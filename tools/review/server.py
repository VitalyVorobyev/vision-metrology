#!/usr/bin/env python3
"""Serve the review page on this machine only.

    python tools/review/server.py            # then open the printed address

The page's files, the images and the results are all served from here, and nothing else can be
loaded by the page. Feedback is saved while the reviewer works.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cases as store
import run
from operators import OPERATORS

APP = store.HERE / "app" / "dist"
BUILD_HINT = "The page is not built. Run: cd tools/review/app && bun install && bun run build"
MAX_BODY = 4_000_000
CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
       "font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".woff2": "font/woff2", ".woff": "font/woff",
         ".svg": "image/svg+xml", ".png": "image/png"}


class NotFound(Exception):
    pass


class Review:
    """The cases with their runs and feedback, as the page sees them."""

    def __init__(self, roots: list[store.Root], cases: dict[str, store.Case]):
        self.roots, self.cases = roots, cases
        self.library = run.library()
        self.lock = threading.Lock()

    def case(self, case_id: str) -> store.Case:
        if case_id not in self.cases:
            raise NotFound("no such case")
        return self.cases[case_id]

    def runs(self) -> list[dict]:
        """Every run with the cases it holds in either root: first those of the installed library,
        then the others, each newest first."""
        found: dict[str, dict] = {}
        for root in self.roots:
            for file in sorted((root.dir / "runs").glob("*/manifest.json")):
                m = root.read("runs", file.parent.name, "manifest.json")
                r = found.setdefault(m["run"], {"name": m["run"], "library": m["library"], "date": "", "cases": []})
                r["date"] = max(r["date"], m["date"])
                r["cases"] += [c for c in m["cases"] if c in self.cases]
        mine = self.library["sha256"]
        return sorted(found.values(), key=lambda r: (r["library"]["sha256"] == mine, r["date"]), reverse=True)

    def state(self) -> dict:
        def view(c: store.Case) -> dict:
            kept = {k: c.data.get(k) for k in ("id", "operator", "title", "question", "area", "region", "licence",
                                               "source", "settings", "show", "gain")}
            try:
                store.check_image(c)
                size, problem = store.image_size(c.image), None
            except store.ReviewError as e:
                size, problem = None, str(e)
            return {**kept, "private": c.root.private, "sha256": c.data["sha256"], "size": size, "problem": problem}

        feedback = {c.id: store.load_feedback(c) for c in self.cases.values()}
        return {"cases": [view(c) for c in self.cases.values()], "runs": self.runs(),
                "feedback": {k: f for k, (f, _) in feedback.items() if f},
                "versions": {k: v for k, (_, v) in feedback.items() if v}, "categories": store.CATEGORIES,
                "operators": [{"id": k, "label": o.label, "defaults": o.defaults} for k, o in OPERATORS.items()]}

    def result(self, case_id: str, name: str) -> dict:
        found = self.case(case_id).root.read("runs", name, f"{case_id}.json")
        if found is None:
            raise NotFound("this run has no result for this case")
        return found

    def save(self, body) -> dict:
        store.only(body, {"case", "feedback", "base"}, "body")
        store.need("base" in body, "this page is older than the server: load it again")
        with self.lock:
            return {"version": store.save_feedback(self.case(body.get("case")), body.get("feedback"), body["base"])}

    def newer(self, body) -> dict:
        """What a refused save has to start from."""
        feedback, version = store.load_feedback(self.case(body["case"]))
        return {"feedback": feedback, "version": version}

    def rerun(self, body) -> dict:
        """The case again with other settings, as a run of its own that nothing overwrites."""
        store.only(body, {"case", "settings"}, "body")
        case, changed = self.case(body.get("case")), body.get("settings")
        store.need(isinstance(changed, dict), "settings must be an object")
        with self.lock:
            taken = {p.name for r in self.roots for p in (r.dir / "runs").glob("try-*")}
            taken |= {n for c in self.cases.values() for n in (store.load_feedback(c)[0] or {}).get("runs", {})}
            name = f"try-{next(i for i in range(1, len(taken) + 2) if f'try-{i}' not in taken)}"
            run.run_case(name, case, changed, self.library)
        return {"run": name, "runs": self.runs()}


def static_file(folder: Path, parts: list[str]) -> Path | None:
    """A file of the built page; never one outside its folder."""
    root = folder.resolve()
    if any("\x00" in p for p in parts):
        return None
    path = root.joinpath(*parts).resolve()
    return path if path.is_relative_to(root) and path.is_file() and path.suffix in TYPES else None


class Handler(BaseHTTPRequestHandler):
    server_version = "vm-review"
    server: Server

    def log_message(self, fmt, *args):
        pass

    def send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))),
                            ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                            ("Cross-Origin-Resource-Policy", "same-origin"),
                            ("Content-Security-Policy", CSP), ("Referrer-Policy", "no-referrer")):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, status: int = 200) -> None:
        self.send(status, json.dumps(data, allow_nan=False).encode(), "application/json")

    def ours(self) -> bool:
        """Another site must not reach this server through the browser, by name or by request."""
        names = {f"{h}:{self.server.server_address[1]}" for h in ("127.0.0.1", "localhost", "[::1]")}
        origin = self.headers.get("Origin")
        return (self.headers.get("Host") or "").lower() in names and (
            origin is None or origin.lower() in {f"http://{n}" for n in names})

    def answer(self, action) -> None:
        if not self.ours():
            return self.json({"error": "refused: another host or origin"}, 403)
        try:
            action()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except NotFound as e:
            self.json({"error": str(e)}, 404)
        except (ValueError, TypeError) as e:
            self.json({"error": str(e)}, 400)
        except Exception as e:
            print(f"{self.command} {self.path}: {e!r}", file=sys.stderr)
            self.json({"error": "internal error"}, 500)

    def do_GET(self):
        self.answer(self.get)

    def do_POST(self):
        self.answer(self.post)

    def get(self) -> None:
        parts = [unquote(p) for p in urlsplit(self.path).path.split("/") if p]
        review = self.server.review
        match parts:
            case ["api", "state"]:
                self.json(review.state())
            case ["api", "case", case_id, "image"]:
                case = review.case(case_id)
                store.check_image(case)
                self.send(200, store.png(store.grey(case.image)), "image/png")
            case ["api", "case", case_id, "result", name]:
                self.json(review.result(case_id, name))
            case _:
                if not (APP / "index.html").is_file():
                    return self.json({"error": BUILD_HINT}, 503)
                path = static_file(APP, parts or ["index.html"])
                if path is None:
                    raise NotFound("not found")
                self.send(200, path.read_bytes(), TYPES[path.suffix])

    def post(self) -> None:
        size = int(self.headers.get("Content-Length") or 0)
        store.need(0 < size <= MAX_BODY, "the request has no body, or one that is too large")
        body = json.loads(self.rfile.read(size))
        match self.path:
            case "/api/feedback":
                try:
                    self.json(self.server.review.save(body))
                except store.Stale as e:
                    self.json({"error": str(e), **self.server.review.newer(body)}, 409)
            case "/api/rerun":
                self.json(self.server.review.rerun(body))
            case _:
                raise NotFound("not found")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, review: Review, host: str = "127.0.0.1", port: int = 0):
        store.need(ipaddress.ip_address(host) == ipaddress.ip_address("127.0.0.1"),
                   f"refused: {host} is not this machine only")
        self.review = review
        super().__init__((host, port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run.add_places(parser)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = parser.parse_args()
    try:
        server = Server(Review(*run.places(args)), port=args.port)
    except store.ReviewError as e:
        sys.exit(str(e))
    if not (APP / "index.html").is_file():
        print(BUILD_HINT, file=sys.stderr)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"{len(server.review.cases)} cases at {url}  (Ctrl-C stops)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
