#!/usr/bin/env python3
"""Assemble and verify the static portal site for vision-metrology.

Generates `/performance/index.html` directly from `docs/performance.md` (single
source of truth), copies `site/index.html` and `site/img/`, optionally merges
prebuilt mdBook (`--book-dir`), rustdoc (`--api-dir`), and WASM Playbook
(`--playbook-dir`) bundles, writes legacy crate redirects, and checks that all
local assets and internal anchor fragments resolve.
"""

from __future__ import annotations

import argparse
import html
import posixpath
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GITHUB_BLOB_BASE = "https://github.com/VitalyVorobyev/vision-metrology/blob/main"

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
LIST_ITEM_RE = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.+)$")
CODE_FENCE_RE = re.compile(r"^\s*```([A-Za-z0-9_+-]*)\s*$")
INLINE_TOKEN_RE = re.compile(
    r"(`[^`]+`|\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*|\*[^*]+\*)"
)
TIME_SINGLE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(ns|µs|us|ms|s)\s*$")


def github_slug(title: str, seen: dict[str, int]) -> str:
    """Compute a GitHub-style heading slug, disambiguating duplicates."""
    plain = re.sub(r"`([^`]+)`", r"\1", title)
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
    plain = re.sub(r"\*\*([^*]+)\*\*", r"\1", plain)
    slug = plain.strip().lower()
    slug = re.sub(r"[^\w\s-]", "", slug, flags=re.UNICODE)
    slug = re.sub(r"\s+", "-", slug).strip("-")
    if not slug:
        slug = "section"
    count = seen.get(slug, 0)
    seen[slug] = count + 1
    return slug if count == 0 else f"{slug}-{count}"


def rewrite_href(href: str) -> str:
    """Keep #anchors and external URLs; map docs/-relative links to GitHub."""
    if href.startswith("#") or href.startswith("http://") or href.startswith("https://"):
        return href
    path_part, sep, frag = href.partition("#")
    norm = posixpath.normpath(posixpath.join("docs", path_part))
    if norm.startswith("../"):
        norm = norm.lstrip("./")
    url = f"{GITHUB_BLOB_BASE}/{norm}"
    return f"{url}#{frag}" if sep else url


def render_inline(text: str) -> str:
    """Render inline code, Markdown links, bold, and italic into safe HTML."""
    out: list[str] = []
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            out.append(html.escape(text[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`"):
            out.append(f"<code>{html.escape(tok[1:-1])}</code>")
        elif tok.startswith("["):
            split = tok.find("](")
            label = tok[1:split]
            href = rewrite_href(tok[split + 2 : -1])
            out.append(
                f'<a href="{html.escape(href, quote=True)}">{render_inline(label)}</a>'
            )
        elif tok.startswith("**") and tok.endswith("**"):
            out.append(f"<strong>{render_inline(tok[2:-2])}</strong>")
        elif tok.startswith("*") and tok.endswith("*"):
            out.append(f"<em>{render_inline(tok[1:-1])}</em>")
        pos = m.end()
    if pos < len(text):
        out.append(html.escape(text[pos:]))
    return "".join(out)


def split_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def is_table_sep(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def parse_align(sep_cell: str) -> str:
    if sep_cell.startswith(":") and sep_cell.endswith(":"):
        return "center"
    if sep_cell.endswith(":"):
        return "right"
    return "left"


def parse_time_us(cell: str) -> float | None:
    """Parse a single duration cell like `3.4 ms` or `2.6 µs` into microseconds."""
    m = TIME_SINGLE_RE.match(cell)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    scale = {"ns": 1e-3, "µs": 1.0, "us": 1.0, "ms": 1e3, "s": 1e6}[unit]
    return val * scale


def render_table(headers: list[str], sep: list[str], rows: list[list[str]]) -> str:
    """Render a pipe table, with visual timing bars for simple 2-col timing tables."""
    aligns = [parse_align(c) for c in sep]
    is_simple_time_table = (
        len(headers) == 2
        and headers[1].strip().lower() == "time"
        and rows
        and all(len(r) == 2 and parse_time_us(r[1]) is not None for r in rows)
    )
    if is_simple_time_table:
        times = [parse_time_us(r[1]) or 0.0 for r in rows]
        max_us = max(times) if times else 1.0
        parts = ['<div class="card"><div class="bars">']
        for (op, raw_time), t_us in zip(rows, times):
            pct = max(1.2, 100.0 * (t_us / max_us)) if max_us > 0 else 1.2
            parts.append(
                '<div class="barrow">'
                f'<div class="bl">{render_inline(op)}</div>'
                f'<div class="track"><div class="fill" style="width:{pct:.1f}%"></div></div>'
                f'<div class="bv">{render_inline(raw_time)}</div>'
                "</div>"
            )
        parts.append("</div></div>")
        return "\n".join(parts)

    parts = ['<div class="card"><div class="table-wrap"><table><thead><tr>']
    for i, h in enumerate(headers):
        cls = ' class="num"' if (i < len(aligns) and aligns[i] == "right") else ""
        parts.append(f"<th{cls}>{render_inline(h)}</th>")
    parts.append("</tr></thead><tbody>")
    for r in rows:
        parts.append("<tr>")
        for i, cell in enumerate(r):
            is_num_col = i < len(aligns) and aligns[i] == "right"
            looks_numeric = bool(
                re.fullmatch(r"[-+~<>≤≥]?\s*[0-9][\d\s.,/–×°%µumsknxa-zA-Z()±]*", cell)
            )
            cls = ' class="num"' if (is_num_col or (i > 0 and looks_numeric and len(cell) <= 24)) else ""
            parts.append(f"<td{cls}>{render_inline(cell)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div></div>")
    return "\n".join(parts)


def convert_performance_markdown(md_text: str) -> tuple[str, set[str], list[tuple[str, str]]]:
    """Convert docs/performance.md into body HTML, heading IDs, and h2 TOC."""
    lines = md_text.splitlines()
    blocks: list[str] = []
    heading_ids: set[str] = set()
    toc_h2: list[tuple[str, str]] = []
    seen_slugs: dict[str, int] = {}

    i = 0
    first_h1_skipped = False

    def flush_paragraph(buf: list[str]) -> None:
        if not buf:
            return
        text = " ".join(s.strip() for s in buf)
        blocks.append(f"<p>{render_inline(text)}</p>")
        buf.clear()

    para_buf: list[str] = []
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush_paragraph(para_buf)
            i += 1
            continue

        # Code fence
        m_fence = CODE_FENCE_RE.match(line)
        if m_fence:
            flush_paragraph(para_buf)
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not CODE_FENCE_RE.match(lines[i]):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing fence
            blocks.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Heading
        m_head = HEADING_RE.match(line)
        if m_head:
            flush_paragraph(para_buf)
            level = len(m_head.group(1))
            title = m_head.group(2)
            slug = github_slug(title, seen_slugs)
            heading_ids.add(slug)
            if level == 1 and not first_h1_skipped:
                first_h1_skipped = True
                i += 1
                continue
            if level == 2:
                toc_h2.append((slug, re.sub(r"`([^`]+)`", r"\1", title)))
            blocks.append(f'<h{level} id="{html.escape(slug, quote=True)}">{render_inline(title)}</h{level}>')
            i += 1
            continue

        # Pipe table
        if (
            line.lstrip().startswith("|")
            and i + 1 < len(lines)
            and lines[i + 1].lstrip().startswith("|")
            and is_table_sep(split_pipe_row(lines[i + 1]))
        ):
            flush_paragraph(para_buf)
            headers = split_pipe_row(lines[i])
            sep = split_pipe_row(lines[i + 1])
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(split_pipe_row(lines[i]))
                i += 1
            blocks.append(render_table(headers, sep, rows))
            continue

        # Unordered / ordered list (including nested 2-space sublists)
        m_list = LIST_ITEM_RE.match(line)
        if m_list:
            flush_paragraph(para_buf)
            list_html: list[str] = []
            items: list[tuple[int, bool, list[str]]] = []
            while i < len(lines):
                cur = lines[i]
                if not cur.strip():
                    # Look ahead to see if the list continues after a blank line.
                    if i + 1 < len(lines) and LIST_ITEM_RE.match(lines[i + 1]):
                        i += 1
                        continue
                    break
                m_item = LIST_ITEM_RE.match(cur)
                if m_item:
                    indent = len(m_item.group(1))
                    ordered = m_item.group(2)[0].isdigit()
                    items.append((indent, ordered, [m_item.group(3).strip()]))
                    i += 1
                elif cur.startswith("  ") and items:
                    items[-1][2].append(cur.strip())
                    i += 1
                else:
                    break

            base_indent = min(it[0] for it in items)
            top_tag = "ol" if items[0][1] else "ul"
            list_html.append(f"<{top_tag}>")
            in_sub = False
            sub_tag = "ul"
            for idx, (indent, ordered, item_lines) in enumerate(items):
                text = " ".join(item_lines)
                if indent > base_indent and not in_sub:
                    sub_tag = "ol" if ordered else "ul"
                    # Append sub-list inside the previous <li> if possible.
                    if list_html and list_html[-1].endswith("</li>"):
                        list_html[-1] = list_html[-1][:-5]
                    list_html.append(f"<{sub_tag}>")
                    in_sub = True
                elif indent == base_indent and in_sub:
                    list_html.append(f"</{sub_tag}></li>")
                    in_sub = False
                list_html.append(f"<li>{render_inline(text)}</li>")
            if in_sub:
                list_html.append(f"</{sub_tag}></li>")
            list_html.append(f"</{top_tag}>")
            blocks.append("\n".join(list_html))
            continue

        para_buf.append(line)
        i += 1

    flush_paragraph(para_buf)
    return "\n".join(blocks), heading_ids, toc_h2


PERFORMANCE_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>vision-metrology · Performance &amp; accuracy</title>
<meta name="description" content="Single-thread speed benchmarks, synthetic subpixel accuracy envelopes, and real-data evaluations for vision-metrology." />
<link rel="icon" type="image/svg+xml" href="../img/vv-logo.svg" />
<style>
  :root {{
    color-scheme: dark;
    --bg: #060a14; --blue: #5b9dff; --amber: #f2a93d; --teal: #33c6e3;
    --green: #3ddc84; --rose: #ff6b6b; --ink: #d8e3f2; --muted: #8294b0;
    --card: #0b1426; --edge: #1b2740; --track: #0e1726;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background:
      radial-gradient(1100px 700px at 14% -10%, rgba(91,157,255,.12), transparent 60%),
      radial-gradient(1000px 720px at 102% 112%, rgba(61,220,132,.08), transparent 60%),
      var(--bg);
    color: var(--ink);
    font: 15px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 30px 24px 80px; }}
  a {{ color: var(--blue); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  a.back {{ color: var(--muted); font-size: 13px; display: inline-flex; align-items: center; gap: 6px; }}
  a.back:hover {{ color: var(--ink); text-decoration: none; }}
  header.top {{ margin: 14px 0 22px; }}
  h1 {{
    margin: 0 0 10px;
    font-size: clamp(30px, 5vw, 44px);
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(96deg, var(--green), #eef4fb 55%, var(--blue));
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
  }}
  .sub {{ color: var(--muted); max-width: 74ch; margin: 0; }}
  .chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 20px 0 18px;
  }}
  .chip {{
    padding: 8px 14px;
    border: 1px solid var(--edge);
    border-radius: 999px;
    background: rgba(11, 20, 38, 0.85);
    font-size: 12.5px;
    color: var(--muted);
  }}
  .chip b {{ color: #eef4fb; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .toc {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 0 0 28px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--edge);
  }}
  .toc a {{
    font-size: 12.5px;
    padding: 5px 11px;
    border: 1px solid var(--edge);
    border-radius: 8px;
    background: var(--card);
    color: var(--ink);
  }}
  .toc a:hover {{ border-color: rgba(91,157,255,.5); color: var(--blue); text-decoration: none; }}
  h2 {{
    margin: 38px 0 12px;
    padding-top: 12px;
    border-top: 1px solid var(--edge);
    font-size: 21px;
    font-weight: 650;
    color: #eef4fb;
  }}
  h3 {{ margin: 26px 0 10px; font-size: 16.5px; font-weight: 650; color: var(--teal); }}
  p {{ margin: 10px 0 14px; max-width: 78ch; }}
  ul, ol {{ margin: 10px 0 16px; padding-left: 22px; max-width: 78ch; }}
  li {{ margin: 6px 0; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.88em;
    color: #c8d8f0;
    background: rgba(27, 39, 64, 0.55);
    padding: 1px 5px;
    border-radius: 5px;
  }}
  pre {{
    padding: 14px 16px;
    border: 1px solid var(--edge);
    border-radius: 10px;
    background: var(--card);
    overflow-x: auto;
  }}
  pre code {{ background: none; padding: 0; }}
  .card {{
    border: 1px solid var(--edge);
    border-radius: 14px;
    background: linear-gradient(180deg, var(--card), #070d18);
    padding: 16px 18px;
    margin: 14px 0 22px;
  }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--edge); vertical-align: top; }}
  tbody tr:last-child td {{ border-bottom: none; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: .05em; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .bars {{ display: flex; flex-direction: column; gap: 6px; }}
  .barrow {{ display: grid; grid-template-columns: minmax(180px, 340px) 1fr 120px; align-items: center; gap: 12px; }}
  .barrow .bl {{ font-size: 13px; color: var(--ink); }}
  .track {{
    background: var(--track);
    border-radius: 6px;
    height: 16px;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,.04);
  }}
  .fill {{
    height: 100%;
    border-radius: 6px;
    background: linear-gradient(90deg, var(--blue), var(--teal));
  }}
  .barrow .bv {{ font-size: 12.5px; font-variant-numeric: tabular-nums; color: #eef4fb; text-align: right; white-space: nowrap; }}
  .foot {{
    color: var(--muted);
    font-size: 12.5px;
    margin-top: 44px;
    border-top: 1px solid var(--edge);
    padding-top: 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px 18px;
  }}
  @media (max-width: 680px) {{
    .barrow {{ grid-template-columns: 1fr; gap: 4px; }}
    .barrow .bv {{ text-align: left; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <a class="back" href="../">&larr; vision-metrology</a>
  <header class="top">
    <h1>Performance &amp; accuracy</h1>
    <p class="sub">
      Measured single-thread benchmarks on Apple M4 Pro, deterministic synthetic accuracy envelopes
      pinned in CI (<code>tests/accuracy.rs</code>), and evaluations on real industrial captures —
      rendered directly from <code>docs/performance.md</code>.
    </p>
  </header>
  <div class="chips">
    <span class="chip">Host: <b>Apple M4 Pro · 1 thread · release</b></span>
    <span class="chip">360° shape find (1280×1024): <b>3.4 ms</b></span>
    <span class="chip">Tracked find (±60 px ROI): <b>1.5 ms</b></span>
    <span class="chip">Circle fit (500 pts): <b>2.6 µs</b></span>
    <span class="chip">Strip caliper (40 px): <b>0.39 µs</b></span>
  </div>
  <nav class="toc" aria-label="Sections">
    {toc_links}
  </nav>
  {body_html}
  <div class="foot">
    <span>Generated from <a href="https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/performance.md">docs/performance.md</a></span>
    <span>·</span>
    <span><a href="../book/">Book</a></span>
    <span>·</span>
    <span><a href="../api/">API reference</a></span>
    <span>·</span>
    <span><a href="../playbook/">Playbook</a></span>
  </div>
</div>
</body>
</html>
"""


def write_redirect(path: Path, target: str, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta http-equiv="refresh" content="0; url={html.escape(target, quote=True)}" />
  <title>{html.escape(title)}</title>
</head>
<body>
  <a href="{html.escape(target, quote=True)}">Go to {html.escape(title)}</a>
</body>
</html>
""",
        encoding="utf-8",
    )


def verify_site(
    out_dir: Path,
    perf_html: str,
    heading_ids: set[str],
    toc_h2: list[tuple[str, str]],
) -> None:
    errors: list[str] = []
    index_html = (out_dir / "index.html").read_text(encoding="utf-8")

    for href in re.findall(r'(?:href|src)="(\./[^"]+)"', index_html):
        rel = href[2:]
        if href.endswith("/"):
            # Must exist if assembled, or at least point to known portal sections.
            if rel.rstrip("/") not in {"book", "api", "playbook", "performance"}:
                errors.append(f"site/index.html: unexpected portal section {href}")
        elif not (out_dir / rel).is_file():
            errors.append(f"site/index.html: missing static asset {rel}")

    if not perf_html.strip():
        errors.append("generated performance/index.html is empty")
    if not toc_h2:
        errors.append("docs/performance.md produced zero h2 sections")

    for line_no, raw_line in enumerate(perf_html.splitlines(), start=1):
        if raw_line.lstrip().startswith("|"):
            errors.append(f"performance/index.html:{line_no}: unparsed Markdown table line")
            break

    for frag in re.findall(r'href="#([^"]+)"', perf_html):
        if frag not in heading_ids:
            errors.append(f"performance/index.html: broken internal anchor #{frag}")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)


def copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "target" / "site-check")
    parser.add_argument("--book-dir", type=Path, default=None)
    parser.add_argument("--api-dir", type=Path, default=None)
    parser.add_argument("--playbook-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out if args.out.is_absolute() else REPO / args.out
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(REPO / "site" / "index.html", out_dir / "index.html")
    copy_dir(REPO / "site" / "img", out_dir / "img")

    perf_md = (REPO / "docs" / "performance.md").read_text(encoding="utf-8")
    body_html, heading_ids, toc_h2 = convert_performance_markdown(perf_md)
    toc_links = "\n    ".join(
        f'<a href="#{html.escape(slug, quote=True)}">{html.escape(title)}</a>'
        for slug, title in toc_h2
    )
    perf_html = PERFORMANCE_HTML_TEMPLATE.format(toc_links=toc_links, body_html=body_html)
    perf_dir = out_dir / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    (perf_dir / "index.html").write_text(perf_html, encoding="utf-8")

    if args.book_dir is not None:
        src = args.book_dir if args.book_dir.is_absolute() else REPO / args.book_dir
        copy_dir(src, out_dir / "book")
    if args.api_dir is not None:
        src = args.api_dir if args.api_dir.is_absolute() else REPO / args.api_dir
        copy_dir(src, out_dir / "api")
        write_redirect(out_dir / "api" / "index.html", "vision_metrology/index.html", "vision-metrology API docs")
        for crate in ("vision_metrology", "vm_primitives"):
            write_redirect(
                out_dir / crate / "index.html",
                f"../api/{crate}/index.html",
                f"{crate} API docs",
            )
    if args.playbook_dir is not None:
        src = args.playbook_dir if args.playbook_dir.is_absolute() else REPO / args.playbook_dir
        copy_dir(src, out_dir / "playbook")

    verify_site(out_dir, perf_html, heading_ids, toc_h2)
    print(f"site verified cleanly at {out_dir} ({len(toc_h2)} performance sections)")


if __name__ == "__main__":
    main()
