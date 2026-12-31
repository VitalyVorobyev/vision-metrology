#!/usr/bin/env python3
"""Assemble and verify the static portal site for vision-metrology.

Generates `/performance/index.html` from `docs/performance.md`,
`docs/assets/showcase-benchmarks.json` and the rendered `docs/assets/showcase-*.png` overlays (copying referenced images
into `/performance/img/`), copies `site/index.html` and `site/img/`, optionally
merges prebuilt mdBook (`--book-dir`), rustdoc (`--api-dir`), and WASM Playbook
(`--playbook-dir`) bundles, writes legacy crate redirects, and checks that all
local assets and internal anchor fragments resolve.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
GITHUB_BLOB_BASE = "https://github.com/VitalyVorobyev/vision-metrology/blob/main"
BENCHMARKS_JSON = REPO / "docs" / "assets" / "showcase-benchmarks.json"
ASSETS_DIR = REPO / "docs" / "assets"

INLINE_CODE_RE = re.compile(r"(`[^`]+`)")

def accuracy_rows(guide: str, title: str, count: int) -> list[list[str]]:
    """Read the `count` five-column tables of the section `title`, before its specialist sweeps."""
    _, heading, section = guide.partition(f"## {title}\n")
    if not heading:
        raise ValueError(f"Missing section {title!r} in docs/performance.md")
    section = re.split(r"\n###? ", section, maxsplit=1)[0]
    tables = [block for block in section.split("\n\n") if block.startswith("| Operator |")]
    if len(tables) != count:
        raise ValueError(f"Expected {count} tables under {title!r} in docs/performance.md")
    rows = []
    for table in tables:
        header, separator, *body = table.splitlines()
        if not (
            header.startswith("| Operator | Unit | Worst ")
            and "| Worst σ | Envelope" in header
            and separator.startswith("|---")
            and body
        ):
            raise ValueError(f"Unexpected accuracy table format: {header}")
        for line in body:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells) != 5 or not all(cells) or " / " not in cells[-1]:
                raise ValueError(f"Malformed accuracy row: {line}")
            rows.append(cells)
    return rows


def render_inline_code(text: str) -> str:
    """Escape HTML text while turning backticked spans into `<code>...</code>`."""
    parts: list[str] = []
    pos = 0
    for m in INLINE_CODE_RE.finditer(text):
        if m.start() > pos:
            parts.append(html.escape(text[pos : m.start()]))
        parts.append(f"<code>{html.escape(m.group(0)[1:-1])}</code>")
        pos = m.end()
    if pos < len(text):
        parts.append(html.escape(text[pos:]))
    return "".join(parts)


def format_ms(val: float) -> str:
    if val < 1.0:
        return f"{val:.3f} ms"
    if val < 10.0:
        return f"{val:.2f} ms"
    return f"{val:.1f} ms"


def format_fps(fps: float) -> str:
    if fps >= 100.0:
        return f"{fps:.0f} FPS"
    return f"{fps:.1f} FPS"


def render_task_cards(tasks: list[dict[str, Any]]) -> str:
    cards: list[str] = ['<div class="task-grid">']
    for item in tasks:
        image = str(item["image"])
        title = str(item["title"])
        module = str(item["module"])
        width = int(item["width"])
        height = int(item["height"])
        pixel_format = str(item["pixel_format"])
        task_desc = str(item["task"])
        output_summary = str(item["output_summary"])
        # A task whose pipeline has not been timed on an idle machine has no time.
        timing = "<span class=\"fps\">not timed</span>"
        if "median_ms" in item:
            timing = f"""<span class="ms">{html.escape(format_ms(float(item["median_ms"])))}</span>
        <span class="fps">{html.escape(format_fps(float(item["fps"])))}</span>
        <span class="fps">{html.escape(str(item["measured"]))}</span>"""
        source_credit = str(item["source_credit"])

        img_src = f"./img/{html.escape(image, quote=True)}"
        cards.append(
            f"""<article class="task-card">
  <a class="thumb" href="{img_src}" target="_blank" rel="noopener" title="Open full-resolution {html.escape(title, quote=True)}">
    <img src="{img_src}" alt="{html.escape(title, quote=True)}" loading="lazy" />
  </a>
  <div class="card-body">
    <div class="card-top">
      <div class="card-titles">
        <h3>{html.escape(title)}</h3>
        <div class="badges">
          <span class="mod-badge"><code>{html.escape(module)}</code></span>
          <span class="res-pill">{width}&times;{height} &middot; <code>{html.escape(pixel_format)}</code></span>
        </div>
      </div>
      <div class="timing">
        {timing}
      </div>
    </div>
    <p class="task-desc">{render_inline_code(task_desc)}</p>
    <p class="task-out"><span>Result:</span> {render_inline_code(output_summary)}</p>
    <p class="credit">{html.escape(source_credit)}</p>
  </div>
</article>"""
        )
    cards.append("</div>")
    return "\n".join(cards)


def render_scaling_table(scaling: list[dict[str, Any]]) -> str:
    max_sxga = max((float(r["sxga_ms"]) for r in scaling), default=1.0)
    rows: list[str] = [
        '<div class="card"><div class="table-wrap"><table class="scale-table"><thead><tr>',
        "<th>Operation</th>",
        '<th class="num">640&times;480</th>',
        '<th class="num">1280&times;1024</th>',
        '<th class="num">Scale</th>',
        '<th class="bar-col">1280&times;1024 cost</th>',
        "<th>Notes</th>",
        "</tr></thead><tbody>",
    ]
    for row in scaling:
        op = str(row["op"])
        vga_ms = float(row["vga_ms"])
        sxga_ms = float(row["sxga_ms"])
        ratio = sxga_ms / vga_ms if vga_ms > 0.0 else 0.0
        pct = max(2.0, 100.0 * (sxga_ms / max_sxga)) if max_sxga > 0.0 else 2.0
        notes = str(row["notes"])
        rows.append(
            "<tr>"
            f"<td>{render_inline_code(op)}</td>"
            f'<td class="num">{html.escape(format_ms(vga_ms))}</td>'
            f'<td class="num"><strong>{html.escape(format_ms(sxga_ms))}</strong></td>'
            f'<td class="num muted">{ratio:.1f}&times;</td>'
            f'<td class="bar-col"><div class="track"><div class="fill" style="width:{pct:.1f}%"></div></div></td>'
            f'<td class="notes">{render_inline_code(notes)}</td>'
            "</tr>"
        )
    rows.append("</tbody></table></div></div>")
    return "\n".join(rows)


def render_accuracy_table(title: str, count: int) -> str:
    rows: list[str] = [
        '<div class="card"><div class="table-wrap"><table><thead><tr>',
        "<th>Operator and quantity</th>",
        "<th>Unit</th>",
        '<th class="num">Measured |Bias|</th>',
        '<th class="num">Measured &sigma;</th>',
        '<th class="num">Test limit (Bias / &sigma;)</th>',
        "</tr></thead><tbody>",
    ]
    guide = (REPO / "docs" / "performance.md").read_text(encoding="utf-8")
    for op, unit, bias, sigma, envelope in accuracy_rows(guide, title, count):
        rows.append(
            "<tr>"
            f"<td>{render_inline_code(op)}</td>"
            f"<td class=\"muted\">{html.escape(unit)}</td>"
            f'<td class="num"><code>{html.escape(bias)}</code></td>'
            f'<td class="num"><code>{html.escape(sigma)}</code></td>'
            f'<td class="num"><code>{html.escape(envelope)}</code></td>'
            "</tr>"
        )
    rows.append("</tbody></table></div></div>")
    return "\n".join(rows)


# The rows of "On photographs" in the performance guide, and the tasks whose time they repeat.
GUIDE_TIMES = {
    "Shape matching, full 360°": "shape-matching",
    "Contours": "contours",
    "Line segments": "lsd",
    "Calipers and circle fit": "outliers",
    "Ribbon tracking": "ribbon",
    "Masked translation": "registration",
}


def check_guide_times(tasks: list[dict[str, Any]]) -> None:
    guide = (REPO / "docs" / "performance.md").read_text(encoding="utf-8")
    section = guide.split("On photographs", 1)[1].split("On synthetic frames", 1)[0]
    times = {t["id"]: float(t["median_ms"]) for t in tasks if "median_ms" in t}
    for row, task in GUIDE_TIMES.items():
        found = re.search(rf"^\| {re.escape(row)} \|.*\| ([0-9.]+) ms \|$", section, re.M)
        digits = len(found[1].partition(".")[2]) if found else 0
        # Two significant digits or more: "0 ms" is right for 0.33 ms, and says nothing.
        short = found and len(found[1].replace(".", "").lstrip("0")) < 2
        if not found or short or float(found[1]) != round(times[task], digits):
            print(f"ERROR: performance.md, {row}: not the {times[task]} ms of {task}", file=sys.stderr)
            sys.exit(1)


PERFORMANCE_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>vision-metrology &middot; Performance &amp; accuracy</title>
<meta name="description" content="Real-image task benchmarks with exact resolutions and outputs, VGA/SXGA scaling, and measured subpixel accuracy envelopes for vision-metrology." />
<link rel="icon" type="image/svg+xml" href="../img/vv-logo.svg" />
<style>
  :root {{
    color-scheme: dark;
    --bg: #060a14; --blue: #5b9dff; --amber: #f2a93d; --teal: #33c6e3;
    --green: #3ddc84; --ink: #d8e3f2; --muted: #8294b0;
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
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 30px 24px 80px; }}
  a {{ color: var(--blue); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  a.back {{ color: var(--muted); font-size: 13px; display: inline-flex; align-items: center; gap: 6px; }}
  a.back:hover {{ color: var(--ink); text-decoration: none; }}
  header.top {{ margin: 14px 0 20px; }}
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
  .sub {{ color: var(--muted); max-width: 78ch; margin: 0; }}
  .chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 18px 0 18px;
  }}
  .chip {{
    padding: 7px 13px;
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
    padding: 5px 12px;
    border: 1px solid var(--edge);
    border-radius: 8px;
    background: var(--card);
    color: var(--ink);
  }}
  .toc a:hover {{ border-color: rgba(91,157,255,.5); color: var(--blue); text-decoration: none; }}
  h2 {{
    margin: 34px 0 8px;
    font-size: 21px;
    font-weight: 650;
    color: #eef4fb;
  }}
  .section-lead {{
    margin: 0 0 16px;
    color: var(--muted);
    max-width: 78ch;
    font-size: 14px;
  }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.87em;
    color: #c8d8f0;
    background: rgba(27, 39, 64, 0.55);
    padding: 1px 5px;
    border-radius: 5px;
  }}
  .task-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
    margin-bottom: 28px;
  }}
  .task-card {{
    border: 1px solid var(--edge);
    border-radius: 14px;
    background: linear-gradient(180deg, var(--card), #070d18);
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .thumb {{
    display: block;
    background: #040811;
    border-bottom: 1px solid var(--edge);
  }}
  .thumb img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .card-body {{
    padding: 15px 17px 16px;
    display: flex;
    flex-direction: column;
    gap: 9px;
    flex: 1;
  }}
  .card-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
  }}
  .card-titles h3 {{
    margin: 0 0 6px;
    font-size: 16px;
    font-weight: 650;
    color: #eef4fb;
    line-height: 1.25;
  }}
  .badges {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }}
  .mod-badge code {{
    color: var(--teal);
    background: rgba(51, 198, 227, 0.12);
    border: 1px solid rgba(51, 198, 227, 0.28);
  }}
  .res-pill {{
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .timing {{
    text-align: right;
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .timing .ms {{
    display: block;
    font-size: 18px;
    font-weight: 700;
    color: var(--green);
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
  }}
  .timing .fps {{
    display: block;
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .task-desc {{
    margin: 0;
    font-size: 13.5px;
    color: var(--ink);
  }}
  .task-out {{
    margin: 0;
    font-size: 12.8px;
    color: #c8d8f0;
  }}
  .task-out span {{
    color: var(--amber);
    font-weight: 600;
  }}
  .credit {{
    margin: auto 0 0;
    padding-top: 6px;
    border-top: 1px solid rgba(27, 39, 64, 0.7);
    font-size: 11.5px;
    color: var(--muted);
  }}
  .card {{
    border: 1px solid var(--edge);
    border-radius: 14px;
    background: linear-gradient(180deg, var(--card), #070d18);
    padding: 14px 18px;
    margin: 12px 0 24px;
  }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--edge); vertical-align: middle; }}
  tbody tr:last-child td {{ border-bottom: none; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: .05em; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  td.muted {{ color: var(--muted); }}
  td.notes {{ color: var(--muted); font-size: 12.8px; }}
  th.bar-col, td.bar-col {{ min-width: 140px; }}
  .track {{
    background: var(--track);
    border-radius: 6px;
    height: 12px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,.04);
  }}
  .fill {{
    height: 100%;
    border-radius: 6px;
    background: linear-gradient(90deg, var(--blue), var(--teal));
  }}
  .foot {{
    color: var(--muted);
    font-size: 12.5px;
    margin-top: 40px;
    border-top: 1px solid var(--edge);
    padding-top: 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px 16px;
  }}
  @media (max-width: 820px) {{
    .task-grid {{ grid-template-columns: 1fr; }}
    .card-top {{ flex-direction: column; gap: 6px; }}
    .timing {{ text-align: left; display: flex; gap: 10px; align-items: baseline; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <a class="back" href="../">&larr; vision-metrology</a>
  <header class="top">
    <h1>Performance &amp; accuracy</h1>
    <p class="sub">
      Single-thread timings tied directly to the actual images, pixel dimensions, and outputs produced
      by each pipeline — plus VGA-to-SXGA resolution scaling and synthetic accuracy bounds.
    </p>
  </header>
  <div class="chips">
    <span class="chip">Host: <b>{host}</b></span>
    <span class="chip">Showcase tasks: <b>{task_count} examples</b></span>
  </div>
  <nav class="toc" aria-label="Sections">
    <a href="#benchmarks">Example tasks</a>
    <a href="#scaling">Resolution scaling</a>
    <a href="#accuracy">Subpixel accuracy</a>
    <a href="#limits">Limits</a>
  </nav>

  <h2 id="benchmarks">Example tasks</h2>
  <p class="section-lead">
    Each card shows the processed output image (click to open full resolution), input dimensions,
    median single-thread execution time with its date and commit, where one was taken, and the measured result. What each number is compared with is in
    <a href="{perf_doc_url}#what-is-proven">what is proven</a>.
  </p>
  {task_cards_html}

  <h2 id="scaling">Resolution scaling (VGA vs SXGA)</h2>
  <p class="section-lead">
    Single-thread median times comparing 640&times;480 (VGA) and 1280&times;1024 (SXGA, 4.27&times; pixel count) frames.
    Measured {scaling_measured}.
  </p>
  {scaling_table_html}

  <h2 id="accuracy">Subpixel accuracy on synthetic images</h2>
  <p class="section-lead">
    Bias and spread with known truth. Each row is the worst of its conditions, which
    <a href="{perf_doc_url}#accuracy-in-ordinary-conditions">the guide</a> lists.
    A real part adds the errors of its light and its shape.
  </p>
  {ordinary_table_html}
  <h2 id="limits">Limits of the tested conditions</h2>
  <p class="section-lead">
    The same up to hard conditions, such as a blur of 3 px with 5 grey levels of noise: limits, not what to expect.
    The edge and caliper rows do not look for the worst place within a pixel, as those above do.
  </p>
  {accuracy_table_html}

  <div class="foot">
    <span>Measurement methods and limitations: <a href="{perf_doc_url}">the guide</a></span>
    <span>&middot;</span>
    <span><a href="{attrib_url}">Image sources &amp; licenses</a></span>
    <span>&middot;</span>
    <span><a href="../book/">Book</a></span>
    <span>&middot;</span>
    <span><a href="../api/">API reference</a></span>
    <span>&middot;</span>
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
    tasks: list[dict[str, Any]],
    scaling: list[dict[str, Any]],
) -> None:
    errors: list[str] = []
    index_html = (out_dir / "index.html").read_text(encoding="utf-8")

    for href in re.findall(r'(?:href|src)="(\./[^"]+)"', index_html):
        rel = href[2:]
        if href.endswith("/"):
            if rel.rstrip("/") not in {"book", "api", "playbook", "performance"}:
                errors.append(f"site/index.html: unexpected portal section {href}")
        elif not (out_dir / rel).is_file():
            errors.append(f"site/index.html: missing static asset {rel}")

    if not perf_html.strip():
        errors.append("generated performance/index.html is empty")
    if not tasks:
        errors.append("showcase-benchmarks.json produced zero tasks")
    if not scaling:
        errors.append("showcase-benchmarks.json produced zero scaling rows")

    for line_no, raw_line in enumerate(perf_html.splitlines(), start=1):
        if raw_line.lstrip().startswith("|"):
            errors.append(f"performance/index.html:{line_no}: unparsed Markdown table line")
            break

    perf_dir = out_dir / "performance"
    for ref in re.findall(r'(?:src|href)="(\./img/[^"]+)"', perf_html):
        target = perf_dir / ref[2:]
        if not target.is_file() or target.stat().st_size == 0:
            errors.append(f"performance/index.html: missing or empty image {ref}")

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

    report = json.loads(BENCHMARKS_JSON.read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = list(report["tasks"])
    scaling: list[dict[str, Any]] = list(report["scaling"])

    check_guide_times(tasks)
    perf_dir = out_dir / "performance"
    perf_img_dir = perf_dir / "img"
    perf_img_dir.mkdir(parents=True, exist_ok=True)
    for item in tasks:
        img_name = str(item["image"])
        src_img = ASSETS_DIR / img_name
        if not src_img.is_file():
            print(f"ERROR: missing showcase image {src_img}", file=sys.stderr)
            sys.exit(1)
        shutil.copy2(src_img, perf_img_dir / img_name)

    perf_html = PERFORMANCE_HTML_TEMPLATE.format(
        host=html.escape(str(report["host"])),
        task_count=len(tasks),
        task_cards_html=render_task_cards(tasks),
        scaling_measured=html.escape(str(report["scaling_measured"])),
        scaling_table_html=render_scaling_table(scaling),
        ordinary_table_html=render_accuracy_table("Accuracy in ordinary conditions", 1),
        accuracy_table_html=render_accuracy_table("Accuracy envelopes", 2),
        perf_doc_url="../book/guides/performance.html",
        attrib_url=f"{GITHUB_BLOB_BASE}/docs/assets/ATTRIBUTION.md",
    )
    (perf_dir / "index.html").write_text(perf_html, encoding="utf-8")

    heading_ids = {"benchmarks", "scaling", "accuracy", "limits"}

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

    verify_site(out_dir, perf_html, heading_ids, tasks, scaling)
    print(f"site verified cleanly at {out_dir} ({len(tasks)} visual task benchmarks, {len(scaling)} scaling rows)")


if __name__ == "__main__":
    main()
