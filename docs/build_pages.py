"""Build the GitHub Pages version of REPORT_zh.md -> docs/index.html.

Usage (from the repository root):

    .venv\\Scripts\\python.exe docs/build_pages.py

The page is fully static: no Jekyll, no build step on GitHub. Images referenced from the
report as ``results/fig_*.png`` are copied to ``docs/img/`` and rewritten to ``img/...``;
math written as ``$...$`` in the report is rendered by KaTeX from a CDN.
"""
from __future__ import annotations

import html
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
IMG = DOCS / "img"
REPORT = ROOT / "REPORT_zh.md"

PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<style>
:root {{ --fg:#1f2328; --muted:#59636e; --line:#d1d9e0; --bg:#ffffff; --soft:#f6f8fa; --accent:#0969da; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg);
  font: 16px/1.75 -apple-system, "Segoe UI", "Noto Sans SC", "PingFang SC",
        "Microsoft YaHei", Helvetica, Arial, sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 96px; }}
h1, h2, h3, h4 {{ line-height:1.3; margin:1.6em 0 .6em; font-weight:600; }}
h1 {{ font-size:1.9em; border-bottom:1px solid var(--line); padding-bottom:.3em; }}
h2 {{ font-size:1.45em; border-bottom:1px solid var(--line); padding-bottom:.25em; margin-top:2.2em; }}
h3 {{ font-size:1.15em; }}
p, li {{ color:var(--fg); }}
a {{ color:var(--accent); text-decoration:none; }}
a:hover {{ text-decoration:underline; }}
hr {{ border:0; border-top:1px solid var(--line); margin:2.4em 0; }}
blockquote {{ margin:1.2em 0; padding:.2em 1em; color:var(--muted);
  border-left:4px solid var(--line); background:var(--soft); border-radius:0 6px 6px 0; }}
code {{ font-family: ui-monospace, SFMono-Regular, "Cascadia Code", Consolas, monospace;
  font-size:.9em; background:var(--soft); padding:.15em .35em; border-radius:4px; }}
pre {{ background:var(--soft); padding:14px 16px; border-radius:8px; overflow:auto;
  border:1px solid var(--line); font-size:.88em; line-height:1.5; }}
pre code {{ background:none; padding:0; }}
table {{ border-collapse:collapse; width:100%; margin:1.2em 0; font-size:.94em; display:block;
  overflow-x:auto; }}
th, td {{ border:1px solid var(--line); padding:7px 11px; text-align:left; vertical-align:top; }}
th {{ background:var(--soft); font-weight:600; white-space:nowrap; }}
tr:nth-child(even) td {{ background:#fcfcfd; }}
img {{ max-width:100%; height:auto; border:1px solid var(--line); border-radius:8px;
  margin:1em 0; background:#fff; }}
#TOC {{ background:var(--soft); border:1px solid var(--line); border-radius:8px;
  padding:14px 20px; margin:1.6em 0; font-size:.95em; }}
#TOC ul {{ margin:.2em 0 .2em 1em; padding:0; }}
#TOC > ul > li > ul > li > ul {{ display:none; }}
#TOC::before {{ content:"目录"; display:block; font-weight:600; margin-bottom:.3em; }}
footer {{ margin-top:4em; padding-top:1.2em; border-top:1px solid var(--line);
  color:var(--muted); font-size:.9em; }}
</style>
</head>
<body>
<main>
{body}
<footer>ME4670J final project · generated from <code>REPORT_zh.md</code> ·
<a href="https://github.com/{repo}">source on GitHub</a></footer>
</main>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body, {{delimiters:[
    {{left:'$$',right:'$$',display:true}},
    {{left:'$',right:'$',display:false}}],
    throwOnError:false, ignoredTags:['script','noscript','style','textarea','pre','code']}});"></script>
</body>
</html>
"""


def main() -> int:
    if not REPORT.exists():
        print(f"missing {REPORT}", file=sys.stderr)
        return 1
    try:
        import markdown
    except ModuleNotFoundError:
        print("pip install markdown (dev-only, needed to build the docs page)", file=sys.stderr)
        return 1

    text = REPORT.read_text(encoding="utf-8")

    # ---- images: results/xxx -> img/xxx, and copy them next to the page
    IMG.mkdir(parents=True, exist_ok=True)
    for src in sorted((ROOT / "results").glob("*")):
        if src.suffix.lower() in {".png", ".gif", ".jpg", ".svg"}:
            shutil.copy2(src, IMG / src.name)
    text = re.sub(r"\((\.\./)?results/([A-Za-z0-9_\-]+\.(?:png|gif|jpg|svg))\)",
                  r"(img/\2)", text)

    # ---- table of contents after the title block
    lines = text.split("\n")
    if not lines[0].startswith("# "):
        lines.insert(0, "# ME4670J 项目报告")
    lines.insert(1, "\n[TOC]\n")
    text = "\n".join(lines)

    title = lines[0].lstrip("# ").strip()
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"],
        extension_configs={"toc": {"toc_depth": "2-3", "anchorlink": False}},
    )

    page = PAGE.format(title=html.escape(title), body=body,
                       repo="lyc322/me4670j-occlusion-aware-mpc")
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    print(f"wrote {DOCS / 'index.html'} ({len(page) / 1e3:.0f} kB), "
          f"{len(list(IMG.glob('*')))} images copied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
