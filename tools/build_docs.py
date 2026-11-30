"""Build crawlable HTML and Markdown documentation; pip install markdown."""

import html
import json
import re
import shutil
import subprocess
from pathlib import Path

import markdown

root = Path(__file__).resolve().parents[1]
out = root / "_site"
out.mkdir(exist_ok=True)
base = "https://selimyaman.github.io/protectbayes-python/"
css = """body{margin:0;font:17px/1.65 system-ui,sans-serif;color:#182b39;background:#f7f9fc}header{background:#102d40;color:white;padding:25px max(24px,calc((100% - 1060px)/2))}header a{color:#c2eaff;margin-right:18px}main{max-width:1060px;margin:35px auto;padding:0 24px 60px}h1,h2,h3{line-height:1.2;color:#123b50}h1{font-size:2.6rem}h2{margin-top:2em}a{color:#006c91}pre{background:#eaf0f5;padding:18px;overflow:auto;border-radius:8px;font-size:14px}code{font-size:.9em}table{border-collapse:collapse;width:100%;display:block;overflow:auto}th,td{text-align:left;padding:10px;border-bottom:1px solid #ccd7df;vertical-align:top}math{font-size:1.03em}.math-display{overflow-x:auto;padding:0.7rem 0.35rem;margin:1.15rem 0 1.4rem;background:#eef4f8;border-radius:8px}.math-display>math{width:max-content;min-width:100%}blockquote{border-left:4px solid #4e9aa6;padding-left:18px}img{max-width:100%}footer{font-size:14px;color:#405967;border-top:1px solid #ccd7df;padding-top:20px}"""
css += """
.gallery-intro{padding:clamp(1rem,4vw,2.4rem);border-radius:13px;color:#e7f4f7;background:#102d40}
.gallery-intro p{margin:0}
.gallery-intro p+p{margin-top:.5rem;font-size:clamp(1.1rem,4vw,1.65rem);line-height:1.3}
.eyebrow{font-size:.76rem;font-weight:750;letter-spacing:.13em;color:#b1e4e6}
.gallery-nav{display:flex;flex-wrap:wrap;gap:.5rem;margin:1rem 0;padding:0}
.gallery-nav a{padding:.35rem .7rem;border:1px solid #b4cbd3;border-radius:.45rem;font-size:.88rem}
.gallery-figure{background:#fefefe;border:1px solid #d6e2e9;border-radius:12px;margin:1rem 0;overflow:hidden}
.gallery-figure a{display:block}
.gallery-figure img{display:block;width:100%;height:auto}
.gallery-figure figcaption{padding:.9rem 1.1rem;font-size:.92rem;background:#edf4f7}
"""
(out / "style.css").write_text(css)
nav = [
    ("./", "Start"),
    ("docs/field-notes.html", "Field notes"),
    ("docs/anes-vote.html", "Election example"),
    ("docs/mathematics.html", "Mathematics"),
    ("docs/validation.html", "Validation"),
    ("docs/visualizations.html", "Visualizations"),
    ("docs/migration.html", "Migration"),
    ("docs/api.html", "Python API"),
]
meta = json.loads((root / "codemeta.json").read_text())
meta["@context"] = "https://schema.org"
files = [root / "README.md", root / "CONTRIBUTING.md", *sorted((root / "docs").glob("*.md"))]
urls = []
for src in files:
    rel = src.relative_to(root)
    dst = out / rel.with_suffix(".html")
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = src.read_text()
    title = text.splitlines()[0].lstrip("# ")
    if rel.as_posix() == "docs/mathematics.md":
        rendered = subprocess.run(
            ["pandoc", "--from=markdown+tex_math_dollars", "--to=html5", "--mathml",
             "--fail-if-warnings"],
            input=text, text=True, capture_output=True, check=True,
        ).stdout
        expected = len(re.findall(r"^\$\$$", text, re.M)) // 2
        content, wrapped = re.subn(
            r'<p>\s*(<math display="block"[^>]*>.*?</math>)\s*</p>',
            r'<div class="math-display">\1</div>', rendered, flags=re.S,
        )
        if not expected or wrapped != expected or '<math display="inline"' not in content:
            raise SystemExit("Mathematics HTML is missing rendered equations")
    else:
        content = markdown.markdown(text, extensions=["fenced_code", "tables", "toc"])
    content = re.sub(
        r'href="(?!https?://)([^"#]+)\.md(#[^"]*)?"',
        lambda m: 'href="' + m[1] + ".html" + (m[2] or "") + '"',
        content,
    )
    depth = len(rel.parts) - 1
    prefix = "../" * depth
    is_home = rel.as_posix() == "README.md"
    canonical = base if is_home else base + rel.with_suffix(".html").as_posix()
    page_title = (
        "protectBayes for Python | Bayesian partially protected Lasso and elastic net"
        if is_home else f"{title} | protectBayes for Python"
    )
    links = "".join(f'<a href="{prefix}{u}">{t}</a>' for u, t in nav)
    description = "Bayesian partially protected Lasso and elastic net for Python: explicit priors, reproducible inference, posterior prediction and validated samplers."
    if rel.name.startswith("field-"):
        first_paragraph = text.split("\n\n", 2)[1].replace("\n", " ")
        description = first_paragraph.split(". ", 1)[0].rstrip(".") + "."
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(page_title)}</title><meta name="description" content="{html.escape(description, quote=True)}"><link rel="canonical" href="{canonical}"><link rel="alternate" type="text/markdown" href="{rel.name}"><link rel="describedby" href="{prefix}llms.txt"><link rel="stylesheet" href="{prefix}style.css"><script type="application/ld+json">{json.dumps(meta)}</script></head><body><header><strong>protectBayes · Bayesian regression for Python</strong><nav>{links}</nav></header><main>{content}<footer>Selim Yaman · Yasir Atalan · Jeff Gill. MIT licensed. Cite the accompanying articles. <a href="{prefix}docs/release-status.html">Verified release status</a>.</footer></main></body></html>'''
    dst.write_text(page)
    shutil.copyfile(src, out / rel)
    urls.append(canonical)
shutil.copyfile(out / "README.html", out / "index.html")
figures = root / "docs" / "figures"
required_figures = ("coefficients.svg", "prediction.svg", "trace.svg", "diagnostics.svg")
if any(not (figures / name).is_file() for name in required_figures):
    raise SystemExit("Gallery assets missing; run python tools/build_gallery.py")
shutil.copytree(figures, out / "docs" / "figures", dirs_exist_ok=True)
for name in ["CITATION.cff", "codemeta.json", "LICENSE", "llms.txt"]:
    shutil.copyfile(root / name, out / name)
llms = (
    (out / "llms.txt")
    .read_text()
    .replace("https://github.com/selimyaman/protectbayes-python/blob/main/", base)
)
(out / "llms.txt").write_text(llms)
(out / "robots.txt").write_text("User-agent: *\nAllow: /\nSitemap: " + base + "sitemap.xml\n")
(out / "sitemap.xml").write_text(
    '<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
    + "".join("<url><loc>" + u + "</loc></url>" for u in urls)
    + "</urlset>"
)
(out / ".nojekyll").touch()
print(f"Built {len(files)} documentation pages in {out}")
