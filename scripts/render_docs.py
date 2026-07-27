"""Render report/paper markdown → journal-style HTML (+ short PDF via fpdf2)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

JOURNAL_CSS = """
@import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,600;0,700;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root {
  --ink: #1a1a1a;
  --muted: #4a5560;
  --rule: #c8cdd3;
  --paper: #faf9f7;
  --panel: #ffffff;
  --accent: #1f4e79;
  --warm: #8b4513;
}
* { box-sizing: border-box; }
html { font-size: 17px; }
body {
  margin: 0;
  font-family: "EB Garamond", "Palatino Linotype", Palatino, Georgia, serif;
  color: var(--ink);
  background:
    linear-gradient(180deg, #eef1f4 0%, #e8ecf0 100%);
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
.page {
  max-width: 720px;
  margin: 2.5rem auto 4rem;
  padding: 2.75rem 3rem 3.25rem;
  background: var(--panel);
  border: 1px solid var(--rule);
  box-shadow: 0 1px 0 rgba(0,0,0,.04), 0 12px 40px rgba(16,42,67,.06);
}
.masthead {
  border-bottom: 1.5px solid var(--ink);
  padding-bottom: .85rem;
  margin-bottom: 1.4rem;
}
.masthead .journal {
  font-family: "IBM Plex Mono", Menlo, monospace;
  font-size: .72rem;
  letter-spacing: .08em;
  text-transform: uppercase;
  color: var(--accent);
  margin: 0 0 .55rem;
}
.masthead .meta {
  display: flex;
  flex-wrap: wrap;
  gap: .4rem .7rem;
  margin-top: .75rem;
}
.chip {
  font-family: "IBM Plex Mono", Menlo, monospace;
  font-size: .68rem;
  letter-spacing: .03em;
  border: 1px solid var(--rule);
  padding: .18rem .45rem;
  color: var(--muted);
  background: var(--paper);
}
.chip.ok { border-color: #9db8a5; color: #1f4e3a; background: #f1f7f3; }
.chip.warn { border-color: #d4b483; color: #6b4f00; background: #fff8ee; }
h1 {
  font-size: 1.85rem;
  font-weight: 700;
  letter-spacing: -0.015em;
  line-height: 1.15;
  margin: 0 0 .35rem;
}
h1 + p { margin-top: 0; }
h2 {
  font-size: 1.15rem;
  font-weight: 700;
  margin: 1.85rem 0 .55rem;
  padding-top: .35rem;
  border-top: 1px solid var(--rule);
}
h3 {
  font-size: 1.02rem;
  font-weight: 600;
  margin: 1.25rem 0 .4rem;
  color: var(--ink);
}
p, li { color: var(--ink); }
p { margin: .55rem 0; }
a { color: var(--accent); text-decoration: none; border-bottom: 1px solid transparent; }
a:hover { border-bottom-color: var(--accent); }
strong { font-weight: 700; }
em { font-style: italic; }
code, pre {
  font-family: "IBM Plex Mono", Menlo, Consolas, monospace;
  font-size: .82em;
}
code {
  background: var(--paper);
  border: 1px solid var(--rule);
  padding: .05em .28em;
}
pre {
  background: var(--paper);
  border: 1px solid var(--rule);
  padding: .75rem 1rem;
  overflow-x: auto;
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: .92rem;
  margin: .85rem 0 1.1rem;
}
th, td {
  border-top: 1px solid var(--rule);
  border-bottom: 1px solid var(--rule);
  padding: .4rem .5rem;
  text-align: left;
  vertical-align: top;
}
th {
  font-family: "IBM Plex Mono", Menlo, monospace;
  font-size: .72rem;
  letter-spacing: .04em;
  text-transform: uppercase;
  color: var(--muted);
  font-weight: 500;
  background: var(--paper);
}
tr:nth-child(even) td { background: #fcfbfa; }
img {
  max-width: 100%;
  height: auto;
  border: 1px solid var(--rule);
  background: #fff;
  display: block;
  margin: 1rem auto;
}
blockquote {
  margin: 1rem 0;
  padding: .55rem 0 .55rem 1rem;
  border-left: 2px solid var(--ink);
  color: var(--muted);
  font-style: italic;
}
hr {
  border: 0;
  border-top: 1px solid var(--rule);
  margin: 1.6rem 0;
}
.footer-note {
  margin-top: 2.5rem;
  padding-top: .75rem;
  border-top: 1.5px solid var(--ink);
  font-family: "IBM Plex Mono", Menlo, monospace;
  font-size: .68rem;
  color: var(--muted);
  letter-spacing: .02em;
}
@media (max-width: 720px) {
  .page { margin: 0; border: 0; box-shadow: none; padding: 1.5rem 1.15rem 2.5rem; }
}
@media print {
  body { background: #fff; }
  .page { box-shadow: none; border: 0; margin: 0; max-width: none; padding: 0; }
  a { color: inherit; border: 0; }
}
"""


def md_to_html(md_path: Path, html_path: Path, title: str, journal: str = "") -> None:
    import markdown

    body = markdown.markdown(
        md_path.read_text(), extensions=["tables", "fenced_code", "toc"]
    )
    journal = journal or "Principal Component · Technical Report"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
<style>{JOURNAL_CSS}</style>
</head>
<body>
<article class="page">
  <header class="masthead">
    <p class="journal">{journal}</p>
    <div class="meta">
      <span class="chip ok">REAL · Qwen</span>
      <span class="chip ok">36/36 verified</span>
      <span class="chip">H5 · H6 · H7 supported</span>
      <span class="chip warn">Llama deferred</span>
    </div>
  </header>
{body}
  <p class="footer-note">Source of truth: report/numbers.json · Full paper: paper/principal_component.pdf · Verify: python scripts/verify_paper_numbers.py</p>
</article>
</body>
</html>"""
    html_path.write_text(html)
    print("wrote", html_path)


def normalize(s: str) -> str:
    repl = {
        "×": "x", "–": "-", "—": "-", "≥": ">=", "≤": "<=", "α": "alpha",
        "Δ": "delta", "·": "*", "μ": "mu", "∈": "in", "′": "'", "“": '"',
        "”": '"', "‘": "'", "’": "'", "→": "->", "§": "Sec.",
        "$$": "", "$": "",
    }
    for a, b in repl.items():
        s = s.replace(a, b)
    s = re.sub(r"!\[(.*?)\]\((.*?)\)", r"[Figure: \1]", s)
    s = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"\\\[[\s\S]*?\\\]", "[equation]", s)
    return s.encode("latin-1", "replace").decode("latin-1")


def md_to_pdf(md_path: Path, pdf_path: Path, title: str) -> None:
    from fpdf import FPDF

    class PDF(FPDF):
        def header(self):
            if self.page_no() == 1:
                return
            self.set_font("Times", "I", 8)
            self.set_text_color(110)
            self.cell(0, 6, "Principal Component - Technical Report", align="C")
            self.ln(8)
            self.set_text_color(0)

        def footer(self):
            self.set_y(-12)
            self.set_font("Times", "I", 8)
            self.set_text_color(100)
            self.cell(0, 8, f"{self.page_no()}", align="C")

    lines = normalize(md_path.read_text()).splitlines()
    pdf = PDF(format="A4")
    pdf.set_margins(22, 20, 22)
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()
    usable = pdf.w - pdf.l_margin - pdf.r_margin
    pdf.set_font("Times", "B", 16)
    pdf.multi_cell(usable, 7, "Principal Component")
    pdf.set_font("Times", "I", 11)
    pdf.multi_cell(usable, 5.5, title.replace("Principal Component - ", "").replace("Principal Component — ", ""))
    pdf.ln(1)
    pdf.set_draw_color(30, 30, 30)
    pdf.set_line_width(0.4)
    y = pdf.get_y()
    pdf.line(pdf.l_margin, y, pdf.l_margin + usable, y)
    pdf.ln(4)
    pdf.set_font("Times", "I", 9)
    pdf.set_text_color(90)
    pdf.multi_cell(usable, 4.5, "REAL Qwen measurements - 36/36 verified - Llama deferred")
    pdf.set_text_color(0)
    pdf.ln(2)
    in_code = False
    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if re.match(r"^\s*\|?\s*:?-{3,}", line):
            continue
        text = line.rstrip()
        if not text.strip():
            pdf.ln(2)
            continue
        if text.startswith("# "):
            continue  # title already rendered
        if text.startswith("## "):
            pdf.set_font("Times", "B", 11)
            pdf.ln(3)
            pdf.multi_cell(usable, 6, text[3:].strip())
            continue
        if text.startswith("### ") or text.startswith("#### "):
            pdf.set_font("Times", "B", 10)
            pdf.multi_cell(usable, 5, text.lstrip("#").strip())
            continue
        if text.startswith(">"):
            pdf.set_font("Times", "I", 9)
            pdf.multi_cell(usable, 4.5, text.lstrip("> ").strip())
            continue
        if text.startswith("|"):
            pdf.set_font("Courier", "", 7.5)
            cells = [c.strip() for c in text.strip("|").split("|")]
            pdf.multi_cell(usable, 3.8, " | ".join(cells))
            continue
        pdf.set_font("Courier" if in_code else "Times", "", 8 if in_code else 10)
        pdf.multi_cell(usable, 4.6 if not in_code else 4.0, text[:2000])
    pdf.output(str(pdf_path))
    print("wrote", pdf_path)


def main():
    title = "Principal Component — Loyalty Vector Report"
    md_to_html(
        ROOT / "report" / "report.md",
        ROOT / "report" / "report.html",
        title,
        journal="Principal Component · Compact Technical Report",
    )
    md_to_pdf(ROOT / "report" / "report.md", ROOT / "report" / "report.pdf", title.replace("—", "-"))
    # paper/paper.md is only the short summary; the full report is built by
    # scripts/build_paper.py, which owns paper/principal_component.pdf.
    paper_md = ROOT / "paper" / "paper.md"
    if paper_md.exists():
        md_to_html(
            paper_md,
            ROOT / "paper" / "paper_summary.html",
            "Principal Component — summary",
            journal="Principal Component · Summary",
        )


if __name__ == "__main__":
    main()
