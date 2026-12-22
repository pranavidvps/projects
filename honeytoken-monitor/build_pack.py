"""Build Honeytoken_Project_Pack.pdf: every document in reading order. Needs pandoc and wkhtmltopdf.
    python build_pack.py"""
import shutil, subprocess, sys, tempfile
from pathlib import Path

ORDER = [("START_HERE.md", "1. Start here: how to run everything"),
         ("docs/FILE_GUIDE.md", "2. File guide: what each file does and why"),
         ("docs/DEMO_SCRIPT.md", "3. Demo script and reviewer hands-on"),
         ("docs/REPORT.md", "4. Project report"),
         ("docs/SPLIT_STUDY.md", "5. Supporting: 80/20 versus 70/30 study"),
         ("docs/EXTERNAL_VALIDATION.md", "6. Supporting: external validation"),
         ("docs/PROTOTYPE_INTEGRATION.md", "7. Supporting: prototype integration")]
CSS = """body{font-family:Helvetica,Arial,sans-serif;font-size:10.5pt;line-height:1.4;margin:0}
h1{font-size:19pt;border-bottom:2px solid #333;padding-bottom:4px} h2{font-size:14pt;margin-top:18px} h3{font-size:11.5pt}
table{border-collapse:collapse;width:100%;font-size:8.6pt;margin:8px 0;page-break-inside:auto} tr{page-break-inside:avoid}
th,td{border:1px solid #999;padding:3px 5px;vertical-align:top;word-break:break-word} th{background:#eee}
code{font-family:Consolas,monospace;font-size:9pt;background:#f2f2f2;padding:0 2px;word-break:break-all} pre{background:#f2f2f2;padding:6px;white-space:pre-wrap}
.part{page-break-before:always} .cover{text-align:center;margin-top:160px} .cover h1{border:0;font-size:26pt}
blockquote{border-left:3px solid #999;margin-left:0;padding-left:10px;color:#444}"""

def main():
    root = Path(__file__).resolve().parent
    for tool in ("pandoc", "wkhtmltopdf"):
        if not shutil.which(tool): sys.exit(f"{tool} is not installed (see the top of this file).")
    tmp = Path(tempfile.mkdtemp())
    (tmp / "s.css").write_text(CSS)
    parts = ['<div class="cover"><h1>Honeytoken Monitoring for Agentic AI</h1><h2>with HMAC-Verified Leak Detection</h2>'
             '<p>Machine Learning for Cyber Security: semester project</p><p>Document pack in reading order</p><ul style="display:inline-block;text-align:left;list-style:none">'
             + "".join(f"<li>{t}</li>" for _, t in ORDER) + "</ul></div>"]
    for f, title in ORDER:
        md = (root / f).read_text(encoding="utf-8")
        h = subprocess.run(["pandoc", "-f", "gfm", "-t", "html"], input=md, capture_output=True, text=True, check=True).stdout
        parts.append(f'<div class="part"><p style="color:#666;font-size:9pt">{title} &nbsp;|&nbsp; source: {f}</p>{h}</div>')
    (tmp / "p.html").write_text("<html><head><meta charset='utf-8'><link rel='stylesheet' href='s.css'></head><body>" + "\n".join(parts) + "</body></html>", encoding="utf-8")
    out = root / "Honeytoken_Project_Pack.pdf"
    subprocess.run(["wkhtmltopdf", "--quiet", "--enable-local-file-access", "--page-size", "A4", "-T", "14mm", "-B", "14mm", "-L", "12mm", "-R", "12mm",
                    "--footer-center", "[page] / [topage]", "--footer-font-size", "8", str(tmp / "p.html"), str(out)], check=True)
    print("wrote", out)

main()
