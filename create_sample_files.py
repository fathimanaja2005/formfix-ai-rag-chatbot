"""
Helper script to generate PDF and DOCX versions of sample knowledge base documents,
ensuring multi-format (PDF, DOCX, TXT) document testing.
"""

from pathlib import Path
import docx
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors


def txt_to_docx(txt_path: Path, docx_path: Path):
    """Converts a text file to a formatted .docx document."""
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    doc = docx.Document()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=3)
        elif line.startswith("- ") or line.startswith("* "):
            doc.add_paragraph(line[2:], style="List Bullet")
        elif line.startswith("Q") and ":" in line:
            p = doc.add_paragraph()
            p.add_run(line).bold = True
        else:
            doc.add_paragraph(line)

    doc.save(str(docx_path))
    print(f"[OK] Created DOCX: {docx_path.name}")


def txt_to_pdf(txt_path: Path, pdf_path: Path):
    """Converts a text file to a formatted .pdf document using reportlab."""
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#1E3A8A"),
        alignment=0,
    )
    h2_style = ParagraphStyle(
        "DocH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#2563EB"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    disclaimer_style = ParagraphStyle(
        "DocDisclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#B45309"),
        spaceAfter=6,
    )

    story = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 4))
            continue
        # Clean special chars not in standard helvetica for PDF rendering
        safe_line = "".join([c if ord(c) < 128 else "" for c in line]).strip()
        if not safe_line:
            continue

        if safe_line.startswith("# "):
            story.append(Paragraph(safe_line[2:], title_style))
            story.append(Spacer(1, 6))
        elif safe_line.startswith("## "):
            story.append(Paragraph(safe_line[3:], h2_style))
        elif "FICTIONAL SAMPLE" in safe_line:
            story.append(Paragraph(safe_line, disclaimer_style))
        else:
            story.append(Paragraph(safe_line, body_style))

    doc.build(story)
    print(f"[OK] Created PDF: {pdf_path.name}")


if __name__ == "__main__":
    kb = Path("./knowledge_base")
    print("Generating sample PDF and DOCX files in knowledge_base/...")

    # Generate 04_indian_passport_guide.pdf
    p_src = kb / "04_indian_passport_guide.txt"
    if p_src.exists():
        txt_to_pdf(p_src, kb / "04_indian_passport_guide.pdf")

    # Generate 05_driving_licence_guide.docx
    dl_src = kb / "05_driving_licence_guide.txt"
    if dl_src.exists():
        txt_to_docx(dl_src, kb / "05_driving_licence_guide.docx")

    # Generate 06_digilocker_guidance.pdf
    dgl_src = kb / "06_digilocker_guidance.txt"
    if dgl_src.exists():
        txt_to_pdf(dgl_src, kb / "06_digilocker_guidance.pdf")

    print("[DONE] Sample files created!")
