"""Build the CampusDesk AI corpus: notice PDFs, fees CSV, source manifest, passages.jsonl.

Run from the repo root:  python scripts/build_corpus.py
Needs:  pip install reportlab
"""
import csv
import json
import os
import sys
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (HRFlowable, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
NOTICES_DIR = os.path.join(DATA, "notices")

PERMISSION = "Authored fictional notice; cleared for sharing."
HEADER_LINES = [
    "KADUNA STATE UNIVERSITY OF TECHNOLOGY (KSTU)",
    "OFFICE OF THE BURSAR",
    "BURSARY AND STUDENT FINANCIAL AID UNIT",
]
CONTACT_LINES = [
    "Admin Block, Room 5, KSTU Main Campus, Kaduna",
    "bursary@kstu.edu.ng | +234 (0) 800 000 0000",
]

# Each clause: (number, text) or (number, text, [sub-items])
NOTICES = [
    {
        "doc_id": "NOT-A-2025",
        "title": "Bursary Application Notice (Main)",
        "heading": "BURSARY APPLICATION NOTICE \u2014 2025/2026 SESSION",
        "reference": "KSTU/BUR/2025/001",
        "date_text": "1 June 2025",
        "date_iso": "2025-06-01",
        "version": "v1",
        "relation": ("Supersedes", "None"),
        "amends": "",
        "sections": [
            ("1", "PURPOSE AND SCOPE", [
                ("1.1", "This notice announces the opening of the 2025/2026 Student Bursary Grant and sets out the principal application rules."),
                ("1.2", "The grant is a non-repayable award of 50,000 naira per successful applicant for the session."),
                ("1.3", "The grant is administered by the Bursary and Student Financial Aid Unit under the Office of the Bursar."),
            ]),
            ("2", "OPENING AND CLOSING DATES", [
                ("2.1", "Applications open on 1 June 2025 at 09:00 (West Africa Time)."),
                ("2.2", "Applications close on 14 June 2025 at 23:59 (WAT)."),
                ("2.3", "Late submissions will not be accepted."),
                ("2.4", "The Bursary Portal closes automatically at the deadline; no manual extensions are granted."),
            ]),
            ("3", "DOCUMENTS REQUIRED", [
                ("3.1", "Every applicant must attach:", [
                    "(a) a valid student ID card (front and back);",
                    "(b) a fee receipt for the current session.",
                ]),
                ("3.2", "Applications missing either document will be rejected."),
                ("3.3", "A fuller checklist, including bank details and format rules, is published separately in Notice D."),
            ]),
            ("4", "HOW TO APPLY", [
                ("4.1", "Submit through the Bursary Portal: portal.kstu.edu.ng/bursary"),
                ("4.2", "Log in with your matriculation number and portal password."),
                ("4.3", "Upload documents as clear PDFs; blurred uploads are rejected."),
                ("4.4", "Retain the submission confirmation email for your records."),
            ]),
            ("5", "ENQUIRIES", [
                ("5.1", "Bursary Office, Room 5, Admin Block."),
                ("5.2", "Email: bursary@kstu.edu.ng"),
                ("5.3", "Office hours: Monday\u2013Friday, 09:00\u201316:00."),
            ]),
            ("6", "DATA PROTECTION", [
                ("6.1", "Personal data submitted with applications is used solely for bursary administration."),
                ("6.2", "Data is retained for the duration of the academic session and the following audit cycle."),
            ]),
        ],
    },
    {
        "doc_id": "NOT-B-2025",
        "title": "Amendment to Closing Date",
        "heading": "AMENDMENT NOTICE \u2014 CLOSING DATE",
        "reference": "KSTU/BUR/2025/004",
        "date_text": "8 June 2025",
        "date_iso": "2025-06-08",
        "version": "v1",
        "relation": ("Amends", "NOT-A-2025 (1 June 2025)"),
        "amends": "NOT-A-2025",
        "sections": [
            ("1", "PURPOSE", [
                ("1.1", "This notice amends the closing date published in Notice A."),
                ("1.2", "It is issued in response to the volume of applications and a scheduled portal maintenance window."),
            ]),
            ("2", "NEW CLOSING DATE", [
                ("2.1", "The closing date in Notice A \u00a72.2 is REPLACED."),
                ("2.2", "Applications now close on 10 June 2025 at 23:59 (WAT)."),
                ("2.3", "The date of 14 June 2025 stated in Notice A \u00a72.2 no longer applies."),
            ]),
            ("3", "SCOPE OF AMENDMENT", [
                ("3.1", "All other requirements in Notice A stand unchanged, including:", [
                    "(a) the documents required in Notice A \u00a73.1;",
                    "(b) the application method in Notice A \u00a74;",
                    "(c) the grant amount in Notice A \u00a71.2;",
                    "(d) the data protection provisions in Notice A \u00a76.",
                ]),
                ("3.2", "This amendment affects the closing date only."),
            ]),
            ("4", "EFFECTIVE DATE", [
                ("4.1", "This amendment takes effect on 8 June 2025 and applies to all applications submitted on or after that date."),
            ]),
        ],
    },
    {
        "doc_id": "NOT-C-2025",
        "title": "Eligibility Criteria",
        "heading": "ELIGIBILITY CRITERIA \u2014 STUDENT BURSARY GRANT",
        "reference": "KSTU/BUR/2025/002",
        "date_text": "25 May 2025",
        "date_iso": "2025-05-25",
        "version": "v1",
        "relation": None,
        "amends": "",
        "sections": [
            ("1", "WHO MAY APPLY", [
                ("1.1", "Only students currently registered for the 2025/2026 session may apply."),
                ("1.2", "Applicants must have completed course registration for the session."),
                ("1.3", "Applicants must possess a valid matriculation number."),
            ]),
            ("2", "ACADEMIC REQUIREMENT", [
                ("2.1", "Applicants must have a CGPA of at least 2.50 on a 5.00 scale."),
                ("2.2", "The CGPA is taken from the most recent published result."),
                ("2.3", "Students with a CGPA below 2.50 are not eligible."),
                ("2.4", "Example: a student with a CGPA of 2.80 meets the requirement; a student with 2.40 does not."),
            ]),
            ("3", "RESIDENCY", [
                ("3.1", "Applicants must be resident in Kaduna State, OR"),
                ("3.2", "be a current KSTU hostel resident."),
                ("3.3", "Residency may be verified against hostel or state records."),
            ]),
            ("4", "EXCLUSIONS", [
                ("4.1", "Students on academic probation are not eligible."),
                ("4.2", "Students with outstanding disciplinary cases are not eligible."),
                ("4.3", "Students who have previously received this grant in the same session are not eligible."),
            ]),
            ("5", "VERIFICATION AND DECLARATIONS", [
                ("5.1", "The Bursary Office may verify CGPA and residency against university records."),
                ("5.2", "False declarations may lead to withdrawal of the award and disciplinary action."),
                ("5.3", "Applicants consent to verification by submitting an application."),
            ]),
            ("6", "ENQUIRIES", [
                ("6.1", "Eligibility queries: bursary@kstu.edu.ng."),
                ("6.2", "Office hours: Monday\u2013Friday, 09:00\u201316:00."),
            ]),
        ],
    },
    {
        "doc_id": "NOT-D-2025",
        "title": "Required Documents Checklist",
        "heading": "REQUIRED DOCUMENTS CHECKLIST",
        "reference": "KSTU/BUR/2025/003",
        "date_text": "27 May 2025",
        "date_iso": "2025-05-27",
        "version": "v1",
        "relation": None,
        "amends": "",
        "sections": [
            ("1", "MANDATORY DOCUMENTS", [
                ("1.1", "Every application must include:", [
                    "(a) student ID card (front and back);",
                    "(b) current session fee receipt;",
                    "(c) bank account details for disbursement \u2014 bank name, account name, and 10-digit account number.",
                ]),
                ("1.2", "Applications missing any mandatory document will be rejected."),
            ]),
            ("2", "OPTIONAL SUPPORTING DOCUMENTS", [
                ("2.1", "Students claiming special circumstances may attach a written statement (see Notice H)."),
                ("2.2", "A statement of result may be attached but is not required."),
                ("2.3", "Optional documents do not replace mandatory ones."),
            ]),
            ("3", "FORMAT AND QUALITY", [
                ("3.1", "Upload all documents as clear PDFs."),
                ("3.2", "Blurred, rotated, or cropped uploads will be rejected."),
                ("3.3", "Each file must not exceed 5 MB."),
                ("3.4", "File names should include your matriculation number."),
            ]),
            ("4", "CHECKLIST SUMMARY", [
                ("4.1", "[ ] Student ID (front)"),
                ("4.2", "[ ] Student ID (back)"),
                ("4.3", "[ ] Fee receipt"),
                ("4.4", "[ ] Bank account details"),
            ]),
            ("5", "ENQUIRIES", [
                ("5.1", "Document queries: bursary@kstu.edu.ng."),
                ("5.2", "Office hours: Monday\u2013Friday, 09:00\u201316:00."),
            ]),
        ],
    },
    {
        "doc_id": "NOT-F-2025",
        "title": "Disbursement Timeline",
        "heading": "DISBURSEMENT TIMELINE",
        "reference": "KSTU/BUR/2025/005",
        "date_text": "3 June 2025",
        "date_iso": "2025-06-03",
        "version": "v1",
        "relation": None,
        "amends": "",
        "sections": [
            ("1", "REVIEW PERIOD", [
                ("1.1", "Applications are reviewed within 14 working days of the closing date."),
                ("1.2", "Review includes verification of CGPA, residency, and documents."),
                ("1.3", "Incomplete applications are excluded from the review queue."),
            ]),
            ("2", "PAYMENT", [
                ("2.1", "Approved bursaries are paid by direct bank transfer to the account details supplied."),
                ("2.2", "Payment is made in one instalment per session."),
                ("2.3", "Applicants with invalid account details will experience delays."),
                ("2.4", "The grant amount is 50,000 naira per successful applicant."),
            ]),
            ("3", "PAYMENT VENUE", [
                ("3.1", "Successful applicants must collect a confirmation slip from the Bursary Office, Room 12, Admin Block."),
                ("3.2", "Slips are available Monday\u2013Friday, 09:00\u201316:00."),
                ("3.3", "Bring your student ID when collecting the slip."),
            ]),
            ("4", "TIMELINE SUMMARY", [
                ("4.1", "Applications close: 10 June 2025 (as amended by Notice B)."),
                ("4.2", "Review period: 14 working days after closing."),
                ("4.3", "Payment: by bank transfer after review."),
                ("4.4", "Slip collection: after payment, at the venue in \u00a73."),
            ]),
            ("5", "ENQUIRIES", [
                ("5.1", "Disbursement queries: bursary@kstu.edu.ng."),
                ("5.2", "Office hours: Monday\u2013Friday, 09:00\u201316:00."),
            ]),
        ],
    },
    {
        "doc_id": "NOT-G-2025",
        "title": "General FAQ",
        "heading": "GENERAL FAQ",
        "reference": "KSTU/BUR/2025/006",
        "date_text": "30 May 2025",
        "date_iso": "2025-05-30",
        "version": "v1",
        "relation": None,
        "amends": "",
        "sections": [
            ("1", "CAN FIRST-YEAR STUDENTS APPLY?", [
                ("1.1", "Yes. Registered 100-level students may apply if they meet the eligibility criteria in Notice C."),
            ]),
            ("2", "IS THE BURSARY REPAYABLE?", [
                ("2.1", "No. The bursary is a non-repayable grant."),
            ]),
            ("3", "HOW MUCH IS THE BURSARY?", [
                ("3.1", "The bursary is 50,000 naira per successful applicant per session."),
            ]),
            ("4", "WHEN WILL I KNOW THE RESULT?", [
                ("4.1", "Results are communicated by email after the review period stated in the disbursement notice (see Notice F \u00a71.1)."),
            ]),
            ("5", "CAN I APPLY FOR MORE THAN ONE AWARD?", [
                ("5.1", "Students may hold only one bursary award per session."),
            ]),
            ("6", "DOES THE BURSARY COVER MY TUITION FEE?", [
                ("6.1", "No. The bursary is a separate grant paid to the student; it does not reduce or replace the tuition fee."),
                ("6.2", "Tuition fees are published in the fees schedule (FEE-CSV)."),
            ]),
            ("7", "ENQUIRIES", [
                ("7.1", "General queries: bursary@kstu.edu.ng."),
                ("7.2", "Office hours: Monday\u2013Friday, 09:00\u201316:00."),
            ]),
        ],
    },
    {
        "doc_id": "NOT-H-2025",
        "title": "Special Circumstances and Late Cases",
        "heading": "SPECIAL CIRCUMSTANCES AND LATE CASES",
        "reference": "KSTU/BUR/2025/007",
        "date_text": "5 June 2025",
        "date_iso": "2025-06-05",
        "version": "v1",
        "relation": None,
        "amends": "",
        "sections": [
            ("1", "SPECIAL CIRCUMSTANCES", [
                ("1.1", "Students facing hardship may note their situation in a written statement attached to the application."),
                ("1.2", "Examples include bereavement, medical hardship, or loss of sponsor."),
                ("1.3", "The statement does not guarantee an award."),
                ("1.4", "Special-circumstance statements are reviewed with the application but do not change the eligibility criteria."),
            ]),
            ("2", "LATE CASES", [
                ("2.1", "Special cases are considered at the discretion of the Bursary Office."),
                ("2.2", "No process, deadline, or guarantee for late applications is stated in this notice."),
                ("2.3", "Applicants should not assume that a late application will be accepted."),
            ]),
            ("3", "ENQUIRIES", [
                ("3.1", "Special-circumstance queries: bursary@kstu.edu.ng."),
                ("3.2", "Office hours: Monday\u2013Friday, 09:00\u201316:00."),
            ]),
        ],
    },
    {
        "doc_id": "NOT-I-2025",
        "title": "Correction: Payment Venue",
        "heading": "CORRECTION NOTICE \u2014 PAYMENT VENUE",
        "reference": "KSTU/BUR/2025/008",
        "date_text": "10 June 2025",
        "date_iso": "2025-06-10",
        "version": "v1",
        "relation": ("Amends", "NOT-F-2025 (3 June 2025)"),
        "amends": "NOT-F-2025",
        "sections": [
            ("1", "CORRECTION", [
                ("1.1", "The payment collection venue in Notice F \u00a73.1 is REPLACED."),
                ("1.2", "Confirmation slips are now collected from the Bursary Office, Room 20, Admin Block (not Room 12)."),
                ("1.3", "The date of 10 June 2025 reflects the date of this correction, not the application deadline."),
            ]),
            ("2", "SCOPE", [
                ("2.1", "All other points in Notice F remain unchanged."),
                ("2.2", "The payment method (bank transfer) and review period are unaffected."),
                ("2.3", "This correction affects the collection venue only."),
            ]),
        ],
    },
]

FEE_ROWS = [
    ("CS", "Computer Science", 100, 85000), ("CS", "Computer Science", 200, 80000), ("CS", "Computer Science", 300, 75000),
    ("ME", "Mechanical Engineering", 100, 90000), ("ME", "Mechanical Engineering", 200, 85000), ("ME", "Mechanical Engineering", 300, 80000),
    ("AC", "Accounting", 100, 70000), ("AC", "Accounting", 200, 65000), ("AC", "Accounting", 300, 60000),
    ("MC", "Mass Communication", 100, 72000), ("MC", "Mass Communication", 200, 68000), ("MC", "Mass Communication", 300, 64000),
]
FEE_DOC = {
    "doc_id": "FEE-CSV-2025",
    "title": "Fees Schedule by Programme and Level",
    "date_iso": "2025-05-20",
    "version": "v1",
}


def clause_text(clause):
    text = clause[1]
    if len(clause) > 2:
        text = text + " " + " ".join(clause[2])
    return text


def build_pdf(n):
    path = os.path.join(NOTICES_DIR, n["doc_id"] + ".pdf")
    base = ParagraphStyle("base", fontName="Helvetica", fontSize=10, leading=14)
    head = ParagraphStyle("head", parent=base, fontName="Helvetica-Bold", fontSize=11, alignment=1, leading=14)
    contact = ParagraphStyle("contact", parent=base, fontSize=9, alignment=1, leading=12, textColor=colors.HexColor("#444444"))
    title = ParagraphStyle("title", parent=base, fontName="Helvetica-Bold", fontSize=13, alignment=1, leading=17, spaceBefore=6, spaceAfter=8)
    sec = ParagraphStyle("sec", parent=base, fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=3)
    clause = ParagraphStyle("clause", parent=base, leftIndent=30, firstLineIndent=-30, spaceAfter=2)
    sub = ParagraphStyle("sub", parent=base, leftIndent=48, spaceAfter=1)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(2 * cm, 1.2 * cm, "%s | %s" % (n["doc_id"], n["reference"]))
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, "Page %d" % doc.page)
        canvas.restoreState()

    story = []
    for line in HEADER_LINES:
        story.append(Paragraph(escape(line), head))
    for line in CONTACT_LINES:
        story.append(Paragraph(escape(line), contact))
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.black))
    story.append(Paragraph(escape(n["heading"]), title))

    meta = [
        ("Document ID:", n["doc_id"]),
        ("Reference:", n["reference"]),
        ("Date issued:", n["date_text"]),
        ("Version:", n["version"]),
    ]
    if n["relation"]:
        meta.append((n["relation"][0] + ":", n["relation"][1]))
    meta.append(("Applies to:", "2025/2026 academic session"))
    meta.append(("Permission:", PERMISSION))
    table = Table([[Paragraph("<b>%s</b>" % escape(k), base), Paragraph(escape(v), base)] for k, v in meta],
                  colWidths=[3.4 * cm, 13.6 * cm])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(table)

    for num, name, clauses in n["sections"]:
        story.append(Paragraph("\u00a7%s&nbsp;&nbsp;%s" % (num, escape(name)), sec))
        for c in clauses:
            story.append(Paragraph("%s&nbsp;&nbsp;%s" % (c[0], escape(c[1])), clause))
            if len(c) > 2:
                for s in c[2]:
                    story.append(Paragraph(escape(s), sub))

    story.append(Spacer(1, 14))
    story.append(Paragraph("Signed:", base))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Dr. A. Bello", base))
    story.append(Paragraph("Bursar, KSTU", base))
    story.append(Paragraph(escape(n["date_text"]), base))

    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm,
                            title="%s - %s" % (n["doc_id"], n["title"]), author="KSTU Bursary (fictional)")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return path


def build_fees_csv():
    path = os.path.join(DATA, "FEE-CSV-2025.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["programme_code", "programme_name", "level", "session", "fee_naira",
                    "payment_deadline", "late_fee_naira", "row_id"])
        for code, name, level, fee in FEE_ROWS:
            w.writerow([code, name, level, "2025/2026", fee, "2025-06-30", 10000,
                        "FEE-CSV-2025#row%s_%d" % (code, level)])
    return path


def build_passages():
    path = os.path.join(DATA, "passages.jsonl")
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for n in NOTICES:
            for num, name, clauses in n["sections"]:
                for c in clauses:
                    rec = {
                        "id": "%s#\u00a7%s" % (n["doc_id"], c[0]),
                        "doc_id": n["doc_id"],
                        "text": clause_text(c),
                        "date": n["date_iso"],
                        "version": n["version"],
                        "amends": n["amends"],
                        "format": "PDF",
                        "section": "\u00a7" + c[0],
                        "heading": name,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    count += 1
        for code, name, level, fee in FEE_ROWS:
            row_id = "FEE-CSV-2025#row%s_%d" % (code, level)
            text = ("%s (%s), %d level, 2025/2026 session: tuition fee %d naira; "
                    "payment deadline 2025-06-30; late fee 10000 naira." % (name, code, level, fee))
            rec = {
                "id": row_id,
                "doc_id": FEE_DOC["doc_id"],
                "text": text,
                "date": FEE_DOC["date_iso"],
                "version": FEE_DOC["version"],
                "amends": "",
                "format": "CSV",
                "section": "row%s_%d" % (code, level),
                "heading": "Fees schedule",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return path, count


def build_manifest():
    path = os.path.join(DATA, "source_manifest.csv")
    rows = []
    for n in NOTICES:
        first, last = n["sections"][0][0], n["sections"][-1][0]
        rows.append([n["doc_id"], n["title"], "PDF", "notices/%s.pdf" % n["doc_id"], n["date_iso"],
                     n["version"], n["amends"], "\u00a7%s-\u00a7%s" % (first, last), PERMISSION])
    rows.append([FEE_DOC["doc_id"], FEE_DOC["title"], "CSV", "FEE-CSV-2025.csv", FEE_DOC["date_iso"],
                 FEE_DOC["version"], "", "rowCS_100-rowMC_300 (12 rows)",
                 "Authored fictional data; cleared for sharing."])
    rows.sort(key=lambda r: r[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["doc_id", "title", "format", "file", "date", "version", "amends",
                    "sections_or_rows", "permission"])
        w.writerows(rows)
    return path


def main():
    os.makedirs(NOTICES_DIR, exist_ok=True)
    pdfs = [build_pdf(n) for n in NOTICES]
    fees = build_fees_csv()
    passages, count = build_passages()
    manifest = build_manifest()
    print("PDFs:", len(pdfs))
    print("Fees CSV:", fees)
    print("Manifest:", manifest)
    print("Passages: %d written to %s" % (count, passages))


if __name__ == "__main__":
    sys.exit(main())
