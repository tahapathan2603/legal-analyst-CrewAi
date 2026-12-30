"""Made-up legal documents, built in memory. No real person, case or company."""

import io
import random
import textwrap

import docx
import pymupdf
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Pt

WIDTH, HEIGHT = 595, 842  # A4


class Pages:
    """A small typesetter: wraps text, starts new pages, repeats a header and a footer."""

    def __init__(self, header: str = "", footer: str = "", size: float = 11, justify_width: float = 451):
        self.pdf, self.header, self.footer, self.size, self.width = pymupdf.open(), header, footer, size, justify_width
        self.new_page()

    def new_page(self) -> "Pages":
        self.page, self.y = self.pdf.new_page(width=WIDTH, height=HEIGHT), 100
        n = self.pdf.page_count
        if self.header:
            self.page.insert_text((72, 50), self.header.replace("{n}", str(n)), fontsize=9)
        if self.footer:
            self.page.insert_text((270, 800), self.footer.replace("{n}", str(n)), fontsize=9)
        return self

    def add(self, text: str, indent: float = 0, bold: bool = False, size: float | None = None, after: float = 8, hang: float = 0) -> "Pages":
        size, font = size or self.size, "hebo" if bold else "helv"
        for i, line in enumerate(self._wrap(text, font, size, self.width - indent - hang)):
            if self.y > 740:
                self.new_page()
            self.page.insert_text((72 + indent + (hang if i else 0), self.y), line, fontsize=size, fontname=font)
            self.y += size * 1.3
        self.y += after
        return self

    @staticmethod
    def _wrap(text, font, size, width):
        lines = [""]
        for word in text.split(" "):
            longer = f"{lines[-1]} {word}".strip()
            if pymupdf.get_text_length(longer, font, size) > width and lines[-1]:
                lines.append(word)
            else:
                lines[-1] = longer
        return lines

    def table(self, rows: list[list[str]], widths: list[float], lines: bool = True) -> "Pages":
        x0, top = 72, self.y
        for row in rows:
            x = x0
            for cell, width in zip(row, widths):
                self.page.insert_text((x + 4, self.y + 14), cell, fontsize=10)
                x += width
            self.y += 20
        if lines:
            for i in range(len(rows) + 1):
                self.page.draw_line((x0, top + 20 * i), (x0 + sum(widths), top + 20 * i))
            for i in range(len(widths) + 1):
                self.page.draw_line((x0 + sum(widths[:i]), top), (x0 + sum(widths[:i]), self.y))
        self.y += 20
        return self

    def bytes(self) -> bytes:
        return self.pdf.tobytes()


def scanned(pdf: bytes, only: set[int] | None = None, dpi: int = 200) -> bytes:
    """The same pages as pictures, without any text. `only`: these page numbers; the others stay typed."""
    source, out = pymupdf.open(stream=pdf), pymupdf.open()
    for n, page in enumerate(source, start=1):
        if only is None or n in only:
            new = out.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, stream=page.get_pixmap(dpi=dpi).tobytes("png"))
        else:
            out.insert_pdf(source, from_page=n - 1, to_page=n - 1)
    return out.tobytes()


def rent_agreement() -> bytes:
    """Typed PDF: nested numbers, a table, a schedule, an annexure, signatures, header and footer."""
    p = Pages(header="Rent Agreement - Flat 12, Example Heights", footer="Page {n} of 3")
    p.add("RENT AGREEMENT", bold=True, size=16, after=14)
    p.add("This Agreement is made at Pune on 5 March 2026 between Asha Example, the Owner, and Vikram Sample, the Tenant, "
          "for the flat described in Schedule I. The Owner lets the flat and the Tenant takes it on the terms below.")
    p.add("1. Definitions", bold=True)
    p.add("In this Agreement, unless the context requires otherwise, the words below have the meaning given to them.")
    p.add("1.1 \"Deposit\" means the sum of Rs. 1,50,000 paid by the Tenant under clause 3 of this Agreement and held by the Owner without interest.", indent=18, hang=24)
    p.add("1.2 \"Term\" means eleven months from 1 April 2026.", indent=18, hang=24)
    p.add("2. Rent", bold=True)
    p.add("2.1 The Tenant shall pay the rent as follows:", indent=18, hang=24)
    p.add("(a) Rs. 25,000 for each month, in advance, on or before the fifth day of that month, to the bank account that the Owner names in writing;", indent=42, hang=18)
    p.add("(b) interest at 12 per cent a year on any rent that is", indent=42, hang=18, after=0)
    p.add("(i) more than seven days late; or", indent=66)
    p.add("(ii) paid by a cheque that is returned unpaid.", indent=66)
    p.add("2.2 The rent for the Term is set out in this table:", indent=18, hang=24)
    p.table([["Period", "Monthly rent", "Due date"], ["April to August", "Rs. 25,000", "5th"], ["September to February", "Rs. 26,250", "5th"]], [180, 120, 100])
    p.add("3. Deposit", bold=True)
    p.add("The Owner shall return the Deposit within thirty days after the Tenant leaves, less any unpaid rent and the cost of repairing damage "
          "that goes beyond ordinary wear.")
    p.add("4. Ending the Agreement", bold=True)
    p.add("4.1 Either party may end this Agreement by one month's written notice.", indent=18, hang=24)
    p.add("4.2 If the Tenant does not pay the rent for two months, the Owner may end this Agreement by fifteen days' written notice, and the Tenant "
          "shall then hand over the flat with all its fittings in the condition in which it was let, ordinary wear excepted.", indent=18, hang=24)
    p.new_page()
    p.add("SCHEDULE I", bold=True, after=4).add("Description of the flat", bold=True)
    p.add("1. Flat No. 12 on the third floor of Example Heights, Pune, of about 850 square feet.").add("2. One covered parking space.")
    p.add("ANNEXURE A - LIST OF FITTINGS", bold=True)
    p.add("1. Four ceiling fans.").add("2. One water heater.")
    p.add("IN WITNESS WHEREOF the parties have signed this Agreement on the date first written above.")
    p.page.insert_text((72, p.y + 30), "Owner: ____________")
    p.page.insert_text((340, p.y + 30), "Tenant: ____________")
    return p.bytes()


def judgment() -> bytes:
    """Typed PDF: numbered paragraphs that are not clauses, a quotation, a footnote, a name with an initial."""
    p = Pages(header="W.P.(C) 1234/2026", footer="{n}")
    p.add("IN THE HIGH COURT OF EXAMPLE", bold=True, size=14).add("W.P.(C) 1234 of 2026", after=12)
    p.add("M. Nagaraj Example ... Petitioner").add("versus").add("State of Example ... Respondent").add("CORAM: HON'BLE JUSTICE A. B. SAMPLE", bold=True).add("JUDGMENT", bold=True)
    for n, text in enumerate((
            "The petitioner challenges an order dated 12.05.2025 by which the respondent refused to renew a licence.",
            "The facts are not in dispute. The petitioner has held the licence since 2009 and applied for its renewal in time, together with the fee of "
            "Rs. 5,000 and the papers that rule 7 requires.",
            "Learned counsel for the petitioner submits that no hearing was given. Reliance is placed on section 4 of the Act.",
            "The respondent answers that a hearing was not necessary, because the refusal rests on the record alone."), start=1):
        p.add(f"{n}. {text}", hang=18)
    p.add("5. Rule 7 reads as follows:", hang=18)
    p.add("\"No application shall be refused unless the applicant has been given an opportunity of being heard.\"", indent=40)
    p.add("6. The writ petition is allowed. The order dated 12.05.2025 is set aside.", hang=18)
    p.page.insert_text((72, 730), "1 The rule was amended in 2019; the amendment does not matter here.", fontsize=8)
    p.new_page().add("7. There is no order as to costs.", hang=18).add("(A. B. SAMPLE)").add("JUDGE")
    return p.bytes()


def legal_notice(typed_numbers: bool = False) -> bytes:
    """A badly made PDF: mixed sizes and indents, no gaps between paragraphs, a table without lines."""
    p = Pages()
    p.add("LEGAL NOTICE", after=0).add("To,", after=0).add("Mr. Vikram Sample", after=0, indent=30).add("Sub: Demand for payment of Rs. 4.5 lakh", after=0, size=12)
    p.add("Sir,", after=0)
    p.add("Under instructions from my client I state that you borrowed Rs. 4.5 lakh on 3.4.2025 and agreed to repay it within six months together with interest at "
          "12 per cent a year.", after=0)
    p.add("1) That you have paid nothing till today.", after=0, indent=9).add("2) that you did not answer the letters of my client.", after=0, size=10)
    p.add("The amounts are:", after=0)
    p.table([["Principal", "4,50,000"], ["Interest", "54,000"], ["Costs of notice", "5,500"], ["Total", "5,09,500"]], [200, 100], lines=False)
    p.add("You are called upon to pay within 15 days of receiving this notice, failing which my client will go to court.", after=0)
    p.add("Yours faithfully,", after=0)
    return p.bytes()


def two_columns() -> bytes:
    p = Pages().add("THE GAZETTE OF EXAMPLE", bold=True, size=14)
    top = p.y
    for x, word in ((72, "left"), (315, "right")):
        p.y = top
        for n in range(1, 13):
            p.page.insert_text((x, p.y), f"{'This is' if n % 3 == 1 else 'and so on in'} the {word} column line {n:02d} of the text", fontsize=9)
            p.y += 13
    return p.bytes()


def _picture_of(text: str, width: float = 516, height: float = 26, size: float = 15) -> bytes:
    """Words as a picture: white on dark, as in the banners of printed forms."""
    page = pymupdf.open().new_page(width=width, height=height)
    page.draw_rect(page.rect, fill=(0.1, 0.2, 0.5))
    page.insert_text((20, height / 2 + size / 3), text, fontsize=size, fontname="hebo", color=(1, 1, 1))
    return page.get_pixmap(dpi=200).tobytes("png")


def _scribble(seed: int, width: float = 200, height: float = 22) -> bytes:
    """Strokes that look like writing and are none: a script that the OCR program does not know."""
    page, rnd = pymupdf.open().new_page(width=width, height=height), random.Random(seed)
    for x in range(6, int(width) - 10, 9):
        for _ in range(3):
            page.draw_line((x + rnd.uniform(0, 7), rnd.uniform(5, 17)), (x + rnd.uniform(0, 7), rnd.uniform(5, 17)), width=1.1)
    return page.get_pixmap(dpi=200).tobytes("png")


def boxed(page: pymupdf.Page, x: float, y: float, text: str) -> float:
    """One letter per drawn box, narrower for narrow letters; a space is an empty box. The sides are thin
    filled shapes, as form programs draw them."""
    for letter in text:
        left, top, wide = x, y - 10, 10.4 if letter in "iltjIJ/-" else 13.2
        x += wide
        for side in ((left, top, left + wide, top + 0.8), (left, top + 12.9, left + wide, top + 13.7), (left, top, left + 0.8, top + 13.7),
                     (left + wide - 0.8, top, left + wide, top + 13.7)):
            page.draw_rect(pymupdf.Rect(side), color=None, fill=(0, 0, 0))
        if letter != " ":
            page.insert_text((left + 4, y), letter, fontsize=8)
    return x + 4


def circle(page: pymupdf.Page, x: float, y: float, ticked: bool = False) -> None:
    """A round field to tick: a grey disc, with a black dot in it if it is chosen."""
    page.draw_circle((x, y - 3), 4.2, color=None, fill=(0.75, 0.75, 0.75))
    if ticked:
        page.draw_circle((x, y - 3), 2, color=None, fill=(0, 0, 0))


SCHEDULE_ROWS = [("a) Borrower's Name", "Vikram Sample"), ("b) Loan Amount", "Up to and not exceeding Rs. 54000"), ("c) Loan Tenor", "24"),
                 ("d) EMI Amount", "2790"), ("e) EMI Schedule", "As per repayment schedule"), ("f) Annual Interest Rate", "12 % per annum"),
                 ("g) Flat Interest Rate", "11.99 % per annum"), ("h) (i) Vehicle Make", "EXAMPLE"), ("(ii) Vehicle Model", "ROADSTER 100"),
                 ("(iii) Chassis Number", "As per Insurance Policy")]


def loan_file() -> bytes:
    """One file with a loan agreement, its schedule as a form, a surrender letter, a power of attorney and
    an insurance form: what lenders have their customers sign in one go."""
    p = Pages(header="Document ID: EX123456", size=10)

    def sign() -> None:  # the stamp of an e-signature; its last line is the year alone
        for n, line in enumerate(("eSigned by Vikram Sample", "Date: Wed May 31 10:05:24 IST", "2023")):
            p.page.insert_text((72, 772 + 7 * n), line, fontsize=5)

    p.page.insert_image(pymupdf.Rect(40, 60, 556, 86), stream=_picture_of("TWO WHEELER FINANCE BOOKLET"))
    p.add("LOAN AGREEMENT", bold=True, size=14)
    p.add("This Agreement is made on 31-05-2023 between Example Credit Private Limited, the Lender, and Vikram Sample, the Borrower. The details of the "
          "Borrower and of any Guarantor are stated in the Schedule.")
    p.add("1. PREPAYMENT", bold=True).add("The Borrower may prepay the Loan at any time against a charge of 5% of the principal outstanding.")
    p.add("2. SECURITY", bold=True).add("The Borrower hypothecates the Vehicle to the Lender until the Loan is repaid in full.")
    p.add("3. ENFORCEMENT", bold=True).add("If an instalment is not paid when due, the Lender may by written notice declare the whole Loan payable at once.")
    p.add("4. DISPUTES", bold=True).add("Disputes are decided by a sole arbitrator appointed by the Lender. The courts of Pune have jurisdiction.")
    sign()

    p.new_page().page.insert_image(pymupdf.Rect(40, 60, 556, 86), stream=_picture_of("SCHEDULE CUM KEY FACT STATEMENT"))
    p.page.insert_text((40, 116), "Effective Date", fontsize=8)
    boxed(p.page, 190, 116, "31-05-2023")
    y = 140
    for label, value in SCHEDULE_ROWS:
        if label.startswith("e)"):  # a line across both sides
            p.page.insert_text((40, y), "The EMI is payable on the 2nd day of every month, or on the working day before it, as per the repayment schedule", fontsize=8)
            y += 16
        p.page.insert_text((40, y), label, fontsize=8)
        p.page.insert_text((190, y), value, fontsize=8)
        p.page.draw_rect(pymupdf.Rect(184, y - 11, 556, y + 5), width=0.6)
        y += 16
    p.page.insert_text((40, y + 16), "The Borrower has read the facts stated above and has received a copy of this Schedule on the date of the Agreement.", fontsize=8)
    y += 50
    for left, right in (("SIGNED AND DELIVERED", "SIGNED AND DELIVERED"), ("by the within named Guarantor", "by the within named Lender"),
                        ("Guarantor Signature", "Lender Signature"), ("Name:", "Name: Example Credit Private Limited")):
        p.page.insert_text((40, y), left, fontsize=8)
        p.page.insert_text((307, y), right, fontsize=8)
        y += 16
    sign()

    p.new_page().add("VEHICLE SURRENDER LETTER", bold=True, size=13)
    p.add("Date:").add("To, Example Credit Private Limited")
    p.add("I am unable to repay the outstanding loan amount and surrender the possession of the Vehicle to you at my own risk and cost.")
    sign()

    p.new_page().add("IRREVOCABLE POWER OF ATTORNEY", bold=True, size=13)
    p.add("I hereby irrevocably appoint the Lender, acting through any of its officers, as my true and lawful attorney to do the following acts:")
    p.add("1. To appear before the Registering Authority and have the hypothecation endorsed in the registration certificate;")
    p.add("2. To take possession of the said Vehicle in case of default and for that purpose enter the premises where the said Vehicle is parked;")
    p.add("3. To transfer, sell or dispose of the said Vehicle and to receive the consideration of the sale and issue proper receipts.")
    sign()

    p.new_page().add("Enrollment Form - Income Protect", bold=True, size=13)
    page, y = p.page, 150
    page.insert_text((40, y), "Name of Proposer:", fontsize=8)
    boxed(page, 112, y, "VIKRAM SAMPLE")
    page.insert_text((40, y + 25), "Loan Tenure:", fontsize=8)
    page.insert_text((boxed(page, 95, y + 25, "24"), y + 25), "years", fontsize=8)
    page.insert_text((40, y + 50), "Date of Birth:", fontsize=8)
    end = boxed(page, 95, y + 50, "10/10/2001")
    page.insert_text((end, y + 50), "One EMI Amount:", fontsize=8)
    boxed(page, end + 70, y + 50, "2790")
    for n, (question, options) in enumerate((("Occupation:", (("Salaried", False), ("Self Employed", True))),
                                             ("Are you taking any medication?", (("Yes", False), ("No", False))))):
        x, at = 40, y + 80 + 25 * n
        page.insert_text((x, at), question, fontsize=8)
        x += pymupdf.get_text_length(question, "helv", 8) + 10
        for option, ticked in options:
            circle(page, x, at, ticked)
            page.insert_text((x + 7, at), option, fontsize=8)
            x += pymupdf.get_text_length(option, "helv", 8) + 22
    for n in range(2):
        page.insert_image(pymupdf.Rect(40, 300 + 40 * n, 240, 322 + 40 * n), stream=_scribble(n))
    p.y = 420
    p.add("I declare that the statements above are true and complete, and that they form the basis of the insurance that is granted to me by the insurer.")
    sign()
    return p.bytes()


def as_docx(document) -> bytes:
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


NUMBERING = f"""<w:abstractNum {nsdecls('w')} w:abstractNumId="77"><w:multiLevelType w:val="multilevel"/>
<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl>
<w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1.%2"/></w:lvl>
<w:lvl w:ilvl="2"><w:start w:val="1"/><w:numFmt w:val="lowerLetter"/><w:lvlText w:val="(%3)"/></w:lvl></w:abstractNum>"""


def numbered(document, text: str, level: int, list_id: str = "77", bold: bool = False):
    """A paragraph that Word numbers itself: the number is not in the text."""
    paragraph = document.add_paragraph()
    paragraph.add_run(text).bold = bold
    props = paragraph._p.get_or_add_pPr()
    props.append(parse_xml(f'<w:numPr {nsdecls("w")}><w:ilvl w:val="{level}"/><w:numId w:val="{list_id}"/></w:numPr>'))
    return paragraph


def service_agreement() -> bytes:
    """Word: automatic numbers, a table with a merged cell, a tracked change, a content control, header and footer."""
    d = docx.Document()
    d.core_properties.title, d.core_properties.author = "Service Agreement", "Example Legal"
    numbering = d.part.numbering_part.element
    numbering.insert(0, parse_xml(NUMBERING))
    numbering.append(parse_xml(f'<w:num {nsdecls("w")} w:numId="77"><w:abstractNumId w:val="77"/></w:num>'))
    numbering.append(parse_xml(f'<w:num {nsdecls("w")} w:numId="78"><w:abstractNumId w:val="77"/><w:lvlOverride w:ilvl="0">'
                               '<w:startOverride w:val="1"/></w:lvlOverride></w:num>'))
    d.sections[0].header.paragraphs[0].text = "Confidential"
    d.sections[0].footer.paragraphs[0].text = "Example Services LLP"
    d.add_heading("Service Agreement", 0)
    d.add_paragraph("Between Example Services LLP and Sample Traders.")
    numbered(d, "Services", 0, bold=True)
    numbered(d, "The Provider shall carry out the work described in Annexure 1.", 1)
    numbered(d, "The work includes:", 1)
    numbered(d, "monthly accounts; and", 2)
    numbered(d, "yearly returns.", 2)
    numbered(d, "Fees", 0, bold=True)
    fee = numbered(d, "The Client shall pay within ", 1)
    fee._p.append(parse_xml(f'<w:del {nsdecls("w")} w:id="1" w:author="Reviewer"><w:r><w:delText>30</w:delText></w:r></w:del>'))
    fee._p.append(parse_xml(f'<w:ins {nsdecls("w")} w:id="2" w:author="Reviewer"><w:r><w:t>45</w:t></w:r></w:ins>'))
    fee._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:t xml:space="preserve"> days of the invoice.</w:t></w:r>'))
    table = d.add_table(rows=3, cols=3)
    for r, row in enumerate((("Service", "Fee", "Fee"), ("", "Month", "Year"), ("Accounts", "Rs. 8,000", "Rs. 90,000"))):
        for c, text in enumerate(row):
            table.cell(r, c).text = text
    table.cell(0, 2).text = ""
    table.cell(0, 1).merge(table.cell(0, 2))
    control = parse_xml(f'<w:sdt {nsdecls("w")}><w:sdtContent><w:p><w:r><w:t>Start date: 1 May 2026</w:t></w:r></w:p></w:sdtContent></w:sdt>')
    d.element.body.insert(len(d.element.body) - 1, control)
    d.add_page_break()
    d.add_paragraph("ANNEXURE 1")
    numbered(d, "Keeping the books.", 0, list_id="78")
    numbered(d, "Filing returns.", 0, list_id="78")
    d.add_paragraph("Signed and delivered by the Provider")
    return as_docx(d)
