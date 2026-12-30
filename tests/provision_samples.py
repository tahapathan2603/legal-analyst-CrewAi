"""Made-up documents for the provisions: harder than those of the other samples. No real person, case or company."""

import docx

from tests.document_samples import Pages, as_docx

_LONG = ("The Contractor shall keep the works insured against fire, flood and theft from the first day until they are handed over, shall give the Client a copy of "
         "each policy within ten days of buying it, and shall not let any policy lapse. ")

SUPPLY = [  # (text, indent, bold); None: a new page
    ("WORKS AND SUPPLY AGREEMENT", 0, True),
    ("This Agreement is made at Nashik on 4 May 2026 between Example Traders, the Client, and Sample Builders, the Contractor.", 0, False),
    ("WHEREAS the Client owns the factory described in Schedule I;", 0, False),
    ("AND WHEREAS the Contractor has offered to repair it;", 0, False),
    ("NOW THEREFORE the parties agree as follows:", 0, False),
    ("1. DEFINITIONS", 0, True),
    ("1.1 \"Works\" means the repairs listed in Schedule II.", 18, False),
    ("2. PAYMENT", 0, True),
    ("2.1 The Client shall pay the price in two parts:", 18, False),
    ("(a) half of the price within ten days of signing; and", 42, False),
    ("(b) the other half when the Works are complete, provided that", 42, False),
    ("(i) no defect is open; and", 66, False),
    ("(ii) the invoice has been received.", 66, False),
    ("2.2 A payment that is late carries interest at 10 per cent a year.", 18, False),
    ("3. INSURANCE", 0, True),
    ("3.1 " + _LONG * 11, 18, False),
    ("Provided that the Client may buy the policy itself if the Contractor does not.", 18, False),
    ("4. TERMINATION", 0, True),
    ("4.1 Either party may terminate this Agreement by thirty days' notice.", 18, False),
    ("5. GENERAL", 0, True),
    ("5.1 The Contractor shall keep the Client's drawings secret and shall pay the wages of its own workers.", 18, False),
    None,
    ("SCHEDULE I", 0, True),
    ("Description of the property", 0, True),
    ("1. The factory building at Plot 9, Example Estate, Nashik.", 0, False),
    ("2. The yard behind it.", 0, False),
    ("SCHEDULE II", 0, True),
    ("1. New roof sheets over the whole factory building.", 0, False),
    ("2. Painting.", 0, False),
    ("ANNEXURE A - PRICE LIST", 0, True),
    ("Roof sheets cost Rs. 700 for each square metre.", 0, False),
    ("IN WITNESS WHEREOF the parties have signed this Agreement.", 0, False),
]


def supply_agreement() -> bytes:
    """Nested to three levels, a clause over two pages, recitals, two schedules and an annexure, each counting from 1 again."""
    pages = Pages(header="Works and Supply Agreement", footer="Page {n}")
    for item in SUPPLY:
        pages.new_page() if item is None else pages.add(item[0], indent=item[1], bold=item[2])
    return pages.bytes()


JUDGMENT = """IN THE HIGH COURT OF EXAMPLE
Asha Example ... Petitioner
versus
State of Example ... Respondent
JUDGMENT
FACTS
1. The petitioner ran a shop under a licence dated 3 March 2020, paid the yearly fee each time before it was due, and was never told that anything was wrong with the shop or its papers.
2. The respondent cancelled the licence on 4 April 2025 without a hearing.
SUBMISSIONS OF THE PETITIONER
3. Counsel for the petitioner submits that rule 7 was not followed.
ISSUES
4. The question is whether the licence could be cancelled without a hearing.
ORDER
5. The petition is allowed. The respondent shall restore the licence within two weeks."""

# No heading says which paragraph accuses and which one demands.
NOTICE = """LEGAL NOTICE
To Mr. Vikram Sample
1. My client lent you Rs. 2,00,000 under an agreement dated 1 June 2025.
2. You have failed to repay any part of it although the time is over.
3. You are hereby called upon to pay Rs. 2,00,000 within fifteen days.
4. If you do not pay, my client will begin proceedings in court.
Yours faithfully,
Advocate for the sender"""

BAD_NUMBERS = """SERVICE AGREEMENT
1. The Provider shall clean the office every day after the staff have left, shall lock the doors and windows, and shall hand the keys to the guard at the gate of the building.
2. The Client shall pay Rs. 9,000 a month.
2. The Provider shall bring its own tools.
5. Either party may end this Agreement by a notice of one month.
b) The keys shall then be returned."""

# The headings have no numbers, and one of them does not fit its text.
UNNUMBERED = """SERVICE AGREEMENT
Between Example Services LLP and Sample Traders.
CONFIDENTIALITY
Each party shall keep the other's information confidential, shall use it only for the work under this Agreement, and shall give it back when the work is done.
TERMINATION
The Client shall buy the paper and the ink for the printers.
FORCE MAJEURE
Neither party is liable for a delay caused by a flood or an earthquake."""

PLAIN = """This is an understanding between Asha Example and Vikram Sample about the garden behind the house at 7 Sample Road, which both of them have used together for many years.
Vikram Sample waters the plants every evening while Asha Example is away.
Asha Example leaves the key with the neighbour and pays for the water."""


def clauses_in_a_table() -> bytes:
    """Word: whole clauses stand in the cells of a table."""
    d = docx.Document()
    d.add_heading("Service Agreement", 0)
    d.add_paragraph("1. The parties agree on the terms of this table:")
    table = d.add_table(rows=2, cols=2)
    for r, (name, text) in enumerate((("Payment", "The Client shall pay the price within thirty days after it has received the invoice, by bank transfer and without any deduction."),
                                      ("Secrecy", "Each party shall keep the information of the other secret, during this Agreement and for two years after its end, whatever the reason."))):
        table.cell(r, 0).text, table.cell(r, 1).text = name, text
    d.add_paragraph("2. This Agreement starts on 1 May 2026.")
    return as_docx(d)
