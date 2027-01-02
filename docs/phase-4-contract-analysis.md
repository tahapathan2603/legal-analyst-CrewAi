# Phase 4: Contract Analysis Engine

Phase 4 reads the clauses that Phase 3 found and says, in plain words, what they make each side do.
It answers four questions about a contract:

| Question | Where in the result |
|---|---|
| What does this clause mean? | `provisions` |
| Who must, may and must not do what? | `rights`, `obligations` |
| What is paid, and by when must things happen? | `financial_commitments`, `deadlines` |
| What are the main points of the whole contract? | `summary` |

It says what the contract says. It does not say whether a clause is valid, fair, usual or risky,
and it looks up no law. That belongs to later phases.

## How to use it

```bash
# What it would cost. Sends nothing.
.venv/bin/python -m scripts.analyse_contract agreement.pdf --dry-run

# Live. Shows the summary and what needs attention.
.venv/bin/python -m scripts.analyse_contract agreement.pdf

# Everything: by party, money, deadlines, clause by clause. Saves the whole result.
.venv/bin/python -m scripts.analyse_contract agreement.pdf --full --json out.json
```

The purpose and the names of the parties come from Phase 2. To have them in the summary, run
`scripts.understand_document` first and pass its saved result with `--understanding`.

From Python:

```python
document = extract_file(path, ocr)                                        # Phase 1
understanding = ...                                                       # Phase 2, optional
collection = identify_provisions(document, understanding)                 # Phase 3
result = analyse_contract(document, collection, understanding)            # Phase 4 -> ContractAnalysis
```

The text of the clauses is sent to the model provider set in `.env`. Answers are saved locally, so
the same run a second time costs nothing. If a limit stops a run, run the same command again later:
it goes on where it stopped.

## How it works

One plain function, one agent (the Contract Analyst), no Crew and no Flow. The steps always follow
each other, so there is nothing to route.

```mermaid
flowchart TD
    A[Clauses from Phase 3] --> B[1. Choose what to read<br>code]
    B --> C[2. Write findings<br>model]
    C --> D[3. Check each finding<br>code]
    D --> E[4. Second reading:<br>same meaning as the clause?<br>model]
    E --> F[5. Put together:<br>repeats, amounts, totals<br>code]
    F --> G[6. Choose the findings<br>for the summary<br>model]
    G --> H[ContractAnalysis]
    D -. refused .-> W[withheld, with the reason]
    E -. refused .-> W
    B -. cannot be read .-> N[not_analysed, with the reason]
```

The main idea is **one list of findings**. A finding is one plain sentence with the clause it came
from. Explanations, rights, obligations, amounts, deadlines and the summary are all made from that
list, so they cannot contradict each other.

| Step | Done by | What it does |
|---|---|---|
| 1. Choose | `src/analysis/passages.py` | A clause is read together with the list that ends its sentence. Headings, recitals and signatures are left out. |
| 2. Write | `src/tasks/contract_analysis.py` | The model writes the sentence and copies conditions, exceptions and time limits from the clause. |
| 3. Check | `src/analysis/engine.py` | See below. |
| 4. Second reading | `src/tasks/meaning_check.py` | The model gets each sentence next to its clause and says whether both mean the same. |
| 5. Put together | `src/analysis/engine.py`, `values.py` | Code reads amounts, dates and frequencies, and works out simple totals. |
| 6. Summary | `src/analysis/summary.py` | The model only picks ids. It writes nothing. If it fails, fixed rules pick. |

### What the code checks

A sentence is **refused** if

- it names a clause the model was not shown
- it has a figure, date or name that is not in the clause
- it makes a legal judgement ("validly", "enforceable")
- it says "not" twice, so that its meaning is unclear
- the second reading finds that it means something else

It is **kept but marked** (`check`) if

- the clause does not name the party, or names two parties that are easily confused (Lessor and Sub Lessor)
- the clause has an "if", "unless" or "subject to" and the finding gives no condition
- a condition or time limit was given that is not in the clause's own words (the words are left out)
- the clause can be read in two ways
- Phase 3 was not sure which list items belong to the clause

Nothing is repaired silently, and no clause disappears: each one is in `provisions`,
`without_content` or `not_analysed`.

### Numbers

- Whether something is a duty, right or prohibition is read by code from must, may and must not.
- A figure is not assumed to be payable. `status` is `must_be_paid`, `may_be_claimed` or `only_mentioned`.
- "Six months' rent" is worked out only if the contract states exactly one monthly rent. The result is
  marked `calculated` and shows the calculation. Otherwise it is marked `inputs_missing`.
- A deadline keeps what it runs from ("receiving the invoice"). If the contract does not say, `trigger`
  is empty. A calendar date is never worked out.
- The other side gets a right from a duty only if the clause names it as the one who is owed.

## The result

`ContractAnalysis` in `src/schemas/contract_analysis.py`:

| Field | Content |
|---|---|
| `status` | `complete`, `partial`, `not_a_contract` or `nothing_found` |
| `findings` | the one list: sentence, kind, party, conditions, exceptions, times, amounts, clause id, block ids, pages |
| `provisions` | clause by clause: original text unchanged, explanation, hard words, what is unclear |
| `rights`, `obligations`, `financial_commitments`, `deadlines` | views of the findings, worked out by code |
| `summary` | eight sections, each naming finding ids, or saying that nothing was found |
| `not_analysed` | clauses without a result, and why. **Read these yourself** |
| `withheld` | refused sentences, and why |
| `limitations` | what went wrong, including what Phases 1 and 3 reported |

`certain` is true for a finding that passed the second reading and has no mark.
`complete` means that every clause was read and compared. It does not mean that every duty was found.

## Tests

```bash
.venv/bin/python -m pytest tests/test_contract_analysis.py      # this phase, about 5 seconds, offline
.venv/bin/python -m pytest                                      # all phases
.venv/bin/python evaluation/mutation_checks.py                  # switches each safety rule off once; a test must notice
```

The offline tests use hand-written answers instead of a model. They show that the program is right.
They say nothing about how well the model reads, which only the live evaluation shows.

## Live evaluation

**Four short documents so far. Nothing can be said yet about long or untidy real contracts.**
2 January 2027, `openai/gpt-oss-120b` on Groq. Read by Claude against the document, not by a lawyer.

| | Works and supply agreement (made up) | Employment letter (made up) | Strict employment agreement (made up) | Simple lease (blank form) |
|---|---|---|---|---|
| Statements | 11 | 5 | 11 | 11 |
| Correct | 11 | 5, one loosely worded | 11 | 11 |
| Wrong, or not in the document | 0 | 0 | 0 | 0 |
| Missed | 2: the definition of "Works", a price in the annexure | 0 | 0 | 1: clause 6 on subletting. The result names it as not analysed |
| Wrong clause or page | 0 | 0 | 0 | 0 |
| Second reading | done | done | done | done |

What these runs changed:

- The missed price was not reported, and the result said "complete". Now a clause with a sum of money in
  which nothing was found is listed under `not_analysed`.
- A condition of one list item was asked for in another. Fixed.
- Clauses that only describe something, such as the choice of courts, were not sent to the model. Now they are.
- Most parts of the summary came back empty, because the request did not explain them. Now it does. The summaries of
  the first three documents were not run again yet.
- "Both parties may end it" was written where the clause says "either party". Code now corrects that.

**Still to run:** an office rent deed (real), and a long agreement for the sale of a
flat (an official form). No real employment or service agreement was available.

## Known limits

- **Completeness cannot be proved.** The checks find wrong statements better than missing ones. A clause in
  which one of two duties was found looks the same as one that was read fully.
- **The second reading is done by the same model.** In a trial it caught 59 of 62 statements that had been
  reversed on purpose, but only 4 of 7 real mistakes.
- **Amounts without a figure** ("half of the price") stand in the rights and obligations, not in the list of amounts.
- **Only one kind of total is worked out:** a number of months' rent or salary.
- **Explanations of hard words** come from the model's general knowledge and are not checked.
- **Phase 3 sometimes loses which clause a list belongs to.** If the list directly follows an unfinished
  clause, it is read with it and marked. Otherwise it is listed under `not_analysed`.
- **It depends on Phases 1 to 3.** Text that was not read, or a clause that was cut wrongly, stays wrong here.
