# Phase 5: Legal Interpretation Engine

Phase 4 says what a contract says. Phase 5 asks what Indian law says about it.

For each clause that raises a question of law, it looks up the law with the existing Legal Research
Engine and explains what that law may mean for the clause. Every statement about the law names the
passage it comes from.

It gives no verdict. It does not score risk, search court decisions, or replace a lawyer.

## How to use it

```bash
# Phase 4 first. Its saved result is the input.
.venv/bin/python -m scripts.analyse_contract agreement.pdf --json analysis.json

# What it would cost. Sends nothing.
.venv/bin/python -m scripts.interpret_contract analysis.json --dry-run

# Live. Researches the five most important questions.
.venv/bin/python -m scripts.interpret_contract analysis.json --json report.json

# One clause of your choice, whether or not it looks remarkable.
.venv/bin/python -m scripts.interpret_contract analysis.json --clause 9.2
```

Add `--understanding` with the saved result of Phase 2 if you have it. The place and date of a contract
can decide which law applies.

From Python:

```python
report = interpret_contract(analysis, understanding, requested=["P0031"], max_issues=5)
```

**Cost:** about four model requests and 20,000 tokens for each question. Groq's free allowance is
200,000 tokens a day. Answers are saved, so a run that hits the limit can be started again later and
continues where it stopped.

## How it works

One CrewAI Flow, one new agent (the Legal Interpreter) and two new tasks. The Legal Research Flow runs
inside it, unchanged.

```mermaid
flowchart TD
    A[ContractAnalysis<br>from Phase 4] --> B[find_issues<br>which clauses raise a question of law?<br>model]
    B --> C{any?}
    C -- no --> R
    C -- yes --> D[Legal Research Flow<br>finds and quotes the law<br>existing engine, unchanged]
    D --> E[interpret_clause<br>what may that law mean here?<br>model]
    E --> F[checks<br>code]
    F -- next question --> D
    F --> G[second_reading<br>does each statement mean what its passage says?<br>model]
    G --> R[LegalInterpretationReport]
```

One question is finished before the next begins, so a daily limit costs only the questions that are left.

| Part | File |
|---|---|
| The Flow | `src/flows/legal_interpretation_flow.py` |
| The agent and its two tasks | `src/agents/legal_interpreter.py`, `src/tasks/legal_interpretation.py` |
| Clauses to questions, questions to research queries | `src/interpretation/issues.py` |
| Material for the interpreter, and what is accepted | `src/interpretation/interpret.py` |
| The checks on sentences about the law | `src/interpretation/checks.py` |
| Input and output | `src/schemas/contract_analysis.py`, `src/schemas/legal_interpretation.py` |

**Reused without a change:** the whole Legal Research Engine with its own checks on sources and quotes,
the second reading (`src/tasks/meaning_check.py`), and the handling of request limits.

### How the research engine is asked

The engine knows nothing of the contract, so the query says everything that matters: the question, the
clause in plain words, the kind of agreement, the roles of the parties, and what the contract says about
law and courts. Names of people and companies are replaced by their roles.

### What the code refuses

| Refused | Why |
|---|---|
| An issue that names no clause | It could not be traced |
| A question with an Act from the model's memory | The engine would read that Act as if the user had named it |
| A sentence without a passage | There is nothing to check it against |
| An Act, section, court decision or figure that is not in the material | It may be invented |
| "The clause is void" | A court decides that. "May be void" is accepted |
| A statement the second reading finds to be wrong, and every conclusion resting only on it | |

Refused sentences are kept in `withheld`, with the reason.

**If the research finds nothing or fails, there is no legal position.** The model is not asked to fill
the gap from memory.

## The result

`LegalInterpretationReport` has `issues`, `findings`, `not_examined` and `limitations`. Each `LegalFinding` has:

| Field | Content |
|---|---|
| `issue` | the question, and the ids of the clauses that raise it |
| `clause_text`, `explanation` | from Phases 3 and 4, unchanged |
| `status` | `interpreted`, `no_law_found`, `research_failed` or `not_interpreted` |
| `legal_position` | what the passages say |
| `applicability` | why this law applies to this contract, or what decides it |
| `analysis`, `implications` | the interpretation, kept apart from the law |
| `missing_facts` | what could change the answer, and why |
| `sources` | the passages word for word, with Act, section and link to India Code |
| `limitations`, `withheld` | what to be careful about, and what was refused |
| `research` | the complete result of the Legal Research Engine |

## Known limits

- **Court decisions are not searched.** For many clauses, such as limits on work after a job ends, they
  matter as much as the Act. Every report says so. A source can have the kind `judgment`, so verified
  decisions can be added later without a new design.
- **Only central Acts are searched.** State laws are not, for example on rent. This matters most for
  rental agreements.
- **The research engine has its own weak spots.** In its last live test it chose 58% of the sections that
  were needed. What it does not find cannot be interpreted.
- **The checks compare words.** They do not know the law. A sentence can pass all of them and still
  read the law wrongly.
- **Not checked:** whether the law shown is in force, or was when the contract was made.

## Tests

```bash
.venv/bin/python -m pytest tests/test_legal_interpretation.py   # this phase, a few seconds, offline
.venv/bin/python evaluation/mutation_checks.py                  # switches each safety rule off once; a test must notice
```

The offline tests use recorded text from India Code and hand-written model answers. They show that the
program is right, not that the model reads the law well.

## Live evaluation

**Not done yet.** It needs Groq's daily allowance. The first test will be a made-up employment agreement with strict
terms: a service bond, dismissal without notice, a limit on work for competitors, withheld salary, and an
arbitrator chosen by the employer. After that, real contracts that Phase 4 has analysed. No finding of this
phase has been checked by a lawyer.
