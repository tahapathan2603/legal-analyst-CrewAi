# Phase 6: Conversational Legal Intelligence

Ask questions about one contract in plain words. Every sentence of an answer names the clause and page it
comes from, or the passage of Indian law. If the contract does not say something, the answer says so.

It talks about one contract at a time. It does not compare or draft contracts, and it gives no verdict.

## How to use it

```bash
# Once for each contract. The analysis is the saved result of Phase 4.
.venv/bin/python -m scripts.analyse_contract agreement.pdf --json analysis.json
.venv/bin/python -m scripts.chat add agreement.pdf --analysis analysis.json

# Talk about it. Say which party you are, so that "my duties" is understood. An empty line ends it.
.venv/bin/python -m scripts.chat ask --as Employee

# One question, then stop.
.venv/bin/python -m scripts.chat ask --question "What is the notice period?"

.venv/bin/python -m scripts.chat list                 # contracts and conversations
.venv/bin/python -m scripts.chat ask --conversation ID  # go on with an earlier one
.venv/bin/python -m scripts.chat remove DOCUMENT      # with its vectors, its law and its conversations
```

`add` also takes `--understanding` (Phase 2), `--report` (Phase 5, so its law is not researched again) and
`--replaces ID` for a newer version of the same contract.

From Python:

```python
assistant = Assistant()
document_id = assistant.add(collection, analysis, understanding, report)
conversation = assistant.start(document_id, speaker="Employee")
answer = assistant.ask(conversation.conversation_id, "Can I work for a competitor after I leave?")
```

**Cost (estimated from request sizes):** about 10,000 tokens for a question about the contract, about
30,000 for a new question about the law. Groq's free allowance is 200,000 a day. Lists such as "all my
duties" need one small request, because Phase 4 has them already.

## How it works

One CrewAI Flow for each question, one new agent (the Contract Assistant) and two new tasks.

```mermaid
flowchart TD
    Q[Question and short history] --> U[understand<br>what is asked, and what does it mean by 'it'?<br>model]
    U --> W{which way?<br>code}
    W -- contract --> C[find_clauses<br>by number, meaning and words<br>code and Qdrant]
    W -- contract and law --> C
    W -- law --> L[find_law<br>saved law, otherwise Phase 5<br>or the Legal Research Flow]
    W -- 'all my duties' --> F[list_findings<br>from Phase 4, no model]
    W -- unclear --> B[ask back]
    C --> L
    L --> A[write_answer<br>only from those clauses and that law<br>model]
    A --> K[check_answer<br>code, then a second reading]
    K --> R[Answer]
    F --> R
    B --> R
```

| Part | File |
|---|---|
| The Flow | `src/flows/conversation_flow.py` |
| The agent and its two tasks | `src/agents/contract_assistant.py`, `src/tasks/conversation.py` |
| Add a contract, start, ask | `src/conversation/assistant.py` |
| Clauses, search by number and by words | `src/conversation/clauses.py` |
| Embedding model and Qdrant | `src/conversation/vectors.py` |
| Context, evidence, checks, "not in the contract" | `src/conversation/answers.py` |
| Saved documents, law and conversations | `src/conversation/library.py` |
| Input and output | `src/schemas/conversation.py` |

**Reused:** the results of Phases 3 and 4, the Legal Interpretation Flow, the Legal Research Flow, the checks on
sentences about the law, the second reading, and the handling of request limits. One addition to Phase 5: it can
be given a question (`questions=`) instead of looking for questions itself.

### Three kinds of question

| Kind | Example | Answered from |
|---|---|---|
| document | "When is the rent due?" | clauses and their explanation |
| legal | "What does Indian law say about gratuity?" | the Legal Research Engine |
| mixed | "Is my non-compete clause enforceable?" | the clause, and Phase 5 with the user's own question |

Law that was researched once is saved with the contract. A follow-up question uses it again.

"Is my whole contract legal?" is not researched, because that would use up a day's allowance. The assistant asks
which subject matters. `scripts.interpret_contract` looks through a whole contract.

## Finding the right clause

| Search | Finds | Example |
|---|---|---|
| By number | the clause and what is below it | "clause 4.2 (a)" |
| By meaning (Qdrant) | other words for the same thing | "how can my boss fire me?" finds "terminate the employment" |
| By words, headings and categories | rare and exact words | "arbitrator", "gratuity" |

Clauses named by number, or meant by "it", come first. The two other lists are joined by rank. A clause number
that does not exist is reported. "Section 27 of the Contract Act" is not taken for a clause.

**The embedding model** is `BAAI/bge-small-en-v1.5`. It is 64 MB, runs on this computer, and costs nothing. The
search sends nothing to another company. Each clause gets one vector for its words and one for its plain
explanation, because people ask in plain words. A long clause gets several, all with the same provision id, because
the model reads at most 512 tokens at once. It is trained for English.

**Trial on three contracts that Phase 4 had analysed, 2 January 2027.** 20 questions in everyday words, each
answered by one clause. The search by meaning put the right clause first 17 times and second 3 times. Search by words
alone found it for 8 of the 20. Three short contracts with 6 to 15 parts each are an easy test. Long contracts were not tested.

**Qdrant holds no contract text.** A point has the owner, document id, provision id, number, pages and categories.
The text that is shown always comes from the saved results of Phases 3 and 4.

Vectors are made when a contract is added, not for each question. A new analysis replaces them, and removing a
contract deletes them. If they are lost, they are made again with the next question.

## The conversation

The model never gets the whole conversation or the whole contract. It gets the last three questions with their
answers and clauses, one line for each older question, and the headings of the contract. All of that is limited in size.

From this it writes the question again so that it is complete: "And for how long?" becomes a question about the
clause that was just discussed. The answer shows how the question was understood, if it was changed. If nothing
shows what "it" means, the assistant asks.

A conversation belongs to one contract and stays with it. It is saved and can be continued later.

## What the code refuses

| Refused | Why |
|---|---|
| A sentence that names no clause and no passage of the law | It could not be traced |
| A figure, Act, section or court decision that is not in its source | It may be invented |
| "This clause is void" | A court decides that. Allowed if the contract itself says it |
| A sentence that the second reading finds to mean something else | |
| An Act from the model's memory in the rewritten question | The research engine would read it as if the user had named it |
| An answer about the law if no law was found | |

Refused sentences are kept in `withheld`, with the reason.

**"It is not in the contract" is said by code.** The model only says that the clauses it saw do not answer the
question. Then code searches the whole text for the words. If they stand somewhere, the answer names the clause. If
part of the document could not be read, it says that too.

**If the model cannot be reached,** the nearest clauses are shown in their own words, with the reason.

## What is saved, and who can see it

Everything is in `data/assistant`, which git ignores: one SQLite file and the Qdrant folder. The project had no
database. SQLite comes with Python and needs no server; PostgreSQL would be needed once several people use this at
the same time.

Every document has an owner. Each read, search and deletion names the owner, and a document of somebody else is "not
found". The script uses one owner, `local`. There is no login: a web application would have to add that and pass the
owner on.

The questions, a short history and the clauses that fit go to the model provider in `.env`.

| Setting | Meaning |
|---|---|
| `QDRANT_URL`, `QDRANT_API_KEY` | use a Qdrant server instead of the local folder. Not tested with a real server |

With the local folder only one program can use it at a time.

## Known limits

- **The checks compare words, and the second reading is done by the same model.** They find most mistakes, not all.
- **It can only be as good as Phases 1 to 4.** Text that was not read cannot be found.
- **A wrong kind of question costs quality.** If a question about the law is taken for one about the contract, the
  answer says only what the contract says.
- **No calculations.** "How much is that each month?" is not worked out.
- **Court decisions and State laws are not searched,** as in Phase 5. Every answer about the law says so.
- **English only** for questions and search by meaning.

## Tests

```bash
.venv/bin/python -m pytest tests/test_conversation.py   # this phase, a few seconds, offline
.venv/bin/python evaluation/mutation_checks.py          # switches each safety rule off once; a test must notice
```

The offline tests use a made-up contract, hand-written model answers and a stand-in for the embedding model. They show
that the program is right, not that the model answers well.

## Live evaluation

**Not done yet.** A conversation of ten questions on a made-up employment agreement is waiting for Groq's daily
allowance: direct questions, follow-ups, something that is not in the contract, a list, and questions about the law.
