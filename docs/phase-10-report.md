# Phase 10: what changed and why

26 to 28 December 2026. Covers steps 10.1 to 10.7.

**Status when this was written: all the building was done, and the ten test queries still had to be run live.** Eight of them were run the same evening, and the Q03 fix was not enough: [live results](../evaluation_runs/phase10_ten_query/REPORT.md). Everything below describes the state before that run.

**What the numbers rest on.** To score the program, somebody has to say which sections of law each query needs. Claude drafted those lists. No qualified person has reviewed them, and no lawyer has reviewed the findings.

## 1. Summary

Before Phase 10, the program looked for the right law without ever looking at the Act. The model recalled section numbers from memory, and code guessed with keywords. Now the program loads the whole Act, shows the model its real list of sections, and lets it choose.

| | Before Phase 10 | Now |
|---|---|---|
| Needed sections found, nine original queries | 14 of 24 | 20 of 24 (saved model answers) |
| Needed sections found, eight new queries | not measured | 22 of 22 |
| Q05 (old loan): needed sections found | 0 of 3 | 3 of 3 in every live run since step 10.3 |
| Q09 (vague query) | researched five guessed Acts | stops and asks what happened |
| Who decides whether there are enough facts | the model's own rating | code, from the user's own words |
| Same query asked again | paid for in full | free, in under a second |
| Model requests in a normal run | 2 | 3 |
| Lines of source code | 5,527 | 5,684 |

Quotes were already exact and stayed exact: 135 of 135 in the live runs of this phase.

## 2. Why Phase 10 was needed

On 26 December, before Phase 10, three queries were run live. All three finished without a crash, but only one gave a useful answer.

| Query | What happened |
|---|---|
| Q01, contract breach and delayed flat | Useful, with gaps |
| Q05, time limit for an old loan | No answer. The model wrote "Limitation Act, 1963 (India)", and the word "(India)" made the Act unfindable. The program then recorded that the Act was not among those in force, which is false |
| Q09, "Someone treated me unfairly" | Researched five guessed Acts instead of asking what happened |

Up to then, each fault had been fixed one at a time, and new ones kept appearing. So Phase 10 began with an audit of the whole design.

**What the audit found**

- **Sound:** exact quotes, checks on findings, handling of failed requests, and the overall order of steps in the CrewAI Flow.
- **Not sound:** finding the law. Better keywords would not have fixed it: a good keyword ranking put a key section of the Specific Relief Act in 33rd place. Yet every needed section was in its Act's own list of sections, with a title a reader would recognise.
- **Missing:** any measure of research quality. The tests checked that the code worked, not that the right law was found.

**The decision:** replace the part that finds the law, keep the rest, and delete old code only after the new code had scored better.

## 3. The design before and after

```
BEFORE                                      NOW

1 Analyst (model) writes a plan,            1 Analyst (model) writes a plan
  suggests section numbers from memory        and quotes the user's facts
2 The model's own rating decides            2 Code checks those quotes:
  whether to go on                            go on, or stop and ask
3 Keyword search, two hits per Act          3 Code matches each Act's name to
4 Queue ranks the guesses, reads five         India Code's official list
                                            4 Code loads the whole Act and Schedules
                                            5 The model chooses up to 10 sections
                                              from the Act's real contents list
5 Researcher (model) writes findings        6 Researcher (model) writes findings
                                              and the conditions they depend on
6 Code checks quotes and findings           7 Code checks quotes, findings
                                              and missing conditions
```

There are still two CrewAI agents: the Query Analyst and the Legal Researcher. Choosing sections is a single model request, not a third agent, because it has no tools to use and no steps to repeat.

## 4. Step by step

### 10.1 Measure first, and fix the worst faults

**Why:** without a score, nobody could tell whether a change helped.

**What changed**
- Expected answers for the ten test queries, and a scorer that reads any saved run without using the model.
- The analyst's output form was being sent twice in every request: once by CrewAI inside the prompt and once as a setting. It is now sent once.
- "We could not match this name" is no longer reported as a statement about the law.
- The word "null" is no longer treated as a section number.

**Result:** the analyst's prompt fell from 3,840 to 1,942 tokens on Q05. The older runs were scored as a baseline.

### 10.2 Know the Acts

**Why:** an Act's name was treated as free text, so one extra word could lose the whole Act. Schedules, where the limitation periods are, were assumed to be unreadable.

**What changed**
- **A saved list of 848 central Acts** from India Code, used to match names exactly. Notes such as "(India)" are removed first. If a name is only close to a title, the program offers it as a hint and never picks it.
- **Four clear results for a name:** matched, replaced by a newer Act, ambiguous, or not matched.
- **Whole Acts are stored on disk** for seven days, instead of being fetched section by section on every run.
- **Schedules can be read** when their text can be split cleanly into numbered entries. If not, the report says the Schedule was not read.
- **A trap was closed:** India Code files amending Acts under the id of the Act they amend. Their names can no longer lead to the wrong Act's sections.

**Result:** Q05 went from no findings to three questions answered, with the correct Schedule entry (article 19, money lent) cited.

### 10.3 Choose sections from the real contents list

**Why:** this was the main cause of failed research.

**What changed**
- The model sees each Act's section numbers and titles and chooses the ones each question needs.
- Any section that is not on the list is dropped, so an invented section cannot be read.
- Sections the user names are always read.
- Very long lists are shortened first. Up to 12 sections with unclear titles are shown with a line of their text.

**The test it had to pass:** the plan said to stop here if this did not beat the old search. It found 18 of 24 needed sections against 14, and 16 against 14 when both were allowed only five sections. On eight new queries it found all 22.

**Also added:** a choice of model provider in `.env` (Groq, OpenRouter or SambaNova), because Groq's daily limit stopped testing. Groq is the one in use. SambaNova could not be tested, because it refused requests without a payment method.

### 10.4 Let code decide whether there are enough facts

**Why:** the model rated "Someone treated me unfairly" as good enough to research.

**What changed**
- The analyst no longer rates the facts. It quotes the user's own words for three things: how the people are connected, what happened, and the legal topic.
- Code checks that the user really wrote those words and that they are not vague ones such as "someone" or "unfairly".
- If something is missing, the run stops and asks for exactly that. The user can add facts or choose to go on anyway.

**Result:** 31 of 32 test queries decided correctly. Some of those were used to improve the rule. The fairer figure is **10 of 12 on queries the rule had not seen**. Q09 now stops after one request and asks.

**Known miss:** "Is an oral agreement valid?" is a general question, but the program still asks for facts.

### 10.5 Keep the conditions of a rule

**Why:** a quote can be exact while the finding is misleading. In Q05 the report said that a written acknowledgment restarts the time limit. It left out that this must happen before the time has run out, so a reader could think a dead claim comes back to life.

**What changed**
- The researcher must list the conditions each finding depends on, and the report prints them.
- Code reads the conditions in the cited text and warns, quoting the clause, when no finding mentions one.
- New warning when the government may have changed a figure. Q08 showed why: the Act says one crore rupees, but [rules from 2021](https://pib.gov.in/PressReleasePage.aspx?PRID=1786342) lowered that to fifty lakh, and the program does not read rules.
- New warning when a finding claims that the law has no such provision.

**Result:** both faults were gone in the two new live runs of each query. Conditions mentioned rose from 1 of 4 to 2 of 3 in Q05, and from 6 of 10 to 8 of 10 in Q08. These numbers are small, and the check compares words, not meaning.

**Tried and removed:** a label saying whether a finding is stated in the law or is an interpretation. The model marked all 29 findings "stated", so the label told the reader nothing.

### 10.6 One exit for every model request

**Why:** a stopped run had to be paid for again in full, requests were often refused by the per-minute limit, and CrewAI sometimes repeated a request without our records showing it.

**What changed:** every request now passes through one piece of our own code, which does three things.
- **Reuses answers.** An identical request gets the saved answer. A stopped run pays only for the steps that did not finish.
- **Spaces requests.** It waits until the provider has room.
- **Counts everything,** including CrewAI's own repeats, against a limit of eight per run.

Saved answers stay on this computer for 30 days, are never sent to GitHub, and never contain the API key. They can repeat what the user asked. `python -m scripts.saved_answers --clear` deletes them.

**Result:** Q05 asked twice gave identical findings. The second run used no tokens and took 0.75 seconds. In a replay of saved runs, refusals fell from 17 to 9. Spacing makes failed runs less likely, but it does not make a run faster.

### The Q03 fix

**Why:** for the broken refrigerator (Q03), the report missed section 39 of the Consumer Protection Act, which covers replacement and refund. That is the main point of the query. In the last live run the model had chosen that section, but our limit of eight dropped it.

**What changed**
- Up to 10 sections and 11,000 characters of law are shown, instead of 8 and 9,000.
- The line of text shown for a section is chosen better.

**Result on saved answers:** 58 of 72 needed sections shown across three sets of answers, up from 55. The latest set reaches 20 of 24, including all four for Q03. **This is not proven live yet.**

### 10.7 Remove the old search

**Why:** the old keyword search was only still there as a backup. Keeping two ways to find sections meant more code to maintain, and the backup could hide errors in the new one.

**What changed**
- Five source files and their tests were deleted. That took the source code from 7,135 to 5,684 lines.
- If the model cannot choose sections, a small piece of code now does it by shared words, and the report says so. It finds 14 of 24, the same as the old search.
- An error in our own code during this step now stops the run with a clear report.

**How it was checked**
- For 17 saved cases, the old and new code build identical requests to the model.
- All 508 remaining tests pass. There were 757 before; 191 test functions were removed and [each one is listed](../evaluation_runs/phase10_cleanup/REMOVED_TESTS.md).
- 74 safety checks were switched off one at a time, and the tests noticed every time.

**Not done yet:** the second half of this step, the ten live queries.

## 5. One query through the whole phase

Q05: "Someone borrowed money from me several years ago and has not repaid it. What limitation rules might apply to a recovery claim?"

| Live run | Needed sections | Questions with findings | Tokens | Seconds |
|---|---|---|---|---|
| Before Phase 10 | 0 of 3 | 0 of 3 | 9,845 | 78.5 |
| After 10.2 | 2 of 3 | 3 of 4 | 8,597 | 10.8 |
| After 10.3 | 3 of 3 | 3 of 4 | 12,071 | 8.9 |
| After 10.5 | 3 of 3 | 4 of 4 | 11,435 | 43.3 |
| After 10.6 | 3 of 3 | 4 of 4 | 10,651 | 27.8 |
| The same again, from saved answers | 3 of 3 | 4 of 4 | 0 | 0.75 |

The times mostly show how long Groq made the run wait, not how fast the program is. Each row is one run, and answers differ between runs.

## 6. Where we stand against the plan's targets

| Target | Now | Met? |
|---|---|---|
| At least 85% of needed sections found | 83% (20 of 24) on the original queries, 100% (22 of 22) on the new ones | Not on the original queries |
| At least 90% of fact decisions right | 97% on all 32, 83% (10 of 12) on unseen ones | Not on unseen queries |
| Every quote exact | 135 of 135 | Yes |
| No false "not in force" or "no such right" | The cause of the first is fixed. The second gets a warning, but is not blocked | Partly |
| Under 5% wrong findings, judged by a person | Not measured | Unknown |

## 7. What is still weak

- **Six queries have not been run live on the new design:** Q01, Q02, Q04, Q06, Q07 and Q10.
- **Needed sections still missed in the latest saved answers:** Contract Act 74 (Q01), Specific Relief Act 16 (Q06), and RERA 19 and 31 (Q07).
- **Only central Acts are read.** Rules, state laws and court decisions are not, so some figures in an Act can be out of date.
- **A correct quote does not make a finding right.** The checks can catch missing words, not a wrong reading of the law.
- **A normal run costs more:** three model requests instead of two, and about 10,700 to 17,300 tokens in the live runs since 10.3. Before, it was 9,800 to 11,500.
- **The fact check knows English only.**
- **Results vary.** Most queries were asked once per version.

**Planned but not built**

| Idea | Why not |
|---|---|
| Showing conflicts between provisions | No live run has shown one yet |
| A second model request to judge the reasoning | Not tried |
| Separate model settings for each role | No result so far asks for it |

## 8. What this phase teaches about CrewAI

- **Use a Flow for order and decisions.** The "enough facts?" step is a `@router`: a plain function that returns the name of the next step.
- **Not every model call needs an agent.** An agent makes sense when there are tools or several steps to decide on.
- **Look at the request that is really sent.** CrewAI added the output form a second time, and it can repeat an empty answer by itself. Neither was visible in our own logs.
- **Let the model read and code decide.** The model is good at seeing that "refund" means "return of amount". Code is better at checking names, numbers, quotes and limits.
- **Set the pass mark before the test.** The section picker had to beat the old search, or the plan would have stopped there.

## 9. What comes next

1. **Run all ten queries live.** This needs about 110,000 to 150,000 of Groq's 200,000 daily tokens. It is the first full test of the new design, and it has to show whether the Q03 fix works.
2. **Have a qualified person review** the expected answers and a sample of findings.
3. **Then choose the next phase** from what the ten runs show. The audit suggested central rules first, then state laws, then court decisions.

## 10. Where to find the details

| Step | Commit | Report |
|---|---|---|
| 10.1 and 10.2 | `34e3a6d` | Removed in the clean-up; in the history at commit `11d9776` (`evaluation/baseline.md`, `evaluation_runs/phase9_live/REPORT.md`) |
| 10.3 | `197f6e3`, `03904b9`; provider choice `98ac154` | [Section picker](../evaluation_runs/phase10_picker/REPORT.md), [live runs](../evaluation_runs/phase10_live/REPORT.md) |
| 10.4 | `2745eb3`, `e528513`, `87988fb` | [Fact check](../evaluation_runs/phase10_facts/REPORT.md) |
| 10.5 | `f9ff134` | [Conditions](../evaluation_runs/phase10_reasoning/REPORT.md) |
| 10.6 | `002d38c` | [Model requests](../evaluation_runs/phase10_requests/REPORT.md) |
| Q03 fix | `327857d`, `b534549` | [Section picker](../evaluation_runs/phase10_picker/REPORT.md) |
| 10.7, first half | `bd43b40` | [Clean-up](../evaluation_runs/phase10_cleanup/REPORT.md) |
