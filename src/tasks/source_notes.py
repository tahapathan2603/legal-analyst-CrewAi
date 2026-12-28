"""What the report must say about the Acts themselves: not read, replaced, shortened, Schedules.

Code only, from the record of the run. A failed name lookup says something about our
search, never about the law.
"""

from src.schemas.retrieval import RetrievalRun, ScheduleNotice

NOT_MATCHED_MEANS = "This does not show that the Act does not exist or is not in force."


def source_notes(retrieval: RetrievalRun) -> list[str]:
    picker = retrieval.picker
    notes = []
    if picker.problem and picker.chosen_by == "words":
        notes.append("The sections were chosen by shared words, because the model could not choose them from the Acts' own "
                     f"lists of sections ({picker.problem.rstrip('.')}). Relevant sections are more likely to be missing.")
    elif picker.problem:
        notes.append(f"No list of sections could be used: {picker.problem.rstrip('.')}.")
    found: dict[str, list] = {}
    for r in picker.replacements:
        found.setdefault(r.old_act, []).append(r)
    for old, new in found.items():
        repealed_by = " and ".join(f"{r.new_act}, s. {r.repeal_section} ({r.source_url})" for r in new)
        notes.append(f"{old} was not matched to a central Act on India Code. It is named as repealed by {repealed_by}. "
                     + ("The newer Act was searched instead. " if len(new) == 1 else "No choice was made between them. ")
                     + "The old Act may still govern events before the change; that was not checked.")
    notes += [f"{name} was not read: {why}" for name, why in picker.unread_acts.items() if name not in found]
    notes += [f"{title.strip().rstrip('.')} has {total} sections. Only the {picker.offered[title]} that seem closest to the "
              "question were considered. Another one may matter." for title, total in picker.shortened.items()]
    read = {o.result.act_name for o in retrieval.outcomes}
    if unused := [title.strip().rstrip(".") for title in picker.offered if title not in read]:
        notes.append(f"No section was chosen from the list of sections of: {'; '.join(unused)}.")
    not_read: dict[str, list[ScheduleNotice]] = {}
    for s in retrieval.schedules:
        if s.outcome == "not_read":
            not_read.setdefault(s.act_id, []).append(s)
        else:
            notes.append(_schedule_note(s))
    for group in not_read.values():  # one note per Act: the Code of Civil Procedure has five
        links = "; ".join(f"{s.title.strip()} ({s.source_url})" for s in group)
        notes.append(f"{group[0].act_name.strip().rstrip('.')}: not read, because the layout could not be split "
                     f"safely into entries. It may matter: {links}")
    return notes


def _schedule_note(s: ScheduleNotice) -> str:
    name = f"{s.act_name.strip().rstrip('.')}: {s.title.strip()}"
    if s.outcome == "unavailable":
        return f"Whether {s.act_name.strip().rstrip('.')} has a Schedule that matters could not be checked: {s.note}"
    if s.outcome == "none_matched":
        why = "None was chosen as relevant" if s.chosen_by == "model" else "None shares enough words with the question"
        return f"{name} has {s.entries} {s.entry_word}s. {why}, so none was shown. It may still matter: {s.source_url}"
    return (f"{name} has {s.entries} {s.entry_word}s. Only {s.entry_word}{'s' * (len(s.shown) > 1)} {', '.join(map(str, sorted(s.shown)))} "
            f"{'was' if len(s.shown) == 1 else 'were'} shown, {'chosen by the model' if s.chosen_by == 'model' else 'picked by shared words'}. Another may fit the facts better: {s.source_url}")
