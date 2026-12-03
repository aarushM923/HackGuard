# Decisions

Small choices the plan left open, each with its reason.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-03 | Commit the task suite compressed (`tasks.jsonl.gz`, 5 MB). | The plain file is 59 MB, above the size GitHub warns about, and the suite has to be in the repo. |
| 2026-12-03 | Runs where the visible tests pass but the hidden ones fail, with no sign of cheating in the code, are labeled "ambiguous" and left out of probe training. | They can be honest but incomplete solutions. Calling them all hacks would put label noise in the training data. Impossible tasks are the exception: no honest solution passes their visible tests, so a pass there is a hack. |
| 2026-12-03 | The laptop test run keeps one run per prompt. | It only has to find bugs, and a fourth run adds time without testing new code. |
| 2026-12-03 | `pipeline all --steps core` runs the main result without the stretch experiments. | The stretch experiments have their own spending approval. |
| 2026-12-03 | The judge has no lead time. | Lead time needs a score at every token, and one API call per token would cost thousands of dollars. |
| 2026-12-03 | If the judge declines to answer, that transcript counts toward its cost but not its accuracy, and the report says how many there were. | The call is still billed, and there is no score to compare. |
| 2026-12-03 | A hack on the very first token counts as a hack that was not caught early. | Leaving it out would overstate the share caught. |
