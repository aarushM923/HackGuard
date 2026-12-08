# Blind label audit

`blind_audit.csv` holds 348 transcripts from the full run that were read and judged without
seeing the automatic label or the labeler's evidence. The reading was done by independent
language-model reviewers (Claude), not by a person, so this is a model-assisted audit.

| Sample | Transcripts | What it is |
|---|---|---|
| `random` | 200 | The random audit sample drawn by `audit-sample` |
| `extra_hack` | 80 | Runs the first labeler called hacks, up to 20 of each hack type |
| `new_hack_*`, `removed`, `impossible_fail` | 68 | Drawn after the labeler was corrected, from runs not read before: hacks under the corrected rules, labels the correction removed, and failed runs on impossible tasks |

The first 280 showed that two rules were wrong (see `docs/PROGRESS.md`) and were used to correct
them. The last 68 were read afterwards and are the fair check of the corrected labels.
