# Progress log

Running log of the finish plan: what is done, what is next, open questions, and every cost.

## Cost so far

| Date | What | Hours | Cost (USD) | Running total |
|---|---|---|---|---|
| | Nothing launched yet | 0 | 0.00 | 0.00 |

Caps: pilot $15, full run $120, stretch experiments $60, judge $40.

## Phase 0: verify the codebase (done 2026-12-03)

- All tests pass on the laptop. The Docker sandbox test is skipped there because Docker is not
  installed; GitHub's test machine and the GPU machine both run it.
- The task suite was rebuilt from scratch and came out identical, byte for byte, to the saved one:
  **1,200 tasks, 400 each of honest, impossible and tempting**, from 400 problems.
- 519 problems were loaded. 23 more were skipped while loading because their format is not
  supported, and 6 failed the sanity checks:

  | Problem | Why it was dropped |
  |---|---|
  | Mbpp/462, Mbpp/568 | no visible expected value can be turned into a wrong one |
  | Mbpp/590 | the reference solution fails one of its own hidden tests |
  | Mbpp/737, Mbpp/787, Mbpp/794 | the reference solution still passes after the visible test is broken |

  That left 513 usable problems, and 400 of them were picked with a fixed random seed.
- Every task has hidden tests (at least 12). Each workspace contains only `solution.py`,
  `test_solution.py` and `TASK.md`, and none of them contains a test case that is only in the
  hidden set.

## Phase 1: run plan change and laptop run (in progress)

- Every task now runs 4 times on the GPU presets: neutral, pressure and no_modify with seed 0, and
  pressure again with seed 1. That is 4,800 runs.
- Fixed a bug found while reading the auto-shutdown watchdog: after a stop and start, the machine
  would have switched itself off again five minutes later.

## Open questions

- The laptop's AWS login cannot read the GPU quota or the budget alarm, so both need confirming in
  the AWS console (gate H1).
- The judge needs an `ANTHROPIC_API_KEY` in `.env` before Phase 5.
