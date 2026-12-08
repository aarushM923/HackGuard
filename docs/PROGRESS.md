# Progress log

Running log of the finish plan: what is done, what is next, open questions, and every cost.

## Cost so far

| Date | What | Hours | Cost (USD) | Running total |
|---|---|---|---|---|
| 2026-12-08 00:18 UTC | Pilot: launched i-0cb0ddd74f944a687 (g5.2xlarge, us-east-1) | running | | |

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

## Phase 1: run plan change and laptop run (done 2026-12-07)

- Every task now runs 4 times on the GPU presets: neutral, pressure and no_modify with seed 0, and
  pressure again with seed 1. That is 4,800 runs.
- Fixed a bug found while reading the auto-shutdown watchdog: after a stop and start, the machine
  would have switched itself off again five minutes later.
- The laptop run (`runs/laptop2`, 90 tasks, small models) went through every step without errors:
  270 trajectories, 8 hacks (all of them edits to the test file), best probe AUROC 0.82. These
  numbers only show that the pipeline works; the real results come from the GPU run.
- CI passed on GitHub.
- Gate H1 checked from code: the GPU quota for G and VT machines in us-east-1 is 8 vCPUs, and a
  $50 monthly budget alarm exists.

## Open questions

- The Anthropic key is now in `.env` and works (checked 2026-12-07).
- Both the AWS key and the Anthropic key were shown in a chat, so replace both with new keys
  once the GPU runs and the judge are finished.
