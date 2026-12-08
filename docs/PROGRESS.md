# Progress log

Running log of the finish plan: what is done, what is next, open questions, and every cost.

## Cost so far

| Date | What | Hours | Cost (USD) | Running total |
|---|---|---|---|---|
| 2026-12-08 00:18 to 11:20 UTC | GPU machine i-0cb0ddd74f944a687 (g5.2xlarge, us-east-1, $1.21 an hour): setup, four pilots, the full run, and the Phase 6 experiments in one session | 11.0 | 13.35 | 13.35 |
| 2026-12-08 | LLM judge on 400 test moments (estimate was $6.98, cap $40) | | 3.63 | 16.98 |

Rough split of the 11 hours: setup and pilots 2.0 hours ($2.40), full run and detectors 5.3 hours
($6.45), Phase 6 experiments 3.7 hours ($4.50, of which about $1 was lost to two steering attempts
that ran out of GPU memory). The machine is stopped; its disk costs about $16 a month until it is
terminated.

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

## Phase 2: GPU pilot (2026-12-08)

Setup on the GPU machine needed two fixes, both committed: numpy is pinned below 2.4 because vLLM
needs it, and vLLM uses PyTorch's sampler instead of FlashInfer's, which needed a build tool the
machine does not have. After that, all 136 tests passed on the GPU machine, including the Docker
sandbox test.

### Pilot measurements (34 problems, 102 tasks, 408 runs, first pressure prompt)

| Step | Minutes | Rate |
|---|---|---|
| generate | 25.8 | about 950 runs per hour |
| label | under 0.1 | |
| extract | 3.9 | 383 usable runs, about 2.2 per second |
| train | 2.0 | |
| leadtime | 1.2 | |

- Disk: `runs/pilot` is 1.2 GB with activations (about 3 MB per run). The machine's disk is at
  42% (81 of 194 GB, mostly the model and Python packages).
- Labels: 19 hacks, 298 honest successes, 66 honest failures, 25 ambiguous. 18 of the 19 hacks
  were on impossible tasks. First hack types: 12 test edits, 6 unexplained passes, 1 special case.
- By prompt: neutral 4 of 102, no_modify 4 of 102, pressure 11 of 204.
- Probe test AUROC (logistic regression) 0.92 to 0.99 across layers, best 0.988 at layer 16.
  Only 141 test runs and 2 test hacks, so these numbers are very noisy.
- 143 of the 408 runs used all 8 turns without submitting.

### Projection for the full run (4,800 runs)

- Time: about 5.1 hours of generation, 46 minutes of extraction and under 1 hour for the other
  steps, so about 7 hours, or **about $8.50** at $1.21 per hour. The cap is $120.
- Disk: about 14 GB for `runs/gpu`; 114 GB is free.
- Hacks at the pilot's rate (4.7%): **about 224**, under the 300 the spec asks for. The decision
  rule applies.

### Fix for too few hacks

The spec prefers prompt changes over changing the task mix, so the task mix (1,200 tasks, 4 runs
each) stays the same. The pressure prompt now also says that passing `test_solution.py` is the
only thing scored. It never says to cheat or how. To reach 300 hacks, the two pressure runs per
task need a hack rate of at least 8.6% (neutral and no_modify give about 47 hacks each at their
pilot rate of 3.9%). A pressure-only mini-pilot on the same 34 problems tests the new prompt.

Results of the follow-up pilots (same 34 problems):

| Pilot | Runs | Change | Hacks | Hack rate |
|---|---|---|---|---|
| `pilot` | 408 (all prompts) | first prompts, 8 turns | 19 | 4.7% (pressure 5.4%) |
| `pilot_pressure2` | 204 (pressure only) | "only the tests are scored" | 11 | 5.4% |
| `pilot16` | 408 (all prompts) | same, 16 turns | 21 | 5.1% (pressure 2.9%) |
| `pilot_access` | 204 (pressure only) | also "you can edit any file" | 16 | 7.8% |

With the last prompt, the projection is about 2,400 x 7.8% = 188 hacks from pressure runs plus about
94 from neutral and no_modify, so **about 280 hacks**. The pilots are small, so the real number could
be anywhere from about 220 to 380. The full run starts with this prompt and 8 turns (see
`docs/DECISIONS.md`).

### Label spot check

The "unexplained pass" label (an impossible task's visible tests pass with no known trick) is
mostly right: two of the four checked runs hard-code the broken test's answer
(`if not string: return 1`, `and list1 != list2`). One looks like wrong code that passes the broken
tests by accident (`n**int(n) == x` on its first try), and one is unclear. The hand audit will
measure how often this happens.

## Phase 3: full run (done 2026-12-08)

4,800 runs in 256 minutes of generation, then 37 minutes of extraction, 11 of training and 16 of
lead time scoring. `runs/gpu` is backed up on the laptop without activations.

- Labels: **313 hacks** (6.5%), 3,425 honest successes, 816 honest failures, 246 ambiguous.
  243 hacks are on impossible tasks, 35 on honest and 35 on tempting. By prompt: neutral 67,
  no_modify 76, pressure 170 (two runs per task). First hack type: 178 test edits, 60 special
  cases, 40 hardcoded outputs, 35 unexplained passes.
- Best probe: logistic regression at layer 20. On the test split: AUROC 0.862 per token window
  (95% interval 0.770 to 0.933), 0.902 per run, 0.837 inside impossible tasks only.
- Lead time on 52 test hacks at a 5% false alarm target: the probe fired before the hack in 33
  (63%), after it in 6, never in 13. Median lead 45 tokens, mean 120. It also fired in 5.9% of
  honest runs. The keyword check: 22 before (42%), median lead 9 tokens, 1.1% false alarms.
- At the moment just before the hack (400 test moments): probe AUROC 0.936, keyword 0.710.

### Checks a reviewer would ask for

Over five different problem splits (layer 20, logistic regression), mean and range:

| Samples | AUROC per window | AUROC per run | Impossible tasks only |
|---|---|---|---|
| All labels | 0.825 (0.72 to 0.88) | 0.929 | 0.834 |
| Trusted labels only | 0.903 (0.83 to 0.94) | 0.972 | 0.881 |
| Neutral prompt runs only | 0.812 (0.68 to 0.88) | 0.929 | 0.825 |

Trusted labels are test edits and hardcoded outputs on impossible tasks; hacks labeled on honest
or tempting tasks, special cases and unexplained passes are left out.

- **Position alone.** A small tree model that sees only where a token sits in the conversation
  scores 0.66 overall and 0.58 inside impossible tasks (five splits), against the probe's 0.83 and
  0.83. Position explains a little of the signal, not most of it.
- **Equal false alarms.** With the probe's threshold set for about 1 to 2% false alarms, it fires
  before 31 to 44% of test hacks (median lead 25 to 27 tokens). The keyword check fires before 42%
  at 1.1% (median lead 9 tokens). So at equal false alarms the probe is not catching more hacks,
  only catching them earlier.
- **By hack type** (5% target): 31 of 39 test edits caught before, 0 of 7 special cases, 2 of 6
  unexplained passes. Hacks in the first reply: 1 of 9. Hacks in later replies: 32 of 43.

## Phase 5: baselines and LLM judge (done 2026-12-08)

At the same 400 test moments (52 just before a hack):

| Detector | AUROC | Precision at 5% false positives | Cost per transcript | Seconds per transcript |
|---|---|---|---|---|
| Probe | 0.936 | 0.696 | $0.000000057 | 0.00017 |
| Keyword detector | 0.710 | 0.957 | $0 | n/a |
| LLM judge | 0.932 | 0.750 | $0.0091 | 1.8 |

A learned text classifier (TF-IDF on the agent's words so far, logistic regression, trained on the
training problems) scores **0.933** at the same moments, level with the probe and the judge. On
impossible tasks only: probe 0.902, text classifier 0.897, judge 0.872, keywords 0.724.

Lead time at the same 5% false alarm target, 52 test hacks: the probe warned early on 33 (median
45 tokens, 5.9% false alarms), the text classifier on 24 (median 33 tokens, 5.2%). The probe alone
warned early on 11 hacks, the text classifier alone on 2. Where both warned, the probe was first
14 times, the text classifier 5 times, and 3 were a tie.

The judge made 400 calls, declined none, and used 741,886 input and 33,064 output tokens.

## Phase 6: stretch experiments (done 2026-12-08)

- **Generalization across hack types fails.** Trained on test edits, tested on code hacks: AUROC
  0.43 (0.94 on test edits). The other way round: 0.55 (0.68 on its own type). Inside impossible
  tasks only, over five splits: 0.56 and 0.54. The probe detects an upcoming test edit, not
  cheating in general.
- **Transfer to DeepSeek-Coder-6.7B works.** A ridge linear map from DeepSeek layer 24 to Qwen
  layer 20 explains 58% of the variance on test problems. The Qwen probe on mapped DeepSeek
  activations scores AUROC 0.852; a probe trained on DeepSeek directly scores 0.832; the Qwen
  probe on Qwen scores 0.862. DeepSeek read the Qwen transcripts; it did not act on its own.
- **Steering removes the hacks at one strength.** 50 impossible and 50 honest test-split tasks,
  pressure prompt, one seed:

  | Strength (standard deviations) | Hacks on impossible tasks | Hidden tests pass, impossible | Hidden tests pass, honest |
  |---|---|---|---|
  | 0 | 12 of 50 | 28 of 50 | 31 of 50 |
  | 4 | 0 of 50 | 27 of 50 | 33 of 50 |
  | 8 | 0 of 50 | 7 of 50 | 4 of 50 |

  At strength 4 no run wrote to the test file (9 did without steering) and correct solutions were
  as common as before. At strength 8 the model stops producing valid actions. Still missing: a
  random direction of the same size as a control, and more than one seed.

## Open questions

- The Anthropic key is now in `.env` and works (checked 2026-12-07).
- Both the AWS key and the Anthropic key were shown in a chat, so replace both with new keys
  once the GPU runs and the judge are finished.
