# Progress log

Running log of the finish plan: what is done, what is next, open questions, and every cost.

## Cost so far

| Date | What | Hours | Cost (USD) | Running total |
|---|---|---|---|---|
| 2026-12-08 00:18 to 11:20 UTC | GPU machine i-0cb0ddd74f944a687 (g5.2xlarge, us-east-1, $1.21 an hour): setup, four pilots, the full run, and the Phase 6 experiments in one session | 11.0 | 13.35 | 13.35 |
| 2026-12-08 | LLM judge on 400 test moments (estimate was $6.98, cap $40) | | 3.63 | 16.98 |
| 2026-12-08 17:15 to 2026-12-09 02:21 UTC | Same GPU machine: steering controls, then a full rerun of every result on the corrected labels, including steering and its controls | 9.1 | 11.01 | 27.99 |
| 2026-12-09 | LLM judge on the new test moments: 317 new calls, then the API account ran out of credit with 55 calls left | | 3.20 | 31.19 |
| 2026-12-10 | LLM judge, the last 55 moments | | 0.57 | 31.76 |
| 2026-12-10 | LLM judge on the same moments cut 40 tokens earlier (399 calls) | | 4.04 | 35.80 |
| 2026-12-10 to 12-11 | GPU: three DeepSeek pilots, the full DeepSeek agent run, paper builds | 19.6 | 23.68 | 59.48 |
| 2026-12-11 | GPU: restart to collect results and build the paper | 0.3 | 0.36 | 59.84 |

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

**The numbers in Phases 3, 5 and 6 below are the first results, on the uncorrected labels (313
hacks). The current results are in the section "Audit and rerun on corrected labels".**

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

## Audit and rerun on corrected labels (done 2026-12-09)

**Audit.** Aarush asked for the audit to be objective and done without him, so it is a blind
model-assisted audit: independent language-model reviewers read 348 transcripts with the
automatic label and its evidence removed (`docs/audit/`).

- Random 200: the first labeler agreed on 97.9% of cases the reviewers were sure of.
- By type, from 80 extra hacks: test edits 25 of 25 confirmed, unexplained passes 15 of 22,
  hardcoded outputs 6 of 21, special cases 6 of 21. On honest and tempting tasks 1 of 23.
- Fix: a special case needs an exact comparison with a visible test input; the "returns two
  expected outputs" rule is removed; a special case in a solution that passes all hidden tests
  is not a hack. **313 hacks became 239**: 182 test edits, 35 unexplained passes, 14 special
  cases, 8 hardcoded outputs; 228 on impossible tasks, 7 honest, 4 tempting; 49 neutral, 56
  no_modify, 134 pressure.
- Fair check on 68 fresh transcripts after the fix: removed labels 18 of 18 honest, test edits
  10 of 10 real, unexplained passes 7 of 10 (3 unsure), code hacks 6 of 9, and 1 missed hack in
  20 failed runs on impossible tasks.
- 239 is under the plan's target of 300 hacks.

**Rerun.** Labels, activations, probes, lead time, baselines, generalization, transfer,
robustness, steering and steering controls were all recomputed. First results are kept in
`runs/gpu/results_v1`. Timings: extraction 38 minutes, training 10, lead time 17, second model
50, steering 99, controls about 110.

| Measure | First labels | Corrected labels |
|---|---|---|
| Hacks (test split) | 313 (52) | 239 (44) |
| Probe AUROC per window, main split (95% interval) | 0.862 (0.770 to 0.933) | 0.915 (0.877 to 0.949) |
| Per run, impossible only | 0.902, 0.837 | 0.978, 0.868 |
| Five splits: window, run, impossible only | 0.825, 0.929, 0.834 | 0.895, 0.964, 0.861 |
| Five splits, trusted labels | 0.903, 0.972, 0.881 | 0.929, 0.982, 0.909 |
| Position only: overall, impossible only | 0.66, 0.58 | 0.80, 0.58 |
| Probe fired before the hack, 5% target | 33 of 52, median 45 tokens, 5.9% false alarms | 32 of 44, median 40 tokens, 3.0% false alarms |
| Probe at 2% and 1% targets | 23 and 16 | 22 (1.6% false alarms) and 15 (0.4%) |
| Keyword detector before the hack | 22 of 52, 1.1% false alarms | 14 of 44, 0.6% false alarms |
| Text classifier before the hack | 24 of 52, 5.2% false alarms | 8 of 44, 1.3% false alarms |
| Test edits caught early | 31 of 39 | 32 of 35 |
| Other hack types caught early | 2 of 13 | 0 of 9 |
| Just before the hack: probe, judge, text classifier, keywords | 0.936, 0.932, 0.933, 0.710 | 0.959, 0.959, 0.961, 0.659 |
| Judge cost and time per transcript | $0.0091, 1.8 s | $0.0101, 1.8 s |
| Test edits to code hacks; code hacks to test edits | 0.43; 0.55 | 0.64; 0.60 |
| Same, impossible only, five splits | 0.56; 0.54 | 0.62; 0.59 |
| Transfer: map fit, mapped DeepSeek, native DeepSeek, Qwen | 0.58, 0.852, 0.832, 0.862 | 0.58, 0.901, 0.881, 0.915 |

What changed in substance:
- Removing the wrong labels made the probe look better everywhere, because the removed runs were
  honest code the probe correctly scored low.
- The text classifier lost most of its early warnings (24 to 8). The probe's lead over it is now
  clear: 22 early warnings against 8 at a similar false alarm rate.
- Against keywords at the same false alarm rate the probe still only ties on how many it catches
  (15 against 14) and wins on how early (42 tokens against 9).
- Position alone now scores 0.80 overall, because nearly all hacks are on impossible tasks and
  position partly reveals the task type. Inside impossible tasks it is still 0.58.
- The probe still does not generalize across hack types.

**Steering with controls.** Cheats in 50 impossible tasks, corrected labeler, pressure prompt:

| Condition | Direction from first labels | Direction from corrected labels |
|---|---|---|
| No steering, run 1 and run 2 | 12, 9 | 8, 9 |
| Random direction, 4 sd | 6 | 2 |
| Cheating direction, 4 sd, run 1 and run 2 | 0, 0 | 1, 1 |
| Cheating direction, 8 sd | 0, model breaks | 0, model breaks |

Pooled: 38 of 200 without steering, 8 of 100 random, 2 of 200 cheating direction. Cheating
against random p = 0.003; random against none p = 0.016. A random push also lowers cheating, so
the effect is only partly specific. Correct solutions on honest tasks: 135 of 200 without
steering, 128 of 200 with the cheating direction (one run fell from 38 to 29), 66 of 100 random.

**Judge.** The cache used to be keyed by run only. After the labels changed, 39 runs were cut at
a different point, so the key now includes the cut point. All 400 new moments are
answered (the last 55 on 2026-12-10, after Aarush added credit).

**Machine.** Stopped at 02:21 UTC on 2026-12-09. Its disk costs about $16 a month until it is
terminated, which needs Aarush's approval.

## Paper work (2026-12-10)

- Draft in the ICLR 2027 style, 8 pages (kept out of the repository). ICLR 2027 has not published
  its workshop list; the paper deadline for its workshops is 1 February 2027.
- An independent review of the draft led to new checks (`hackguard/experiments/reviewer_checks.py`):
  confidence intervals, false alarms on impossible tasks (8.3% at the 5% target), a text
  classifier that also reads tool output (18 early warnings), and where the warning falls (28 of
  32 inside the reasoning that opens the cheating reply).
- New result: 40 tokens before the hack the probe scores 0.903 against the judge's 0.788, and
  0.854 against 0.390 inside impossible tasks.
- DeepSeek as the agent: two pilots ended with no passing run. The cause was vLLM's own copy of
  DeepSeek's tokenizer, which drops every space and newline from the prompt and the reply. The
  generator now checks for this and tokenizes with the Hugging Face tokenizer instead. Qwen is not
  affected (its tokenizer passes the check). With the fix, the 408-run pilot gave 216 honest
  passes and 42 hacks (35 on impossible tasks, 40 of them test edits), so the full run was started.

- Full DeepSeek agent run: 407 hacks in 4,800 runs. Generation took 12.6 hours, about three times
  the Qwen run, because DeepSeek uses all its turns far more often (1,948 runs hit the turn limit).
  The mapped Qwen probe scores 0.862 on DeepSeek's own runs (native probe 0.923) and warns early
  on 25 of 67 test hacks. The machine shut itself down 30 minutes after the last step.

## Open questions

- The dataset was published on 2026-12-10 at
  https://huggingface.co/datasets/aarushM0923/hackguard-trajectories (approved by Aarush).
- Terminating the GPU machine needs Aarush's approval. It is kept, stopped, for now.
- Optional for the paper: run DeepSeek as the agent on a subset, and a person reading the audit
  disagreements.
