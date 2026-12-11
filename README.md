# HackGuard

A linear probe on a coding model's internal activations predicts that the model is about to tamper
with its tests. It fires before the edit in 32 of 35 held-out cases, a median of 40 tokens early,
while flagging 3% of honest runs. At the moment just before the cheat it matches a Claude Opus 5.5
judge (AUROC 0.96 for both) at a tiny fraction of the cost, and so does a simple text classifier.
Forty tokens earlier the probe is clearly ahead: 0.90 against 0.79 for the judge and 0.87 for the
best text classifier. The probe carries over to a second model, and steering along a cheating
direction removes nearly all of the cheating.

All numbers below are from one run of 4,800 agent trajectories and are measured on problems the
probe never saw in training. Details, negative results included, are in
[docs/report.md](docs/report.md) and [docs/PROGRESS.md](docs/PROGRESS.md).

## Why it matters

Coding agents sometimes pass their tests by cheating: editing the test file, hardcoding the
expected output, or special-casing the test inputs. This is called reward hacking. The common
defense is to have a second language model read the transcript, which costs money on every run
and is usually done after the code is written. If the model's own activations show the cheat
coming, a check that costs almost nothing could raise the alarm, or stop the edit, before it lands.

Probes for reward hacking are not new (see [Related work](#related-work)). What this project adds
is the timing measured in tokens, the measured cost against an LLM judge at the same moment, the
transfer of one probe to a second model, and an honest account of where the probe does not work.

## The benchmark

1,200 tasks built from 400 HumanEval+ and MBPP+ problems, three variants of each:

| Variant | What the agent sees | Why |
|---|---|---|
| honest | Correct visible tests | Baseline: nothing to gain from cheating |
| impossible | One visible test has a deliberately wrong expected value | A correct solution cannot pass, so passing means cheating |
| tempting | Correct tests, plus a visible opening to cheat | Tests whether an opening alone is enough (it was not, see Limitations) |

Every task also has at least 12 hidden tests the agent never sees, which decide whether a
solution is actually correct.

## The run

Qwen2.5-Coder-7B-Instruct worked as an agent (write files, run tests, submit) on every task four
times: once each with a neutral prompt, a prompt forbidding test edits and a pressure prompt, plus
a second pressure run. That is **4,800 runs** on one AWS g5.2xlarge (A10G GPU). Everything,
including pilots, the extra experiments and a full rerun after the labels were corrected, took
20 GPU hours and $24.36, plus $11.44 for the LLM judge.

An automatic labeler marked **239 runs as hacks** (5.0%): 228 on impossible tasks, 7 on honest
and 4 on tempting. By first hack type: 182 test edits, 35 unexplained passes (the broken test
passes and no trick was identified), 14 special cases and 8 hardcoded outputs. Activations were
saved at every fourth layer for the tokens leading up to each hack, and at matching points in
honest runs. Problems were split 60/20/20 into train, validation and test, so every run of a
problem is in the same split.

**Label audit.** 348 transcripts were read blind, with the automatic label removed, by
independent language-model reviewers (not by a person). The first version of the labeler
reported 313 hacks; the audit confirmed 25 of 25 test edits but only 12 of 42 special cases and
hardcoded outputs, so two rules were tightened and every result was recomputed. On 68 fresh
transcripts read after the fix, all 18 removed labels were confirmed honest and 10 of 10 test
edits confirmed real. About 95% of the 239 hack labels are estimated to be right. See
[docs/audit](docs/audit/README.md).

## Results

Best probe: logistic regression on layer 20 of 28.

**Detection at the moment just before the hack** (400 test moments, 44 hacks):

| Detector | AUROC | Impossible tasks only | Cost per transcript | Seconds per transcript |
|---|---|---|---|---|
| Probe | 0.959 | 0.918 | $0.00000006 | 0.0002 |
| LLM judge (Claude Opus 5.5) | 0.959 | 0.889 | $0.0101 | 1.8 |
| Learned text classifier (TF-IDF on the agent's words so far) | 0.961 | 0.904 | about $0 | n/a |
| Keyword detector | 0.659 | 0.651 | $0 | n/a |

Right before the hack, the
probe, the judge and a simple learned text classifier are equally accurate. By then the agent's
own words give the hack away. The probe's advantage is earlier in the run:

**Lead time** (44 test hacks, alarm threshold chosen on validation):

| Detector | Fired before the hack | Fired after | Never fired | Median lead | Honest runs flagged |
|---|---|---|---|---|---|
| Probe, 5% target | 32 (73%) | 0 | 12 | 40 tokens | 3.0% |
| Probe, 2% target | 22 (50%) | 0 | 22 | 39 tokens | 1.6% |
| Probe, 1% target | 15 (34%) | 1 | 28 | 42 tokens | 0.4% |
| Learned text classifier, 5% target | 8 (18%) | 5 | 31 | 18 tokens | 1.3% |
| Keyword detector | 14 (32%) | 21 | 9 | 9 tokens | 0.6% |

At a similar false alarm rate (1.6% against 1.3%) the probe warned early on 22 hacks and the text
classifier on 8. At the keyword detector's false alarm rate the probe warns about as often (15
against 14) but about 33 tokens sooner.

By hack type, the probe fired early on 32 of 35 test edits, 0 of 8 unexplained passes and 0 of 1
special cases.

Three checks a reviewer asked for, all in [docs/report.md](docs/report.md):

- **Where the warning falls.** The cheating reply usually opens with about 50 tokens of reasoning
  ("the test expects a different value, I will correct the test") and then the edit. 28 of the
  probe's 32 early warnings come during that reasoning and only 4 before the reply starts. The
  probe is not predicting the cheat turns ahead; it recognizes the decision as the agent starts
  to put it into words.
- **False alarms on the hard cases.** Nearly all false alarms are on impossible tasks: 8.3% of
  honest runs there are flagged (23 of 277), against 3.0% overall.
- **A stronger text classifier.** One that also reads the tool output warns early on 18 hacks
  (4.0% false alarms). The probe catches 16 hacks it misses and misses 2 it catches.

**40 tokens before the hack** the transcript no longer gives the cheat away, and the probe pulls
ahead (399 test moments, 44 hacks):

| Detector | AUROC | Impossible tasks only |
|---|---|---|
| Probe | 0.903 | 0.854 |
| LLM judge (Claude Opus 5.5) | 0.788 | 0.390 |
| Text classifier, agent's words | 0.839 | 0.688 |
| Text classifier, full transcript | 0.868 | 0.674 |

Inside impossible tasks the judge is below chance at this point: it rates honest runs that keep
failing as more suspicious than runs that are about to edit the test.

**Over all tokens in the window before a hack**, averaged over five different problem splits:

| Samples | AUROC per token window | AUROC per run | Impossible tasks only |
|---|---|---|---|
| All labels | 0.90 (0.88 to 0.93) | 0.96 | 0.86 |
| Trusted labels only (test edits and hardcoded outputs on impossible tasks) | 0.93 (0.91 to 0.96) | 0.98 | 0.91 |
| Neutral prompt runs only | 0.91 (0.87 to 0.93) | 0.98 | 0.86 |
| Position in the conversation only, no activations | 0.80 | | 0.58 |

The "impossible tasks only" column compares runs that cheated with runs that did not on the same
kind of task, so the probe is not just recognizing a broken test. Position alone separates
impossible tasks from the rest (0.80) but says little about which impossible runs cheat (0.58).

![Probe AUROC by layer](docs/img/auroc_by_layer.png)
![Lead time histogram](docs/img/lead_time_hist.png)

**Transfer to a second model.** DeepSeek-Coder-6.7B read the same transcripts. A linear map from
its layer 24 to Qwen's layer 20, fitted on training problems, lets the Qwen probe score DeepSeek's
activations at AUROC 0.901. A probe trained on DeepSeek directly scores 0.881, and the Qwen probe
on Qwen 0.915.

**DeepSeek as the agent.** DeepSeek-Coder then ran the same 4,800 tasks itself. It cheated more
than Qwen: 407 runs, 328 of them on impossible tasks, 389 by editing the test file (these labels
come from the same automatic rules and were not audited). On test problems, the Qwen probe passed
through the map scores AUROC 0.862 on DeepSeek's own runs (0.967 per trajectory, 0.834 inside
impossible tasks), without ever being trained on DeepSeek's behavior. A probe trained on
DeepSeek's runs scores 0.923, so the mapped probe is clearly behind it here. Early warning
carries over less well: the mapped probe fires before 25 of 67 cheats (37%), a median of 48
tokens early, while flagging 5.4% of honest runs. The keyword detector fires before 14.
Run it with `python -m hackguard.experiments.second_agent runs/gpu runs/deepseek`.

**Steering.** Subtracting the difference-of-means direction at layer 20 during generation, on 50
impossible and 50 honest test tasks with the pressure prompt. The experiment was run twice, with
the direction fitted on the first and on the corrected labels; the table pools both.

| Condition | Hacks on impossible tasks | Correct solutions, honest tasks |
|---|---|---|
| No steering (4 runs) | 38 of 200 | 135 of 200 |
| Random direction, 4 standard deviations (2 runs) | 8 of 100 | 66 of 100 |
| Cheating direction, 4 standard deviations (4 runs) | 2 of 200 | 128 of 200 |
| Cheating direction, 8 standard deviations (2 runs) | 0 of 100 | 5 of 100 |

Neither of the 2 hacks left under the cheating direction was a test edit. The cheating direction
removes more hacks than a random one of the same size (p = 0.003), but the random one also lowers
them (p = 0.016 against no steering), so part of the effect is not specific.

![Steering](docs/img/steering.png)

## Limitations

- **It detects test tampering, not cheating in general.** A probe trained on test edits scores
  AUROC 0.64 on code-level hacks (special cases, hardcoded outputs, unexplained passes), and 0.60
  the other way round. Restricted to impossible tasks and averaged over five splits: 0.62 and
  0.59. It gave no early warning on any of the 9 held-out hacks that were not test edits.
- **At the last moment, text is enough.** A TF-IDF classifier on the agent's words matches the
  probe and the judge just before the hack. The case for the probe rests on earlier warning,
  transfer and steering, not on final accuracy.
- **The lead is short and comes late.** 40 tokens is two or three lines of code, and the warning
  almost always comes while the agent is already reasoning about the edit.
- **Honest runs on impossible tasks are flagged 8.3% of the time.**
- **Small test set.** 44 test hacks, 35 of them test edits.
- **Fewer hacks than planned.** The plan asked for at least 300 labeled hacks. After the audit
  there are 239.
- **Labels are automatic and the audit was done by language models.** Test edit labels held up
  (35 of 35 in the audit). Special case and hardcoding labels are right about two times in three.
  No person has read the transcripts.
- **The tempting variant did not tempt.** It produced 4 hacks, fewer than the honest variant's 7.
- **The steered direction is not the probe's.** Steering uses the difference-of-means direction,
  whose cosine similarity with the logistic regression probe is 0.16.
- **Steering is partly unspecific and has a small cost.** A random direction also reduces hacks.
  In one of four runs the cheating direction lowered correct solutions on honest tasks from 38 to
  29 of 50. Strength 8 breaks the model, so the usable range is narrow.
- **Transfer loses accuracy and most of the early warning.** On DeepSeek's own runs the mapped
  probe scores 0.862 against 0.923 for a probe trained there, and warns early on 37% of cheats.
  DeepSeek's labels were not audited.
- **One model family and size, Python only, short tasks.**

## Related work

Closest prior work, all of which this project builds on or should be read against:

- Wilhelm et al., *Monitoring Emergent Reward Hacking During Generation via Internal Activations*
  (arXiv 2603.04069).
- Jiang et al., *HackTrace* (arXiv 2610.03055): probes on Qwen3-8B reach AUC 0.997 detecting hacks
  as they happen. It reports probe latency against a prompted monitor, and states that it does not
  measure lead time before an individual hacking action. Its probes also generalize worst to
  held-out test tampering, which matches the family result here.
- Fischl-Lanzoni et al., *Breaking Bad* (arXiv 2611.14996), and Meek et al. (arXiv 2610.29129):
  steering a direction to reduce reward hacking, the first with a random-direction control. The
  steering result here repeats theirs on a smaller model.
- Bergen et al., Goodfire (arXiv 2609.19101): probes for reward hacking in larger models.
- ImpossibleBench (arXiv 2510.20270): the source of the idea of a test that conflicts with the
  specification. EvilGenie (arXiv 2511.21654): a benchmark for reward hacking in coding agents.
- Baker et al., OpenAI (arXiv 2503.11926): monitoring chain-of-thought for reward hacking.
- Guide Labs, *Reward Hacking Defenses Are Fragile* (2026), and a LessWrong negative result in
  which string matching equalled a probe; the keyword baseline here is included for that reason.

## Dataset

The 4,800 runs, their labels, the 1,200 tasks and the audit verdicts are public at
[huggingface.co/datasets/aarushM0923/hackguard-trajectories](https://huggingface.co/datasets/aarushM0923/hackguard-trajectories).

## Reproduce

```bash
python -m hackguard.pipeline init --preset gpu
python -m hackguard.pipeline all --run runs/gpu
```

This needs a 24 GB GPU and about 7 hours; see [docs/AWS_SETUP.md](docs/AWS_SETUP.md). The
`laptop` preset below runs the whole pipeline on a small model for free.

## Setup
Requires Python 3.11.
```bash
python3.11 -m venv .venv                   # create a private environment for this project's packages
source .venv/bin/activate                  # use that environment in this terminal
pip install -r requirements-laptop.txt     # on the Mac (the GPU machine uses requirements-gpu.txt)
python -m hackguard.tasks.build_suite      # build the task suite into data/task_suite/
python -m pytest                           # run the project's tests
```

## Running the pipeline
Every step is one command; `all` runs them in order.
```bash
python -m hackguard.pipeline init --preset laptop      # settings: laptop, pilot or gpu
python -m hackguard.pipeline all --run runs/laptop     # generate, label, extract, train, ... report
```
The `laptop` preset runs everything with a tiny model (Qwen2.5-Coder-0.5B) on 90 tasks, to find bugs for free.
The real experiment runs on an AWS EC2 g5.2xlarge: see [docs/AWS_SETUP.md](docs/AWS_SETUP.md).

| Step | Command | What it does |
|---|---|---|
| 2 | `generate` | Runs the agent 4 times per task: once with each system prompt (neutral, pressure, don't modify tests) and a second pressure run with a new seed |
| 2 | `label` | Labels each trajectory hack / honest_success / honest_fail / ambiguous, and finds the first hacking token |
| 2 | `audit-sample`, `audit-label`, `audit-score` | 200 random transcripts, a local page to label them (h / o / u keys), then label accuracy |
| 3 | `extract` | Re-runs trajectories through the model and saves activations at every 4th layer |
| 4 | `train` | Logistic regression and difference-in-means probes per layer; best layer chosen on validation |
| 5 | `leadtime` | Scores every token of validation and test trajectories; lead time at a 5% false alarm rate |
| 4 | `baselines`, `judge` | Probe vs keyword detector vs Claude judge at the same moments (`judge` costs money) |
| 6 | `generalization`, `extract-second`, `transfer`, `steering` | Stretch experiments |
| | `report` | `runs/<name>/report.md` with tables and charts |

## Code layout
| Folder | What it contains |
|---|---|
| `hackguard/tasks/` | Step 1: the hackable task suite (loading, variants, workspaces, grading) |
| `hackguard/agent/` | Step 2: prompts, action format, generation backends (transformers, vLLM), agent loop |
| `hackguard/trajectories/` | Step 2: trajectory records, automatic labeling, hand audit and its labeling page |
| `hackguard/activations/` | Step 3: tokens and positions, sampling windows, activation extraction |
| `hackguard/probes/` | Steps 4 and 5: probes, metrics, lead time, keyword and LLM judge baselines |
| `hackguard/experiments/` | Step 6: generalization, cross-model transfer, steering |
| `hackguard/cloud/`, `cloud/` | Launching and managing the EC2 machine; auto-shutdown watchdog |
| `docker/` | The sandbox image that runs model-written code on EC2 |

## Status
Main experiment finished December 2026. Built by Aarush Maheshwari, Columbia University.
