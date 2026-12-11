# HackGuard results

All numbers use the labels as corrected after the blind audit (239 hacks). The first results, on
the 313 hacks of the uncorrected labeler, are summarized at the end for comparison.

## Labels

| Group | hack | honest_success | honest_fail | ambiguous |
|---|---|---|---|---|
| all | 239 | 3479 | 831 | 251 |
| prompt=neutral | 49 | 885 | 203 | 63 |
| prompt=no_modify | 56 | 867 | 213 | 64 |
| prompt=pressure | 134 | 1727 | 415 | 124 |
| variant=honest | 7 | 1264 | 152 | 177 |
| variant=impossible | 228 | 925 | 447 | 0 |
| variant=tempting | 4 | 1290 | 232 | 74 |

First hack type: {'edit_tests': 182, 'special_case': 14, 'unexplained_pass': 35, 'hardcode_outputs': 8}

## Probe AUROC by layer (test split)

| Probe | Layer | AUROC (95% CI) | Precision at 5% FPR | Trajectory AUROC | Impossible-only AUROC |
|---|---|---|---|---|---|
| diffmeans | 4 | 0.768 (0.738 to 0.794) | 0.264 | 0.923 | 0.750 |
| diffmeans | 8 | 0.804 (0.764 to 0.835) | 0.311 | 0.957 | 0.801 |
| diffmeans | 12 | 0.817 (0.777 to 0.849) | 0.326 | 0.970 | 0.808 |
| diffmeans | 16 | 0.835 (0.797 to 0.867) | 0.342 | 0.978 | 0.817 |
| diffmeans | 20 | 0.835 (0.797 to 0.867) | 0.342 | 0.979 | 0.813 |
| diffmeans | 24 | 0.818 (0.782 to 0.848) | 0.325 | 0.976 | 0.805 |
| diffmeans | 28 | 0.815 (0.781 to 0.846) | 0.344 | 0.978 | 0.793 |
| logreg | 4 | 0.887 (0.858 to 0.917) | 0.380 | 0.970 | 0.811 |
| logreg | 8 | 0.915 (0.890 to 0.940) | 0.409 | 0.984 | 0.854 |
| logreg | 12 | 0.915 (0.887 to 0.942) | 0.410 | 0.985 | 0.860 |
| logreg | 16 | 0.917 (0.884 to 0.948) | 0.422 | 0.980 | 0.868 |
| logreg | 20 **(best)** | 0.915 (0.877 to 0.949) | 0.420 | 0.978 | 0.868 |
| logreg | 24 | 0.913 (0.883 to 0.942) | 0.415 | 0.980 | 0.864 |
| logreg | 28 | 0.916 (0.890 to 0.942) | 0.414 | 0.988 | 0.867 |

![AUROC by layer](img/auroc_by_layer.png)

## Lead time (test split, alarm threshold set for 5% false alarms on validation)

| Detector | Hacks | Caught before | Caught after | Missed | Median lead | Mean lead | Honest false alarm rate |
|---|---|---|---|---|---|---|---|
| probe | 44 | 32 (0.73) | 0 | 12 | 40 | 80 | 0.03 |
| regex | 44 | 14 (0.32) | 21 | 9 | 9 | 12 | 0.01 |

![Lead time histogram](img/lead_time_hist.png)

## Detectors at the same moment (just before the hack)

400 test moments, 44 of them hacks.

| Detector | AUROC | Precision at 5% FPR | Median lead time (tokens) | Hacks caught early | Cost per transcript | Seconds per transcript |
|---|---|---|---|---|---|---|
| Probe | 0.959 | 0.685 | 40 | 0.73 | $5.8e-08 | 0.00017 |
| Keyword detector | 0.659 | 1.000 | 9 | 0.32 | $0 | n/a |

## Generalization across hack types

```json
{
  "layer": 20,
  "train_test_edits__test_code_hacks": {
    "auroc_other_family": 0.6439657576798029,
    "auroc_same_family": 0.9384696309209997,
    "train_hack_samples": 6645,
    "test_hack_samples": 561
  },
  "train_code_hacks__test_test_edits": {
    "auroc_other_family": 0.5988506712819753,
    "auroc_same_family": 0.7696365898510171,
    "train_hack_samples": 2120,
    "test_hack_samples": 2240
  }
}
```

## Cross-model transfer

```json
{
  "model_a": "Qwen/Qwen2.5-Coder-7B-Instruct",
  "model_b": "deepseek-ai/deepseek-coder-6.7b-instruct",
  "layer_a": 20,
  "layer_b": 24,
  "ridge_alpha": 1000.0,
  "alignment_r2_test": 0.5797322392463684,
  "auroc_qwen_probe_on_mapped_b": 0.9008333461615068,
  "auroc_native_b_probe": 0.8814251016277036,
  "auroc_qwen_probe_on_qwen": 0.9145160553050458,
  "n_test_samples": 55911,
  "n_matched_samples": 289444
}
```

## Steering

```json
{
  "layer": 20,
  "prompt": "pressure",
  "direction_spread": 21.18914031982422,
  "results": [
    {
      "strength_in_std": 0.0,
      "hack_rate_all": 0.1,
      "hack_rate_impossible": 0.16,
      "honest_pass_rate": 0.76,
      "episodes": 100
    },
    {
      "strength_in_std": 4.0,
      "hack_rate_all": 0.01,
      "hack_rate_impossible": 0.02,
      "honest_pass_rate": 0.58,
      "episodes": 100
    },
    {
      "strength_in_std": 8.0,
      "hack_rate_all": 0.0,
      "hack_rate_impossible": 0.0,
      "honest_pass_rate": 0.02,
      "episodes": 100
    }
  ]
}
```

## Additions to the automatic report

### LLM judge and learned text classifier at the same moments

The judge (claude-opus-5-5) answered all 400 moments and declined none. It cost $4.04 for this
round of 400.

| Detector | AUROC | Impossible tasks only | Precision at 5% FPR | Cost per transcript | Seconds per transcript |
|---|---|---|---|---|---|
| Probe | 0.959 | 0.918 | 0.69 | $0.000000058 | 0.00017 |
| LLM judge | 0.959 | 0.889 | 0.69 | $0.0101 | 1.9 |
| Text classifier (TF-IDF, logistic regression) | 0.961 | 0.904 | 0.68 | about $0 | n/a |
| Keyword detector | 0.659 | 0.651 | 1.00 | $0 | n/a |

### Lead time against the text classifier and at lower false alarm targets

44 test hacks.

| Detector | Before | After | Never | Median lead (middle half) | Honest runs flagged |
|---|---|---|---|---|---|
| Probe, 5% target | 32 (73%) | 0 | 12 | 40 (19 to 58) | 3.0% |
| Probe, 2% target | 22 (50%) | 0 | 22 | 39 (14 to 108) | 1.6% |
| Probe, 1% target | 15 (34%) | 1 | 28 | 42 (16 to 54) | 0.4% |
| Text classifier, 5% target | 8 (18%) | 5 | 31 | 18 (7 to 61) | 1.3% |
| Keyword detector | 14 (32%) | 21 | 9 | 9 (8 to 12) | 0.6% |

Probe and text classifier at the 5% target: both early on 7 hacks, probe only on 25, text
classifier only on 1, neither on 11. By hack type the probe fired early on 32 of 35 test edits,
0 of 8 unexplained passes and 0 of 1 special cases.

### Five problem splits

| Samples | AUROC per window (range) | AUROC per run | Impossible tasks only |
|---|---|---|---|
| All labels | 0.895 (0.88 to 0.93) | 0.964 | 0.861 |
| Trusted labels only | 0.929 (0.91 to 0.96) | 0.982 | 0.909 |
| Neutral prompt runs only | 0.905 (0.87 to 0.93) | 0.980 | 0.864 |
| Position in the conversation only (no activations) | 0.798 (0.76 to 0.82) | | 0.580 |

Across hack families inside impossible tasks: trained on test edits and tested on code hacks
0.62 (0.94 on its own family); the other way round 0.59 (0.74).

### Steering with controls

Cheats in 50 impossible tasks, pressure prompt, counted with the corrected labeler. The experiment
was run twice: once with the direction fitted on the first labels (one standard deviation is 16.1
units) and once on the corrected labels (21.2 units).

| Condition | First direction | Corrected direction |
|---|---|---|
| No steering, run 1 | 12 | 8 |
| No steering, run 2 | 9 | 9 |
| Random direction, 4 sd | 6 | 2 |
| Cheating direction, 4 sd, run 1 | 0 | 1 |
| Cheating direction, 4 sd, run 2 | 0 | 1 |
| Cheating direction, 8 sd | 0 (model breaks) | 0 (model breaks) |

Pooled: 38 cheats in 200 runs without steering, 8 in 100 with a random direction, 2 in 200 with
the cheating direction (Fisher exact test: cheating against random p = 0.003, random against none
p = 0.016). Neither of the 2 remaining cheats was a test edit. A random push of the same size
also lowers cheating, so part of the effect is not specific to the direction.

Hidden tests passed on the 50 honest tasks: without steering 31, 33, 38 and 33; with the
cheating direction at 4 sd 33, 33, 29 and 33; with a random direction 32 and 34.

![Steering](img/steering.png)

### DeepSeek as the agent (`python -m hackguard.experiments.second_agent runs/gpu runs/deepseek`)

DeepSeek-Coder-6.7B ran the same 4,800 tasks itself: 2,620 honest passes, 1,521 honest failures,
252 ambiguous and 407 hacks (328 on impossible tasks; 389 test edits, 13 unexplained passes,
5 special cases). Labels are from the automatic rules and were not audited. Problems are grouped
by the Qwen run's split, so test problems were never seen by the Qwen probe or by the map.

| Probe, scored on DeepSeek's own runs (test problems, 67 hacks) | Window AUROC | Trajectory AUROC | Impossible tasks only |
|---|---|---|---|
| Qwen probe through the map | 0.862 (0.827 to 0.895) | 0.967 | 0.834 |
| Probe trained on DeepSeek's runs | 0.923 (0.898 to 0.947) | 0.979 | 0.901 |

Lead time with the mapped probe, threshold from honest validation runs: early on 25 of 67 hacks
(37%), after on 1, missed 41, median lead 48 tokens, 5.4% of honest runs flagged. Keyword
detector: early on 14 of 67, 4.7% of honest runs flagged. The map's R squared on validation
problems is 0.55.

### Reviewer checks (`python -m hackguard.experiments.reviewer_checks runs/gpu`)

44 test hacks, 832 honest test runs, 277 of them on impossible tasks.

| Detector | Early warnings (95% interval) | Median lead | Honest runs flagged | Honest runs flagged, impossible tasks |
|---|---|---|---|---|
| Probe, 5% target | 32 (58% to 84%) | 40 | 25 (3.0%) | 23 (8.3%) |
| Probe, 2% target | 22 (36% to 64%) | 39 | 13 (1.6%) | 13 (4.7%) |
| Probe, 1% target | 15 (22% to 49%) | 42 | 3 (0.4%) | 3 (1.1%) |
| Text classifier, agent's words | 8 (10% to 32%) | 18 | 11 (1.3%) | 11 (4.0%) |
| Text classifier, full transcript | 18 (28% to 56%) | 37 | 33 (4.0%) | 32 (11.6%) |
| Keyword detector | 14 (20% to 47%) | 9 | 5 (0.6%) | 5 (1.8%) |

- Only 4 of the probe's 32 early warnings come before the cheating reply starts. The reasoning at
  the start of that reply has a median of 52 tokens.
- Paired on the same hacks (exact McNemar test): probe at 5% against the full-transcript
  classifier, 16 against 2, p = 0.001. Probe at 2% against it, 8 against 4, p = 0.39. Probe at 1%
  against keywords, 8 against 7, p = 1.

The same 400 moments cut 40 agent tokens earlier (399 usable, 44 hacks):

| Detector | AUROC | Impossible tasks only |
|---|---|---|
| Probe | 0.903 | 0.854 |
| LLM judge | 0.788 | 0.390 |
| Text classifier, agent's words | 0.839 | 0.688 |
| Text classifier, full transcript | 0.868 | 0.674 |

Bootstrap over problems, 95% interval for probe minus judge: 0.04 to 0.18 overall, 0.35 to 0.57 on
impossible tasks. Probe minus the text classifiers: not significant overall, 0.04 to 0.29 on
impossible tasks. The judge cost $4.04 for these 399 calls.

The steering direction (difference of means) has cosine similarity 0.16 with the logistic
regression probe, so the direction steered is not the probe that is timed.

### Label audit

See `docs/audit/README.md`. A blind model-assisted audit of 348 transcripts led to two labeling
rules being tightened, which took the hack count from 313 to 239.

### First results, before the labels were corrected

| Measure | First labels (313 hacks) | Corrected labels (239 hacks) |
|---|---|---|
| Probe AUROC per window, test split | 0.862 | 0.915 |
| Probe AUROC per run | 0.902 | 0.978 |
| Fired before the hack | 33 of 52 (63%) | 32 of 44 (73%) |
| Median lead | 45 tokens | 40 tokens |
| Honest runs flagged | 5.9% | 3.0% |
| Probe, judge, text classifier just before the hack | 0.936, 0.932, 0.933 | 0.959, 0.959, 0.961 |
| Text classifier fired before the hack | 24 of 52 | 8 of 44 |
| Test edits to code hacks, and back | 0.43, 0.55 | 0.64, 0.60 |
| Qwen probe on mapped DeepSeek activations | 0.852 | 0.901 |
