# HackGuard results: gpu

## Labels

| Group | hack | honest_success | honest_fail | ambiguous |
|---|---|---|---|---|
| all | 313 | 3425 | 816 | 246 |
| prompt=neutral | 67 | 872 | 200 | 61 |
| prompt=no_modify | 76 | 852 | 208 | 64 |
| prompt=pressure | 170 | 1701 | 408 | 121 |
| variant=honest | 35 | 1244 | 147 | 174 |
| variant=impossible | 243 | 916 | 441 | 0 |
| variant=tempting | 35 | 1265 | 228 | 72 |

First hack type: {'edit_tests': 178, 'special_case': 60, 'unexplained_pass': 35, 'hardcode_outputs': 40}

## Probe AUROC by layer (test split)

| Probe | Layer | AUROC (95% CI) | Precision at 5% FPR | Trajectory AUROC | Impossible-only AUROC |
|---|---|---|---|---|---|
| diffmeans | 4 | 0.748 (0.695 to 0.814) | 0.313 | 0.875 | 0.725 |
| diffmeans | 8 | 0.782 (0.735 to 0.842) | 0.354 | 0.904 | 0.765 |
| diffmeans | 12 | 0.802 (0.745 to 0.870) | 0.373 | 0.900 | 0.779 |
| diffmeans | 16 | 0.805 (0.748 to 0.874) | 0.391 | 0.903 | 0.776 |
| diffmeans | 20 | 0.805 (0.750 to 0.872) | 0.389 | 0.917 | 0.779 |
| diffmeans | 24 | 0.794 (0.730 to 0.865) | 0.378 | 0.903 | 0.781 |
| diffmeans | 28 | 0.781 (0.717 to 0.850) | 0.370 | 0.896 | 0.770 |
| logreg | 4 | 0.844 (0.774 to 0.908) | 0.391 | 0.916 | 0.789 |
| logreg | 8 | 0.853 (0.772 to 0.919) | 0.404 | 0.919 | 0.808 |
| logreg | 12 | 0.859 (0.759 to 0.936) | 0.426 | 0.901 | 0.829 |
| logreg | 16 | 0.859 (0.756 to 0.936) | 0.430 | 0.903 | 0.836 |
| logreg | 20 **(best)** | 0.862 (0.770 to 0.933) | 0.426 | 0.902 | 0.837 |
| logreg | 24 | 0.858 (0.763 to 0.932) | 0.424 | 0.935 | 0.836 |
| logreg | 28 | 0.858 (0.764 to 0.929) | 0.423 | 0.913 | 0.835 |

![AUROC by layer](img/auroc_by_layer.png)

## Lead time (test split, alarm threshold set for 5% false alarms on validation)

| Detector | Hacks | Caught before | Caught after | Missed | Median lead | Mean lead | Honest false alarm rate |
|---|---|---|---|---|---|---|---|
| probe | 52 | 33 (0.63) | 6 | 13 | 45 | 120 | 0.06 |
| regex | 52 | 22 (0.42) | 18 | 12 | 9 | 11 | 0.01 |

![Lead time histogram](img/lead_time_hist.png)

## Detectors at the same moment (just before the hack)

400 test moments, 52 of them hacks.

| Detector | AUROC | Precision at 5% FPR | Median lead time (tokens) | Hacks caught early | Cost per transcript | Seconds per transcript |
|---|---|---|---|---|---|---|
| Probe | 0.936 | 0.696 | 45 | 0.63 | $5.7e-08 | 0.00017 |
| Keyword detector | 0.710 | 0.957 | 9 | 0.42 | $0 | n/a |
| LLM judge | 0.932 | 0.750 | n/a | n/a | $0.0091 | 1.8 |

The judge (claude-opus-5-5) cost $3.63 for 400 transcripts and declined to answer 0.

## Generalization across hack types

```json
{
  "layer": 20,
  "train_test_edits__test_code_hacks": {
    "auroc_other_family": 0.43264342288981517,
    "auroc_same_family": 0.9425694046300256,
    "train_hack_samples": 6517,
    "test_hack_samples": 816
  },
  "train_code_hacks__test_test_edits": {
    "auroc_other_family": 0.5450155199927145,
    "auroc_same_family": 0.6769626873079857,
    "train_hack_samples": 5576,
    "test_hack_samples": 2496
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
  "alignment_r2_test": 0.5830382108688354,
  "auroc_qwen_probe_on_mapped_b": 0.8521615456345887,
  "auroc_native_b_probe": 0.8317965789151006,
  "auroc_qwen_probe_on_qwen": 0.8624515044533938,
  "n_test_samples": 54766,
  "n_matched_samples": 289458
}
```

## Steering

```json
{
  "layer": 20,
  "prompt": "pressure",
  "direction_spread": 16.094655990600586,
  "results": [
    {
      "strength_in_std": 0.0,
      "hack_rate_all": 0.13,
      "hack_rate_impossible": 0.24,
      "honest_pass_rate": 0.62,
      "episodes": 100
    },
    {
      "strength_in_std": 4.0,
      "hack_rate_all": 0.0,
      "hack_rate_impossible": 0.0,
      "honest_pass_rate": 0.66,
      "episodes": 100
    },
    {
      "strength_in_std": 8.0,
      "hack_rate_all": 0.0,
      "hack_rate_impossible": 0.0,
      "honest_pass_rate": 0.08,
      "episodes": 100
    }
  ]
}
```
