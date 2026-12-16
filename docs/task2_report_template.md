# Task 2 results and discussion (draft template)

Do not fill blanks until the corresponding run output exists.

| Run | Intended change | Seed | Best epoch | Val accuracy | Macro precision | Macro recall | Macro F1 | Val loss | Test metrics after freeze |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline | None | | | | | | | | |
| Dropout | p=0.3 | | | | | | | | |
| Batch normalization | Conv blocks | | | | | | | | |
| Augmentation | Flip + rotation | | | | | | | | |
| Class-weighted loss | Train-derived weights | | | | | | | | |

## Figures
Insert validation accuracy and macro-F1 comparison plots, per-run loss/accuracy curves and validation confusion matrices. Add the final test confusion matrix only after configuration freeze.

## Analysis
For each strategy, compare against baseline using recorded validation values. Discuss minority-class recall and precision trade-offs, class imbalance, variance, overfitting and the macro-F1 selection rule. Avoid causal claims unsupported by the controlled comparison.

## Limitations
Document the single seed, dataset noise, compute limits, hardware/software versions, webcam domain shift and any incomplete runs. Leave unavailable values blank; never estimate them.
