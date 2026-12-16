# Task 2: Model Improvement and Ablation Study Plan

## Purpose and evidence boundary

This plan uses the existing Task 1 run as the reference: test accuracy **56.69%**, best validation accuracy **56.51%**, macro F1 **53.97%**, and **1,274,375** trainable parameters. Its three convolutional layers and two fully connected layers are trained for 15 epochs with batch size 128, Adam at learning rate 0.001, and unweighted cross-entropy. The saved history shows training accuracy reaching 97.91% while validation accuracy peaks at 56.51% and validation loss rises markedly. The saved class counts show Disgust is rare (371 training examples compared with 6,133 Happy).

These are recorded baseline metrics, not independently reproduced results. No outcome for any proposed Task 2 experiment is known or asserted here.

## Official requirements and recommendations

**Official requirement (from the assessment summary available for this project):** Task 2 is “Model Improvement and Ablation Study” (18 marks), and at least four different improvement strategies must be implemented and evaluated. Consult `reference/PUSL3123_Assessment_Brief 26-27.pdf` when implementing to confirm the exact rubric wording and deliverables; this plan does not add rubric requirements that have not been verified from the brief.

**Experimental recommendations in this plan:** Use the five candidate methods below; hold the data split and evaluation protocol fixed; use validation data for model selection; reserve test data until the experiment designs and selected configuration are frozen; report macro F1, accuracy, per-class recall, validation loss, and confusion matrices. These support a fair and interpretable ablation but should not be represented as extra official requirements unless the brief says so.

## Experimental protocol

1. Use the same FER2013 training and test folders and the exact same stratified 85/15 train/validation indices as Task 1. Prefer saving those indices once in a reproducible split artifact (for example, `splits/fer2013_seed42.npz`) and reusing them for every run. Confirm class-to-index order is fixed. Do not derive new splits per strategy.
2. Fit preprocessing only from training data if any transform requires fitted statistics. For this dataset, retain Task 1 grayscale, 48×48 resize and normalization (`mean=0.5`, `std=0.5`) as the common base. Apply stochastic augmentation only to training samples; validation/test transforms stay deterministic.
3. Keep the baseline architecture/training recipe as the control. For comparisons, keep seed(s), epochs, batch size, optimizer, learning rate, split, preprocessing, and checkpoint-selection rule fixed wherever possible. If a method inherently changes a setting, document that as part of the treatment. Run at least one fixed seed for initial comparisons; preferably repeat the final control and candidate with several predetermined seeds and report mean and spread, subject to compute budget.
4. Log per-epoch train/validation loss and accuracy, epoch duration, learning rate and selected checkpoint epoch. On validation, additionally compute macro F1, macro precision/recall and per-class precision/recall/F1. Select checkpoints by **validation macro F1** (with validation loss as a documented tie-breaker), rather than test performance. Also report the Task 1-style best-validation-accuracy checkpoint result for comparability if desired; state the selection rule clearly.
5. Do not inspect test results while choosing strategies or hyperparameters. Once the configuration is frozen, load the selected checkpoint and evaluate the test set once per final selected experiment/control. Report those results as final held-out evaluation, not tuning feedback. Do not pick the “best” among many variants by test score.
6. Preserve raw per-run JSON/CSV, confusion matrices and training curves. Use identical class order and plot conventions. Include a row for the unchanged Task 1 baseline, identifying its saved metrics as historical and noting if its run environment or split indices cannot be reconstructed.

### Fairness caveats

The current script constructs a fresh stratified split with seed 42 but does not save indices. Reproducing that exact split depends on the same dataset ordering, scikit-learn behavior/version and labels. The dataset is not tracked in the repository. If exact index reproduction cannot be established, disclose the discrepancy and avoid presenting the comparison as strictly paired. Do not silently compare runs made on different splits.

The current Task 1 script calculates training accuracy on predictions made during each optimizer pass, so it is not an end-of-epoch evaluation using one frozen set of weights. Task 2 should calculate train metrics in a separate evaluation pass if those curves are compared; label the baseline training-accuracy curve as measured during training.

## Candidate strategies

At least four must be implemented and evaluated. A practical set is dropout, augmentation, batch normalization and class-weighted loss; weight decay is a fifth useful candidate. Treat each as an isolated ablation against the common control first. Interactions should be a later, explicitly labeled combined experiment.

| Strategy | Why it addresses this baseline | Exact change and initial values to investigate | Fair comparison | Trade-offs / limitations |
|---|---|---|---|---|
| **Dropout** | The large train/validation gap indicates overfitting; the dense layer has most parameters. | Add `nn.Dropout(p)` after the 256-unit hidden ReLU (optionally compare feature-block dropout separately, not simultaneously). Try `p=0.3` and `0.5`; keep inference behavior correctly controlled by `model.train()` / `model.eval()`. | Same baseline layers, split, optimizer, data and epochs; only dropout changes. Record parameter count (unchanged) and selected epoch. | Too much dropout can underfit, slow convergence, or make results noisier. One location and rate should be stated per run. |
| **Training data augmentation** | FER images vary in pose/lighting; augmentation can reduce memorization. | Training-only modest transforms: horizontal flip (p≈0.5), small rotation (e.g. ±10°), small translation/scale via affine transform; optionally mild brightness/contrast changes. Compare a defined subset of transforms before combining. | Same examples/split and deterministic validation preprocessing. Seed augmentation RNG; record transform parameters. Do not augment validation/test. | FER expressions can be altered by aggressive crops, rotations or photometric changes. Horizontal flipping assumes expression labels remain valid. Stochastic augmentation adds run variance. |
| **Batch normalization** | Can stabilize activation distributions and optimization, potentially improve generalization. | Insert `BatchNorm2d` after each convolution and before ReLU (Conv→BN→ReLU→Pool); optionally test a separate variant with `BatchNorm1d(256)` before hidden ReLU. Do not combine placements in one ablation. | Only add the specified normalization layers; retain optimizer recipe initially. Report changed parameter count and use correct train/eval modes (running statistics). | Adds parameters/buffers and batch-dependent behavior; small/variable batches can affect estimates. It is not guaranteed to reduce overfitting and may interact with learning rate. |
| **Class-weighted cross-entropy** | Disgust has very few examples and low test recall (40.54%); unweighted loss lets frequent classes dominate. | Pass class weights to `CrossEntropyLoss`, computed from **training split only**. Start with normalized inverse-frequency weights, e.g. `N/(K*n_c)`. Consider a tempered scheme `1/sqrt(n_c)` as a separate setting to avoid extreme rare-class weights. | Same architecture, split and batches. Keep weights derived only from train labels. Report macro F1 and per-class recall alongside accuracy. | May improve minority recall while reducing precision/overall accuracy; inverse-frequency weighting can overcorrect rare/noisy labels. Do not use validation/test frequencies to set weights. |
| **Weight decay (optional fifth)** | Penalizes large weights and may reduce overfitting. | Adam `weight_decay` (preferably decoupled AdamW as a separately named optimizer choice); investigate `1e-4` and `1e-3`. If using AdamW, compare it as the treatment and disclose optimizer change. | To isolate classical L2 with Adam, set Adam `weight_decay` while keeping other settings fixed. Do not conflate Adam and AdamW in one row. | Excessive decay can underfit. PyTorch optimizer semantics/version should be recorded; weight decay does not directly address class imbalance. |

These values are starting points for a small planned search, not established optimal values. Avoid an uncontrolled Cartesian grid. Use a small predeclared set and validation-only selection.

## Metrics and figures to preserve

For each run and selected checkpoint record:

- validation loss, accuracy, macro precision, macro recall and macro F1;
- per-class precision, recall, F1 and support, especially Disgust;
- final held-out test equivalents only after configuration freeze;
- epoch selected, parameters, seed, elapsed training time, hyperparameters and software/device metadata.

Save per-run training/validation loss and accuracy curves. Save validation confusion matrix for model selection diagnostics; save final test confusion matrix only in the final evaluation stage. Prefer both raw-count and row-normalized confusion matrices: raw counts show volume, normalized rows show recall/error proportions. Keep class order constant and label axes clearly. Do not describe plots as evidence of improvement unless the recorded values support that claim.

## Suggested Task 2 structure

```text
docs/
  task2_experiment_plan.md
task2/
  configs/
    baseline.yaml
    dropout.yaml
    augmentation.yaml
    batch_norm.yaml
    class_weighted_loss.yaml
    weight_decay.yaml
  data.py                 # transforms, dataset loading, stable split/index handling
  models.py               # baseline and explicit strategy variants
  train.py                # shared train/validation loop and checkpoint selection
  evaluate.py             # metrics/plots; test evaluation gated to frozen runs
  run_experiments.py      # executes named configs and records metadata
  compare_results.py      # aggregates run JSON/CSV without changing results
  README.md               # environment, paths, commands, protocol
task2_outputs/            # generated, preferably ignored by Git
  runs/<run_id>/...
  comparison.csv
splits/                   # split indices/provenance; do not include dataset images
```

This is a proposed organization, not a requirement to move or rewrite Task 1. Reuse Task 1 as an immutable reference and keep Task 2 code separate.

### Python files and responsibilities

| File | Responsibility |
|---|---|
| `task2/data.py` | Load FER2013, apply common normalization and train-only augmentation, create/reuse stable split indices, validate class mapping. |
| `task2/models.py` | Define unchanged baseline and explicit model variants (dropout / batch norm). |
| `task2/train.py` | Shared training loop, train/validation metrics, checkpoint rule, seeding and run metadata. |
| `task2/evaluate.py` | Classification metrics and confusion matrices; final test evaluation after freeze. |
| `task2/run_experiments.py` | Load a named configuration and launch one controlled run. |
| `task2/compare_results.py` | Build a comparison table from saved run records; no training. |

Config files are declarative settings, not Python scripts. A small `README.md` should explain data placement, environment setup, run commands and the validation/test boundary.

## Experiment configuration table

| ID | Variant | Single intended change | Suggested values | Stage |
|---|---|---|---|---|
| B0 | Task 1 baseline control | None | Existing architecture; batch 128; 15 epochs; Adam lr 0.001; CE; seed 42 | Reproduce only if needed and feasible; otherwise retain historical baseline with provenance caveat |
| E1 | Dropout | Dropout after dense hidden ReLU | `p=0.3`; optional `p=0.5` validation comparison | Validation ablation |
| E2 | Augmentation | Training transform only | Flip p=.5; rotation ±10°; small affine translation/scale | Validation ablation |
| E3 | Batch normalization | BN after each convolution, before ReLU | Standard `BatchNorm2d` defaults; separate optional dense BN variant | Validation ablation |
| E4 | Class-weighted loss | Loss weights only | Train-derived normalized inverse frequency; optional tempered inverse-square-root variant | Validation ablation |
| E5 | Weight decay | Optimizer regularization only | Adam `weight_decay=1e-4`, then possibly `1e-3` | Optional validation ablation |
| C1 | Combined candidate | Only validated individual strategies | Predeclare combination based on validation evidence; e.g. best regularizer + augmentation, with/without class weighting | Confirmatory validation run; label as combination, not isolated ablation |

The minimum four distinct strategy requirement is met only once at least four strategy variants have actually been implemented and evaluated; this plan alone does not satisfy it.

## Execution order

1. Read and transcribe the exact Task 2 rubric from the official brief; confirm required evidence and report format.
2. Inventory dataset availability and document dataset source, class mapping and environment versions. Check whether baseline split indices can be recovered; if not, record the reproducibility limitation.
3. Define a shared split artifact and deterministic validation/test transforms. Ensure test labels are not used in configuration choices.
4. Create separate Task 2 code/config structure while leaving Task 1 files and outputs untouched.
5. Implement a shared metric/logger/checkpoint pipeline and a baseline-control configuration. Verify it computes validation macro F1, accuracy, per-class metrics and loss consistently.
6. Implement each of the four required candidate strategies as isolated variants; add weight decay only as an optional fifth. Do not begin combined runs yet.
7. Execute B0 and isolated strategy runs under the frozen split and comparable conditions. Save configs, seeds, logs, curves, checkpoints, validation metrics and validation confusion matrices per run.
8. Select each strategy's candidate using validation macro F1 with a documented tie-breaker; examine accuracy, loss, per-class recall and normalized confusion matrix for trade-offs. Keep all tried variants in the record.
9. Optionally run a predeclared combined candidate based on validation findings. Do not select it based on test metrics.
10. Freeze the final configuration(s), then perform held-out test evaluation once for the baseline and selected final candidate(s). Record this as final evaluation, not tuning.
11. Aggregate results, write the ablation discussion and limitations, and verify the report matches saved JSON/CSV and plots.

## Final comparison table template

Populate only from completed experiment records; leave values blank until measured. Report means and standard deviations if runs use multiple seeds, alongside the seed count.

| Run | Strategy/config | Seed(s) | Params | Best epoch | Val loss | Val accuracy | Val macro F1 | Val Disgust recall | Val per-class recall / confusion | Test accuracy* | Test macro F1* | Test per-class recall / confusion* | Notes/trade-offs |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| B0 | Task 1 baseline (historical) | 42 recorded | 1,274,375 | 8 by saved history | 1.1893 at epoch 6; checkpoint epoch's loss should be extracted from history | 56.51% best | Not saved for validation | Not saved | Validation confusion not saved | 56.69% | 53.97% | Saved test metrics/matrix | Historical run; test value is reference only |
| E1 | Dropout |  |  |  |  |  |  |  |  |  |  |  |  |
| E2 | Augmentation |  |  |  |  |  |  |  |  |  |  |  |  |
| E3 | Batch normalization |  |  |  |  |  |  |  |  |  |  |  |  |
| E4 | Class-weighted loss |  |  |  |  |  |  |  |  |  |  |  |  |
| E5 | Weight decay (optional) |  |  |  |  |  |  |  |  |  |  |  |  |
| C1 | Combined candidate (optional) |  |  |  |  |  |  |  |  |  |  |  |  |

`*` Fill test columns only after the final configuration is frozen. The Task 1 JSON does not include validation macro F1 or a validation confusion matrix, so those historical cells are unavailable; do not infer them from test metrics.

## Preserving Task 1 baseline evidence and weights

- Treat `task1_baseline_cnn.py`, `task1_outputs/metrics.json`, its plots, and `task1_outputs/baseline_cnn.pth` as historical baseline artifacts. Do not overwrite them during Task 2.
- Write all new checkpoints and metrics under `task2_outputs/runs/<run_id>/`, with a unique run ID and a copy of the exact configuration and metadata beside each checkpoint.
- Keep a read-only copy or checksum/provenance record for the baseline checkpoint and metrics before any future work that might write into the same directory. Record file hashes, commit ID, dataset source/version, split-index hash, seed, software versions, device, checkpoint epoch and selection metric.
- Decide deliberately whether large model weights should be committed, stored with the team, or archived elsewhere; `.gitignore` currently ignores `*.pth` and `*.pt`, so a normal Git clone will not preserve these weights. Never imply an ignored local checkpoint is available to teammates.
- Track small result records and documentation in version control where appropriate, but do not add FER2013 image data to Git.

## Implementation steps summary

1. Confirm exact official rubric wording and dataset/split provenance.
2. Freeze and document the shared split, class mapping, transforms, seed policy and metrics.
3. Create isolated Task 2 files and output paths without changing Task 1 artifacts.
4. Build the shared training/evaluation/logger pipeline and baseline control.
5. Implement and evaluate dropout, augmentation, batch normalization and class-weighted loss as separate ablations; optionally add weight decay.
6. Compare using validation macro F1, accuracy, per-class recall, loss and confusion matrices; preserve every run and select without test access.
7. Optionally evaluate a predeclared combination on validation.
8. Freeze the configuration, use the test set for final evaluation, then complete the comparison table and evidence-based discussion.
