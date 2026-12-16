# Task 2 methodology

## Experimental arms
The shared control uses the configurable CNN, Adam (learning rate 0.001), batch 128, 15 epochs, seed 42 and unweighted cross-entropy. Each ablation changes one property: dropout 0.3 after the hidden ReLU; BatchNorm2d after each convolution; modest horizontal flip and ±10° rotation on training images only; or inverse-frequency cross-entropy weights computed from the training subset. Configurations are stored in `task2/configs/`.

## Data and reproducibility
FER2013 ImageFolder class order is fixed to angry, disgust, fear, happy, neutral, sad, surprise. A stratified 85/15 split of the training folder uses seed 42 and `splits/fer2013_seed42.npz`; all runs reuse it. Grayscale resize to 48×48 and normalization (0.5, 0.5) are common. Validation and test transforms are deterministic.

## Training and selection
Each run records seed, config, epoch history, best checkpoint, metrics and plots in its own run directory. Training metrics are measured in a separate post-epoch pass. The checkpoint is chosen by validation macro F1; validation loss breaks ties. Accuracy, macro precision/recall, loss and per-class classification metrics should be interpreted together. Compare isolated arms before any combined method.

## Test boundary
The experiment runner does not load the test dataset. Freeze the selected validation configuration first; use `--evaluate-test` once for final held-out reporting. Test scores must not influence hyperparameter choices, ablation selection or webcam checkpoint selection.

## Reproducibility caveats
Record software, hardware, seed, split artifact, configuration and any interrupted runs. GPU kernels may not be bitwise deterministic in every environment. The Task 1 baseline is historical unless independently reproduced; do not present its old metrics as a new run.
