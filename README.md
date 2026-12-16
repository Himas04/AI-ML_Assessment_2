# PUSL3123 Assessment 2 — FER2013

Task 2 contains a reproducible CNN ablation pipeline; Task 3 provides webcam inference. The test set is reserved for final evaluation after validation selection. No measured Task 2 results are included until produced by a local run.

## Dataset
Expected layout: `FER2013/train/{angry,disgust,fear,happy,neutral,sad,surprise}` and corresponding `test` folders. The loader expects 28,709 train and 7,178 test images and uses grayscale 48×48 inputs normalized with mean/std 0.5. The stratified 85/15 training split is saved at `splits/fer2013_seed42.npz` and reused.

## Windows setup
From repository root in CMD, activate the existing environment (or create one locally if needed), then install the compatible PyTorch build appropriate to your CUDA setup and install the remaining requirements:

```cmd
.venv\Scripts\activate
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Do not reinstall PyTorch if the existing CUDA-enabled build is already configured.

## Run
```cmd
.venv\Scripts\python.exe -m task2.verify_data
.venv\Scripts\python.exe -m task2.workflow
```
The workflow resumes valid completed experiments, runs missing/invalid ones, aggregates validation metrics, and freezes the validation macro-F1 winner (validation loss breaks ties). To force reruns:
```cmd
.venv\Scripts\python.exe -m task2.workflow --force
```
After reviewing the frozen selection, evaluate the test set explicitly:
```cmd
.venv\Scripts\python.exe -m task2.workflow --evaluate-test
```
Launch webcam separately after selection:
```cmd
.venv\Scripts\python.exe -m task2.webcam --checkpoint task2_outputs\comparison\selected_model.json --camera 0
```
Press Q or Esc to exit. Package and inspect deliverables:
```cmd
.venv\Scripts\python.exe scripts\verify_submission.py
.venv\Scripts\python.exe scripts\package_submission.py
```

Outputs are written beneath `task2_outputs/runs`, `task2_outputs/comparison`, and `task2_outputs/final_test`. Webcam inference and recording a demonstration require a camera and human participation.
