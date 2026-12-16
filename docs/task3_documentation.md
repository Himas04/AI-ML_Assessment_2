# Task 3 webcam application

`task2.webcam` loads a validation-selected checkpoint (or selection JSON), checks its stored class order, rebuilds the CNN from checkpoint BatchNorm/Dropout settings and loads its state dict. OpenCV `FaceDetectorYN` uses the YuNet `face_detection_yunet_2023mar.onnx` model at `models/face_detection/`. Detector input size follows webcam frame dimensions. Face boxes are clipped to frame boundaries and empty crops are ignored. Each crop is grayscale, resized to 48×48, scaled to [0,1], then normalized with mean/std 0.5 to match training input. Softmax probabilities cover all seven FER classes; the top label, confidence and per-class bars are displayed with FPS. Missing ONNX, incompatible OpenCV, checkpoint or camera raises a clear error; Q/Esc exits and releases camera/window resources.

Download the official model from OpenCV Zoo. From repository root in CMD:

```cmd
if not exist models\face_detection mkdir models\face_detection
curl.exe -L "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -o models\face_detection\face_detection_yunet_2023mar.onnx
```

Run from repository root: `.venv\Scripts\python.exe -m task2.webcam --checkpoint task2_outputs\comparison\selected_model.json --camera 0`. Webcam capture and expression demonstration require a connected camera and presenter. Live predictions are demonstrations, not clinical or ground-truth emotion measurements.
