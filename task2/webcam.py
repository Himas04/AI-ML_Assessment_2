"""Live FER2013 inference using OpenCV FaceDetectorYN and the YuNet ONNX model."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from task2.data import CLASS_NAMES
from task2.models import FER2013CNN

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YUNET = ROOT / "models" / "face_detection" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def load_model(checkpoint_arg: Path, device: torch.device):
    checkpoint = checkpoint_arg if checkpoint_arg.is_absolute() else (ROOT / checkpoint_arg).resolve()
    if checkpoint.suffix.lower() == ".json":
        selection = json.loads(checkpoint.read_text(encoding="utf-8"))
        if not selection.get("selected_experiment") or selection.get("test_evaluated") is not False:
            raise ValueError("Checkpoint selection must be frozen using validation results first")
        checkpoint = Path(selection["checkpoint_path"])
        if not checkpoint.is_absolute():
            checkpoint = (ROOT / checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Selected FER checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if state.get("class_names") != list(CLASS_NAMES):
        raise ValueError(f"Checkpoint class mapping must be {list(CLASS_NAMES)}")
    config = state.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing model configuration")
    model = FER2013CNN(
        bool(config.get("batch_norm", False)),
        float(config.get("dropout", 0.0)),
        double_conv=bool(config.get("double_conv", False)),
        global_avg_pool=bool(config.get("global_avg_pool", False)),
    ).to(device)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    return model


def preprocess_face(gray_crop: np.ndarray) -> torch.Tensor:
    """Mirror grayscale -> 48x48 -> [0,1] -> normalize(0.5,0.5) training pipeline."""
    resized = cv2.resize(gray_crop, (48, 48), interpolation=cv2.INTER_AREA)
    pixels = resized.astype(np.float32) / 255.0
    pixels = (pixels - 0.5) / 0.5
    return torch.from_numpy(pixels[None, None, :, :])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "task2_outputs" / "comparison" / "selected_model.json")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--yunet-model", type=Path, default=DEFAULT_YUNET)
    parser.add_argument("--score-threshold", type=float, default=0.8)
    args = parser.parse_args()

    if not hasattr(cv2, "FaceDetectorYN"):
        raise RuntimeError("This OpenCV build does not provide cv2.FaceDetectorYN; install/use a compatible build.")
    if not args.yunet_model.is_file():
        raise FileNotFoundError(
            f"YuNet model is missing: {args.yunet_model}\nDownload the official OpenCV Zoo model with:\n"
            f"mkdir models\\face_detection 2>nul & curl.exe -L \"{YUNET_URL}\" -o models\\face_detection\\face_detection_yunet_2023mar.onnx"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    detector = cv2.FaceDetectorYN.create(
        str(args.yunet_model.resolve()), "", (320, 240), float(args.score_threshold), 0.3, 5000
    )
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open webcam at camera index {args.camera}")

    last_size: tuple[int, int] | None = None
    started, frame_count = time.time(), 0
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Webcam frame read failed; closing camera.")
                break
            height, width = frame.shape[:2]
            size = (width, height)
            if size != last_size:
                detector.setInputSize(size)
                last_size = size
            _, detections = detector.detect(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_count = 0
            if detections is not None:
                for detection in detections:
                    x, y, box_w, box_h = [int(round(v)) for v in detection[:4]]
                    # Clip to image bounds; reject empty or fully out-of-frame boxes.
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(width, x + box_w), min(height, y + box_h)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = gray[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    tensor = preprocess_face(crop).to(device)
                    with torch.inference_mode():
                        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
                    predicted = int(np.argmax(probabilities))
                    confidence = float(probabilities[predicted])
                    face_count += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    cv2.putText(frame, f"{CLASS_NAMES[predicted]} {confidence:.1%}", (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
                    for index, name in enumerate(CLASS_NAMES):
                        yy = 25 + index * 23
                        fill = int(130 * float(probabilities[index]))
                        cv2.putText(frame, name, (10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                        cv2.rectangle(frame, (95, yy - 11), (95 + fill, yy), (0, 180, 255), -1)
                        cv2.rectangle(frame, (95, yy - 11), (225, yy), (255, 255, 255), 1)
                # all seven probabilities come from one softmax and sum to one per detected face.
            if face_count == 0:
                cv2.putText(frame, "No face detected", (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
            frame_count += 1
            fps = frame_count / max(time.time() - started, 1e-6)
            cv2.putText(frame, f"FPS {fps:.1f} | Q/Esc quits", (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow("FER2013 Live Emotion Recognition", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
