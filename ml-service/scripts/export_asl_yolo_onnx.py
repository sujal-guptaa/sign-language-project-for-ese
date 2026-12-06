"""Export the approved ASL alphabet checkpoint for browser inference.

The training checkpoint stays in ml-service/models/external. This script writes
only the ONNX runtime model, its labels, and attribution into the web model folder.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = ROOT / "ml-service"
MODEL_DIR = ML_ROOT / "models" / "external" / "asl-alphabet"
WEB_MODEL_DIR = ROOT / "web" / "public" / "models" / "asl-alphabet"
CHECKPOINT = MODEL_DIR / "asl_unified_letters_yolo11n_mp_best.pt"
IMAGE_SIZE = 512

# Keep library caches inside the approved project folder instead of the user's home.
os.environ.setdefault("MPLCONFIGDIR", str(ML_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ML_ROOT / ".cache" / "ultralytics"))


def main() -> None:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Approved ASL checkpoint not found: {CHECKPOINT}")

    from ultralytics import YOLO

    WEB_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    detector = YOLO(str(CHECKPOINT))
    export_path = Path(
        detector.export(
            format="onnx",
            imgsz=IMAGE_SIZE,
            opset=17,
            simplify=False,
            nms=True,
            conf=0.001,
            device="cpu",
        )
    )
    onnx_path = WEB_MODEL_DIR / "asl_unified_letters_yolo11n_mp_best.onnx"
    if export_path.resolve() != onnx_path.resolve():
        shutil.copy2(export_path, onnx_path)

    import onnx

    graph = onnx.load(str(onnx_path)).graph
    input_name = graph.input[0].name
    output_name = graph.output[0].name
    labels = [str(detector.names[index]) for index in range(len(detector.names))]
    if len(labels) != 26 or set(labels) != set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        raise ValueError(f"Expected all 26 ASL letter labels, received: {labels}")

    (WEB_MODEL_DIR / "labels.json").write_text(
        json.dumps(labels, indent=2) + "\n", encoding="utf-8"
    )
    (WEB_MODEL_DIR / "manifest.json").write_text(
        json.dumps(
            {
                "model": "ASL Unified Letters YOLO11n",
                "inputName": input_name,
                "outputName": output_name,
                "inputSize": IMAGE_SIZE,
                "labelsFile": "labels.json",
                "outputFormat": "xyxy-confidence-class",
                "confidenceThreshold": 0.85,
                "stablePredictionsRequired": 1,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (WEB_MODEL_DIR / "ATTRIBUTION.md").write_text(
        """# ASL alphabet model attribution

Model: ASL Unified Letters Gesture Detector (YOLO11n, MediaPipe boxes)

- Author: Alexander Jdanoff
- Source: https://huggingface.co/ajdanoff/asl-unified-letters-yolo11n-mp
- Model checkpoint: `asl_unified_letters_yolo11n_mp_best.pt`
- License stated by the model author: MIT
- Trained for A–Z American Sign Language alphabet detection.

The author reports validation results on the model's letter validation split,
not an independent webcam accuracy test. J and Z have few validation instances.
The source card asks downstream users to review source dataset terms separately.
""",
        encoding="utf-8",
    )
    print(f"Exported ONNX model: {onnx_path}")
    print(f"Input: {input_name}; output: {output_name}; labels: {len(labels)}")


if __name__ == "__main__":
    main()
