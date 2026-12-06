"""Export the approved ISL fingerspelling checkpoint for browser inference.

The small architecture definition below matches the published checkpoint. The
third-party inference repository is not copied into this project.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision import models


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models/external/isl-fingerspelling-dense/recognition_signer.pt"
DEFAULT_OUTPUT = ROOT.parent / "web/public/models/isl-fingerspelling-dense/recognition_signer.onnx"


class FingerspellingTranscriber(nn.Module):
    """ResNet-18 frame features followed by the released two-layer BiLSTM/CTC head."""

    def __init__(self) -> None:
        super().__init__()
        self.cnn = models.resnet18(weights=None)
        self.cnn.fc = nn.Identity()
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.ctc_fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 28))
        # Present in joint-training checkpoints, though transcription uses the CTC head.
        self.frame_classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 28))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        features = self.cnn(frames).unsqueeze(0)
        sequence, _ = self.rnn(features)
        return self.ctc_fc(sequence).squeeze(0)


def load_checkpoint(path: Path) -> FingerspellingTranscriber:
    # weights_only avoids executing arbitrary Python objects from a checkpoint.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state = dict(state)
    if not any(name.startswith("ctc_fc.") for name in state):
        state = {("ctc_fc." + name[3:] if name.startswith("fc.") else name): value for name, value in state.items()}

    model = FingerspellingTranscriber()
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexpected_missing = [name for name in missing if not name.startswith("frame_classifier.")]
    if unexpected_missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not match the expected released architecture; "
            f"missing={unexpected_missing[:5]}, unexpected={unexpected[:5]}"
        )
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Missing approved checkpoint: {args.checkpoint}")

    model = load_checkpoint(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros((8, 3, 224, 224), dtype=torch.float32)
    torch.onnx.export(
        model,
        sample,
        args.output,
        input_names=["frames"],
        output_names=["logits"],
        dynamic_axes={"frames": {0: "frame_count"}, "logits": {0: "frame_count"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
