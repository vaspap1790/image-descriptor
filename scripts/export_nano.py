# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["onnx", "onnxruntime", "pillow", "torch", "torchvision", "transformers"]
# ///
"""Converts the original D-FINE nano to ONNX, only for the detector comparison.

The ready-made file (onnx-community/dfine_n_coco-ONNX) is faulty: it finds 8% of the
objects, while the original finds 56%. Run it with: uv run scripts/export_nano.py
"""

from pathlib import Path

import torch
from transformers import AutoModelForObjectDetection

SOURCE = "ustc-community/dfine-nano-coco"
REVISION = "066438d3d8f0da137a37b38fdf3368fd4afceced"
TARGET = Path("models/dfine_nano.onnx")


class TwoOutputs(torch.nn.Module):
    """Keeps only the two outputs that the application reads."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(pixel_values=pixel_values)
        return output.logits, output.pred_boxes


def main() -> None:
    model = AutoModelForObjectDetection.from_pretrained(SOURCE, revision=REVISION).eval()
    TARGET.parent.mkdir(exist_ok=True)
    torch.onnx.export(
        TwoOutputs(model),
        (torch.rand(1, 3, 640, 640),),
        str(TARGET),
        input_names=["pixel_values"],
        output_names=["logits", "pred_boxes"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Saved {TARGET}")


if __name__ == "__main__":
    main()
