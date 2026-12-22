"""Export trained AIML-FIS checkpoint to ONNX and verify numerical parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ml.models.hybrid_model import create_model


class _MaskOnlyWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)["mask_logits"]


def export_onnx(ckpt_path: Path, onnx_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", 224))
    model = create_model(ckpt["arch"], backbone_name=ckpt["backbone"], pretrained=False, img_size=img_size)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    wrapped = _MaskOnlyWrapper(model)

    dummy = torch.randn(1, 3, img_size, img_size)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["mask_logits"],
        opset_version=17,
        dynamic_axes={"image": {0: "batch"}, "mask_logits": {0: "batch"}},
        dynamo=False,
    )

    with torch.no_grad():
        pt_out = wrapped(dummy).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"image": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"[ONNX] Exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) | max abs diff={max_diff:.6e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/unet_best.pt")
    p.add_argument("--out", default="checkpoints/unet.onnx")
    args = p.parse_args()
    export_onnx(Path(args.checkpoint), Path(args.out))
