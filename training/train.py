#!/usr/bin/env python3
"""Train, QAT fine-tune, and export cargo-area-detector (YOLOv8n, 256x256 FP32 + INT8).

Expected dataset layout under ``--data-dir``:
  - ``images/<key>.jpg``
  - ``labels/<key>.txt`` (YOLO normalized ``0 cx cy w h`` per line)
  - ``splits.json`` containing ``{"train": [<key>, ...], "val": [<key>, ...]}``
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
import infer  # noqa: E402
from qat_utils import ModelEMA, unwrap_qat_convs, wrap_convs_for_qat  # noqa: E402


class CargoCalReader(CalibrationDataReader):
    """Static INT8 calibration reader using the repo's exact letterbox preprocessing."""

    def __init__(self, image_paths: list[Path], side: int = 256):
        self._paths = list(image_paths)
        self._side = side
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self._paths):
            return None
        path = self._paths[self._idx]
        self._idx += 1
        with Image.open(path) as im:
            tensor, _ = infer.letterbox(im.convert("RGB"), self._side)
        return {"images": tensor}

    def rewind(self) -> None:
        self._idx = 0


def load_yolo_sample(img_path: Path, lbl_path: Path, side: int, augment: bool, rng: random.Random):
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        if augment and rng.random() < 0.5:
            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            flipped = True
        else:
            flipped = False
        tensor, meta = infer.letterbox(rgb, side)
    boxes = []
    if lbl_path.exists():
        for line in lbl_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            if flipped:
                cx = 1.0 - cx
            # Map normalized original coords into letterboxed square coords
            scale, pad_x, pad_y, orig_w, orig_h = meta
            x1 = (cx - bw / 2.0) * orig_w * scale + pad_x
            y1 = (cy - bh / 2.0) * orig_h * scale + pad_y
            x2 = (cx + bw / 2.0) * orig_w * scale + pad_x
            y2 = (cy + bh / 2.0) * orig_h * scale + pad_y
            ncx = ((x1 + x2) / 2.0) / side
            ncy = ((y1 + y2) / 2.0) / side
            nbw = max(0.0, (x2 - x1) / side)
            nbh = max(0.0, (y2 - y1) / side)
            if nbw > 0.004 and nbh > 0.004:
                boxes.append([0.0, ncx, ncy, nbw, nbh])
    return tensor[0], boxes


def export_fp32_and_int8(
    yolo_model: YOLO,
    out_dir: Path,
    calib_paths: list[Path],
    side: int = 256,
    opset: int = 17,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "cargo-area-detector-fp32.onnx"
    int8_path = out_dir / "cargo-area-detector-int8.onnx"
    prep_path = out_dir / "_prep.onnx"

    yolo_model.model.names = {0: "cargo"}
    yolo_model.model.float().eval()
    dummy = torch.zeros(1, 3, side, side, dtype=torch.float32)
    torch.onnx.export(
        yolo_model.model,
        dummy,
        str(fp32_path),
        dynamo=False,
        opset_version=opset,
        input_names=["images"],
        output_names=["output0"],
    )
    onnx.checker.check_model(str(fp32_path))

    quant_pre_process(str(fp32_path), str(prep_path), skip_optimization=True, skip_symbolic_shape=True)
    graph = onnx.load(str(prep_path))
    exclude = [n.name for n in graph.graph.node if "dfl" in n.name.lower()]
    quantize_static(
        str(prep_path),
        str(int8_path),
        CargoCalReader(calib_paths, side=side),
        quant_format=QuantFormat.QDQ,
        calibrate_method=CalibrationMethod.MinMax,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=exclude,
        extra_options={"WeightSymmetric": True, "ActivationSymmetric": False},
    )
    prep_path.unlink(missing_ok=True)
    onnx.checker.check_model(str(int8_path))
    return fp32_path, int8_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/cargo256"))
    parser.add_argument("--base-weights", type=Path, default=Path("data/yolov8n.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/cargo256_v2"))
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--qat-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--calib-size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = json.loads((args.data_dir / "splits.json").read_text())
    train_keys: list[str] = splits["train"]
    if not train_keys:
        raise SystemExit("splits.json has an empty train split")

    yolo = YOLO(str(args.base_weights))
    net = yolo.model.to(device).float()
    net.args = get_cfg()
    for p in net.parameters():
        p.requires_grad_(True)
    ema = ModelEMA(net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    def run_epochs(n_epochs: int, phase_name: str) -> None:
        for epoch in range(1, n_epochs + 1):
            net.train()
            order = list(train_keys)
            rng.shuffle(order)
            total_loss = 0.0
            steps = 0
            for i in range(0, len(order), args.batch_size):
                batch_keys = order[i : i + args.batch_size]
                imgs, cls_list, box_list, idx_list = [], [], [], []
                for bi, key in enumerate(batch_keys):
                    t, boxes = load_yolo_sample(
                        args.data_dir / "images" / f"{key}.jpg",
                        args.data_dir / "labels" / f"{key}.txt",
                        args.side,
                        augment=True,
                        rng=rng,
                    )
                    imgs.append(torch.from_numpy(t))
                    for b in boxes:
                        cls_list.append([b[0]])
                        box_list.append(b[1:])
                        idx_list.append(bi)
                batch = {
                    "img": torch.stack(imgs).to(device),
                    "cls": torch.tensor(cls_list, dtype=torch.float32, device=device)
                    if cls_list
                    else torch.zeros((0, 1), dtype=torch.float32, device=device),
                    "bboxes": torch.tensor(box_list, dtype=torch.float32, device=device)
                    if box_list
                    else torch.zeros((0, 4), dtype=torch.float32, device=device),
                    "batch_idx": torch.tensor(idx_list, dtype=torch.float32, device=device)
                    if idx_list
                    else torch.zeros((0,), dtype=torch.float32, device=device),
                }
                optimizer.zero_grad(set_to_none=True)
                loss, _ = net(batch)
                loss.sum().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                optimizer.step()
                ema.update(net)
                total_loss += float(loss.sum().item())
                steps += 1
            scheduler.step()
            print(f"[{phase_name}] epoch {epoch}/{n_epochs} loss={total_loss / max(1, steps):.4f}", flush=True)

    run_epochs(args.epochs, "fp32")
    net.load_state_dict(ema.ema.state_dict())
    if args.qat_epochs > 0:
        wrap_convs_for_qat(net, exclude_substrings=("dfl",))
        optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr * 0.1, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.qat_epochs)
        run_epochs(args.qat_epochs, "qat")
        unwrap_qat_convs(net)

    yolo.model = copy.deepcopy(net).cpu().eval()
    calib_keys = rng.sample(train_keys, min(args.calib_size, len(train_keys)))
    calib_paths = [args.data_dir / "images" / f"{k}.jpg" for k in calib_keys]
    fp32_p, int8_p = export_fp32_and_int8(yolo, args.out_dir, calib_paths, side=args.side)
    print(f"Exported {fp32_p} ({fp32_p.stat().st_size:,} B) and {int8_p} ({int8_p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
