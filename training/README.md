# Training `cargo-area-detector`

Trains the single-class YOLOv8n (`256x256`) cargo-area detector with FP32 EMA training, quantization-aware fine-tuning (QAT, keeping DFL in FP32), and static QDQ INT8 ONNX export.

## Setup

```sh
python -m pip install -r training/requirements.txt
```

## Expected dataset layout

Place training data outside version control under `data/cargo256/`:

```text
data/cargo256/
  images/<key>.jpg
  labels/<key>.txt   # YOLO normalized: 0 cx cy w h
  splits.json        # {"train": ["<key>", ...], "val": ["<key>", ...]}
```

## Train and export

```sh
python training/train.py \
  --data-dir data/cargo256 \
  --base-weights data/yolov8n.pt \
  --out-dir runs/cargo256_v2
```

Exports `runs/cargo256_v2/cargo-area-detector-fp32.onnx` and `runs/cargo256_v2/cargo-area-detector-int8.onnx`.
