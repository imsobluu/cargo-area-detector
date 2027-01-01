# Cargo Area Detector

Single-class YOLOv8n detector for vehicle cargo regions (`256x256` RGB letterbox). Outputs pixel-space `xyxy` boxes and confidence scores.

## Model details

- **Status:** Experimental candidate for offline evaluation.
- **Runtime:** ONNX Runtime CPU with one intra-op and one inter-op thread.
- **Default export:** `int8` (use `--variant` in `infer.py` to select another export).
- **Input convention:** Supply upright pixels; apply EXIF orientation before inference.

| Variant | Artifact | Bytes | Input |
| --- | --- | ---: | --- |
| `int8` | `models/cargo-area-detector-int8.onnx` | 3,334,275 | `images` [1, 3, 256, 256] |
| `fp32` | `models/cargo-area-detector-fp32.onnx` | 12,110,603 | `images` [1, 3, 256, 256] |

## Inference

Run from a complete repository checkout with Python 3.12:

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c SHA256SUMS
python infer.py input.jpg
```

## Intended uses and out-of-scope uses

- **Intended use:** Localizing vehicle cargo compartments as a crop stage for downstream open/closed/loaded inspection.
- **Out-of-scope use:** Determining parcel presence on its own, counting parcels, or unattended production gating without independent validation.

## Training and evaluation

Full-network fine-tuning from a YOLOv8n checkpoint on 1,457 screened train images (292 groups) with EMA, followed by QAT (DFL kept in FP32) and static QDQ INT8 calibration (`training/train.py`).

On the 371-image (70-group) grouped development holdout at IoU >= 0.50 and score > 0.25:
- **INT8 (`cargo256_v2_qat_int8`):** 297 TP, 5 FP, 4 FN (**98.3% precision, 98.7% recall, 98.5% F1**; -92.2% FP vs v1); 24.01 ms mean / 38.00 ms p95 (1T CPU).
- **Quarantine-clean subset (146 images, 29 groups):** 116 TP, 2 FP, 1 FN (98.3% P, 99.1% R).
- **FP32 (`cargo256_v2_fp32`):** 297 TP, 3 FP, 4 FN (**99.0% precision, 98.7% recall, 98.8% F1**); 44.33 ms mean / 99.62 ms p95 (1T CPU).

See [training/README.md](training/README.md) for training/export scripts and [benchmarks/results.json](benchmarks/results.json) for structured metrics and artifact hashes. Training images and optimizer checkpoints remain outside the repository.

## Limitations and failure modes

- Region localization alone cannot establish whether parcels are present inside the cargo bay.
- Trained on private delivery-fleet imagery; unseen truck body types, extreme occlusion, or unrotated EXIF images can degrade localization.
- Production metrics require an independent multi-group human-labeled validation cohort.

## Provenance

Based on [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) (GNU AGPL v3). Detector postprocessing adapts [Thai Plate Detector](https://github.com/imsobluu/thai-plate-detector). Training scripts are in [training/README.md](training/README.md); private datasets remain outside the repository.

[GitHub project](https://github.com/imsobluu/cargo-area-detector)

## License

The code and model weights are licensed under the [GNU Affero General Public License v3.0](https://huggingface.co/imsobluu/cargo-area-detector/blob/main/LICENSE). Third-party materials retain their respective licenses.

## Citation

```bibtex
@misc{imsobluu2026_cargo_area_detector,
  title  = {Cargo Area Detector},
  author = {imsobluu},
  year   = {2026},
  url    = {https://huggingface.co/imsobluu/cargo-area-detector}
}
```

[Architecture](ARCHITECTURE.md) · [Agent guide](AGENTS.md) · [Contributing](CONTRIBUTING.md) · [Model card](docs/MODEL_CARD.md) · [Training](training/README.md) · [Results](benchmarks/results.json) · [License](LICENSE)
