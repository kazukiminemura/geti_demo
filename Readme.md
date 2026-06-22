
# GETI demo datasets

## Stamp object detection

Synthetic postage-stamp detection dataset:

- Dataset root: `dataset/stamp_detection`
- Format: YOLO detection
- Class: `stamp`
- Splits: train 96, val 16, test 8
- Config: `dataset/stamp_detection/data.yaml`

Regenerate the dataset:

```powershell
python scripts/generate_stamp_dataset.py --clean
```

Use `dataset/stamp_detection/data.yaml` with YOLO-compatible training tools.
