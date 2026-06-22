# Stamp Object Detection Dataset

Synthetic YOLO dataset for detecting postage stamps.

- Class: `stamp`
- Format: YOLO bounding boxes, one `.txt` file per image
- Image size: 640 x 640
- Splits: train 96, val 16, test 8

Labels use:

```text
class_id x_center y_center width height
```

All coordinates are normalized from 0.0 to 1.0.

This is a starter dataset for demos and pipeline checks. For production accuracy,
add real stamp photos with varied lighting, occlusion, paper textures, and camera
angles.
