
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
uv run python scripts/generate_stamp_dataset.py --clean
```

Use `dataset/stamp_detection/data.yaml` with YOLO-compatible training tools.

## Active learning loop

This demo shows a small active-learning style workflow for object detection.
The goal is to bootstrap a detector from generated data, use the first model to
help label more data, and then improve the model with the corrected labels.

The loop works like this:

1. Generate synthetic training images and YOLO labels for the `stamp` class.
2. Convert the generated YOLO dataset into a YOLOX-compatible COCO layout.
3. Train the first YOLOX-S model from this initial synthetic dataset.
4. Generate or collect another round of images.
5. Run inference with the initial model on the new images to create candidate
   annotations.
6. Review and adjust the predicted bounding boxes in the browser.
7. Save the corrected annotations as the next training dataset.
8. Train again with the expanded, corrected dataset.

In this repository, the first dataset is written to `dataset/stamp_detection`,
the second generated round is written to `dataset/stamp_detection_round2`, and
Geti inference/training handoff artifacts are written to `output/intel_geti`.

```mermaid
flowchart TD
    A[Generate synthetic stamp images] --> B[YOLO labels<br/>dataset/stamp_detection]
    B --> C[Convert to COCO<br/>dataset/stamp_detection_yolox]
    C --> D[Train initial YOLOX-S model]
    D --> E[Initial detector]
    E --> F[Generate or collect new images]
    F --> G[Run model inference]
    G --> H[Candidate bounding boxes]
    H --> I[Review and adjust annotations<br/>browser editor]
    I --> J[Corrected training data<br/>dataset/stamp_detection_round2]
    J --> K[Retrain / fine-tune model]
    K --> E
```

With local Intel Geti running, the same loop can be handed off to Geti:

```mermaid
sequenceDiagram
    participant Demo as Demo UI
    participant Data as Synthetic Dataset
    participant Geti as Local Intel Geti
    participant User as Reviewer

    Demo->>Data: Generate images and YOLO boxes
    Demo->>Geti: Upload images and annotations
    Demo->>Geti: Submit YOLOX-S training job
    Geti-->>Demo: Trained model is available
    Demo->>Geti: Upload new image for inference
    Geti-->>Demo: Return predicted boxes
    Demo->>User: Show predictions as editable boxes
    User->>Demo: Correct boxes and save labels
    Demo->>Geti: Use corrected data for next training cycle
```

## Interactive GETI-style demo

Start the local demo UI:

```powershell
uv sync
uv run python scripts/demo_server.py
```

Open http://127.0.0.1:8765 and run the loop:

1. Generate the initial synthetic training dataset.
2. Convert it to COCO layout for YOLOX-S.
3. Create a lightweight YOLOX-S training progress demo, or run real YOLOX-S training.
4. Generate another synthetic round and adjust bounding boxes in the browser.
5. Use the Intel Geti buttons to trigger a model-training handoff and run inference.

The browser editor saves adjusted labels back to the YOLO text files under
`dataset/stamp_detection` or `dataset/stamp_detection_round2`.

The Intel Geti buttons use the local Windows App REST API at
`http://localhost:7860` by default. They write job and inference artifacts under
`output/intel_geti` and draw inference boxes in yellow on the canvas.

Before using them, start the Intel Geti Windows App and confirm the local API is
available:

```powershell
Invoke-RestMethod http://localhost:7860/health
uv run python scripts/demo_server.py
```

Optional environment variables:

- `GETI_HOST`: override the local Geti URL, default `http://localhost:7860`
- `GETI_PROJECT`: use a specific detection project name
- `GETI_MODEL_ARCHITECTURE`: default `object-detection-yolox-s`
- `GETI_UPLOAD_LIMIT`: number of synthetic images to upload when a new empty
  project is created, default `36`

If local Geti is not reachable, the UI falls back to demo predictions so the
workflow remains presentable.

## YOLOX-S training scaffold

Prepare the dataset and YOLOX experiment file:

```powershell
uv sync
powershell -ExecutionPolicy Bypass -File scripts/run_yolox_demo.ps1 -PrepareOnly
```

For real YOLOX-S training, install YOLOX into `external/YOLOX` first:

```powershell
git clone https://github.com/Megvii-BaseDetection/YOLOX external/YOLOX
pip install -v -e external/YOLOX
powershell -ExecutionPolicy Bypass -File scripts/run_yolox_demo.ps1 -Epochs 20 -Batch 8
```

The generated YOLOX assets are:

- COCO dataset: `dataset/stamp_detection_yolox`
- Experiment file: `scripts/yolox_stamp_exp.py`
- Demo training artifacts: `output/yolox_s_initial`
