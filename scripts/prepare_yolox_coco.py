from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image


SPLITS = {
    "train": "train2017",
    "val": "val2017",
    "test": "test2017",
}


def read_classes(dataset_root: Path) -> list[str]:
    classes_path = dataset_root / "classes.txt"
    if classes_path.exists():
        return [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return ["stamp"]


def yolo_to_coco_bbox(line: str, width: int, height: int) -> tuple[int, float, float, float, float]:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"Expected 5 YOLO fields, got {len(parts)}: {line!r}")
    class_id = int(parts[0])
    cx, cy, bw, bh = [float(value) for value in parts[1:]]
    box_w = bw * width
    box_h = bh * height
    x = cx * width - box_w / 2
    y = cy * height - box_h / 2
    return class_id, max(0.0, x), max(0.0, y), max(0.0, box_w), max(0.0, box_h)


def convert_split(dataset_root: Path, output_root: Path, split: str, classes: list[str], copy_images: bool) -> None:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    coco_image_dir = output_root / SPLITS[split]
    coco_ann_dir = output_root / "annotations"
    coco_image_dir.mkdir(parents=True, exist_ok=True)
    coco_ann_dir.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    annotation_id = 1
    image_id = 1

    for image_path in sorted(image_dir.glob("*.jpg")):
        target_image = coco_image_dir / image_path.name
        if copy_images:
            shutil.copy2(image_path, target_image)
        elif not target_image.exists():
            shutil.copy2(image_path, target_image)

        with Image.open(image_path) as image:
            width, height = image.size

        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )

        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                class_id, x, y, box_w, box_h = yolo_to_coco_bbox(line, width, height)
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": class_id + 1,
                        "bbox": [round(x, 3), round(y, 3), round(box_w, 3), round(box_h, 3)],
                        "area": round(box_w * box_h, 3),
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1
        image_id += 1

    payload = {
        "info": {"description": "Synthetic stamp dataset prepared for YOLOX-S"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": index + 1, "name": name, "supercategory": "object"} for index, name in enumerate(classes)],
    }
    ann_name = "instances_train2017.json" if split == "train" else f"instances_{SPLITS[split]}.json"
    (coco_ann_dir / ann_name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"{split}: {len(images)} images, {len(annotations)} annotations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert the YOLO stamp dataset to COCO layout for YOLOX.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset/stamp_detection"), help="YOLO dataset root.")
    parser.add_argument("--out", type=Path, default=Path("dataset/stamp_detection_yolox"), help="COCO output root.")
    parser.add_argument("--copy-images", action="store_true", help="Overwrite copied images even when output exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    classes = read_classes(args.dataset)
    for split in SPLITS:
        convert_split(args.dataset, args.out, split, classes, args.copy_images)
    print(f"Prepared YOLOX COCO dataset at {args.out}")


if __name__ == "__main__":
    main()
