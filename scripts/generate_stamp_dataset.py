from __future__ import annotations

import argparse
import math
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


CLASS_NAME = "stamp"
SPLITS = {
    "train": 96,
    "val": 16,
    "test": 8,
}


def load_fonts() -> tuple[ImageFont.ImageFont, ImageFont.ImageFont]:
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/meiryo.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, 28), ImageFont.truetype(path, 16)
    return ImageFont.load_default(), ImageFont.load_default()


def rotated_points(cx: float, cy: float, w: float, h: float, angle: float) -> list[tuple[float, float]]:
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    points = []
    for x, y in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]:
        points.append((cx + x * cos_a - y * sin_a, cy + x * sin_a + y * cos_a))
    return points


def bbox_from_points(points: list[tuple[float, float]], image_size: int) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1 = max(0, min(xs))
    y1 = max(0, min(ys))
    x2 = min(image_size - 1, max(xs))
    y2 = min(image_size - 1, max(ys))
    return x1, y1, x2, y2


def yolo_line(bbox: tuple[float, float, float, float], image_size: int) -> str:
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2) / image_size
    cy = ((y1 + y2) / 2) / image_size
    w = (x2 - x1) / image_size
    h = (y2 - y1) / image_size
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def make_background(rng: random.Random, size: int) -> Image.Image:
    base_colors = [
        (229, 226, 218),
        (216, 222, 225),
        (226, 219, 207),
        (235, 232, 224),
        (213, 217, 211),
    ]
    image = Image.new("RGB", (size, size), rng.choice(base_colors))
    draw = ImageDraw.Draw(image)

    for _ in range(1500):
        x = rng.randrange(size)
        y = rng.randrange(size)
        shade = rng.randint(-12, 12)
        r, g, b = image.getpixel((x, y))
        image.putpixel((x, y), (max(0, min(255, r + shade)), max(0, min(255, g + shade)), max(0, min(255, b + shade))))

    for _ in range(rng.randint(3, 8)):
        x1 = rng.randint(-80, size - 80)
        y1 = rng.randint(-80, size - 80)
        x2 = x1 + rng.randint(120, 320)
        y2 = y1 + rng.randint(70, 210)
        color = tuple(max(0, min(255, c + rng.randint(-20, 20))) for c in rng.choice(base_colors))
        draw.rounded_rectangle((x1, y1, x2, y2), radius=4, fill=color, outline=(190, 190, 185), width=1)

    return image.filter(ImageFilter.GaussianBlur(radius=0.25))


def make_stamp(rng: random.Random, w: int, h: int, fonts: tuple[ImageFont.ImageFont, ImageFont.ImageFont]) -> Image.Image:
    stamp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(stamp)
    face = rng.choice([(238, 241, 231), (239, 235, 222), (225, 235, 238), (241, 226, 227), (230, 230, 242)])
    border = rng.choice([(39, 92, 140), (134, 44, 62), (44, 118, 84), (116, 83, 42), (93, 75, 136)])

    draw.rounded_rectangle((8, 8, w - 9, h - 9), radius=4, fill=face + (255,), outline=border + (255,), width=5)

    # Perforation holes around the edge.
    hole_r = 5
    step = 15
    for x in range(8, w - 7, step):
        draw.ellipse((x - hole_r, 1 - hole_r, x + hole_r, 1 + hole_r), fill=(0, 0, 0, 0))
        draw.ellipse((x - hole_r, h - 2 - hole_r, x + hole_r, h - 2 + hole_r), fill=(0, 0, 0, 0))
    for y in range(8, h - 7, step):
        draw.ellipse((1 - hole_r, y - hole_r, 1 + hole_r, y + hole_r), fill=(0, 0, 0, 0))
        draw.ellipse((w - 2 - hole_r, y - hole_r, w - 2 + hole_r, y + hole_r), fill=(0, 0, 0, 0))

    inner = (22, 22, w - 23, h - 46)
    art = tuple(max(0, min(255, c + rng.randint(-32, 32))) for c in border)
    draw.rectangle(inner, fill=art + (210,), outline=border + (255,), width=2)

    motif = rng.choice(["mountain", "wave", "sun", "flower"])
    if motif == "mountain":
        draw.polygon([(30, h - 56), (w * 0.42, 44), (w * 0.66, h - 56)], fill=(248, 248, 238, 230))
        draw.polygon([(w * 0.48, h - 56), (w * 0.78, 62), (w - 31, h - 56)], fill=(205, 222, 214, 230))
    elif motif == "wave":
        for yy in range(54, h - 58, 24):
            draw.arc((28, yy, w - 28, yy + 42), 0, 180, fill=(245, 245, 232, 230), width=5)
    elif motif == "sun":
        draw.ellipse((w * 0.36, 46, w * 0.64, 46 + w * 0.28), fill=(245, 212, 93, 235), outline=(120, 88, 35), width=2)
    else:
        cx, cy = w / 2, h / 2 - 14
        for a in range(0, 360, 45):
            dx = math.cos(math.radians(a)) * 31
            dy = math.sin(math.radians(a)) * 31
            draw.ellipse((cx + dx - 20, cy + dy - 12, cx + dx + 20, cy + dy + 12), fill=(245, 238, 222, 225))
        draw.ellipse((cx - 15, cy - 15, cx + 15, cy + 15), fill=(232, 180, 76, 245))

    large_font, small_font = fonts
    label = rng.choice(["POST", "AIR", "JP", "MAIL"])
    draw.text((22, h - 39), label, font=small_font, fill=border + (255,))
    draw.text((w - 64, h - 48), rng.choice(["84", "110", "50", "63"]), font=large_font, fill=border + (255,))
    return stamp


def paste_rotated(base: Image.Image, stamp: Image.Image, center: tuple[int, int], angle: float) -> tuple[float, float, float, float]:
    rotated = stamp.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    shadow = Image.new("RGBA", rotated.size, (0, 0, 0, 0))
    shadow_alpha = rotated.split()[-1].filter(ImageFilter.GaussianBlur(5))
    shadow.putalpha(shadow_alpha.point(lambda p: int(p * 0.35)))

    x = int(center[0] - rotated.width / 2)
    y = int(center[1] - rotated.height / 2)
    base.alpha_composite(shadow, (x + 5, y + 5))
    base.alpha_composite(rotated, (x, y))

    points = rotated_points(center[0], center[1], stamp.width, stamp.height, -angle)
    return bbox_from_points(points, base.width)


def draw_distractors(rng: random.Random, image: Image.Image) -> None:
    draw = ImageDraw.Draw(image)
    for _ in range(rng.randint(2, 6)):
        x = rng.randint(20, image.width - 110)
        y = rng.randint(20, image.height - 70)
        w = rng.randint(30, 95)
        h = rng.randint(18, 56)
        color = rng.choice([(250, 246, 170, 130), (178, 211, 235, 120), (235, 188, 188, 110), (202, 226, 182, 120)])
        draw.rounded_rectangle((x, y, x + w, y + h), radius=4, fill=color, outline=(150, 150, 145, 120), width=1)


def generate_one(rng: random.Random, path: Path, label_path: Path, size: int, fonts: tuple[ImageFont.ImageFont, ImageFont.ImageFont]) -> None:
    image = make_background(rng, size).convert("RGBA")
    draw_distractors(rng, image)

    labels = []
    stamp_count = rng.choices([1, 2, 3], weights=[0.62, 0.30, 0.08], k=1)[0]
    for _ in range(stamp_count):
        w = rng.randint(110, 210)
        h = rng.randint(140, 250)
        cx = rng.randint(120, size - 120)
        cy = rng.randint(130, size - 130)
        angle = rng.uniform(-38, 38)
        stamp = make_stamp(rng, w, h, fonts)
        bbox = paste_rotated(image, stamp, (cx, cy), angle)
        labels.append(yolo_line(bbox, size))

    image = image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.0, 0.35)))
    path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=92)
    label_path.write_text("\n".join(labels) + "\n", encoding="utf-8")


def write_metadata(root: Path) -> None:
    (root / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {root.as_posix()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "names:",
                f"  0: {CLASS_NAME}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (root / "classes.txt").write_text(f"{CLASS_NAME}\n", encoding="utf-8")
    (root / "README.md").write_text(
        """# Stamp Object Detection Dataset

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
""",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic postage stamp detection dataset.")
    parser.add_argument("--out", type=Path, default=Path("dataset/stamp_detection"), help="Output dataset directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--size", type=int, default=640, help="Square image size.")
    parser.add_argument("--clean", action="store_true", help="Remove the output directory before generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    fonts = load_fonts()

    if args.clean and args.out.exists():
        shutil.rmtree(args.out)

    for split, count in SPLITS.items():
        for index in range(count):
            stem = f"stamp_{split}_{index:04d}"
            image_path = args.out / "images" / split / f"{stem}.jpg"
            label_path = args.out / "labels" / split / f"{stem}.txt"
            generate_one(rng, image_path, label_path, args.size, fonts)

    write_metadata(args.out)
    total = sum(SPLITS.values())
    print(f"Generated {total} images in {args.out}")


if __name__ == "__main__":
    main()
