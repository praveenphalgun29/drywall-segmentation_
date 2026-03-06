import os
import cv2
import numpy as np
from pathlib import Path

def bbox_to_mask(image_path, label_path, output_path):
    """Convert a YOLOv8 bounding box label to a binary segmentation mask."""
    img = cv2.imread(str(image_path))
    if img is None:
        return False
    h, w = img.shape[:2]

    # Black canvas — same size as image
    mask = np.zeros((h, w), dtype=np.uint8)

    if label_path.exists():
        with open(label_path, "r") as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                _, x_c, y_c, bw, bh = map(float, parts[:5])

                # Convert normalized coords to pixel coords
                x1 = int((x_c - bw / 2) * w)
                y1 = int((y_c - bh / 2) * h)
                x2 = int((x_c + bw / 2) * w)
                y2 = int((y_c + bh / 2) * h)

                # Fill rectangle with white (255)
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    cv2.imwrite(str(output_path), mask)
    return True


def process_dataset(dataset_name, prompt_text):
    """Process all splits of a dataset and generate masks."""
    base = Path(f"/content/data/{dataset_name}")
    mask_base = Path(f"/content/data/{dataset_name}_masks")

    total = 0
    for split in ["train", "valid", "test"]:
        img_dir = base / split / "images"
        lbl_dir = base / split / "labels"
        out_dir = mask_base / split

        if not img_dir.exists():
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        for img_file in img_dir.iterdir():
            if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue

            label_file = lbl_dir / (img_file.stem + ".txt")
            # Filename format: imageid__prompt.png
            prompt_slug = prompt_text.replace(" ", "_")
            out_file = out_dir / f"{img_file.stem}__{prompt_slug}.png"

            bbox_to_mask(img_file, label_file, out_file)
            total += 1

    print(f"{dataset_name}: {total} masks generated ")


# Process both datasets
process_dataset("taping", "segment taping area")
process_dataset("cracks", "segment crack")
