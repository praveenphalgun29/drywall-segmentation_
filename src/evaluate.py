from pathlib import Path
import numpy as np
import cv2

def compute_metrics(dataset_name, prompt, split="valid"):
    prompt_slug  = prompt.replace(" ", "_")
    gt_mask_dir  = Path(f"/content/data/{dataset_name}_masks/{split}")
    pred_mask_dir = Path(f"/content/outputs/masks/{dataset_name}")

    iou_scores  = []
    dice_scores = []
    skipped     = 0

    for pred_file in sorted(pred_mask_dir.iterdir()):
        if not pred_file.name.endswith(".png"):
            continue

        # Match predicted mask to GT mask by stem
        img_stem  = pred_file.stem.replace(f"__{prompt_slug}", "")
        gt_file   = gt_mask_dir / f"{img_stem}__{prompt_slug}.png"

        if not gt_file.exists():
            skipped += 1
            continue

        pred = cv2.imread(str(pred_file), cv2.IMREAD_GRAYSCALE)
        gt   = cv2.imread(str(gt_file),   cv2.IMREAD_GRAYSCALE)

        if pred is None or gt is None:
            skipped += 1
            continue

        # Resize pred to match GT size if needed
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Binarize
        pred_bin = (pred >= 128).astype(np.uint8)
        gt_bin   = (gt   >= 128).astype(np.uint8)

        # Compute IoU
        intersection = np.logical_and(pred_bin, gt_bin).sum()
        union        = np.logical_or(pred_bin,  gt_bin).sum()
        iou          = intersection / union if union > 0 else 0.0

        # Compute Dice
        dice = (2 * intersection) / (pred_bin.sum() + gt_bin.sum()) if (pred_bin.sum() + gt_bin.sum()) > 0 else 0.0

        iou_scores.append(iou)
        dice_scores.append(dice)

    miou      = np.mean(iou_scores)
    mean_dice = np.mean(dice_scores)

    print(f"\n{'='*45}")
    print(f"  Dataset  : {dataset_name}")
    print(f"  Prompt   : '{prompt}'")
    print(f"  Images   : {len(iou_scores)} evaluated, {skipped} skipped")
    print(f"  mIoU     : {miou:.4f}  ({miou*100:.1f}%)")
    print(f"  Dice     : {mean_dice:.4f}  ({mean_dice*100:.1f}%)")
    print(f"{'='*45}")

    return miou, mean_dice

# Evaluate both datasets
miou_tap,  dice_tap  = compute_metrics("taping", "segment taping area", split="valid")
miou_crak, dice_crak = compute_metrics("cracks",  "segment crack",       split="valid")

print(f"\nFINAL RESULTS TABLE")
print(f"{'Dataset':<20} {'mIoU':>10} {'Dice':>10}")
print(f"{'-'*42}")
print(f"{'Taping Area':<20} {miou_tap:>10.4f} {dice_tap:>10.4f}")
print(f"{'Cracks':<20} {miou_crak:>10.4f} {dice_crak:>10.4f}")
print(f"{'Average':<20} {(miou_tap+miou_crak)/2:>10.4f} {(dice_tap+dice_crak)/2:>10.4f}")
