# Prompted Segmentation for Drywall QA

Text-conditioned binary segmentation using CLIPSeg for drywall quality inspection.
Given an image and a natural-language prompt, the model produces a binary mask
highlighting the defect region.

---

## Goal
Fine-tune a text-conditioned segmentation model so that, given an image and a
natural-language prompt, it produces a binary mask for:
- `"segment taping area"` → drywall seams and joint tape
- `"segment crack"` → wall surface cracks

---

## Datasets

| Dataset | Source | Version | Total Images |
|---|---|---|---|
| Taping Area | [drywall-join-detect](https://universe.roboflow.com/objectdetect-pu6rn/drywall-join-detect) | v2 | 1022 |
| Cracks | [cracks_data](https://app.roboflow.com/objdetect-y6myx/cracks_data) | v1 | 5369 |

### Data Split Counts

| Dataset | Train | Valid | Test |
|---|---|---|---|
| Taping Area | 820 | 202 | 0 |
| Cracks | 5164 | 201 | 4 |

> **Note:** Both datasets use bounding box annotations (object detection format).
> Ground-truth binary segmentation masks were derived by filling bounding boxes
> with white (255) on a black (0) canvas.
> Original crack dataset (fyp-ny1jt/cracks-3ii36) had no downloadable version;
> a forked equivalent dataset was used instead.

---

## Model & Approach

- **Model:** CLIPSeg (`CIDAS/clipseg-rd64-refined`)
- **Approach:** Fine-tuned decoder only — 1.1M of 150.7M parameters trainable
- **Loss:** Binary Cross Entropy with Logits (BCEWithLogitsLoss)
- **Optimizer:** AdamW, lr=1e-4
- **Scheduler:** StepLR (step_size=3, gamma=0.5)
- **Epochs:** 15
- **Batch size:** 8
- **Training samples used:** 500 taping + 500 cracks = 1000 total
- **Validation samples used:** 202 taping + 201 cracks = 403 total
- **Random seed:** `42` (set for Python, NumPy, and PyTorch)
- **Training environment:** Google Colab, NVIDIA T4 GPU

---

## Results

| Dataset | Prompt | Images Evaluated | mIoU | Dice Score |
|---|---|---|---|---|
| Taping Area | segment taping area | 202 | 0.5041 (50.4%) | 0.6484 (64.8%) |
| Cracks | segment crack | 201 | 0.1801 (18.0%) | 0.2529 (25.3%) |
| **Average** | | 403 | **0.3421** | **0.4507** |

---

## Prediction Mask Format

- Format: PNG, single-channel, pixel values {0, 255}
- Size: same spatial dimensions as source image
- Filename: `{image_id}__{prompt_slug}.png`
- Example: `123__segment_crack.png`

---

## Runtime & Footprint

| Metric | Value |
|---|---|
| Total training time | 19.2 minutes |
| Avg inference time - taping | 48.4 ms/image |
| Avg inference time - cracks | 48.5 ms/image |
| Model total parameters | 150.7M |
| Trainable parameters (decoder) | 1.1M |
| Best validation loss | 0.3346 |
| Random seed | 42 |

---

## Failure Cases

- **Crack mIoU is low (18%)** because bounding box GT masks are large rectangles
  while CLIPSeg produces blob-shaped predictions for thin crack lines - causing
  low IoU overlap even when the model visually finds the correct crack region.
- **Possible solutions:** Use pixel-level annotation tools (CVAT, Labelme) or
  SAM-guided mask refinement for tighter GT masks around thin crack structures.

---

## Project Structure

```
drywall-segmentation/
├── src/
│   ├── download_data.py
│   ├── preprocess.py
│   ├── dataset.py
│   ├── train.py
│   ├── predict.py
│   └── evaluate.py
├── notebooks/
│   └── Drywall_Segmentation_CLIPSeg.ipynb
├── outputs/
│   └── visuals/
│       ├── taping_results.png
│       └── cracks_results.png
├── report  
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Roboflow API key
```bash
echo "ROBOFLOW_API_KEY=your_key_here" > .env
```

### 3. Run full pipeline
```bash
python src/download_data.py   # Download datasets
python src/preprocess.py      # Generate GT masks
python src/train.py           # Fine-tune CLIPSeg
python src/predict.py         # Generate prediction masks
python src/evaluate.py        # Compute mIoU and Dice
```

