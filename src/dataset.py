import torch
import random
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image

class DrywallSegDataset(Dataset):
    def __init__(self, dataset_name, prompt, processor,
                 split="train", max_samples=500, base_dir="data"):
        self.prompt    = prompt
        self.processor = processor
        self.samples   = []
        img_dir     = Path(f"{base_dir}/{dataset_name}/{split}/images")
        mask_dir    = Path(f"{base_dir}/{dataset_name}_masks/{split}")
        prompt_slug = prompt.replace(" ", "_")

        if not img_dir.exists():
            return

        for img_file in sorted(img_dir.iterdir()):
            if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue
            mask_file = mask_dir / f"{img_file.stem}__{prompt_slug}.png"
            if mask_file.exists():
                self.samples.append((img_file, mask_file))

        if len(self.samples) > max_samples:
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path).convert("L")
        mask  = mask.resize((352, 352), Image.NEAREST)
        mask_tensor = torch.tensor(np.array(mask), dtype=torch.float32) / 255.0
        inputs = self.processor(
            text=[self.prompt], images=[image],
            return_tensors="pt", padding="max_length",
            max_length=77, truncation=True
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        return inputs, mask_tensor
