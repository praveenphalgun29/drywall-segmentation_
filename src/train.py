import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, ConcatDataset
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from dataset import DrywallSegDataset
import random, numpy as np, time

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
model     = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")
model     = model.to(device)

for name, param in model.named_parameters():
    param.requires_grad = True if "decoder" in name else False

train_data = ConcatDataset([
    DrywallSegDataset("taping", "segment taping area", processor, "train", 500),
    DrywallSegDataset("cracks", "segment crack",       processor, "train", 500)
])
val_data = ConcatDataset([
    DrywallSegDataset("taping", "segment taping area", processor, "valid", 200),
    DrywallSegDataset("cracks", "segment crack",       processor, "valid", 200)
])
train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_data,   batch_size=8, shuffle=False)

criterion = nn.BCEWithLogitsLoss()
optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
scheduler = StepLR(optimizer, step_size=3, gamma=0.5)
EPOCHS    = 15
best_val  = float("inf")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for batch_inputs, batch_masks in train_loader:
        batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
        batch_masks  = batch_masks.to(device)
        optimizer.zero_grad()
        logits = model(**batch_inputs).logits
        target = nn.functional.interpolate(
            batch_masks.unsqueeze(1), size=logits.shape[-2:], mode="nearest"
        ).squeeze(1)
        loss = criterion(logits, target)
        loss.backward(); optimizer.step()
        train_loss += loss.item()
    model.eval(); val_loss = 0.0
    with torch.no_grad():
        for batch_inputs, batch_masks in val_loader:
            batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
            batch_masks  = batch_masks.to(device)
            logits = model(**batch_inputs).logits
            target = nn.functional.interpolate(
                batch_masks.unsqueeze(1), size=logits.shape[-2:], mode="nearest"
            ).squeeze(1)
            val_loss += criterion(logits, target).item()
    scheduler.step()
    avg_val = val_loss / len(val_loader)
    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train: {train_loss/len(train_loader):.4f} | Val: {avg_val:.4f}")
    if avg_val < best_val:
        best_val = avg_val
        torch.save(model.state_dict(), "clipseg_best.pt")
        print("Best model saved")
