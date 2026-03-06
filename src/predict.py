def generate_masks(dataset_name, prompt, split="valid"):
    img_dir  = Path(f"/content/data/{dataset_name}/{split}/images")
    out_dir  = output_dir / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        print(f"Skipping {dataset_name}/{split} — not found")
        return

    image_files = sorted([f for f in img_dir.iterdir()
                          if f.suffix.lower() in [".jpg", ".jpeg", ".png"]])

    inference_times = []
    prompt_slug = prompt.replace(" ", "_")

    for img_file in image_files:
        image = Image.open(img_file).convert("RGB")
        orig_w, orig_h = image.size

        # Time each inference
        t0 = time.time()

        inputs = processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
            padding="max_length",
            max_length=77,
            truncation=True
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        # Convert logits to binary mask
        logits = outputs.logits[0]
        pred   = torch.sigmoid(logits).cpu().numpy()

        # Resize back to original image size
        pred_resized = cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Threshold at 0.5 to binary {0, 255}
        binary_mask = (pred_resized >= 0.5).astype(np.uint8) * 255

        inference_times.append(time.time() - t0)

        # Save with required filename format: imageid__prompt.png
        out_path = out_dir / f"{img_file.stem}__{prompt_slug}.png"
        cv2.imwrite(str(out_path), binary_mask)

    avg_time = np.mean(inference_times)
    print(f"{dataset_name}/{split}: {len(image_files)} masks saved | "
          f"Avg inference time: {avg_time*1000:.1f}ms/image ")
    return avg_time

# Generate for both datasets
t1 = generate_masks("taping", "segment taping area", split="valid")
t2 = generate_masks("cracks", "segment crack",        split="valid")

print(f"\nAll prediction masks saved to /content/outputs/masks/ ")
print(f" Avg inference time: taping={t1*1000:.1f}ms | cracks={t2*1000:.1f}ms")
