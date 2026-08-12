import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import glob
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from segformer_plusplus.build_model import create_model

IMG_ROOT = r"D:\facultate\proiecte_bune\segmentare_semantica\leftImg8bit_trainvaltest\leftImg8bit"
GT_ROOT = r"D:\facultate\proiecte_bune\segmentare_semantica\gtFine_trainvaltest\gtFine"
OUTPUT_DIR = "D:\\facultate\\practica_lic\\segformer_plusplus_cityscapes"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_LABELS = 19
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CityscapesSegDatasetRaw(Dataset):
    def __init__(self, split, max_images=None, resize_to=(512, 1024)):
        self.resize_to = resize_to  # (H, W)
        self.samples = []

        img_split_dir = os.path.join(IMG_ROOT, split)
        gt_split_dir = os.path.join(GT_ROOT, split)

        cities = sorted(os.listdir(img_split_dir))
        n_seen = 0
        for city in cities:
            img_city_dir = os.path.join(img_split_dir, city)
            gt_city_dir = os.path.join(gt_split_dir, city)
            for fname in sorted(os.listdir(img_city_dir)):
                if not fname.endswith("_leftImg8bit.png"):
                    continue
                base = fname.replace("_leftImg8bit.png", "")
                img_path = os.path.join(img_city_dir, fname)
                label_path = os.path.join(gt_city_dir, base + "_gtFine_labelTrainIds.png")
                if not os.path.exists(label_path):
                    continue
                self.samples.append((img_path, label_path))
                n_seen += 1
                if max_images and n_seen >= max_images:
                    break
            if max_images and n_seen >= max_images:
                break

        print(f"[CityscapesSegDatasetRaw] {len(self.samples)} exemple pentru split={split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB").resize(
            (self.resize_to[1], self.resize_to[0]), Image.BILINEAR
        )
        label = Image.open(label_path).resize(
            (self.resize_to[1], self.resize_to[0]), Image.NEAREST
        )

        img_arr = np.array(image, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1)  # (C, H, W)

        label_arr = np.array(label, dtype=np.int64)
        label_tensor = torch.from_numpy(label_arr)  # (H, W)

        return img_tensor, label_tensor


train_dataset = CityscapesSegDatasetRaw(split="train", max_images=600)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)

model = create_model(
    backbone="b0",
    tome_strategy="bsm_hq",
    out_channels=NUM_LABELS,
    pretrained=True,
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5)
num_epochs = 30


def find_latest_checkpoint(output_dir):
    checkpoints = glob.glob(os.path.join(output_dir, "epoch_*.pth"))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda p: int(p.split("_")[-1].split(".")[0]))
    return checkpoints[-1]


start_epoch = 0
resume_path = find_latest_checkpoint(OUTPUT_DIR)
if resume_path:
    print(f"Checkpoint gasit, reiau de la: {resume_path}")
    checkpoint = torch.load(resume_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
else:
    print("Niciun checkpoint gasit, pornesc de la zero.")

if __name__ == "__main__":
    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        for step, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)  # (B, num_classes, H', W') -- posibil rezolutie redusa
            outputs = F.interpolate(outputs, size=labels.shape[-2:], mode="bilinear", align_corners=False)

            loss = F.cross_entropy(outputs, labels, ignore_index=255)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if step % 10 == 0:
                print(f"Epoca {epoch+1}/{num_epochs} | Pas {step}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_loss = running_loss / len(train_loader)
        print(f"--- Epoca {epoch+1} terminata. Loss mediu: {avg_loss:.4f} ---")

        # checkpoint dupa fiecare epoca, ca sa poti relua daca se opreste
        checkpoint_path = os.path.join(OUTPUT_DIR, f"epoch_{epoch+1}.pth")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_loss,
        }, checkpoint_path)
        print(f"Checkpoint salvat: {checkpoint_path}")

    print("Antrenare SegFormer++ terminata.")