import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HOME"] = "D:\\facultate\\huggingface_cache"

import re
import time
import torch
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from peft import PeftModel

from segformer_plusplus.build_model import create_model

# --- Cai de configurat ---
PALIGEMMA_BASE = "google/paligemma-3b-pt-224"
PALIGEMMA_ADAPTER_DIR = "D:\\facultate\\practica_lic\\paligemma_funetuned\\checkpoint-856"
SEGFORMER_PLUSPLUS_CHECKPOINT = "D:\\facultate\\practica_lic\\segformer_plusplus_cityscapes\\epoch_30.pth"  # ajusteaza la ultimul checkpoint
IMAGE_PATH = r"D:\\facultate\\proiecte_bune\\segmentare_semantica\\leftImg8bit_trainvaltest\\leftImg8bit\\test\\bonn\\bonn_000041_000019_leftImg8bit.png"


CLASS_NAME = "car"
NUM_LABELS = 19

CLASS_NAME_TO_TRAINID = {
    "road": 0, "sidewalk": 1, "building": 2, "wall": 3, "fence": 4,
    "pole": 5, "traffic light": 6, "traffic sign": 7, "vegetation": 8,
    "terrain": 9, "sky": 10, "person": 11, "rider": 12, "car": 13,
    "truck": 14, "bus": 15, "train": 16, "motorcycle": 17, "bicycle": 18,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Incarcare PaliGemma ---
print("Se incarca PaliGemma...")
processor = AutoProcessor.from_pretrained(PALIGEMMA_BASE, local_files_only=True)
base_model = PaliGemmaForConditionalGeneration.from_pretrained(
    PALIGEMMA_BASE, torch_dtype=torch.bfloat16, local_files_only=True
).to(device)
paligemma = PeftModel.from_pretrained(base_model, PALIGEMMA_ADAPTER_DIR).to(device)
paligemma.eval()

# --- Incarcare SegFormer++ ---
print("Se incarca SegFormer++...")
segformer_pp = create_model(
    backbone="b0",
    tome_strategy="bsm_hq",
    out_channels=NUM_LABELS,
    pretrained=False,  # incarcam greutatile noastre, nu cele ImageNet
).to(device)
checkpoint = torch.load(SEGFORMER_PLUSPLUS_CHECKPOINT, map_location=device)
segformer_pp.load_state_dict(checkpoint["model_state_dict"])
segformer_pp.eval()

# --- Imaginea de test ---
pil_image = Image.open(IMAGE_PATH).convert("RGB")
img_w, img_h = pil_image.size


def decode_loc_tokens(text, img_w, img_h):
    locs = re.findall(r"<loc(\d{4})>", text)
    locs = [int(x) for x in locs]
    boxes = []
    for i in range(0, len(locs) - 3, 4):
        y0, x0, y1, x1 = locs[i:i + 4]
        boxes.append((
            x0 / 1023 * img_w, y0 / 1023 * img_h,
            x1 / 1023 * img_w, y1 / 1023 * img_h,
        ))
    return boxes


# --- Pasul 1: PaliGemma detecteaza bbox-ul ---
print(f"Rulez PaliGemma pentru clasa '{CLASS_NAME}'...")
prompt = f"<image> detect {CLASS_NAME}"
inputs = processor(text=prompt, images=pil_image, return_tensors="pt").to(device)
input_len = inputs["input_ids"].shape[-1]

with torch.inference_mode():
    outputs = paligemma.generate(
        **inputs, max_new_tokens=100, do_sample=False,
        repetition_penalty=1.3, no_repeat_ngram_size=8,
    )

generated_tokens = outputs[0][input_len:]
output_text = processor.decode(generated_tokens, skip_special_tokens=True)
print("Output brut PaliGemma:", output_text)

boxes = decode_loc_tokens(output_text, img_w, img_h)
if not boxes:
    print(f"PaliGemma nu a detectat nicio instanta de '{CLASS_NAME}'. Opresc aici.")
    exit()

bbox = boxes[0]
xmin, ymin, xmax, ymax = bbox
print(f"Bbox gasit: ({xmin:.0f}, {ymin:.0f}, {xmax:.0f}, {ymax:.0f})")

# --- Pasul 2: SegFormer++ segmenteaza toata imaginea ---
print("Rulez SegFormer++ pentru segmentare semantica...")
resize_h, resize_w = 512, 1024
img_resized = pil_image.resize((resize_w, resize_h), Image.BILINEAR)
img_arr = np.array(img_resized, dtype=np.float32) / 255.0
img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1).unsqueeze(0).to(device)

t0 = time.time()
with torch.no_grad():
    seg_logits = segformer_pp(img_tensor)  # posibil rezolutie redusa fata de input
    seg_logits = F.interpolate(seg_logits, size=(img_h, img_w), mode="bilinear", align_corners=False)
    seg_map = seg_logits.argmax(dim=1)[0].cpu().numpy()
t1 = time.time()
print(f"Timp inferenta SegFormer++: {(t1 - t0)*1000:.1f} ms")

# --- Pasul 3: combinam -- masca doar in interiorul bbox-ului ---
target_id = CLASS_NAME_TO_TRAINID.get(CLASS_NAME)
mask_full = (seg_map == target_id).astype(np.uint8)

mask_in_bbox = np.zeros_like(mask_full)
x0, y0, x1, y1 = int(xmin), int(ymin), int(xmax), int(ymax)
mask_in_bbox[y0:y1, x0:x1] = mask_full[y0:y1, x0:x1]

# --- Vizualizare ---
fig, ax = plt.subplots(figsize=(12, 8))
ax.imshow(pil_image)

overlay = np.zeros((img_h, img_w, 4))
overlay[mask_in_bbox == 1] = [1, 0, 0, 0.45]
ax.imshow(overlay)

rect = patches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                         linewidth=2, edgecolor="lime", facecolor="none")
ax.add_patch(rect)
ax.text(xmin, ymin - 8, CLASS_NAME, color="lime", fontsize=14, weight="bold")

ax.axis("off")
ax.set_title(f"PaliGemma (bbox) + SegFormer++ (masca) | clasa: {CLASS_NAME}")
plt.tight_layout()
plt.show()