import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HOME"] = "D:\\facultate\\huggingface_cache"

import re
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from peft import PeftModel

MODEL_ID = "D:\\facultate\\practica_lic\\paligemma\\local_paligemma"
TOKEN = ""
ADAPTER_DIR = "D:\\facultate\\practica_lic\\paligemma_finetuned\\checkpoint-856"

image_path = r"D:\\facultate\\proiecte_bune\\segmentare_semantica\\leftImg8bit_trainvaltest\\leftImg8bit\\test\\bonn\\bonn_000041_000019_leftImg8bit.png"
#image_path = r"D:\\facultate\\proiecte_bune\\segmentare_semantica\\leftImg8bit_trainvaltest\\leftImg8bit\\test\\bonn\\bonn_000045_000019_leftImg8bit.png"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Incarcare")
processor = AutoProcessor.from_pretrained(MODEL_ID, token=TOKEN, local_files_only=True)

model = PaliGemmaForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    token=TOKEN,
    local_files_only=True,
).to(device)

print("Adaptorii fine-tuned")
model = PeftModel.from_pretrained(model, ADAPTER_DIR)
model.eval()

if os.path.exists(image_path):
    pil_image = Image.open(image_path).convert("RGB")
else:
    print(f"Imaginea nu e la calea: {image_path}")
    exit()

prompt = ("<image> detect traffic sign")

inputs = processor(text=prompt, images=pil_image, return_tensors="pt").to(device)
input_len = inputs["input_ids"].shape[-1]

print(f"Inferenta pentru: '{prompt}'...")
with torch.inference_mode():
    # outputs = model.generate(
    #     **inputs,
    #     max_new_tokens=100,
    #     do_sample=False,
    # )

    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
        repetition_penalty=1.3,
        no_repeat_ngram_size=8,
    )


generated_tokens = outputs[0][input_len:]
output_text = processor.decode(generated_tokens, skip_special_tokens=True)

print("\n--- REZULTAT GENERAT DE MODEL ---")
print(output_text)

def decode_loc_tokens(text, img_w, img_h):
    locs = re.findall(r"<loc(\d{4})>", text)
    locs = [int(x) for x in locs]
    boxes = []
    for i in range(0, len(locs) - 3, 4):
        y0, x0, y1, x1 = locs[i : i + 4]
        boxes.append({
            'box': (x0 / 1023 * img_w, y0 / 1023 * img_h, x1 / 1023 * img_w, y1 / 1023 * img_h),
            'label': 'object'
        })
    return boxes



boxes_data = decode_loc_tokens(output_text, pil_image.width, pil_image.height)

if not boxes_data:
    print("Modelul nu a detectat niciun obiect sau formatul de ieșire este gresit.")
def compute_iou(box1, box2):
    # box = (xmin, ymin, xmax, ymax)
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0:
        return 0.0

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def apply_nms(boxes, iou_threshold=0.5):
    """Filtrează box-urile suprapuse pe baza pragului de IoU."""
    if not boxes:
        return []

    filtered_boxes = []
    while boxes:
        current = boxes.pop(0)
        filtered_boxes.append(current)
        boxes = [
            b
            for b in boxes
            if compute_iou(current["box"], b["box"]) < iou_threshold
        ]

    return filtered_boxes

boxes_data = apply_nms(boxes_data, iou_threshold=0.4)


plt.figure(figsize=(12, 8))
plt.imshow(pil_image)
plt.axis('off')
plt.title(f"Detecții cu modelul fin-tuned | Prompt: '{prompt}'", fontsize=15)

ax = plt.gca()
for item in boxes_data:
    xmin, ymin, xmax, ymax = item['box']
    width = xmax - xmin
    height = ymax - ymin

    rect = patches.Rectangle((xmin, ymin), width, height,
                             linewidth=2, edgecolor='red', facecolor='none')
    ax.add_patch(rect)


print(f"Se afișează imaginea cu {len(boxes_data)} detecții în fereastra Matplotlib...")

plt.show()
