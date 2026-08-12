import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HOME"] = "D:\\facultate\\huggingface_cache"

import json
import random
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset

IMG_ROOT = r"D:\facultate\An3\An3_sem2\segmentare_semantica\leftImg8bit_trainvaltest\leftImg8bit"
GT_ROOT = r"D:\facultate\An3\An3_sem2\segmentare_semantica\gtFine_trainvaltest\gtFine"

THING_CLASSES = [
    "person", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign"
]

IGNORE_LABELS = {
    "ego vehicle", "rectification border", "out of roi",
    "static", "dynamic", "license plate", "ground", "unlabeled"
}

# --- VQ-VAE pentru segmentare (big_vision, TensorFlow) ---
# Se incarca o singura data, lazy, doar daca tasks include "segment"
# (ca sa nu forteze dependinta de TensorFlow cand faci doar caption/detect).
_vqvae_checkpoint = None


def _get_vqvae_checkpoint():
    global _vqvae_checkpoint
    if _vqvae_checkpoint is None:
        from big_vision.pp.proj.paligemma.segmentation import get_checkpoint
        _vqvae_checkpoint = get_checkpoint(model="oi")
    return _vqvae_checkpoint


def mask_to_seg_tokens(mask_64x64):
    """
    mask_64x64: numpy array binar (0/1), shape (64, 64) -- masca deja
    decupata la bounding box si redimensionata.
    Returneaza un string de forma "<seg013><seg087>...<seg042>" (16 tokeni).
    """
    from big_vision.pp.proj.paligemma.segmentation import encode_to_codebook_indices
    import tensorflow as tf

    checkpoint = _get_vqvae_checkpoint()
    mask_tf = tf.constant(mask_64x64[None, ..., None], dtype=tf.float32)
    codes = encode_to_codebook_indices(mask_tf, checkpoint)  # shape (1, 16)
    codes = codes.numpy()[0]
    return "".join(f"<seg{int(c):03d}>" for c in codes)


def polygon_to_mask(polygon, img_w, img_h):
    """Rasterizeaza un poligon (lista de puncte [x,y]) intr-o masca binara PIL."""
    mask_img = Image.new("L", (img_w, img_h), 0)
    draw = ImageDraw.Draw(mask_img)
    draw.polygon([tuple(p) for p in polygon], fill=1)
    return mask_img


def polygon_to_bbox(polygon):
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def bbox_to_loc_tokens(xmin, ymin, xmax, ymax, img_w, img_h):
    y0 = int(round(ymin / img_h * 1023))
    x0 = int(round(xmin / img_w * 1023))
    y1 = int(round(ymax / img_h * 1023))
    x1 = int(round(xmax / img_w * 1023))
    return f"<loc{y0:04d}><loc{x0:04d}><loc{y1:04d}><loc{x1:04d}>"


def build_detection_target(objects, img_w, img_h, class_name):
    parts = []
    for poly in objects:
        xmin, ymin, xmax, ymax = polygon_to_bbox(poly)
        loc = bbox_to_loc_tokens(xmin, ymin, xmax, ymax, img_w, img_h)
        parts.append(f"{loc} {class_name}")
    return " ; ".join(parts)


def build_segmentation_target(objects, img_w, img_h, class_name):
    """
    Pentru fiecare instanta (poligon) din aceasta clasa: bbox + masca decupata
    si redimensionata la 64x64, encodata in 16 tokeni <seg>.
    """
    parts = []
    for poly in objects:
        xmin, ymin, xmax, ymax = polygon_to_bbox(poly)
        xmin_i, ymin_i = int(max(0, xmin)), int(max(0, ymin))
        xmax_i, ymax_i = int(min(img_w, xmax)), int(min(img_h, ymax))
        if xmax_i <= xmin_i or ymax_i <= ymin_i:
            continue  # bbox degenerat, sarim instanta

        full_mask = polygon_to_mask(poly, img_w, img_h)
        cropped = full_mask.crop((xmin_i, ymin_i, xmax_i, ymax_i))
        cropped = cropped.resize((64, 64), Image.NEAREST)
        mask_np = np.array(cropped, dtype=np.float32)

        loc = bbox_to_loc_tokens(xmin, ymin, xmax, ymax, img_w, img_h)
        seg = mask_to_seg_tokens(mask_np)
        parts.append(f"{loc}{seg} {class_name}")
    return " ; ".join(parts)


def build_caption_target(class_counts):
    fragments = []
    for cls, count in class_counts.items():
        if cls in THING_CLASSES and count > 0:
            noun = cls if count == 1 else cls + "s"
            fragments.append(f"{count} {noun}")
    scene_parts = ["road", "sidewalk", "building", "sky"]
    present_scene = [s for s in scene_parts if class_counts.get(s, 0) > 0]

    caption = "a street scene"
    if fragments:
        caption += " with " + ", ".join(fragments)
    if present_scene:
        caption += ", " + ", ".join(present_scene)
    return caption + "."


def parse_polygons_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    img_w = data["imgWidth"]
    img_h = data["imgHeight"]

    by_class = {}
    counts = {}
    for obj in data["objects"]:
        label = obj["label"]
        if label in IGNORE_LABELS:
            continue
        counts[label] = counts.get(label, 0) + 1
        if label in THING_CLASSES:
            by_class.setdefault(label, []).append(obj["polygon"])
    return img_w, img_h, by_class, counts


class CityscapesVLMDataset(Dataset):
    """
    caption + detectie + segmentare de instanta.
    tasks: subset din ("caption", "detect", "segment")
    """

    def __init__(self, split="train", processor=None, max_images=None,
                 tasks=("caption", "detect"), max_target_chars=2000,
                 max_seg_target_chars=6000):
        self.processor = processor
        self.samples = []
        self.max_target_chars = max_target_chars
        self.max_seg_target_chars = max_seg_target_chars
        self.skipped_long = 0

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
                json_path = os.path.join(gt_city_dir, base + "_gtFine_polygons.json")
                if not os.path.exists(json_path):
                    continue

                img_w, img_h, by_class, counts = parse_polygons_json(json_path)

                if "caption" in tasks:
                    caption = build_caption_target(counts)
                    self.samples.append({"image_path": img_path,
                                         "prompt": "<image>caption en",
                                         "target": caption,
                                         })

                if "detect" in tasks and by_class:
                    classes_present = list(by_class.keys())
                    prompt = "<image> detect " + " ; ".join(classes_present)
                    target = " ; ".join(
                        build_detection_target(polys, img_w, img_h, cls)
                        for cls, polys in by_class.items()
                    )
                    if len(target) > self.max_target_chars:
                        self.skipped_long += 1
                    else:
                        self.samples.append({
                            "image_path": img_path,
                            "prompt": prompt,
                            "target": target,
                        })

                if "segment" in tasks and by_class:
                    classes_present = list(by_class.keys())
                    prompt = "<image> segment " + " ; ".join(classes_present)
                    target = " ; ".join(
                        build_segmentation_target(polys, img_w, img_h, cls)
                        for cls, polys in by_class.items()
                    )
                    if len(target) > self.max_seg_target_chars:
                        self.skipped_long += 1
                    elif target:
                        self.samples.append({
                            "image_path": img_path,
                            "prompt": prompt,
                            "target": target,
                        })

                n_seen += 1
                if max_images and n_seen >= max_images:
                    break
            if max_images and n_seen >= max_images:
                break

        if self.skipped_long:
            print(f"[CityscapesVLMDataset] Sarite {self.skipped_long} exemple "
                  f"cu target prea lung (scene prea aglomerate).")

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        image = Image.open(item["image_path"]).convert("RGB")
        return {
            "image": image,
            "prompt": item["prompt"],
            "target": item["target"],
        }


def make_fn(processor, max_length=1024):
    def fn(batch):
        images = [b["image"] for b in batch]
        prompts = [b["prompt"] for b in batch]
        targets = [b["target"] for b in batch]

        model_inputs = processor(text=prompts,
                                 images=images,
                                 suffix=targets,
                                 return_tensors="pt",
                                 padding="longest",
                                 truncation="only_second",
                                 max_length=max_length
                                 )
        return model_inputs

    return fn


if __name__ == "__main__":
    print("Test rapid: caption + detect + segment, pe 2 imagini")
    dataset = CityscapesVLMDataset(
        split="train",
        max_images=2,
        tasks=("caption", "detect", "segment"),
    )
    print(f"Numar total de exemple generate: {len(dataset)}")
    for i in range(min(6, len(dataset))):
        sample = dataset[i]
        print(f"\nExemplu {i}")
        print("Prompt:", sample["prompt"])
        print("Target (primele 300 caractere):", sample["target"][:300])