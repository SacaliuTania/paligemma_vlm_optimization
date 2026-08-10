import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HOME"] = "D:\\facultate\\huggingface_cache"

import json
import random
from PIL import Image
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


def polygon_to_bbox(polygon):
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def bbox_to_loc_tokens(xmin, ymin, xmax, ymax, img_w, img_h):
    # PaliGemma: ordinea e y_min, x_min, y_max, x_max, normalizat pe 1024 bins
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
    caption + detection
    fiecare item este un dictionar de forma {image_path, prompt, target}.
    """

    def __init__(self, split="train", processor=None, max_images=None,
                 tasks=("caption", "detect"), max_target_chars=2000):

        self.processor = processor
        self.samples = []
        self.max_target_chars = max_target_chars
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
                        # scena prea aglomerata (multe obiecte) -> target foarte
                        # lung -> pas de antrenare mult mai lent decat media.
                        # Sarim exemplul, dar imaginea conteaza in continuare la
                        # n_seen / max_images, ca sa nu schimbam volumul global.
                        self.skipped_long += 1
                    else:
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
            print(f"[CityscapesVLMDataset] Sarite {self.skipped_long} exemple de detectie "
                  f"cu target > {self.max_target_chars} caractere (scene prea aglomerate).")

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        image = Image.open(item["image_path"]).convert("RGB")
        return{
            "image": image,
            "prompt": item["prompt"],
            "target": item["target"],
        }

def make_fn(processor, max_length = 1024):
    def fn(batch):
        images = [b["image"] for b in batch]
        prompts = [b["prompt"] for b in batch]
        targets = [b["target"] for b in batch]

        model_inputs = processor(text = prompts,
                                 images = images,
                                 suffix = targets,
                                 return_tensors = "pt",
                                 padding = "longest",
                                 truncation = "only_second",
                                 max_length = max_length
                                 )

        return model_inputs

    return fn


if __name__ == "__main__":
    dataset = CityscapesVLMDataset(
        split="train",
        max_images=2,          # doar 2 imagini, ca sa vezi rapid
        tasks=("caption", "detect"),
    )

    print(f"Numar total de exemple generate: {len(dataset)}")

    for i in range(min(5, len(dataset))):
        sample = dataset[i]
        print(f"Exemplu {i}")
        print("Prompt:", sample["prompt"])
        print("Target:", sample["target"])
        print("Imagine:", sample["image"].size)  # (width, height)

    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(
        "google/paligemma-3b-pt-224",
        token=os.environ.get("HF_TOKEN"),
        local_files_only=True,
    )

    full_dataset = CityscapesVLMDataset(
        split="train",
        max_images=1000,
        tasks=("caption", "detect"),
    )

    token_lengths = []
    for s in full_dataset.samples:
        n_tokens = len(processor.tokenizer(s["target"])["input_ids"])
        token_lengths.append(n_tokens)

    token_lengths.sort()
    print(f"\nNumar total exemple (max_images=1000): {len(full_dataset)}")
    print(f"Lungime target (tokeni) - min: {token_lengths[0]}, "
          f"median: {token_lengths[len(token_lengths)//2]}, "
          f"max: {token_lengths[-1]}")
    n_over = sum(1 for t in token_lengths if t > 800)
    print(f"Exemple cu target > 800 tokeni (risc de trunchiere cu max_length=1024): {n_over}")