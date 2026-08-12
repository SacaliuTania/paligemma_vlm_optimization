import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HOME"] = "D:\\facultate\\huggingface_cache"

import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import (SegformerForSemanticSegmentation, SegformerImageProcessor,
                          TrainingArguments, Trainer, TrainerCallback)
import evaluate

IMG_ROOT = r"D:\facultate\proiecte_bune\segmentare_semantica\leftImg8bit_trainvaltest\leftImg8bit"
GT_ROOT = r"D:\facultate\proiecte_bune\segmentare_semantica\gtFine_trainvaltest\gtFine"
OUTPUT_DIR = "D:\\facultate\\practica_lic\\segformer_cityscapes"

MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
NUM_LABELS = 19

class CityscapesSegDataset(Dataset):
    def __init__(self, split, image_processor, max_images=None):
        self.image_processor = image_processor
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

        if len(self.samples) == 0:
            raise RuntimeError(
                "Nu am gasit niciun fisier *_gtFine_labelTrainIds.png. "
                "Trebuie generate intai cu cityscapesscripts (vezi comentariul din script)."
            )
        print(f"[CityscapesSegDataset] {len(self.samples)} exemple gasite pentru split={split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        label = Image.open(label_path)  # grayscale, valori 0-18 + 255 (ignore)

        encoded = self.image_processor(image, label, return_tensors="pt")
        # image_processor intoarce batch dim -- o scoatem, Trainer-ul reface batch-ul
        return {
            "pixel_values": encoded["pixel_values"][0],
            "labels": encoded["labels"][0],
        }


image_processor = SegformerImageProcessor(
    do_resize=True,
    size={"height": 512, "width": 1024},
    do_normalize=True,
)

train_dataset = CityscapesSegDataset(
    split="train",
    image_processor=image_processor,
    max_images=600,   # ajusteaza dupa timpul disponibil, la fel ca la PaliGemma
)

model = SegformerForSemanticSegmentation.from_pretrained(
    MODEL_ID,
    num_labels=NUM_LABELS,
    ignore_mismatched_sizes=True,  # capul de clasificare are alt nr de clase decat ADE20K
)

metric = evaluate.load("mean_iou")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    logits_tensor = torch.from_numpy(logits)
    logits_tensor = torch.nn.functional.interpolate(
        logits_tensor, size=labels.shape[-2:], mode="bilinear", align_corners=False
    )
    preds = logits_tensor.argmax(dim=1).numpy()
    result = metric.compute(
        predictions=preds, references=labels,
        num_labels=NUM_LABELS, ignore_index=255, reduce_labels=False,
    )
    return {"mean_iou": result["mean_iou"], "mean_accuracy": result["mean_accuracy"]}


training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,     # SegFormer-B0 e mult mai mic decat PaliGemma, incape mai mult batch
    gradient_accumulation_steps=4,
    num_train_epochs=30,               # SegFormer converge de obicei mai greu decat un VLM fine-tuning, are nevoie de mai multe epoci pe puține date
    learning_rate=6e-5,                # valoare standard pentru fine-tuning SegFormer
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=3,
    bf16=True,
    remove_unused_columns=False,
    report_to="none",
    disable_tqdm=True,
)


class PrettyLoggingCallback(TrainerCallback):
    def __init__(self, steps_per_epoch):
        self.steps_per_epoch = steps_per_epoch

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or "loss" not in logs:
            return
        epoch = logs.get("epoch", 0)
        step_in_epoch = state.global_step % self.steps_per_epoch
        if step_in_epoch == 0:
            step_in_epoch = self.steps_per_epoch
        print(f"Epoca {epoch:.2f} | Pas {step_in_epoch}/{self.steps_per_epoch} | Loss: {logs.get('loss'):.4f}")


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    callbacks=[PrettyLoggingCallback(steps_per_epoch=len(train_dataset))],
)


def find_latest_checkpoint(output_dir):
    if not os.path.isdir(output_dir):
        return None
    checkpoints = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda p: int(p.split("-")[-1]))
    return checkpoints[-1]


if __name__ == "__main__":
    resume_path = find_latest_checkpoint(OUTPUT_DIR)
    if resume_path:
        print(f"Checkpoint gasit, reiau antrenarea de la: {resume_path}")
    else:
        print("Niciun checkpoint gasit, pornesc antrenarea de la zero.")

    trainer.train(resume_from_checkpoint=resume_path)

    model.save_pretrained(OUTPUT_DIR)
    image_processor.save_pretrained(OUTPUT_DIR)
    print(f"Antrenare terminata. Model salvat in: {OUTPUT_DIR}")