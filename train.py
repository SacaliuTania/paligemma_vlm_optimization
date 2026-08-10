import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HOME"] = "D:\\facultate\\huggingface_cache"

import torch
from transformers import (AutoProcessor, PaliGemmaForConditionalGeneration,
                          TrainingArguments, Trainer, BitsAndBytesConfig)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from data_loader import CityscapesVLMDataset, make_fn

MODEL_ID = "google/paligemma-3b-pt-224"
TOKEN = os.environ.get("HF_TOKEN")
OUTPUT_DIR = "D:\\facultate\\practica_lic\\paligemma_finetuned"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

bnb_config = BitsAndBytesConfig(load_in_4bit = True,
                                bnb_4bit_quant_type = "nf4",
                                bnb_4bit_compute_dtype = torch.bfloat16,)

processor = AutoProcessor.from_pretrained(MODEL_ID, token = TOKEN, local_files_only = True)

model = PaliGemmaForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config = bnb_config,
    torch_dtype = torch.bfloat16,
    token = TOKEN,
    local_files_only = True,
)
print(model)

#frozen: ingheata vision tower si antreneaza doar limbaj + proiectie
frozen_cnt = 0

for name, param in model.named_parameters():
    if "vision_tower" in name or "multi_modal_projector" in name:
        param.requires_grad = False
        frozen_cnt += 1


print(f"Parametri inghetati (vision + projector): {frozen_cnt}")

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(r = 16,
                         lora_alpha = 32,
                         target_modules =["q_proj", "k_proj", "v_proj", "o_proj"],
                         lora_dropout = 0.05,
                         bias = "none",
                         task_type = "CAUSAL_LM",
                         )

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


train_dataset = CityscapesVLMDataset(
    split="train",
    max_images= 400,
    tasks=("caption", "detect"),
)

collate_fn = make_fn(processor)

training_args = TrainingArguments(output_dir=OUTPUT_DIR,
                                  per_device_train_batch_size=1,
                                  gradient_accumulation_steps=4,
                                  num_train_epochs=4,
                                  learning_rate=1e-4,
                                  logging_steps=10,
                                  save_strategy="epoch",
                                  bf16=True,
                                  remove_unused_columns=False,
                                  report_to="none",
                                  disable_tqdm=True
                                  )


effective_batch_size = training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
steps_per_epoch = len(train_dataset)

from transformers import TrainerCallback

class PrettyLoggingCallback(TrainerCallback):

    def __init__(self, steps_per_epoch, batch_size, grad_accum):
        self.steps_per_epoch = steps_per_epoch
        self.examples_per_step = batch_size * grad_accum

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or "loss" not in logs:
            return

        epoch = logs.get("epoch", 0)
        step_in_epoch = state.global_step % self.steps_per_epoch
        if step_in_epoch == 0:
            step_in_epoch = self.steps_per_epoch

        loss = logs.get("loss")

        print(
            f"Epoca {epoch:.2f} | Pas {step_in_epoch}/{self.steps_per_epoch} | Loss:"
            f" {loss:.4f}"
        )

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=collate_fn,
    callbacks=[PrettyLoggingCallback(
        steps_per_epoch= steps_per_epoch,
        batch_size=training_args.per_device_train_batch_size,
        grad_accum=training_args.gradient_accumulation_steps,
    )],
)

if __name__ == "__main__":

    print("Se porneste antrenarea de la zero, cu configuratia corectata.")
    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)