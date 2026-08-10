import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

os.environ["HF_HOME"] = "D:\\facultate\\practica_lic\\paligemma\\huggingface_cache"
os.environ["HF_HUB_CACHE"] = "D:\\facultate\\practica_lic\\paligemma\\huggingface_cache\\hub"

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
from huggingface_hub import login

login(token="", add_to_git_credential=True)

MODEL_ID = "google/paligemma-3b-pt-224"
LOCAL_MODEL_DIR = "D:\\facultate\\practica_lic\\paligemma\\local_paligemma"
CHECKPOINT_PATH = "D:\\facultate\\practica_lic\\paligemma_finetuned\\checkpoint-856"
OUTPUT_DIR = "./final_exported_model"
PT_OUTPUT_PATH = "paligemma_libtorch_new.pt"

if not os.path.exists(LOCAL_MODEL_DIR):
    print("Se descarca local...")
    os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.save_pretrained(LOCAL_MODEL_DIR)

    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32
    )
    base_model.save_pretrained(LOCAL_MODEL_DIR)
    print("Modelul descarcat local!")
else:
    print("Modelul exista deja local.")

print("Incarcare...")
processor = AutoProcessor.from_pretrained(LOCAL_MODEL_DIR)
base_model = AutoModelForImageTextToText.from_pretrained(
    LOCAL_MODEL_DIR,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    low_cpu_mem_usage=True)

print("Model incarcat cu succes!")

print("Se aplica adaptorii PEFT (fine-tuned)...")
model = PeftModel.from_pretrained(base_model, CHECKPOINT_PATH)
model = model.merge_and_unload()
model.eval()

os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print(f"Modelul fuzionat a fost salvat in: {OUTPUT_DIR}")


class LibTorchWrapper(nn.Module):

    def __init__(self, hf_model):
        super().__init__()
        self.hf_model = hf_model

    def forward(self, input_ids, pixel_values, attention_mask):
        outputs = self.hf_model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )
        return outputs.logits


print("Se genereaza fisierul .pt pentru libtorch...")

if not torch.cuda.is_available():
    print("Modelul va fi exportat pe CPU")
    EXPORT_DEVICE = "cpu"
else:
    print(f"CUDA disponibil: {torch.cuda.get_device_name(0)}")
    EXPORT_DEVICE = "cuda"

try:
    wrapped_model = LibTorchWrapper(model)
    wrapped_model.eval()
    wrapped_model = wrapped_model.to(EXPORT_DEVICE)  # modelul e "copt" pe GPU inainte de trace

    dummy_pixel_values = torch.randn(1, 3, 224, 224, dtype=torch.bfloat16).to(EXPORT_DEVICE)  # bfloat16, ca sa se potriveasca cu dtype-ul modelului
    dummy_input_ids = torch.randint(0, 256, (1, 260), dtype=torch.long).to(EXPORT_DEVICE)
    dummy_attention_mask = torch.ones(1, 260, dtype=torch.long).to(EXPORT_DEVICE)

    # Neutralizam torch._check_with — functia interna pe care torch._check
    # o apeleaza de fapt. Patch-ul pe torch._check nu functiona pentru ca
    # transformers a capturat o referinta directa la ea la import;
    # _check_with e cautata dinamic, deci patch-ul aici chiar functioneaza.
    _orig_check_with = torch._check_with
    torch._check_with = lambda error_type, cond, message=None: None

    try:
        with torch.no_grad():
            traced_model = torch.jit.trace(
                wrapped_model,
                example_kwarg_inputs={
                    "input_ids": dummy_input_ids,
                    "pixel_values": dummy_pixel_values,
                    "attention_mask": dummy_attention_mask,
                },
                strict=False,
                check_trace=False,
            )
    finally:
        torch._check_with = _orig_check_with

    traced_model = torch.jit.freeze(traced_model)

    torch.jit.save(traced_model, PT_OUTPUT_PATH)
    print(f"Succes! Fisierul .pt pentru libtorch a fost salvat ca: {PT_OUTPUT_PATH}")
    print(f"Model exportat pentru device: {EXPORT_DEVICE}")

    reloaded = torch.jit.load(PT_OUTPUT_PATH)
    with torch.no_grad():
        test_out = reloaded(dummy_input_ids, dummy_pixel_values, dummy_attention_mask)
    print(f"Verificare: output shape = {test_out.shape}, device = {test_out.device}")

except Exception as e:
    print(f"Atentie la tracing TorchScript: {e}")

print("Proces finalizat complet!")