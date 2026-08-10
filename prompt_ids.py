from transformers import AutoProcessor
from PIL import Image
import numpy as np

processor = AutoProcessor.from_pretrained("./final_exported_model")

dummy_image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))

inputs = processor(text="caption en", images=dummy_image, return_tensors="pt")
print("Prompt input_ids:", inputs["input_ids"].tolist())
print("Attention mask:", inputs["attention_mask"].tolist())

import json
vocab = processor.tokenizer.get_vocab()
id_to_token = {v: k for k, v in vocab.items()}
with open("vocab.json", "w", encoding="utf-8") as f:
    json.dump(id_to_token, f, ensure_ascii=False)

print("EOS token id:", processor.tokenizer.eos_token_id)
print("Numar total de input_ids:", len(inputs["input_ids"][0]))