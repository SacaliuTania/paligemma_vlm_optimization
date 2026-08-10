import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor

print("export onnx")
model_dir = os.path.abspath("./final_exported_model")
onnx_path = "paligemma_onnx.onnx"

model = AutoModelForImageTextToText.from_pretrained(
    model_dir,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
)




model.eval()
model.config.use_cache = False


batch_size = 1
seq_len = 260
channels = 3
height = 224
width = 224

image_token_id = model.config.image_token_id
num_image_tokens = (height // 14) * (width // 14)
num_text_tokens = seq_len - num_image_tokens
image_part = torch.full((batch_size, num_image_tokens), image_token_id, dtype=torch.long)
text_part = torch.randint(0, model.config.text_config.vocab_size, (batch_size, num_text_tokens), dtype=torch.long)


input_ids = torch.cat([image_part, text_part], dim=1)
pixel_values = torch.randn(batch_size, channels, height, width, dtype=torch.float32)
attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)


print(f"Se exporta in {onnx_path}")

class OnnxModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, pixel_values, attention_mask):
        out = self.model(input_ids = input_ids,
                         pixel_values = pixel_values,
                         attention_mask = attention_mask,
                         use_cache = False)

        return out.logits

wrapped_model = OnnxModel(model)


torch.onnx.export(wrapped_model,
                  (input_ids, pixel_values, attention_mask),
                  onnx_path,
                  input_names=["input_ids", "pixel_values", "attention_mask"],
                  output_names=["logits"],
                  opset_version=17,
                  dynamic_axes={
                      "input_ids": {1: "seq_len"},
                      "attention_mask": {1: "seq_len"},
                      "logits": {1: "seq_len"}
                  })
