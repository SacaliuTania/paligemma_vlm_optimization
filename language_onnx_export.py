import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText

model_dir = os.path.abspath("./final_exported_model")
onnx_path = "paligemma_language.onnx"

model = AutoModelForImageTextToText.from_pretrained(
    model_dir,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)
model.eval()
model.config.use_cache = False

image_token_id = model.config.image_token_id
text_embed_layer = model.get_input_embeddings()
language_model = model.model.language_model

lm_head = getattr(model, "language_model_head", None)
if lm_head is None:
    lm_head = getattr(model, "lm_head", None)


class LanguageFromEmbeds(nn.Module):
    def __init__(self, language_model, lm_head, text_embed_layer, image_token_id):
        super().__init__()
        self.language_model = language_model
        self.lm_head = lm_head
        self.text_embed_layer = text_embed_layer
        self.image_token_id = image_token_id

    def forward(self, input_ids, image_embeds, attention_mask):
        inputs_embeds = self.text_embed_layer(input_ids)
        image_mask = (input_ids == self.image_token_id).unsqueeze(-1)
        image_mask = image_mask.expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        return logits


wrapped = LanguageFromEmbeds(language_model, lm_head, text_embed_layer, image_token_id)
wrapped.eval()

batch_size = 1
seq_len = 260
num_image_tokens = 256
num_text_tokens = seq_len - num_image_tokens
hidden_size = model.config.text_config.hidden_size

image_part = torch.full((batch_size, num_image_tokens), image_token_id, dtype=torch.long)
text_part = torch.randint(0, model.config.text_config.vocab_size, (batch_size, num_text_tokens), dtype=torch.long)
dummy_input_ids = torch.cat([image_part, text_part], dim=1)
dummy_image_embeds = torch.randn(batch_size, num_image_tokens, hidden_size, dtype=torch.float16)
dummy_attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

print(f"Se exporta in {onnx_path} (FP16)")
torch.onnx.export(
    wrapped,
    (dummy_input_ids, dummy_image_embeds, dummy_attention_mask),
    onnx_path,
    input_names=["input_ids", "image_embeds", "attention_mask"],
    output_names=["logits"],
    opset_version=17,
    dynamic_axes={
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "image_embeds": {0: "batch_size", 1: "num_image_tokens", 2: "hidden_size"}, # <-- Adăugat aici!
        "attention_mask": {0: "batch_size", 1: "seq_len"},
        "logits": {0: "batch_size", 1: "seq_len", 2: "vocab_size"},
    },
)
print("Export terminat.")