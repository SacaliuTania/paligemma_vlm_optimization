import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText

print("Export ONNX - doar vision tower + proiector")
model_dir = os.path.abspath("./final_exported_model")
onnx_path = "paligemma_vision.onnx"

model = AutoModelForImageTextToText.from_pretrained(
    model_dir,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
)
model.eval()

vision_tower = model.model.vision_tower
projector = model.model.multi_modal_projector


class VisionOnnxWrapper(nn.Module):
    def __init__(self, vision_tower, projector):
        super().__init__()
        self.vision_tower = vision_tower
        self.projector = projector

    def forward(self, pixel_values):
        vision_outputs = self.vision_tower(pixel_values=pixel_values)
        image_features = vision_outputs.last_hidden_state
        image_embeds = self.projector(image_features)
        return image_embeds


wrapped_vision = VisionOnnxWrapper(vision_tower, projector)
wrapped_vision.eval()

batch_size = 1
channels = 3
height = 224
width = 224
dummy_pixel_values = torch.randn(batch_size, channels, height, width, dtype=torch.float32)

with torch.no_grad():
    test_out = wrapped_vision(dummy_pixel_values)
    print(f"Shape output image_embeds: {test_out.shape}")

print(f"Se exporta in {onnx_path}")
torch.onnx.export(
    wrapped_vision,
    (dummy_pixel_values,),
    onnx_path,
    input_names=["pixel_values"],
    output_names=["image_embeds"],
    opset_version=17,
    dynamic_axes=None,
)

print("Export terminat.")