import os

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HOME"] = "D:\\facultate\\huggingface_cache"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from PIL import Image
import torch
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

MODEL_ID = "google/paligemma-3b-pt-224"
TOKEN = ""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoProcessor.from_pretrained(
    MODEL_ID, token=TOKEN, local_files_only=True
)
model = PaliGemmaForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, token=TOKEN, local_files_only=True
).to(device)
model.eval()

# img = Image.open(
#     "D:\\facultate\\An3\\An3_sem2\\segmentare_semantica\\leftImg8bit_trainvaltest\\leftImg8bit\\val\\frankfurt\\frankfurt_000000_000294_leftImg8bit.png"
# ).convert("RGB")

img = Image.open(
    "D:\\facultate\\practica_lic\\foggy_cityscapes.png"
).convert("RGB")

# #captioning
# caption_prompt_1 = "caption en" #descriere a imaginii
# caption_prompt_2 = "detdesc" #descriere mai detaliata a imaginii
#
# #intrebari libere
# vqa_prompt = "what is the color of the car?"
#
# inputs = processor(text= vqa_prompt, images=img, return_tensors="pt").to(
#     device)
#
#
# #object detection
# od_prompt_1 = "detect car"
# od_prompt_2 = "detect traffic sign"
#
# #count
#
prompt = "<image>detect dog"
inputs = processor(text= prompt, images=img, return_tensors="pt").to(
     device
 )
output = model.generate(**inputs, max_new_tokens=30)

rezultat = processor.decode(output[0], skip_special_tokens=True)
print("Prompt:", processor.decode(output[0], skip_special_tokens=True))

# prompts = ["<image>caption en", "<image>detdesc", "<image>what is the color of the car?",
#            "<image>detect car", "<image>detect traffic sign", "<image>how many cars are in the image?"]
#
# for p in prompts:
#     inputs = processor(text = p, images = img, return_tensors = "pt"). to(device)
#
#     with torch.no_grad():
#         output = model.generate(**inputs, max_new_tokens=20)
#
#     rezultat = processor.decode(output[0], skip_special_tokens=True)
#     print("Prompt:", processor.decode(output[0], skip_special_tokens=True))