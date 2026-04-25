import torch
from diffusers.utils import load_image
from diffusers import FluxControlNetModel
from diffusers.pipelines import FluxControlNetPipeline

from accelerate import Accelerator
import time

def get_compute_capability(device: int = 0):
    # return a tuple, e.g., (8, 6)
    return torch.cuda.get_device_capability(device)

# If you just want bf16 support, this is cleaner:
BF16_OK = torch.cuda.is_bf16_supported()

print("Compute capability:", get_compute_capability())  # e.g., (8, 6)

model_path = "../Hunyuan3D-2.1/models/Flux.1-dev-Controlnet-Upscaler"

# Load pipeline
controlnet = FluxControlNetModel.from_pretrained(
  model_path,
  torch_dtype=torch.bfloat16,
  local_files_only=True
)
# pipe = FluxControlNetPipeline.from_pretrained(
#   "../Hunyuan3D-2.1/models/FLUX.1-dev",
#   controlnet=controlnet,
#   torch_dtype=torch.bfloat16
# )
# pipe.to("cuda")

print("First Model Loaded")
time.sleep(60)

pipe = FluxControlNetPipeline.from_pretrained(
    "../Hunyuan3D-2.1/models/FLUX.1-dev",
    controlnet=controlnet,
    torch_dtype=torch.bfloat16 if BF16_OK else torch.float16,
    load_in_4bit=True,
    # use bf16 only if supported
    bnb_4bit_compute_dtype=torch.bfloat16 if BF16_OK else torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    local_files_only=True
)
pipe.to("cuda")

# Load a control image
# control_image = load_image(
#   "https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Upscaler/resolve/main/examples/input.jpg"
# )

img_pth = "/mnt/data2/Hammad/Datasets/ReID_data/Market1501/bounding_box_train/visible/1007_c1s4_070336_01.jpg"
control_image = load_image(img_pth)

w, h = control_image.size

# Upscale x4
control_image = control_image.resize((w * 4, h * 4))

image = pipe(
    prompt="", 
    control_image=control_image,
    controlnet_conditioning_scale=0.6,
    num_inference_steps=28, 
    guidance_scale=3.5,
    height=control_image.size[1],
    width=control_image.size[0]
).images[0]
image

# CUDA_VISIBLE_DEVICES=1 python app_upscale.py
