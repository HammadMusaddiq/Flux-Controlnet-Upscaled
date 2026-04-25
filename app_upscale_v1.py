# import torch
# from diffusers import FluxControlNetModel
# from diffusers.pipelines import FluxControlNetPipeline
# from diffusers.utils import load_image

# BF16_OK = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
# DTYPE = torch.bfloat16 if BF16_OK else torch.float16

# # bnb4 = dict(
# #     load_in_4bit=True,
# #     bnb_4bit_quant_type="nf4",
# #     bnb_4bit_compute_dtype=DTYPE,
# #     bnb_4bit_use_double_quant=True,
# #     low_cpu_mem_usage=True,
# # )

# # # ControlNet: 4-bit, no device_map (it doesn't support it)
# # controlnet = FluxControlNetModel.from_pretrained(
# #     "../Hunyuan3D-2.1/models/Flux.1-dev-Controlnet-Upscaler",
# #     torch_dtype=DTYPE,
# #     **bnb4,
# # )

# # # Pipeline: 4-bit, NO device_map here either
# # pipe = FluxControlNetPipeline.from_pretrained(
# #     "../Hunyuan3D-2.1/models/FLUX.1-dev",
# #     controlnet=controlnet,
# #     torch_dtype=DTYPE,
# #     **bnb4,
# # )

# # # Now you can offload safely
# # pipe.enable_sequential_cpu_offload()  # lowest VRAM (slower) ; or pipe.enable_model_cpu_offload()

# # when creating both controlnet and pipeline:
# # bnb4 = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4",
# #             bnb_4bit_compute_dtype=DTYPE, bnb_4bit_use_double_quant=True,
# #             low_cpu_mem_usage=True)

# # controlnet = FluxControlNetModel.from_pretrained("../Hunyuan3D-2.1/models/Flux.1-dev-Controlnet-Upscaler", torch_dtype=DTYPE, **bnb4)
# # pipe = FluxControlNetPipeline.from_pretrained("../Hunyuan3D-2.1/models/FLUX.1-dev", controlnet=controlnet, torch_dtype=DTYPE, **bnb4)

# # # IMPORTANT: no device_map, no enable_*offload here
# # pipe.to("cuda")

# max_mem = {0: "22GiB", "cpu": "64GiB"}  # adjust to your card/RAM
# bnb4_no_map = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4",
#                    bnb_4bit_compute_dtype=DTYPE, bnb_4bit_use_double_quant=True,
#                    low_cpu_mem_usage=True)
# bnb4_with_map = dict(**bnb4_no_map, device_map="balanced", max_memory=max_mem)


# # ControlNet CAN'T take a device_map → load without it
# controlnet = FluxControlNetModel.from_pretrained("../Hunyuan3D-2.1/models/Flux.1-dev-Controlnet-Upscaler", torch_dtype=DTYPE, **bnb4_no_map)

# # Pipeline takes the map (no CPU offload calls later!)
# pipe = FluxControlNetPipeline.from_pretrained("../Hunyuan3D-2.1/models/FLUX.1-dev", controlnet=controlnet,
#                                               torch_dtype=DTYPE, **bnb4_with_map)

# pipe.set_progress_bar_config(disable=True) 


# # Put ControlNet on the same device the pipeline executes on
# exec_device = torch.device("cuda:0")  # or infer: torch.device("cuda", 0)
# pipe._execution_device = exec_device  # hint execution device to diffusers
# pipe.controlnet.to(exec_device)       # <<< key line

# # ---- Inference (unchanged)
# img_pth = "/mnt/data2/Hammad/Datasets/ReID_data/Market1501/bounding_box_train/visible/1007_c1s4_070336_01.jpg"
# control_image = load_image(img_pth)
# w, h = control_image.size
# control_image = control_image.resize((w * 4, h * 4))

# image = pipe(
#     prompt="",
#     control_image=control_image,
#     controlnet_conditioning_scale=0.6,
#     num_inference_steps=28,
#     guidance_scale=3.5,
#     height=control_image.size[1],
#     width=control_image.size[0],
# ).images[0]

# # image.save("upscaled_output.png")
# image.save("upscaled_output1.jpg", quality=95)


import os, time, torch
from diffusers import FluxControlNetModel, FluxControlNetPipeline, BitsAndBytesConfig as DF_BNB
from diffusers.quantizers import PipelineQuantizationConfig
from transformers import BitsAndBytesConfig as HF_BNB
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils import load_image

torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = True
try: torch.set_float32_matmul_precision("high")
except Exception: pass

BF16_OK = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
DTYPE = torch.bfloat16 if BF16_OK else torch.float16
AMP_DTYPE = torch.float16 if DTYPE==torch.float16 else torch.bfloat16

CONTROLNET_PATH = "../Hunyuan3D-2.1/models/Flux.1-dev-Controlnet-Upscaler"
BASE_ID        = "../Hunyuan3D-2.1/models/FLUX.1-dev"  # or your local path
IMG_IN         = "/mnt/data2/Hammad/Datasets/ReID_data/Market1501/bounding_box_train/visible/1007_c1s4_070336_01.jpg"
OUT_PATH       = "upscaled_fast7.jpg"

# 4-bit configs
bnb4_df = DF_BNB(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                 bnb_4bit_compute_dtype=DTYPE, bnb_4bit_use_double_quant=True)
bnb4_hf = HF_BNB(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                 bnb_4bit_compute_dtype=DTYPE, bnb_4bit_use_double_quant=True)

# Quantize FLUX submodules
quant_map = PipelineQuantizationConfig(quant_mapping={
    "transformer": bnb4_df,      # big one → 4-bit
    "text_encoder_2": bnb4_hf,   # T5 → 4-bit
    # leave VAE / CLIP in (b)fp16 for quality & speed
})

# ControlNet in 4-bit
controlnet = FluxControlNetModel.from_pretrained(
    CONTROLNET_PATH, quantization_config=bnb4_df, torch_dtype=DTYPE
)

# Build pipeline with quant map; keep it all on GPU if it fits
pipe = FluxControlNetPipeline.from_pretrained(
    BASE_ID, controlnet=controlnet, quantization_config=quant_map, torch_dtype=DTYPE
)
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
pipe.to("cuda")                     # no device_map/offload needed now
pipe.set_progress_bar_config(disable=True)
if hasattr(pipe, "disable_vae_slicing"): pipe.disable_vae_slicing()
if hasattr(pipe, "disable_vae_tiling"):  pipe.disable_vae_tiling()

# Input
control_image = load_image(IMG_IN)
w, h = control_image.size
control_image = control_image.resize((w*4, h*4))   # try 2x for big speedup

# Timed inference (tune steps/guidance)
steps, guidance, cond_scale = 16, 2.2, 0.6
# steps, guidance, cond_scale = 8, 2.2, 0.6
# steps, guidance, cond_scale = 12, 2.2, 0.6
# steps, guidance, cond_scale = 16, 2.8, 0.6
# steps, guidance, cond_scale = 16, 3.5, 0.6
# steps, guidance, cond_scale = 28, 2.2, 0.6
# steps, guidance, cond_scale = 28, 3.5, 0.6
t0 = time.time()
with torch.inference_mode(), torch.amp.autocast("cuda", dtype=AMP_DTYPE):
    out = pipe(prompt="",
               control_image=control_image,
               controlnet_conditioning_scale=cond_scale,
               num_inference_steps=steps,
               guidance_scale=guidance,
               height=control_image.size[1], width=control_image.size[0])
t1 = time.time()

out.images[0].save(OUT_PATH, quality=95)
print(f"Saved: {os.path.abspath(OUT_PATH)}")
print(f"Time: {t1-t0:.2f}s | steps={steps} | {control_image.size[0]}x{control_image.size[1]}")
