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
BASE_ID        = "../Hunyuan3D-2.1/models/FLUX.1-dev"  
INPUT_DIR  = "/mnt/data2/Hammad/Datasets/ReID_data/DukeMTMC_reid/DukeMTMC-reID/bounding_box_train/visible"
OUTPUT_DIR = "/mnt/data2/Hammad/Datasets/ReID_data/DukeMTMC_reid/DukeMTMC-reID/bounding_box_train/visible_upscaled"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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


steps = 16
guidance = 2.2
cond_scale = 0.6
resize_fac = 4

def process_one(img_path, out_dir):
    name = os.path.basename(img_path)
    out_path = os.path.join(out_dir, name)

    # skip if already exists
    if os.path.exists(out_path):
        print(f"[SKIP] Already exists: {name}")
        return False  # skipped

    control_image = load_image(img_path)
    w, h = control_image.size
    control_image = control_image.resize((w * resize_fac, h * resize_fac))

    torch.cuda.synchronize()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
        result = pipe(
            prompt="",
            control_image=control_image,
            controlnet_conditioning_scale=cond_scale,
            num_inference_steps=steps,
            guidance_scale=guidance,
            height=control_image.size[1],
            width=control_image.size[0],
        )
    torch.cuda.synchronize()

    image = result.images[0]
    # save with same name but to output folder
    image.save(out_path, quality=95)


def main():
    files = [os.path.join(INPUT_DIR, f)
             for f in os.listdir(INPUT_DIR)
             if f.lower().endswith((".jpg",".jpeg",".png"))]

    total = len(files)
    existing = sum(1 for f in files if os.path.exists(os.path.join(OUTPUT_DIR, os.path.basename(f))))
    todo = total - existing

    print(f"Total images: {total}")
    print(f"Already existed: {existing}")
    print(f"Remaining to generate: {todo}")

    time.sleep(5)

    for img_path in files:
        process_one(img_path, OUTPUT_DIR)

if __name__ == "__main__":
    main()

# conda activate 3d_env
# CUDA_VISIBLE_DEVICES=2 python app_upscale.py