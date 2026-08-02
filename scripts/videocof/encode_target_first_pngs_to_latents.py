#!/usr/bin/env python3

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from tqdm.auto import tqdm

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
    os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))),
]
for project_root in project_roots:
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from videox_fun.models import AutoencoderKLWan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode target-first PNG images into VAE latent pt files.")
    parser.add_argument("--config_path", type=str, default="config/wan2.1/wan_civitai.yaml")
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--dtype", type=str, choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--resize_mode", type=str, choices=["crop", "pad"], default="crop")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def get_weight_dtype(dtype_name: str):
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    return torch.float32


def resize_and_crop_image(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    scale = max(target_width / image.size[0], target_height / image.size[1])
    resized = image.resize(
        (int(round(image.size[0] * scale)), int(round(image.size[1] * scale))),
        Image.Resampling.BICUBIC,
    )
    left = max((resized.size[0] - target_width) // 2, 0)
    top = max((resized.size[1] - target_height) // 2, 0)
    return resized.crop((left, top, left + target_width, top + target_height))


def resize_and_pad_image(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    scale = min(target_width / image.size[0], target_height / image.size[1])
    resized = image.resize(
        (max(int(round(image.size[0] * scale)), 1), max(int(round(image.size[1] * scale)), 1)),
        Image.Resampling.BICUBIC,
    )
    canvas = Image.new("RGB", (target_width, target_height), (0, 0, 0))
    left = max((target_width - resized.size[0]) // 2, 0)
    top = max((target_height - resized.size[1]) // 2, 0)
    canvas.paste(resized, (left, top))
    return canvas


def parse_manifest_index(file_path: Path) -> int:
    match = re.match(r"(\d+)$", file_path.stem)
    if match is None:
        raise ValueError(f"Expected numeric PNG stem, got: {file_path.name}")
    return int(match.group(1))


def build_image_tensor(
    image_path: Path, height: int, width: int, resize_mode: str
) -> tuple[torch.Tensor, int, int]:
    image = Image.open(image_path).convert("RGB")
    raw_width, raw_height = image.size
    if resize_mode == "pad":
        image = resize_and_pad_image(image, target_height=height, target_width=width)
    else:
        image = resize_and_crop_image(image, target_height=height, target_width=width)
    image_np = np.array(image)
    tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float()
    tensor = tensor * (2.0 / 255.0) - 1.0
    return tensor.unsqueeze(2), raw_height, raw_width


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input dir does not exist: {input_dir}")

    png_paths = sorted(path for path in input_dir.glob("*.png") if path.is_file())
    if not png_paths:
        raise ValueError(f"No PNG files found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = get_weight_dtype(args.dtype)
    config = OmegaConf.load(args.config_path)
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(device=device, dtype=weight_dtype).eval()

    for image_path in tqdm(png_paths, desc="encode_target_first", unit="image", dynamic_ncols=True):
        manifest_index = parse_manifest_index(image_path)
        output_path = output_dir / f"{manifest_index:06d}_{args.height}x{args.width}_vae.pt"
        if output_path.exists() and not args.overwrite:
            continue

        image_tensor, raw_height, raw_width = build_image_tensor(
            image_path,
            height=args.height,
            width=args.width,
            resize_mode=args.resize_mode,
        )
        with torch.no_grad():
            image_latents = vae.encode(image_tensor.to(device=device, dtype=weight_dtype).contiguous())[0].mode()
        image_latents = image_latents.to("cpu", dtype=weight_dtype)

        payload = {
            "image_path": str(image_path.resolve()),
            "raw_source_height": int(raw_height),
            "raw_source_width": int(raw_width),
            "target_height": int(args.height),
            "target_width": int(args.width),
            "dtype": args.dtype,
            "resize_mode": args.resize_mode,
            "image_latents": image_latents[0],
            "tgt_latents": image_latents[0],
        }
        torch.save(payload, output_path)
        print(f"saved {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
