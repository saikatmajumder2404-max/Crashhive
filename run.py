"""
CrashHive CLI entrypoint.
Runs the damage detection pipeline directly from the command line.
"""
import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# CPU environment optimization
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import asyncio
import argparse
from config.settings import Settings
from core.context import PipelineContext
from drivers.pipeline_driver import run_inference_pipeline
from utils.file_utils import load_images_from_dir


def main():
    parser = argparse.ArgumentParser(description="CrashHive Car Damage Detection Pipeline")
    parser.add_argument("--base", default="/home/subhadip/Crashhive/Damage_truck/",
                        help="Path to folder containing vehicle images")
    parser.add_argument("--vehicle", default="truck", choices=["sedan", "hatchback", "truck"],
                        help="Type of vehicle")
    parser.add_argument("--max-images", type=int, default=1,
                        help="Maximum images to process (0 = all, 1 = single image)")
    parser.add_argument("--out", default="outputs",
                        help="Output directory for verdicts")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"],
                        help="Model precision (bfloat16 uses ~8GB RAM, float32 uses ~16GB RAM)")
    parser.add_argument("--perms", type=int, default=1,
                        help="Option permutations per crop")
    args = parser.parse_args()

    settings = Settings(
        base_dir=args.base,
        vehicle=args.vehicle,
        max_images=args.max_images,
        output_dir=args.out,
        dtype=args.dtype,
        perms=args.perms
    )

    images, files = load_images_from_dir(settings.base_dir, settings.max_images)
    print(f"Loaded {len(images)} image(s) from {settings.base_dir}")
    if not images:
        print("No valid images found in directory. Exiting.")
        return

    ctx = PipelineContext(
        settings=settings,
        image_paths=[],
        images=images,
        files=files
    )

    ctx = asyncio.run(run_inference_pipeline(ctx))

    os.makedirs(settings.output_dir, exist_ok=True)
    out_file = os.path.join(settings.output_dir, "verdicts.json")
    with open(out_file, "w") as fh:
        json.dump(ctx.verdicts, fh, indent=2)

    print(f"\nFinal verdicts successfully saved to {out_file}!")


if __name__ == "__main__":
    main()
