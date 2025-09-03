"""
jersey_ocr_multiprocess.py - simple multi-GPU, multi-process inference
=====================================================================

* Replicates the Llava model once **per GPU**.
* Uses **multiprocessing** with spawn method to avoid CUDA fork issues.
* **Correct LLaVA chat format** via `processor.apply_chat_template`, preventing the
  "Image features and image tokens do not match" exception.
* Saves a single `jersey_numbers.csv` after all processes finish.

This approach can be faster than threading as it bypasses Python's GIL,
especially for CPU-intensive image preprocessing tasks.
"""
from __future__ import annotations

import os
import csv
import re
import pathlib
import multiprocessing as mp
from typing import Dict, List, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration

###############################################################################
# Configuration
###############################################################################
MODEL_NAME = "llava-hf/llava-1.5-13b-hf"  # or "llava-hf/llava-1.5-7b-hf"
IMAGE_FOLDER = pathlib.Path(
    "soccernet_jersey_digits"
)
OUTPUT_CSV = pathlib.Path("jersey_visibility.csv")
BATCH_SIZE = 24           # tune per GPU memory
DTYPE = torch.float16    # half precision for speed + memory
JERSEY_PROMPT = (
    "Is the jersey number clearly visible in the image? Answer with only 'yes' or 'no'."
)
###############################################################################

# Set spawn method for multiprocessing to avoid CUDA fork issues
mp.set_start_method('spawn', force=True)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # silence HF warning

def make_message(jersey_prompt: str) -> List[Dict]:
    """Return a single‑turn chat message expected by LLaVA."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},  # No "image" key - just type
                {"type": "text", "text": jersey_prompt},
            ],
        }
    ]

# ---------------------------------------------------------------------------
# Worker function: run one subset of images on a dedicated GPU in a process
# ---------------------------------------------------------------------------

def run_on_gpu_process(args: Tuple[int, List[pathlib.Path], str, str, int, str]) -> Dict[str, str]:
    """Check jersey number visibility for the given *paths* on ``cuda:{gpu_idx}``."""
    
    gpu_idx, paths, model_name, jersey_prompt, batch_size, dtype_str = args
    
    # Convert dtype string back to torch dtype
    dtype = torch.float16 if dtype_str == 'float16' else torch.float32
    
    device = f"cuda:{gpu_idx}"
    torch.cuda.set_device(device)

    # Load model replica on *this* GPU only
    model = LlavaForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()

    processor = AutoProcessor.from_pretrained(model_name, use_fast=False)

    results_local: Dict[str, str] = {}
    generation_kwargs = {"max_new_tokens": 5, "do_sample": False}

    # Process images individually for stability
    for i, p in enumerate(tqdm(paths, desc=f"GPU {gpu_idx}", position=gpu_idx, leave=False)):
        try:
            img = Image.open(p).convert("RGB")
        except Exception as e:
            print(f"[WARN] Could not open {p}: {e}")
            results_local[p.name] = "none"
            continue

        try:
            # Build chat message for this single image
            messages = make_message(jersey_prompt)

            # Apply chat template to get the formatted prompt
            text_prompt = processor.apply_chat_template(
                messages, 
                add_generation_prompt=True,
                tokenize=False  # Get string first
            )

            # Process the image and text together
            inputs = processor(
                text=text_prompt,
                images=img,
                return_tensors="pt",
                padding=True
            ).to(device, dtype)

            # Generate response
            with torch.inference_mode():
                out_ids = model.generate(**inputs, **generation_kwargs)

            # Decode only the new tokens (skip input)
            input_length = inputs["input_ids"].shape[1]
            new_tokens = out_ids[:, input_length:]
            decoded = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip().lower()

            # Extract yes/no answer
            if "yes" in decoded:
                results_local[p.name] = "yes"
            elif "no" in decoded:
                results_local[p.name] = "no"
            else:
                # If neither yes nor no is clearly found, mark as unclear
                results_local[p.name] = "unclear"
            
        except Exception as e:
            print(f"[ERROR] Failed to process {p}: {e}")
            results_local[p.name] = "error"

        # Cleanup GPU memory periodically
        if (i + 1) % batch_size == 0:
            torch.cuda.empty_cache()

    # Free GPU memory before returning
    del model
    torch.cuda.empty_cache()
    return results_local

def init_worker():
    """Initialize worker process - set up CUDA context properly."""
    torch.multiprocessing.set_sharing_strategy('file_system')

def main():
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No CUDA GPUs detected – aborting.")

    print(f"Detected {num_gpus} GPU(s). Spawning {num_gpus} processes …")

    # Split image list evenly across GPUs
    all_images = sorted(IMAGE_FOLDER.glob("*.*"))
    # all_images = all_images[:120]
    if not all_images:
        raise RuntimeError(f"No images found in {IMAGE_FOLDER}")
    
    splits: List[List[pathlib.Path]] = [all_images[i::num_gpus] for i in range(num_gpus)]
    
    print(f"Processing {len(all_images)} images across {num_gpus} GPUs...")
    for i, split in enumerate(splits):
        print(f"  GPU {i}: {len(split)} images")

    # Prepare arguments for each process
    dtype_str = 'float16' if DTYPE == torch.float16 else 'float32'
    process_args = [
        (idx, split, MODEL_NAME, JERSEY_PROMPT, BATCH_SIZE, dtype_str)
        for idx, split in enumerate(splits) if split  # Only create processes for non-empty splits
    ]

    combined_results: Dict[str, str] = {}
    
    # Use multiprocessing with spawn method
    with mp.Pool(
        processes=len(process_args),
        initializer=init_worker
    ) as pool:
        try:
            # Submit all jobs
            results = pool.map(run_on_gpu_process, process_args)
            
            # Combine results from all processes
            for result in results:
                combined_results.update(result)
                
        except Exception as e:
            print(f"Error during multiprocessing: {e}")
            pool.terminate()
            pool.join()
            raise
        finally:
            pool.close()
            pool.join()

    # Save CSV once everything is complete
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "jersey_number"])
        writer.writerows(sorted(combined_results.items()))

    print(f"Saved {len(combined_results):,} results → {OUTPUT_CSV.resolve()}")
    print("CSV format: file,jersey_number")
    print("Example rows:")
    for i, (filename, result) in enumerate(sorted(combined_results.items())):
        if i < 3:  # Show first 3 examples
            print(f"  {filename},{result}")
        else:
            break

if __name__ == "__main__":
    main()