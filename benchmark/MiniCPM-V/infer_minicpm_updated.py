import argparse
import sys
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoTokenizer
import inspect
from decord import VideoReader, cpu

from . import prompts

MAX_NUM_FRAMES=12

def load_video(video_path):
    def uniform_sample(l, n):
        gap = len(l) / n
        idxs = [int(i * gap + gap / 2) for i in range(n)]
        return [l[i] for i in idxs]
    
    vr = VideoReader(video_path, ctx=cpu(0))
    sample_fps = round(vr.get_avg_fps() / 1)
    frame_idx = [i for i in range(0, len(vr), sample_fps)]
    if len(frame_idx) > MAX_NUM_FRAMES:
        frame_idx = uniform_sample(frame_idx, MAX_NUM_FRAMES)
    frames = vr.get_batch(frame_idx).asnumpy()
    frames = [Image.fromarray(v.astype('uint8')) for v in frames]
    return frames

def load_and_preprocess(path, flipped=False):
    """Open an image"""
    img = Image.open(path).convert("RGB")
    if flipped:
        img = ImageOps.mirror(img)
    return img


def run_inference(image_paths, prompt_file, output_file, model, tokenizer, max_new_tokens, flipped, video_path=None):
    """Run inference on multiple images with the given prompt."""
    
    with open(prompt_file, 'r', encoding='utf-8') as f:
        prompt = f.read()
    
    # Load and resize all images
    images = [load_and_preprocess(img_path, flipped=flipped) for img_path in image_paths]
    if video_path is not None:
        video = load_video(video_path)
        video_prompt = "An interpolation video illustrating visual correspondence between the agent views is also provided - the first frame of which is placed immediately after the final agent's viewpoint. You may use this video as supporting visual context when forming your answer."
    else:
        video_prompt = ""

    # Build message content with all images
    message = [
        {
            "role": "user",
            "content": images + video + [prompt + video_prompt]
        }
    ]

    output_text = model.chat(
        image=None,
        msgs=message,
        tokenizer=tokenizer,
        system_prompt=prompts.SYSTEM_PROMPT,
        max_new_tokens=1
    )

    print(f"Output text: {output_text}")
    
    # Write output to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(output_text[0] if output_text else "")



def run_main(images, prompt_file, output_file, model, tokenizer, max_new_tokens=1, flipped=False, video_path=None):
    run_inference(
        image_paths=images,
        prompt_file=prompt_file,
        output_file=output_file,
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=int(max_new_tokens),
        flipped=flipped,
        video_path=video_path
    )
