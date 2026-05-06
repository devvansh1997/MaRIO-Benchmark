import argparse
import sys
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoTokenizer, AutoProcessor
from decord import VideoReader, cpu
from . import prompts

MAX_NUM_FRAMES=12

def load_and_preprocess(path, flipped=False):
    """Open an image"""
    img = Image.open(path).convert("RGB")
    if flipped:
        img = ImageOps.mirror(img)
    return img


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


def run_inference(image_paths, prompt_file, output_file, model, tokenizer, max_new_tokens, flipped, video_path=None):
    """Run inference on multiple images with the given prompt."""
    
    with open(prompt_file, 'r', encoding='utf-8') as f:
        prompt = f.read()
    
    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    processor = model.init_processor(tokenizer)

    # Load and resize all images
    images = [load_and_preprocess(img_path, flipped) for img_path in image_paths]
    if video_path is not None:
        video = load_video(video_path)
    

    # build user content (anchor image order in user prompt)
    content = None
    for i in range(len(images)):
        if i == 0:
            content = """Image 1: <|image|>"""
        else:
            content += f"""\nImage {i+1}: <|image|>"""

    if video_path is not None:
        for i in range(len(video)):
            content += f"""\nInterpolated Video frame {i}: <|image|>"""

    import numpy as np
    if video_path is not None:
        for frame in video:
            images.append(frame)
    
    diffusion_prompt = ""
    if video_path is not None:
        diffusion_prompt = "An interpolation video illustrating visual correspondence between the agent views is also provided. You may use this video as supporting visual context when forming your answer."
    messages = [
        {
            "role": "system",
            "content": prompts.SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": content + prompt + diffusion_prompt,  # your images + prompt text
        },
        {
            "role": "assistant",
            "content": "",
        }
    ]

    inputs = processor(
        messages, 
        images=images, 
        videos=None
    ).to(device)


    inputs.update({
        "tokenizer": tokenizer,
        "max_new_tokens": 1,
        "decode_text": True
    })

    with torch.no_grad():
        output_text = model.generate(**inputs)

    print(f"\n\n\nOutput text: {output_text}\n\n\n")
    
    # Write output to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(output_text[0] if output_text else "")



def run_main(images, prompt_file, output_file, model, tokenizer, max_new_tokens, flipped=False, video_path=None):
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
