import argparse
import sys
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration, LlavaNextVideoProcessor, LlavaNextVideoForConditionalGeneration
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

def load_and_preprocess(path):
    """Open an image"""
    img = Image.open(path).convert("RGB")
    return img


def run_inference(image_paths, prompt_file, output_file, model, processor, max_new_tokens, video_path=None):
    """Run inference on multiple images with the given prompt."""
    
    with open(prompt_file, 'r', encoding='utf-8') as f:
        prompt = f.read()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load images
    images = [load_and_preprocess(img_path) for img_path in image_paths]

    if video_path is not None:
        video = load_video(video_path)
        video_prompt = "An interpolation video illustrating visual correspondence between the agent views is also provided - the first frame of which is placed immediately after the final agent's viewpoint. You may use this video as supporting visual context when forming your answer."
        for frame in video:
            images.append(frame)
    else:
        video_prompt = ""

    # Build conversation with images
    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": prompts.SYSTEM_PROMPT}]
        },
        {
            "role": "user",
            "content": [
                *[{"type": "image"} for _ in images],
                {"type": "text", "text": prompt + video_prompt + "Answer with exactly one letter: 'A', 'B', 'C', or 'D'. Do not explain your answer."}
            ]
        }
    ]
    
    # Apply chat template
    prompt_text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    
    # Process inputs
    inputs = processor(
        images=images,
        text=prompt_text,
        return_tensors="pt",
        padding=True
    )

    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )
    
    # Decode (strip input tokens)
    input_len = inputs["input_ids"].shape[1]
    generated_ids_trimmed = generated_ids[:, input_len:]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0].strip()

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(output_text)


def run_main(images, prompt_file, output_file, model, tokenizer, max_new_tokens, flipped, video_path=None):
    run_inference(
        image_paths=images,
        prompt_file=prompt_file,
        output_file=output_file,
        model=model,
        processor=tokenizer,
        max_new_tokens=int(max_new_tokens),
        video_path=video_path
    )
