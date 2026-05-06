import argparse
import sys
import torch
from PIL import Image
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info


from . import prompts

import torch
import torch.nn.functional as F

def load_and_preprocess(path):
    """Open an image"""
    img = Image.open(path).convert("RGB")
    return img


def run_inference(image_paths, prompt_file, output_file, model, processor, max_new_tokens, video_path=None):
    """Run inference on multiple images with the given prompt."""
    
    with open(prompt_file, 'r', encoding='utf-8') as f:
        prompt = f.read()
    
    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"


    # Load and resize all images
    images = [load_and_preprocess(img_path) for img_path in image_paths]
    
    # Build message content with all images
    content = []
    for img in images:
        content.append({"type": "image", "image": img})
    if video_path is not None:
        content.append({"type": "video", "video": video_path, "max_pixels": 360*420, "fps":8})
        content.append({"type": "text", "text": prompt+" An interpolation video illustrating visual correspondence between the agent views is also provided. You may use this video as supporting visual context when forming your answer."})
    else:
        content.append({"type": "text", "text": prompt})


    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": prompts.SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": content,
        }
    ]

    # Prepare inputs
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=None,
        padding=True,
        return_tensors="pt",
    )
    model.eval()

    # Move tensors to the model's first device (works with device_map sharding)
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}


    # Inference
    import torch.nn.functional as F

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            use_cache=False,   # helps memory, esp. since only 1 token
        )

    # logits for the one generated step
    scores = out.scores[0]
    probs = F.softmax(scores, dim=-1)

    tokenizer = processor.tokenizer
    choices = ["A", "B", "C", "D"]
    variants = [c for c in choices]

    ans_token_ids = [tokenizer.encode(v, add_special_tokens=False)[0] for v in variants]
    lm_probs = [probs[0, tid].item() for tid in ans_token_ids]

    pred = choices[int(torch.argmax(torch.tensor(lm_probs)).item())]
    print("probs:", dict(zip(choices, lm_probs)), "pred:", pred)


    del inputs
    torch.cuda.empty_cache()
    print(f"Output text: {pred}")
    
    # Write output to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(pred)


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

