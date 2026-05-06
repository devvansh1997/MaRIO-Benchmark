import argparse
import json
import os
import re
from typing import List, Optional, Tuple

import torch
import transformers
from PIL import Image
from transformers import AutoConfig

from oryx.conversation import conv_templates, SeparatorStyle
from oryx.model.builder import load_pretrained_model
from oryx.utils import disable_torch_init
from oryx.mm_utils import (
    get_model_name_from_path,
    KeywordsStoppingCriteria,
    process_anyres_highres_image_genli,
)
from oryx.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX


def preprocess_qwen(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
    system_message: str = "You are a helpful assistant.",
) -> torch.Tensor:
    roles = {"human": "<|im_start|>user", "gpt": "<|im_start|>assistant"}

    im_start, im_end = tokenizer.additional_special_tokens_ids
    nl_tokens = tokenizer("\n").input_ids
    _system = tokenizer("system").input_ids + nl_tokens

    input_ids = []

    source = sources
    if roles[source[0]["from"]] != roles["human"]:
        source = source[1:]

    input_id = []
    system = [im_start] + _system + tokenizer(system_message).input_ids + [im_end] + nl_tokens
    input_id += system

    for sentence in source:
        role = roles[sentence["from"]]
        if has_image and sentence["value"] is not None and "<image>" in sentence["value"]:
            num_image = len(re.findall(DEFAULT_IMAGE_TOKEN, sentence["value"]))
            texts = sentence["value"].split("<image>")
            _input_id = tokenizer(role).input_ids + nl_tokens
            for i, text in enumerate(texts):
                _input_id += tokenizer(text).input_ids
                if i < len(texts) - 1:
                    _input_id += [IMAGE_TOKEN_INDEX] + nl_tokens
            _input_id += [im_end] + nl_tokens
            assert sum([i == IMAGE_TOKEN_INDEX for i in _input_id]) == num_image
        else:
            if sentence["value"] is None:
                _input_id = tokenizer(role).input_ids + nl_tokens
            else:
                _input_id = (
                    tokenizer(role).input_ids
                    + nl_tokens
                    + tokenizer(sentence["value"]).input_ids
                    + [im_end]
                    + nl_tokens
                )
        input_id += _input_id

    input_ids.append(input_id)
    return torch.tensor(input_ids, dtype=torch.long)


def load_model(model_path: str, model_base: Optional[str], overwrite: bool = True):
    disable_torch_init()

    overwrite_config = None
    if overwrite:
        overwrite_config = {
            "mm_resampler_type": "dynamic_compressor",
            "patchify_video_feature": False,
            "attn_implementation": "sdpa" if torch.__version__ >= "2.1.2" else "eager",
        }
        _ = AutoConfig.from_pretrained(model_path)

    model_name = get_model_name_from_path(model_path)

    if "7b" in model_path.lower():
        tokenizer, model, image_processor, _context_len = load_pretrained_model(
            model_path,
            model_base,
            model_name,
            device_map="cuda:0",
            overwrite_config=overwrite_config,
        )
    else:
        tokenizer, model, image_processor, _context_len = load_pretrained_model(
            model_path,
            model_base,
            model_name,
            device_map="auto",
            overwrite_config=overwrite_config,
        )

    model.to("cuda").eval()
    return tokenizer, model, image_processor


def read_master_prompt(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"master_prompt.txt not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    return txt.strip()


def build_prompt(master_prompt: str, question: str, choices: List[str], n_images: int) -> str:
    """
    REQUIRED ORDER:
      1) <image> tokens
      2) master_prompt (from file)
      3) question (from JSON object)
      4) choices
    """
    letters = ["A", "B", "C", "D", "E"]
    if len(choices) not in (4, 5):
        raise ValueError(f"Expected 4 or 5 choices, got {len(choices)}")

    image_tokens = "<image>\n" * n_images
    choice_lines = [f"{letters[i]}) {choices[i]}" for i in range(len(choices))]

    prompt = (
        image_tokens
        + master_prompt.strip()
        + "\n\n"
        + question.strip()
        + "\n\n"
        + "\n".join(choice_lines)
        + "\n\nYou MUST respond with exactly ONE capital letter: "
        + "/".join(letters[: len(choices)])
        + ". No explanation."
    )
    return prompt


def extract_letter(raw_text: str, n_choices: int) -> Optional[str]:
    allowed = ["A", "B", "C", "D"] if n_choices == 4 else ["A", "B", "C", "D", "E"]
    s = (raw_text or "").strip().upper()

    m = re.search(r"\b([A-E])\b", s)
    if m:
        letter = m.group(1)
        return letter if letter in allowed else None

    m = re.search(r"^\s*([A-E])\s*[\)\.\:\-]?", s)
    if m:
        letter = m.group(1)
        return letter if letter in allowed else None

    return None

def letter_to_choice(choices: List[str], letter: str) -> Optional[str]:
    letters = ["A", "B", "C", "D", "E"]
    if letter not in letters:
        return None
    idx = letters.index(letter)
    if idx >= len(choices):
        return None
    return choices[idx]


def safe_acc(correct: int, total: int) -> float:
    return (correct / total) if total > 0 else 0.0


def preprocess_images(
    image_paths: List[str],
    image_processor,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[Tuple[int, int]]]:
    # Oryx expects LISTS: one tensor per image, each [1,3,H,W]
    image_processor.do_resize = False
    image_processor.do_center_crop = False

    images_list: List[torch.Tensor] = []
    images_highres_list: List[torch.Tensor] = []
    image_sizes: List[Tuple[int, int]] = []

    for p in image_paths:
        v = Image.open(p).convert("RGB")
        w, h = v.size
        w2, h2 = (w // 16) * 16, (h // 16) * 16
        v = v.resize((w2, h2))
        image_sizes.append((w2, h2))

        low, high = process_anyres_highres_image_genli(v, image_processor)
        images_list.append(low.to(dtype=torch.bfloat16, device="cuda"))
        images_highres_list.append(high.to(dtype=torch.bfloat16, device="cuda"))

    return images_list, images_highres_list, image_sizes


def predict_one(
    tokenizer,
    model,
    image_processor,
    master_prompt: str,
    image_paths: List[str],
    question: str,
    choices: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: Optional[float],
    num_beams: int,
    debug_prompt: bool = False,
) -> Tuple[str, Optional[str]]:
    prompt = build_prompt(master_prompt, question, choices, n_images=len(image_paths))

    if debug_prompt:
        print("=== PROMPT ===")
        print(prompt)

    input_ids = preprocess_qwen(
        [{"from": "human", "value": prompt}, {"from": "gpt", "value": None}],
        tokenizer,
        has_image=True,
        system_message="You are a helpful assistant.",
    ).to("cuda")

    images_list, images_highres_list, image_sizes = preprocess_images(image_paths, image_processor)

    conv = conv_templates["qwen_1_5"].copy()
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

    do_sample = True if temperature > 0 else False

    gen_kwargs = {
        "do_sample": do_sample,
        "num_beams": num_beams,
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "stopping_criteria": [stopping_criteria],
    }

    if do_sample:
        gen_kwargs["temperature"] = temperature
        if top_p is not None:
            gen_kwargs["top_p"] = top_p
    else:
        # Override model.generation_config non-defaults to avoid warnings in greedy/beam modes
        gen_kwargs["temperature"] = 1.0
        gen_kwargs["top_p"] = 1.0
        gen_kwargs["top_k"] = 50
    # Only pass sampling params when sampling is enabled to avoid warnings
    if do_sample:
        gen_kwargs["temperature"] = temperature
        if top_p is not None:
            gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            modalities=["image"] * len(images_list),
            images=images_list,
            images_highres=images_highres_list,
            image_sizes=image_sizes,
            **gen_kwargs,
        )

    raw = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    if raw.endswith(stop_str):
        raw = raw[: -len(stop_str)].strip()

    letter = extract_letter(raw, n_choices=len(choices))
    return raw, letter

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="THUdyh/Oryx-7b")
    parser.add_argument("--model-base", type=str, default=None)

    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--image-root", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None)

    # IMPORTANT: this is now a DIRECTORY
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory where predictions.jsonl and summary.json will be written.")

    parser.add_argument("--master-prompt", type=str, default="master_prompt.txt")
    parser.add_argument("--debug-prompt", action="store_true")

    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    pred_path = os.path.join(args.output, "predictions.jsonl")
    summary_path = os.path.join(args.output, "summary.json")
    print(f"INFO: writing predictions to: {pred_path}", flush=True)


    # --------------------------------------------------
    # Prepare output directory
    # --------------------------------------------------
    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)

    predictions_path = os.path.join(output_dir, "predictions.jsonl")
    summary_path = os.path.join(output_dir, "summary.json")

    # --------------------------------------------------
    # Load model + prompt
    # --------------------------------------------------
    master_prompt = read_master_prompt(args.master_prompt)
    tokenizer, model, image_processor = load_model(
        args.model_path, args.model_base, overwrite=args.overwrite
    )
    print("INFO: model loaded, starting dataset loop...", flush=True)
    with open(os.path.join(args.output, "HEARTBEAT.txt"), "w", encoding="utf-8") as hb:
        hb.write("model_loaded\n")


    per_skill = {}
    n_done = 0

    with open(args.input, "r", encoding="utf-8") as f_in, open(pred_path, "w", encoding="utf-8", buffering=1) as f_out:

        for line in f_in:
            if args.limit is not None and n_done >= args.limit:
                break

            line = line.strip()
            if not line:
                continue

            sample = json.loads(line)
            if n_done == 0:
                print("INFO: first sample parsed, running first inference...", flush=True)
                with open(os.path.join(args.output, "HEARTBEAT.txt"), "a", encoding="utf-8") as hb:
                    hb.write("first_sample_parsed\n")


            image_paths = [
                os.path.join(args.image_root, fn)
                for fn in sample["images"]
            ]

            raw, letter = predict_one(
                tokenizer=tokenizer,
                model=model,
                image_processor=image_processor,
                master_prompt=master_prompt,
                image_paths=image_paths,
                question=sample["question"],
                choices=sample["choices"],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                debug_prompt=args.debug_prompt,
            )

            prediction_letter = letter if letter is not None else "INVALID"

            # Write prediction JSONL
            out_obj = {
                "skill": sample["skill"],
                "images": sample["images"],
                "choices": sample["choices"],
                "ground_truth": sample["ground_truth"],
                "question": sample["question"],
                "prediction": prediction_letter,
            }

            f_out.write(json.dumps(out_obj) + "\n")
            f_out.flush()
            os.fsync(f_out.fileno())

            if n_done == 0:
                print("INFO: first prediction written.", flush=True)
                with open(os.path.join(args.output, "HEARTBEAT.txt"), "a", encoding="utf-8") as hb:
                    hb.write("first_pred_written\n")


            # --------------------------------------------------
            # Accuracy tracking
            # --------------------------------------------------
            letters = ["A", "B", "C", "D", "E"]
            pred_choice = None
            if prediction_letter in letters:
                idx = letters.index(prediction_letter)
                if idx < len(sample["choices"]):
                    pred_choice = sample["choices"][idx]

            is_correct = (pred_choice == sample["ground_truth"])
            skill = sample["skill"]

            if skill not in per_skill:
                per_skill[skill] = {"correct": 0, "total": 0}

            per_skill[skill]["total"] += 1
            if is_correct:
                per_skill[skill]["correct"] += 1

            print(f"[{n_done}] skill={skill} pred={prediction_letter} raw={raw!r}")
            n_done += 1

    # --------------------------------------------------
    # Build summary.json
    # --------------------------------------------------
    def safe_acc(c, t):
        return c / t if t > 0 else 0.0

    overall_correct = sum(v["correct"] for v in per_skill.values())
    overall_total = sum(v["total"] for v in per_skill.values())
    overall_acc = safe_acc(overall_correct, overall_total)

    per_skill_out = {}
    accs = []

    for skill, v in per_skill.items():
        acc = safe_acc(v["correct"], v["total"])
        per_skill_out[skill] = {
            "accuracy": acc,
            "correct": v["correct"],
            "total": v["total"],
        }
        accs.append(acc)

    macro_skill_accuracy = sum(accs) / len(accs) if accs else 0.0

    summary_obj = {
        "overall": {
            "accuracy": overall_acc,
            "correct": overall_correct,
            "total": overall_total,
        },
        "macro_skill_accuracy": macro_skill_accuracy,
        "per_skill": per_skill_out,
    }

    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(summary_obj, sf, indent=2)

    print("Predictions written to:", predictions_path)
    print("Summary written to:", summary_path)



if __name__ == "__main__":
    main()
