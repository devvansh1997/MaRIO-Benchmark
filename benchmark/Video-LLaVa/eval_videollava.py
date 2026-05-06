import argparse
import json
import os
import random
import re
import string
import sys
import time
from collections import defaultdict

import torch

from videollava.constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from videollava.conversation import SeparatorStyle, conv_templates
from videollava.mm_utils import (
    KeywordsStoppingCriteria,
    get_model_name_from_path,
    tokenizer_image_token,
)
from videollava.model.builder import load_pretrained_model
from videollava.utils import disable_torch_init


SYSTEM_PROMPT = """
You are an AI assistant performing an academic benchmark evaluation.
You will be given one question and a set of answer choices labeled with letters (A, B, C, ...).

You MUST respond with exactly ONE letter corresponding to your chosen option (for example: A).
Do NOT provide explanations, reasoning, analysis, or any additional text.
Do NOT include multiple answers.
Your response must consist of a single line containing only the letter.

The answer MUST be based strictly on the visual evidence in the provided images.
If more than one option appears plausible, select the single most consistent option with the given views.
""".strip()

LETTERS = string.ascii_uppercase  # A-Z (supports up to 26 choices)


def iter_jsonl(path: str):
    with open(path, "r") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_no, json.loads(line)
            except Exception as e:
                print(f"[WARN] bad json at line {line_no}: {e}", file=sys.stderr)


def build_prompt(question: str, choices: list[str]) -> tuple[str, str]:
    """
    Returns: (prompt_text, valid_letters)
    """
    if not isinstance(choices, list) or len(choices) < 2:
        raise ValueError(f"Expected >=2 choices, got: {choices}")

    if len(choices) > len(LETTERS):
        raise ValueError(f"Too many choices ({len(choices)}). Max supported: {len(LETTERS)}")

    valid_letters = LETTERS[: len(choices)]
    letters_list = ", ".join(valid_letters)

    choice_lines = []
    for i, c in enumerate(choices):
        choice_lines.append(f"{valid_letters[i]}) {c}")
    choices_str = "\n".join(choice_lines)

    prompt = (
        SYSTEM_PROMPT
        + "\n\n"
        + f"You MUST respond with exactly ONE letter from: {letters_list}.\n\n"
        + "QUESTION:\n"
        + question.strip()
        + "\n\n"
        + "CHOICES:\n"
        + choices_str
        + "\n"
        + "ANSWER:"
    )
    return prompt, valid_letters


def extract_answer_letter(text: str, valid_letters: str) -> str | None:
    """
    Extract a single answer letter from model output.
    Accepts: 'A', 'A.', 'A)', 'Answer: A', etc.
    """
    if not text:
        return None

    s = text.strip().upper()

    if s and s[0] in valid_letters:
        return s[0]

    pat = r"(?:^|\s)([" + re.escape(valid_letters) + r"])(?:\s|$|[\).,:;])"
    m = re.search(pat, s)
    return m.group(1) if m else None


def load_visual_tensors(paths: list[str], image_processor):
    tensors = []
    special_tokens = []

    for p in paths:
        # Video-LLaVA's LanguageBind image processor accepts a path
        t = image_processor.preprocess(p, return_tensors="pt")["pixel_values"][0]
        t = t.to(dtype=torch.float16)
        tensors.append(t)
        special_tokens.append(DEFAULT_IMAGE_TOKEN)

    return tensors, special_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--images", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means run all")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--resume", action="store_true", help="Skip items already in predictions.jsonl")

    parser.add_argument("--model-path", type=str, default="LanguageBind/Video-LLaVA-7B")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--conv-mode", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)

    os.makedirs(args.output, exist_ok=True)
    pred_path = os.path.join(args.output, "predictions.jsonl")
    summary_path = os.path.join(args.output, "summary.json")

    # Resume support (simple: store processed keys by (skill, tuple(images), question))
    done_keys = set()
    if args.resume and os.path.exists(pred_path):
        with open(pred_path, "r") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    k = (obj.get("skill"), tuple(obj.get("images", [])), obj.get("question"))
                    done_keys.add(k)
                except Exception:
                    continue
        print(f"[INFO] resume enabled: found {len(done_keys)} existing predictions")

    disable_torch_init()

    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, processor, _context_len = load_pretrained_model(
        args.model_path,
        args.model_base,
        model_name,
        args.load_8bit,
        args.load_4bit,
        device=args.device,
        cache_dir=args.cache_dir,
    )
    image_processor = processor["image"]

    # Conv mode inference (same as their cli.py logic)
    if "llama-2" in model_name.lower():
        auto_conv_mode = "llava_llama_2"
    elif "v1" in model_name.lower():
        auto_conv_mode = "llava_v1"
    elif "mpt" in model_name.lower():
        auto_conv_mode = "mpt"
    else:
        auto_conv_mode = "llava_v0"

    if args.conv_mode is not None and args.conv_mode != auto_conv_mode:
        print(
            f"[WARNING] auto conv_mode={auto_conv_mode}, but using --conv-mode={args.conv_mode}"
        )
    else:
        args.conv_mode = auto_conv_mode

    conv_template = conv_templates[args.conv_mode]

    # Stats
    total_seen = 0
    total_pred = 0
    total_correct = 0
    total_skipped = 0
    skipped_reasons = defaultdict(int)
    per_skill = defaultdict(lambda: {"correct": 0, "total": 0})

    t0 = time.time()

    with open(pred_path, "a") as pred_f:
        for line_no, sample in iter_jsonl(args.input):
            if args.limit and total_seen >= args.limit:
                break
            total_seen += 1

            skill = sample.get("skill", "unknown")
            images = sample.get("images", [])
            question = sample.get("question", "")
            gt = sample.get("ground_truth", "")
            base_choices = sample.get("choices", [])

            # Resume key
            key = (skill, tuple(images), question)
            if key in done_keys:
                continue

            # Validate
            if not images or not isinstance(images, list):
                total_skipped += 1
                skipped_reasons["bad_images_field"] += 1
                continue

            if not base_choices or not isinstance(base_choices, list):
                total_skipped += 1
                skipped_reasons["bad_choices_field"] += 1
                continue

            if gt not in base_choices:
                total_skipped += 1
                skipped_reasons["gt_not_in_choices"] += 1
                continue

            if len(base_choices) > len(LETTERS):
                total_skipped += 1
                skipped_reasons["too_many_choices"] += 1
                continue

            # Shuffle choices (preserve strings exactly)
            choices = list(base_choices)
            random.shuffle(choices)

            # Prompt + valid letters
            try:
                prompt_text, valid_letters = build_prompt(question, choices)
            except Exception as e:
                total_skipped += 1
                skipped_reasons[f"prompt_build_error:{type(e).__name__}"] += 1
                continue

            gt_letter = valid_letters[choices.index(gt)]

            # Resolve absolute image paths
            img_paths = [os.path.join(args.images, p) for p in images]

            # Load tensors + tokens
            try:
                tensors, special_tokens = load_visual_tensors(img_paths, image_processor)
                tensors = [t.to(model.device) for t in tensors]
            except PermissionError as e:
                total_skipped += 1
                skipped_reasons["permission_error"] += 1
                if args.debug:
                    print(f"[SKIP] line {line_no}: permission error: {e}")
                continue
            except FileNotFoundError as e:
                total_skipped += 1
                skipped_reasons["file_not_found"] += 1
                if args.debug:
                    print(f"[SKIP] line {line_no}: missing file: {e}")
                continue
            except Exception as e:
                total_skipped += 1
                skipped_reasons[f"image_load_error:{type(e).__name__}"] += 1
                if args.debug:
                    print(f"[SKIP] line {line_no}: image load error: {e}")
                continue

            # Build conversation (first message includes image tokens)
            conv = conv_template.copy()
            if "mpt" in model_name.lower():
                roles = ("user", "assistant")
            else:
                roles = conv.roles

            if getattr(model.config, "mm_use_im_start_end", False):
                vision_prefix = "".join(
                    [DEFAULT_IM_START_TOKEN + tok + DEFAULT_IM_END_TOKEN for tok in special_tokens]
                )
            else:
                vision_prefix = "".join(special_tokens)

            user_msg = vision_prefix + "\n" + prompt_text
            conv.append_message(roles[0], user_msg)
            conv.append_message(roles[1], None)
            full_prompt = conv.get_prompt()

            input_ids = (
                tokenizer_image_token(full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
                .unsqueeze(0)
                .to(model.device)
            )

            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

            # Generate
            with torch.inference_mode():
                out_ids = model.generate(
                    input_ids,
                    images=tensors,
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                    stopping_criteria=[stopping_criteria],
                )

            out_text = tokenizer.decode(out_ids[0, input_ids.shape[1] :]).strip()
            pred_letter = extract_answer_letter(out_text, valid_letters) or ""

            is_correct = pred_letter == gt_letter

            total_pred += 1
            if is_correct:
                total_correct += 1

            per_skill[skill]["total"] += 1
            if is_correct:
                per_skill[skill]["correct"] += 1

            record = {
                "skill": skill,
                "images": images,
                "choices": choices,
                "ground_truth": gt,
                "question": question,
                "prediction": pred_letter,
            }
            pred_f.write(json.dumps(record) + "\n")
            pred_f.flush()

            if args.debug:
                print(f"[DEBUG] line={line_no} n_visual_inputs={len(images)}")
                print(f"[DEBUG] n_special_tokens={len(special_tokens)} prompt_image_token_count={len(special_tokens)}")
                for i, t in enumerate(tensors):
                    print(f"[DEBUG] tensor[{i}].shape: {tuple(t.shape)}")
                print(f"[DEBUG] decoded_completion_only: {out_text!r}")
                print(f"[DEBUG] extracted_letter: {pred_letter}")
                print(f"[DEBUG] gt_letter: {gt_letter} is_correct={is_correct}")

    elapsed = time.time() - t0
    overall_acc = (total_correct / total_pred) if total_pred else 0.0

    summary = {
        "input": args.input,
        "images_dir": args.images,
        "model_path": args.model_path,
        "output_dir": args.output,
        "limit": args.limit,
        "seed": args.seed,
        "time_seconds": elapsed,
        "total_rows_seen": total_seen,
        "total_predictions": total_pred,
        "total_correct": total_correct,
        "overall_accuracy": overall_acc,
        "total_skipped": total_skipped,
        "skipped_reasons": dict(sorted(skipped_reasons.items(), key=lambda x: (-x[1], x[0]))),
        "per_skill": {
            k: {
                "accuracy": (v["correct"] / v["total"]) if v["total"] else 0.0,
                "correct": v["correct"],
                "total": v["total"],
            }
            for k, v in sorted(per_skill.items())
        },
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote: {pred_path}")
    print(f"Wrote: {summary_path}")
    print(f"Overall accuracy: {overall_acc:.4f} ({total_correct}/{total_pred})")


if __name__ == "__main__":
    main()