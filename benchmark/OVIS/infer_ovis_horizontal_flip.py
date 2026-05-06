import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM

MODEL_ID = "AIDC-AI/Ovis2.5-9B"
MASTER_PROMPT_PATH = Path("./master_prompt.txt")
THINKING = False

LABELS = ["A", "B", "C", "D", "E"]  # Support up to 5 choices


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str, debug: bool = True):
    if debug:
        print(f"[{now_ts()}] {msg}", flush=True)


def hb_write(hb_path: Path, msg: str):
    # Overwrite heartbeat with latest status (easy tail/inspect)
    hb_path.write_text(f"[{now_ts()}] {msg}\n", encoding="utf-8")


def format_choices(choices):
    return "\n".join(f"{LABELS[i]}. {ch}" for i, ch in enumerate(choices))


def extract_letter(text: str) -> str:
    s = text.strip()
    if s and s[0] in LABELS:
        return s[0]
    for ch in LABELS:
        if ch in s:
            return ch
    return "?"


def ground_truth_to_letter(choices, ground_truth_str):
    for i, ch in enumerate(choices):
        if ch == ground_truth_str:
            return LABELS[i]
    return None


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=str, required=True)
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--limit", type=int, default=None, help="Max number of samples (default: full dataset)")
    ap.add_argument("--debug", action="store_true", help="Enable verbose step-by-step debug logging")
    args = ap.parse_args()

    debug = bool(args.debug)

    jsonl_path = Path(args.jsonl)
    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / "predictions.jsonl"
    sum_path = out_dir / "summary.json"
    hb_path = out_dir / "heartbeat.txt"

    hb_write(hb_path, "start")

    # Load master prompt
    t0 = time.time()
    master_prompt = MASTER_PROMPT_PATH.read_text(encoding="utf-8").strip()
    log(f"Loaded master_prompt.txt ({len(master_prompt)} chars)", debug)
    hb_write(hb_path, "master_prompt_loaded")

    # Load model
    log("Loading model...", debug)
    hb_write(hb_path, "loading_model")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    ).cuda()
    log(f"Model loaded on: {next(model.parameters()).device}", debug)
    hb_write(hb_path, "model_loaded")

    # Stats
    overall_correct = 0
    overall_total = 0
    per_skill = {}

    # Process samples
    with pred_path.open("w", encoding="utf-8") as pred_f:
        n = 0
        log(f"Opening JSONL: {jsonl_path}", debug)
        hb_write(hb_path, "jsonl_opened")

        for row in iter_jsonl(jsonl_path):
            if n == 0:
                hb_write(hb_path, "first_row_read")
            skill = row["skill"]
            rel_images = row["images"]
            question = row["question"]
            choices = row["choices"]
            ground_truth_str = row["ground_truth"]

            log(f"Sample {n}: skill={skill} n_images={len(rel_images)} n_choices={len(choices)}", debug)
            hb_write(hb_path, f"sample_{n}_start")

            # Load images
            log(f"Sample {n}: loading images...", debug)
            hb_write(hb_path, f"sample_{n}_loading_images")
            pil_images = []
            for name in rel_images:
                img_path = images_dir / name
                # This is a common hang point on NFS; log each path
                log(f"  opening {img_path}", debug)
                pil_images.append(Image.open(img_path).convert("RGB").transpose(Image.FLIP_LEFT_RIGHT))

            log(f"Sample {n}: images loaded", debug)
            hb_write(hb_path, f"sample_{n}_images_loaded")

            # Build prompt
            prompt_text = (
                f"{master_prompt}\n\n"
                f"{question}\n\n"
                f"Choices:\n{format_choices(choices)}\n\n"
                f"Answer with a SINGLE capital letter only: A, B, C, D, or E."
            )

            content = [{"type": "image", "image": im} for im in pil_images]
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]

            # Preprocess
            log(f"Sample {n}: preprocess_inputs start", debug)
            hb_write(hb_path, f"sample_{n}_preprocess_start")
            input_ids, pixel_values, grid_thws = model.preprocess_inputs(
                messages=messages,
                add_generation_prompt=True,
                enable_thinking=THINKING
            )
            hb_write(hb_path, f"sample_{n}_preprocess_done")
            log(f"Sample {n}: preprocess_inputs done", debug)

            input_ids = input_ids.cuda()
            pixel_values = pixel_values.cuda().to(model.dtype) if pixel_values is not None else None
            grid_thws = grid_thws.cuda() if grid_thws is not None else None

            # Generate
            log(f"Sample {n}: generate start", debug)
            hb_write(hb_path, f"sample_{n}_generate_start")
            with torch.inference_mode():
                outputs = model.generate(
                    inputs=input_ids,
                    pixel_values=pixel_values,
                    grid_thws=grid_thws,
                    max_new_tokens=6,
                    do_sample=False,
                    pad_token_id=model.text_tokenizer.pad_token_id,
                )
            hb_write(hb_path, f"sample_{n}_generate_done")
            log(f"Sample {n}: generate done", debug)

            decoded = model.text_tokenizer.decode(outputs[0], skip_special_tokens=True)
            pred = extract_letter(decoded)

            # Write prediction (flush immediately so file is never "empty" while running)
            record = {
                "skill": skill,
                "images": rel_images,
                "choices": choices,
                "ground_truth": ground_truth_str,
                "question": question,
                "prediction": pred,
            }
            pred_f.write(json.dumps(record) + "\n")
            pred_f.flush()

            if n == 0:
                hb_write(hb_path, "first_pred_written")

            # Update metrics
            overall_total += 1
            gt_letter = ground_truth_to_letter(choices, ground_truth_str)
            is_correct = 1 if (gt_letter is not None and pred == gt_letter) else 0
            overall_correct += is_correct

            if skill not in per_skill:
                per_skill[skill] = {"correct": 0, "total": 0}
            per_skill[skill]["total"] += 1
            per_skill[skill]["correct"] += is_correct

            log(f"Sample {n}: decoded={repr(decoded)} pred={pred} gt={gt_letter} correct={bool(is_correct)}", debug)
            hb_write(hb_path, f"sample_{n}_done")

            n += 1
            if args.limit is not None and n >= args.limit:
                break

    hb_write(hb_path, "loop_done")

    # Build summary
    per_skill_out = {}
    skill_accs = []
    for sk, st in per_skill.items():
        acc = st["correct"] / st["total"] if st["total"] > 0 else 0.0
        per_skill_out[sk] = {"accuracy": acc, "correct": st["correct"], "total": st["total"]}
        skill_accs.append(acc)

    overall_acc = overall_correct / overall_total if overall_total > 0 else 0.0
    macro_skill_acc = sum(skill_accs) / len(skill_accs) if skill_accs else 0.0

    summary = {
        "overall": {"accuracy": overall_acc, "correct": overall_correct, "total": overall_total},
        "macro_skill_accuracy": macro_skill_acc,
        "per_skill": per_skill_out,
    }

    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    hb_write(hb_path, "summary_written")

    log(f"Wrote: {pred_path}", debug)
    log(f"Wrote: {sum_path}", debug)
    log(f"Total runtime: {time.time() - t0:.1f}s", debug)


if __name__ == "__main__":
    main()
