import argparse
import json
import os
import random
from pathlib import Path
from collections import defaultdict

import llava
from llava.media import Image
from transformers import GenerationConfig
from PIL import Image as PILImage

SYSTEM_PROMPT = Path("master_prompt.txt").read_text(encoding="utf-8").strip()


def build_prompt(question: str, choices: list[str]) -> str:
    opts = "\n".join([f"{chr(ord('A')+i)}) {c}" for i, c in enumerate(choices)])
    strict = (
        "\n\nThe question has exactly four answer options presented in alphabetical order (A, B, C, D).\n"
        "You MUST answer with exactly ONE capital letter: A, B, C, or D.\n"
        "Do not provide any explanation.\n\n"
    )
    return SYSTEM_PROMPT + strict + question.strip() + "\n\nChoices:\n" + opts + "\n\nAnswer:"


def extract_letter(text: str) -> str:
    if not text:
        return ""
    s = text.strip().upper()
    # take first A/B/C/D we see
    for ch in s:
        if ch in ("A", "B", "C", "D"):
            return ch
    return s[:1] if s else ""


def safe_acc(correct: int, total: int) -> float:
    return (correct / total) if total > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--output_dir", default="output_vila_1")
    ap.add_argument("--model_path", default="Efficient-Large-Model/NVILA-8B")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--do_sample", type=int, default=0)  # 0/1
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    summary_path = out_dir / "summary.json"

    # temp/cache directory for flipped images
    flip_dir = out_dir / "flipped_images"
    flip_dir.mkdir(parents=True, exist_ok=True)

    # Load model ONCE
    model = llava.load(args.model_path, model_base=None)
    model = model.cuda()
    model.eval()

    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=bool(args.do_sample),
        temperature=args.temperature if bool(args.do_sample) else None,
        top_p=None,
        num_beams=1,
        use_cache=True,
    )

    overall_total = 0
    overall_correct = 0
    per_skill = defaultdict(lambda: {"total": 0, "correct": 0})

    with open(predictions_path, "w", encoding="utf-8") as out_f:
        with open(args.jsonl, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx < args.start:
                    continue
                if args.limit is not None and (idx - args.start) >= args.limit:
                    break

                try:
                    sample = json.loads(line)
                    skill = sample["skill"]
                    images = sample["images"]
                    question = sample["question"]
                    choices_orig = list(sample["choices"])
                    gt_text = sample["ground_truth"]

                    if len(choices_orig) != 4:
                        raise ValueError("Expected exactly 4 choices")

                    rng = random.Random(args.seed + idx)
                    choices = choices_orig[:]
                    rng.shuffle(choices)

                    choice_to_letter = {choices[i]: chr(ord("A") + i) for i in range(4)}
                    if gt_text not in choice_to_letter:
                        raise ValueError("ground_truth text not found in shuffled choices")
                    gt_letter = choice_to_letter[gt_text]

                    # Create/use flipped versions of every image before sending to VILA
                    media_paths = []
                    for img_name in images:
                        orig_path = Path(args.images_dir) / img_name
                        if not orig_path.exists():
                            raise FileNotFoundError(orig_path)

                        flipped_path = flip_dir / f"flip_{img_name}"
                        flipped_path.parent.mkdir(parents=True, exist_ok=True)

                        if not flipped_path.exists():
                            img = PILImage.open(orig_path).convert("RGB")
                            flipped = img.transpose(PILImage.FLIP_LEFT_RIGHT)
                            flipped.save(flipped_path)

                        media_paths.append(str(flipped_path))

                    prompt_text = build_prompt(question, choices)

                    # Build multi-modal prompt list exactly like vila-infer
                    prompt = [Image(p) for p in media_paths]
                    prompt.append(prompt_text)

                    response = model.generate_content(prompt, generation_config=gen_cfg)
                    pred_letter = extract_letter(response)

                    is_correct = (pred_letter == gt_letter)
                    overall_total += 1
                    overall_correct += int(is_correct)
                    per_skill[skill]["total"] += 1
                    per_skill[skill]["correct"] += int(is_correct)

                    pred_obj = {
                        "skill": skill,
                        "images": images,
                        "choices": choices,
                        "ground_truth": gt_text,
                        "question": question,
                        "prediction": pred_letter,
                    }
                    out_f.write(json.dumps(pred_obj) + "\n")
                    if overall_total % 10 == 0:
                        out_f.flush()

                    print(f"Processed sample {idx}")

                except Exception as e:
                    print(f"Error at idx {idx}: {e}")
                    continue

    per_skill_out = {}
    skill_accs = []
    for skill, s in per_skill.items():
        acc = safe_acc(s["correct"], s["total"])
        per_skill_out[skill] = {"accuracy": acc, "correct": s["correct"], "total": s["total"]}
        skill_accs.append(acc)

    summary = {
        "overall": {
            "accuracy": safe_acc(overall_correct, overall_total),
            "correct": overall_correct,
            "total": overall_total,
        },
        "macro_skill_accuracy": (sum(skill_accs) / len(skill_accs)) if skill_accs else 0.0,
        "per_skill": per_skill_out,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote summary to: {summary_path}")


if __name__ == "__main__":
    main()