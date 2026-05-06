import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from PIL import Image as PILImage

import torch
import llava
from llava.media import Image
from transformers import GenerationConfig
from decord import VideoReader, cpu

SYSTEM_PROMPT = Path("master_prompt.txt").read_text(encoding="utf-8").strip()


def build_master_prompt() -> str:
    strict = (
        "\n\nThe question has exactly four answer options presented in alphabetical order (A, B, C, D).\n"
        "You MUST answer with exactly ONE capital letter: A, B, C, or D.\n"
        "Do not provide any explanation.\n"
    )
    return SYSTEM_PROMPT + strict


def build_question_choices_text(question: str, choices: list[str]) -> str:
    opts = "\n".join([f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(choices)])
    return (
        question.strip()
        + "\n\nChoices:\n"
        + opts
        + "\n\nAnswer with a SINGLE capital letter only."
    )


def build_interpolation_text() -> str:
    return (
        "An interpolation video illustrating visual correspondence between the agent views "
        "is also provided. You may use this video to support visual context when forming your answer."
    )


def extract_letter(text: str) -> str:
    if not text:
        return ""
    s = text.strip().upper()
    for ch in s:
        if ch in ("A", "B", "C", "D"):
            return ch
    return s[:1] if s else ""


def safe_acc(correct: int, total: int) -> float:
    return (correct / total) if total > 0 else 0.0


def stable_shuffle_seed(base_seed: int, sample_id, question: str) -> int:
    payload = f"{sample_id}||{question}".encode("utf-8")
    digest = hashlib.md5(payload).hexdigest()
    return base_seed + int(digest[:8], 16)


def resolve_video_paths(image_names: list[str], videos_root: Path) -> list[str]:
    stems = sorted([Path(x).stem for x in image_names])

    if len(stems) == 2:
        p = videos_root / f"{stems[0]}_{stems[1]}" / "diffusion.mp4"
        return [str(p)] if p.exists() else []

    if len(stems) == 3:
        full_triplet = videos_root / f"{stems[0]}_{stems[1]}_{stems[2]}" / "diffusion.mp4"
        if full_triplet.exists():
            return [str(full_triplet)]

        pairwise = []
        pairs = [
            (stems[0], stems[1]),
            (stems[0], stems[2]),
            (stems[1], stems[2]),
        ]
        for a, b in pairs:
            p = videos_root / f"{a}_{b}" / "diffusion.mp4"
            if p.exists():
                pairwise.append(str(p))
        return pairwise

    return []


def distribute_frames(total_frames: int, num_videos: int) -> list[int]:
    if total_frames <= 0 or num_videos <= 0:
        return []
    base = total_frames // num_videos
    rem = total_frames % num_videos
    counts = [base] * num_videos
    for i in range(rem):
        counts[i] += 1
    return counts


def uniform_sample_indices(num_available: int, num_to_sample: int) -> list[int]:
    if num_available <= 0 or num_to_sample <= 0:
        return []
    if num_to_sample >= num_available:
        return list(range(num_available))
    if num_to_sample == 1:
        return [num_available // 2]
    return [round(i * (num_available - 1) / (num_to_sample - 1)) for i in range(num_to_sample)]


def extract_video_frames(video_path: str, num_frames: int, temp_dir: Path, prefix: str) -> list[str]:
    if num_frames <= 0:
        return []

    vr = VideoReader(video_path, ctx=cpu(0))
    total = len(vr)
    if total == 0:
        return []

    idxs = uniform_sample_indices(total, num_frames)
    frames = vr.get_batch(idxs).asnumpy()

    frame_paths = []
    for i, frame in enumerate(frames):
        out_path = temp_dir / f"{prefix}_frame_{i:03d}.jpg"
        PILImage.fromarray(frame).save(out_path)
        frame_paths.append(str(out_path))

    return frame_paths


def reconstruct_correct_letter(choices: list[str], ground_truth_text: str) -> str:
    choice_to_letter = {choices[i]: chr(ord("A") + i) for i in range(4)}
    if ground_truth_text not in choice_to_letter:
        raise ValueError("ground_truth text not found in shuffled choices")
    return choice_to_letter[ground_truth_text]


def is_cuda_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda oom" in msg or isinstance(exc, torch.cuda.OutOfMemoryError)


def load_resume_state(predictions_path: Path):
    processed_ids = set()
    overall_total = 0
    overall_correct = 0
    per_skill = defaultdict(lambda: {"total": 0, "correct": 0})

    if not predictions_path.exists():
        return processed_ids, overall_total, overall_correct, per_skill

    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                sample_id = obj.get("sample_id")
                if sample_id is not None:
                    processed_ids.add(str(sample_id))

                skill = obj.get("skill", "unknown")
                choices = obj.get("choices", [])
                gt_text = obj.get("ground_truth", "")
                pred = obj.get("prediction", "")

                if len(choices) == 4 and gt_text:
                    gt_letter = reconstruct_correct_letter(choices, gt_text)
                    is_correct = pred == gt_letter
                    overall_total += 1
                    overall_correct += int(is_correct)
                    per_skill[skill]["total"] += 1
                    per_skill[skill]["correct"] += int(is_correct)
            except Exception:
                continue

    return processed_ids, overall_total, overall_correct, per_skill


def write_summary(summary_path: Path, overall_correct: int, overall_total: int, per_skill):
    per_skill_out = {}
    skill_accs = []

    for skill, s in per_skill.items():
        acc = safe_acc(s["correct"], s["total"])
        per_skill_out[skill] = {
            "accuracy": acc,
            "correct": s["correct"],
            "total": s["total"],
        }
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


def build_prompt_sequence(
    image_paths: list[str],
    video_frame_arrays: list,
    question: str,
    choices: list[str],
) -> list:
    prompt = []

    # 1) actual agent images first
    for p in image_paths:
        prompt.append(Image(p))

    # 2) master prompt
    prompt.append(build_master_prompt())

    # 3) interpolation images
    for frame in video_frame_arrays:
        prompt.append(Image(frame))

    # 4) interpolation text
    if len(video_frame_arrays) > 0:
        prompt.append(build_interpolation_text())

    # 5) question + choices
    prompt.append(build_question_choices_text(question, choices))

    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--videos_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_video_frames", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--model_path", default="Efficient-Large-Model/NVILA-8B")
    ap.add_argument("--max_new_tokens", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--do_sample", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_frames_dir = out_dir / "tmp_video_frames"
    temp_frames_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    summary_path = out_dir / "summary.json"

    if args.resume:
        processed_ids, overall_total, overall_correct, per_skill = load_resume_state(predictions_path)
        out_mode = "a"
        if args.debug:
            print(f"[DEBUG] resume enabled, found {len(processed_ids)} processed samples")
    else:
        processed_ids = set()
        overall_total = 0
        overall_correct = 0
        per_skill = defaultdict(lambda: {"total": 0, "correct": 0})
        out_mode = "w"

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

    eligible_seen = 0

    with open(predictions_path, out_mode, encoding="utf-8") as out_f:
        with open(args.jsonl, "r", encoding="utf-8") as f:
            for raw_idx, line in enumerate(f):
                try:
                    sample = json.loads(line)
                except Exception as e:
                    print(f"Error parsing line {raw_idx}: {e}")
                    continue

                try:
                    sample_id = str(sample.get("sample_id", raw_idx))
                    skill = sample["skill"]
                    images = sample["images"]
                    question = sample["question"]
                    choices_orig = list(sample["choices"])
                    gt_text = sample["ground_truth"]

                    if len(images) == 4:
                        if args.debug:
                            print(f"[DEBUG] skipping 4-image sample_id={sample_id}")
                        continue

                    if len(images) not in (2, 3):
                        if args.debug:
                            print(f"[DEBUG] skipping unsupported image count={len(images)} sample_id={sample_id}")
                        continue

                    if args.resume and sample_id in processed_ids:
                        if args.debug:
                            print(f"[DEBUG] resume skip sample_id={sample_id}")
                        continue

                    if args.limit is not None and eligible_seen >= args.limit:
                        break
                    eligible_seen += 1

                    if len(choices_orig) != 4:
                        raise ValueError("Expected exactly 4 choices")

                    rng = random.Random(stable_shuffle_seed(args.seed, sample_id, question))
                    choices = choices_orig[:]
                    rng.shuffle(choices)
                    gt_letter = reconstruct_correct_letter(choices, gt_text)

                    image_paths = [str(Path(args.images_dir) / p) for p in images]
                    for p in image_paths:
                        if not os.path.exists(p):
                            raise FileNotFoundError(p)

                    video_paths = resolve_video_paths(images, Path(args.videos_root))
                    video_error = None
                    appended_frames = []
                    appended_frame_count = 0

                    if args.debug:
                        print(f"[DEBUG] resolved_video_paths={video_paths}")

                    if args.num_video_frames > 0 and len(video_paths) > 0:
                        try:
                            frame_plan = distribute_frames(args.num_video_frames, len(video_paths))
                            for vid_idx, (vp, n_frames) in enumerate(zip(video_paths, frame_plan)):
                                appended_frames.extend(
                                    extract_video_frames(
                                        vp,
                                        n_frames,
                                        temp_frames_dir,
                                        prefix=f"sample_{sample_id}_video_{vid_idx}"
                                    )
                                )
                            appended_frame_count = len(appended_frames)
                        except Exception as e:
                            video_error = f"video_frame_extraction_failed: {type(e).__name__}: {e}"
                            appended_frames = []
                            appended_frame_count = 0

                    if args.debug:
                        print(f"[DEBUG] frames appended={appended_frame_count}")
                        print(f"[DEBUG] final visual input count={len(image_paths) + appended_frame_count}")

                    prompt = build_prompt_sequence(
                        image_paths=image_paths,
                        video_frame_arrays=appended_frames,
                        question=question,
                        choices=choices,
                    )

                    if args.debug:
                        prompt_text_for_len = (
                            build_master_prompt()
                            + "\n\n"
                            + (build_interpolation_text() + "\n\n" if appended_frame_count > 0 else "")
                            + build_question_choices_text(question, choices)
                        )
                        print(f"[DEBUG] prompt token length={len(prompt_text_for_len.split())}")

                    used_video = appended_frame_count > 0

                    try:
                        response = model.generate_content(prompt, generation_config=gen_cfg)
                    except Exception as e:
                        if used_video and is_cuda_oom_error(e):
                            if args.debug:
                                print(f"[DEBUG] CUDA OOM with video for sample_id={sample_id}, retrying images-only")
                            torch.cuda.empty_cache()

                            prompt = build_prompt_sequence(
                                image_paths=image_paths,
                                video_frame_arrays=[],
                                question=question,
                                choices=choices,
                            )
                            response = model.generate_content(prompt, generation_config=gen_cfg)
                            video_error = "oom_with_video_retry_images_only"
                            used_video = False
                            video_paths = []
                            appended_frame_count = 0
                        else:
                            raise

                    pred_letter = extract_letter(response)
                    is_correct = pred_letter == gt_letter

                    overall_total += 1
                    overall_correct += int(is_correct)
                    per_skill[skill]["total"] += 1
                    per_skill[skill]["correct"] += int(is_correct)

                    pred_obj = {
                        "sample_id": sample.get("sample_id", raw_idx),
                        "skill": skill,
                        "images": images,
                        "question": question,
                        "choices": choices,
                        "ground_truth": gt_text,
                        "prediction": pred_letter,
                        "used_video": used_video,
                        "video_paths": video_paths,
                        "num_video_frames": appended_frame_count,
                        "video_error": video_error,
                    }

                    out_f.write(json.dumps(pred_obj) + "\n")
                    out_f.flush()

                    if args.debug:
                        print(f"[DEBUG] prediction={pred_letter} ground_truth={gt_letter}")

                    print(f"Processed sample_id={sample_id}")

                except Exception as e:
                    print(f"Error at sample_id={sample.get('sample_id', raw_idx)}: {e}")
                    torch.cuda.empty_cache()
                    continue

    write_summary(summary_path, overall_correct, overall_total, per_skill)
    print(f"Wrote summary to: {summary_path}")


if __name__ == "__main__":
    main()