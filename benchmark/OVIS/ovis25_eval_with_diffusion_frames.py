import argparse
import gc
import json
import time
import random
import re
import hashlib
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM

# Prefer decord for uniform frame sampling
try:
    from decord import VideoReader, cpu  # type: ignore
    HAVE_DECORD = True
except Exception:
    HAVE_DECORD = False

MODEL_ID = "AIDC-AI/Ovis2.5-9B"
MASTER_PROMPT_PATH = Path("./master_prompt.txt")
THINKING = False

LABELS = ["A", "B", "C", "D", "E"]  # Support up to 5 choices

LETTER_RE = re.compile(
    r"^\s*([A-E])\s*$|^\s*([A-E])\s*[\)\.\:\-]\s*|answer\s*[:\-]?\s*([A-E])",
    flags=re.IGNORECASE,
)

VIDEO_HINT_LINE = (
    "An interpolation video illustrating visual correspondence between the agent views, the sampled frames of which are also provided. "
    "You may use this video to support visual context when forming your answer."
)


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str, debug: bool = True):
    if debug:
        print(f"[{now_ts()}] {msg}", flush=True)


def hb_write(hb_path: Path, msg: str):
    hb_path.write_text(f"[{now_ts()}] {msg}\n", encoding="utf-8")


def format_choices(choices):
    return "\n".join(f"{LABELS[i]}. {ch}" for i, ch in enumerate(choices))


def extract_letter(text: str) -> str:
    s = (text or "").strip().upper()
    if not s:
        return "?"
    # Exact single-letter
    if len(s) == 1 and s in LABELS:
        return s

    m = LETTER_RE.search(text)
    if m:
        for g in m.groups():
            if g:
                g2 = g.upper()
                if g2 in LABELS:
                    return g2

    # Fallback: first occurrence scan (loose)
    for ch in LABELS:
        if ch in s:
            return ch
    return "?"


def deterministic_int(s: str) -> int:
    h = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def shuffle_choices_seeded(choices, ground_truth_str, base_seed: int, sample_key: str):
    """
    Shuffle choices deterministically per sample and recompute GT letter.
    ground_truth_str is the correct choice TEXT (as in your current JSONL).
    Returns: (shuffled_choices, gt_letter_after_shuffle)
    """
    if ground_truth_str not in choices:
        return None, None

    gt_idx = choices.index(ground_truth_str)

    idxs = list(range(len(choices)))
    rng = random.Random(base_seed + deterministic_int(sample_key))
    rng.shuffle(idxs)

    shuf_choices = [choices[i] for i in idxs]
    new_gt_idx = idxs.index(gt_idx)
    gt_letter = LABELS[new_gt_idx]
    return shuf_choices, gt_letter


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def stems_from_images(rel_images):
    return [Path(x).stem for x in rel_images]


def sorted_folder_name(stems):
    return "_".join(sorted(stems))


def resolve_video_paths(rel_images, videos_root: Path):
    """
    Implements your order-invariant folder rule.
    For 2 images: <sorted(stemA, stemB)>/diffusion.mp4
    For 3 images: try triplet first, else pairwise (A_B, A_C, B_C) if exist.
    Returns list of candidate existing paths (may be empty).
    """
    stems = stems_from_images(rel_images)

    paths = []
    if len(stems) == 2:
        folder = sorted_folder_name(stems)
        p = videos_root / folder / "diffusion.mp4"
        if p.is_file():
            paths.append(p)
        return paths

    if len(stems) == 3:
        folder3 = sorted_folder_name(stems)
        p3 = videos_root / folder3 / "diffusion.mp4"
        if p3.is_file():
            paths.append(p3)
            return paths

        a, b, c = stems
        pair_folders = [
            sorted_folder_name([a, b]),
            sorted_folder_name([a, c]),
            sorted_folder_name([b, c]),
        ]
        for fd in pair_folders:
            p2 = videos_root / fd / "diffusion.mp4"
            if p2.is_file():
                paths.append(p2)
        return paths

    return []


def uniform_frame_indices(num_frames_total: int, k: int):
    if num_frames_total <= 0:
        return []
    if k <= 1:
        return [num_frames_total // 2]
    return [int(round(i * (num_frames_total - 1) / (k - 1))) for i in range(k)]


def allocate_frames(total_k: int, n_videos: int):
    if n_videos <= 0:
        return []
    base = total_k // n_videos
    rem = total_k % n_videos
    alloc = [base] * n_videos
    for i in range(rem):
        alloc[i] += 1
    return alloc


def sample_frames_decord(video_path: Path, k: int):
    vr = VideoReader(str(video_path), ctx=cpu(0))
    n = len(vr)
    idxs = uniform_frame_indices(n, k)
    batch = vr.get_batch(idxs).asnumpy()  # (k, H, W, 3)
    frames = []
    for arr in batch:
        frames.append(Image.fromarray(arr).convert("RGB"))
    return frames


def load_done_sample_ids(pred_path: Path):
    done = set()
    if not pred_path.is_file():
        return done
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                sid = rec.get("sample_id", None)
                if sid is not None:
                    done.add(str(sid))
            except Exception:
                continue
    return done


def gpu_mem_str():
    if not torch.cuda.is_available():
        return "cuda_unavailable"
    alloc = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    max_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
    return (
        f"alloc={alloc:.2f}GB reserved={reserved:.2f}GB "
        f"max_alloc={max_alloc:.2f}GB max_reserved={max_reserved:.2f}GB"
    )


def periodic_cleanup(debug: bool = False, note: str = ""):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if debug:
            log(f"[MEM][cleanup] {note} {gpu_mem_str()}", debug)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=str, required=True)
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    # Diffusion video augmentation
    ap.add_argument("--videos_root", type=str, default=None,
                    help="Root containing order-invariant diffusion folders (…/inter_combinations)")
    ap.add_argument("--num_video_frames", type=int, default=8,
                    help="Total uniformly sampled frames appended per sample (default: 8)")
    ap.add_argument("--strict_video", action="store_true",
                    help="If set, skip samples where usable video frames are not available")

    # Seeded shuffle + resume
    ap.add_argument("--seed", type=int, default=1337, help="Deterministic seed for per-sample shuffling")
    ap.add_argument("--resume", action="store_true",
                    help="Append to predictions.jsonl and skip sample_ids already present")

    ap.add_argument("--limit", type=int, default=None, help="Max number of eligible samples (default: full dataset)")
    ap.add_argument("--debug", action="store_true", help="Enable verbose step-by-step debug logging")

    # Memory-only controls
    ap.add_argument("--cleanup_every", type=int, default=25,
                    help="Run gc.collect() + torch.cuda.empty_cache() every N processed samples")
    ap.add_argument("--mem_log_every", type=int, default=0,
                    help="Log GPU memory every N processed samples; 0 disables periodic memory logging")

    args = ap.parse_args()

    debug = bool(args.debug)

    jsonl_path = Path(args.jsonl)
    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / "predictions.jsonl"
    sum_path = out_dir / "summary.json"
    hb_path = out_dir / "heartbeat.txt"

    videos_root = Path(args.videos_root) if args.videos_root else None
    if args.num_video_frames < 0:
        raise ValueError("--num_video_frames must be >= 0")

    if args.num_video_frames > 0 and videos_root is not None and not HAVE_DECORD:
        log("[WARN] decord is not available. Video decoding will fail unless you install decord.", True)

    hb_write(hb_path, "start")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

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
    model.eval()
    log(f"Model loaded on: {next(model.parameters()).device}", debug)
    if debug:
        log(f"[MEM][after_model_load] {gpu_mem_str()}", debug)
    hb_write(hb_path, "model_loaded")

    # Resume bookkeeping
    done_ids = set()
    if args.resume:
        done_ids = load_done_sample_ids(pred_path)
        log(f"Resume enabled. Found {len(done_ids)} existing sample_ids in {pred_path}", debug)

    # Stats
    overall_correct = 0
    overall_total = 0
    per_skill = {}

    # Process samples
    mode = "a" if args.resume else "w"
    with pred_path.open(mode, encoding="utf-8") as pred_f:
        n_eligible = 0
        row_idx = -1

        log(f"Opening JSONL: {jsonl_path}", debug)
        hb_write(hb_path, "jsonl_opened")

        for row in iter_jsonl(jsonl_path):
            row_idx += 1

            # sample_id: use provided id if present else row index
            sample_id = row.get("sample_id", row.get("id", row_idx))
            sample_id_str = str(sample_id)

            # Skip if already processed
            if args.resume and sample_id_str in done_ids:
                continue

            skill = row["skill"]
            rel_images = row["images"]
            question = row["question"]
            choices = row["choices"]
            ground_truth_str = row["ground_truth"]

            # Only process 2 or 3 images; skip 4 explicitly
            n_imgs = len(rel_images)
            if n_imgs == 4:
                continue
            if n_imgs not in (2, 3):
                continue

            # Keep support up to 5 choices
            if len(choices) > len(LABELS):
                continue

            # Limit counts only eligible (post-skip)
            if args.limit is not None and n_eligible >= args.limit:
                break

            if n_eligible == 0:
                hb_write(hb_path, "first_row_read")

            log(f"Eligible {n_eligible}: sample_id={sample_id_str} skill={skill} n_images={n_imgs} n_choices={len(choices)}", debug)
            hb_write(hb_path, f"sample_{n_eligible}_start")

            # Shuffle choices deterministically and recompute GT letter
            sample_key = f"{sample_id_str}|{question}"
            shuf_choices, gt_letter = shuffle_choices_seeded(choices, ground_truth_str, args.seed, sample_key)
            if shuf_choices is None or gt_letter is None:
                log(f"Sample {n_eligible}: GT not found in choices; skipping sample_id={sample_id_str}", debug)
                continue

            # Keep refs local so we can always clean them up
            used_video = False
            video_paths_used = []
            num_video_frames_appended = 0
            video_error = None
            video_frames = None
            pil_images = None
            content = None
            messages = None
            input_ids = None
            pixel_values = None
            grid_thws = None
            outputs = None
            decoded = None
            prompt_len_tokens = None

            try:
                # Resolve video paths + sample frames
                video_frames = []
                if videos_root is not None and args.num_video_frames > 0:
                    resolved = resolve_video_paths(rel_images, videos_root)
                    if debug:
                        log(f"Sample {n_eligible}: resolved_video_paths={ [str(p) for p in resolved] }", debug)

                    if resolved:
                        if not HAVE_DECORD:
                            video_error = "decord_not_available"
                        else:
                            try:
                                alloc = allocate_frames(args.num_video_frames, len(resolved))
                                for vp, k in zip(resolved, alloc):
                                    if k <= 0:
                                        continue
                                    frames = sample_frames_decord(vp, k)
                                    if frames:
                                        video_frames.extend(frames)
                                        video_paths_used.append(str(vp))
                                if video_frames:
                                    used_video = True
                                    num_video_frames_appended = len(video_frames)
                            except Exception as ex:
                                video_error = f"video_decode_failed: {ex}"
                                used_video = False
                                video_frames = []
                                video_paths_used = []
                                num_video_frames_appended = 0

                if (not used_video) and args.strict_video:
                    log(f"Sample {n_eligible}: strict_video on and no usable video; skipping sample_id={sample_id_str}", debug)
                    continue

                # Load images
                log(f"Sample {n_eligible}: loading images...", debug)
                hb_write(hb_path, f"sample_{n_eligible}_loading_images")
                pil_images = []
                for name in rel_images:
                    img_path = images_dir / name
                    log(f"  opening {img_path}", debug)
                    with Image.open(img_path) as im:
                        pil_images.append(im.convert("RGB"))
                log(f"Sample {n_eligible}: images loaded", debug)
                hb_write(hb_path, f"sample_{n_eligible}_images_loaded")

                # Build prompt (prepend video hint only when video frames included)
                prompt_text = (
                    f"{master_prompt}\n\n"
                    f"{VIDEO_HINT_LINE}\n\n" if used_video else f"{master_prompt}\n\n"
                )
                prompt_text += (
                    f"{question}\n\n"
                    f"Choices:\n{format_choices(shuf_choices)}\n\n"
                    f"Answer with a SINGLE capital letter only: A, B, C, D, or E."
                )

                # Build multimodal messages: base images + optional video frames + text
                content = [{"type": "image", "image": im} for im in pil_images]
                if used_video:
                    content.extend([{"type": "image", "image": im} for im in video_frames])
                content.append({"type": "text", "text": prompt_text})
                messages = [{"role": "user", "content": content}]

                # Preprocess
                log(f"Sample {n_eligible}: preprocess_inputs start", debug)
                hb_write(hb_path, f"sample_{n_eligible}_preprocess_start")
                with torch.inference_mode():
                    input_ids, pixel_values, grid_thws = model.preprocess_inputs(
                        messages=messages,
                        add_generation_prompt=True,
                        enable_thinking=THINKING
                    )
                hb_write(hb_path, f"sample_{n_eligible}_preprocess_done")
                log(f"Sample {n_eligible}: preprocess_inputs done", debug)

                prompt_len_tokens = int(input_ids.shape[-1])

                input_ids = input_ids.cuda(non_blocking=True)
                pixel_values = pixel_values.cuda(non_blocking=True).to(model.dtype) if pixel_values is not None else None
                grid_thws = grid_thws.cuda(non_blocking=True) if grid_thws is not None else None

                if debug and args.mem_log_every > 0 and (n_eligible % args.mem_log_every == 0):
                    log(f"[MEM][before_generate][sample={n_eligible}] {gpu_mem_str()}", debug)

                # Generate
                log(f"Sample {n_eligible}: generate start", debug)
                hb_write(hb_path, f"sample_{n_eligible}_generate_start")
                with torch.inference_mode():
                    outputs = model.generate(
                        inputs=input_ids,
                        pixel_values=pixel_values,
                        grid_thws=grid_thws,
                        max_new_tokens=6,
                        do_sample=False,
                        pad_token_id=model.text_tokenizer.pad_token_id,
                    )
                hb_write(hb_path, f"sample_{n_eligible}_generate_done")
                log(f"Sample {n_eligible}: generate done", debug)

                # Original working decode logic preserved exactly
                decoded = model.text_tokenizer.decode(outputs[0], skip_special_tokens=True)
                pred = extract_letter(decoded)

                # Write prediction (flush immediately)
                record = {
                    "sample_id": sample_id,
                    "skill": skill,
                    "images": rel_images,
                    "question": question,
                    "choices": shuf_choices,
                    "ground_truth": gt_letter,
                    "prediction": pred,
                    "used_video": bool(used_video),
                    "video_paths": video_paths_used,
                    "num_video_frames": int(num_video_frames_appended),
                    "video_error": video_error,
                    "prompt_len_tokens": prompt_len_tokens,
                }
                pred_f.write(json.dumps(record) + "\n")
                pred_f.flush()

                if n_eligible == 0:
                    hb_write(hb_path, "first_pred_written")

                # Update metrics
                overall_total += 1
                is_correct = 1 if (pred == gt_letter) else 0
                overall_correct += is_correct

                if skill not in per_skill:
                    per_skill[skill] = {"correct": 0, "total": 0}
                per_skill[skill]["total"] += 1
                per_skill[skill]["correct"] += is_correct

                if debug:
                    log(
                        f"Sample {n_eligible}: used_video={used_video} frames={num_video_frames_appended} "
                        f"final_visuals={len(pil_images) + len(video_frames)} prompt_tokens={prompt_len_tokens}",
                        debug,
                    )
                    log(f"Sample {n_eligible}: decoded={repr(decoded)} pred={pred} gt={gt_letter} correct={bool(is_correct)}", debug)
                    if args.mem_log_every > 0 and (n_eligible % args.mem_log_every == 0):
                        log(f"[MEM][after_generate][sample={n_eligible}] {gpu_mem_str()}", debug)

                hb_write(hb_path, f"sample_{n_eligible}_done")
                n_eligible += 1

                if args.cleanup_every > 0 and (n_eligible % args.cleanup_every == 0):
                    periodic_cleanup(debug=debug, note=f"after_sample={n_eligible}")

            finally:
                if outputs is not None:
                    del outputs
                if input_ids is not None:
                    del input_ids
                if pixel_values is not None:
                    del pixel_values
                if grid_thws is not None:
                    del grid_thws
                if messages is not None:
                    del messages
                if content is not None:
                    del content
                if pil_images is not None:
                    del pil_images
                if video_frames is not None:
                    del video_frames
                if decoded is not None:
                    del decoded
                gc.collect()

    hb_write(hb_path, "loop_done")

    # Build summary (this run only)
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

    if debug:
        log(f"[MEM][final] {gpu_mem_str()}", debug)

    log(f"Wrote: {pred_path}", debug)
    log(f"Wrote: {sum_path}", debug)
    log(f"Total runtime: {time.time() - t0:.1f}s", debug)


if __name__ == "__main__":
    main()