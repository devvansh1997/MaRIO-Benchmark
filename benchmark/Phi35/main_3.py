import os
import sys
import json
import argparse
import subprocess
import tempfile
from pathlib import Path

import torch
from PIL import Image

try:
    from decord import VideoReader, cpu
except Exception:
    VideoReader = None
    cpu = None

from utils import build_full_prompt, save_results, print_summary, get_inference_script


# ============================================================
# VIDEO / DIFFUSION FRAME HELPERS
# ============================================================

def strip_ext(name):
    return Path(name).stem


def find_video_paths(videos_root, image_names):
    stems = [strip_ext(x) for x in image_names]
    root = Path(videos_root)

    if len(stems) == 2:
        folder = "_".join(sorted(stems))
        p = root / folder / "diffusion.mp4"
        return [str(p)] if p.exists() else []

    if len(stems) == 3:
        triplet = root / "_".join(sorted(stems)) / "diffusion.mp4"
        if triplet.exists():
            return [str(triplet)]

        pairs = [
            (stems[0], stems[1]),
            (stems[0], stems[2]),
            (stems[1], stems[2]),
        ]
        found = []
        for a, b in pairs:
            p = root / "_".join(sorted([a, b])) / "diffusion.mp4"
            if p.exists():
                found.append(str(p))
        return found

    return []


def allocate_frames_across_videos(total_frames, n_videos):
    if total_frames <= 0 or n_videos <= 0:
        return [0] * n_videos
    base = total_frames // n_videos
    rem = total_frames % n_videos
    counts = [base] * n_videos
    for i in range(rem):
        counts[i] += 1
    return counts


def uniform_indices(num_frames, k):
    if k <= 0 or num_frames <= 0:
        return []
    if k >= num_frames:
        return list(range(num_frames))

    vals = torch.linspace(0, num_frames - 1, steps=k).tolist()
    idxs = sorted(set(int(round(x)) for x in vals))

    while len(idxs) < k:
        for i in range(num_frames):
            if i not in idxs:
                idxs.append(i)
                if len(idxs) == k:
                    break
        idxs = sorted(idxs)

    return idxs[:k]


def sample_frames_to_tempfiles(video_paths, total_frames, tmp_dir):
    if total_frames <= 0 or not video_paths:
        return []

    if VideoReader is None:
        raise ImportError("decord is not installed")

    frame_paths = []
    alloc = allocate_frames_across_videos(total_frames, len(video_paths))

    saved_idx = 0
    for vp, k in zip(video_paths, alloc):
        if k <= 0:
            continue

        vr = VideoReader(vp, ctx=cpu(0))
        idxs = uniform_indices(len(vr), k)
        if not idxs:
            continue

        batch = vr.get_batch(idxs).asnumpy()
        for arr in batch:
            img = Image.fromarray(arr).convert("RGB")
            out_path = os.path.join(tmp_dir, f"diff_frame_{saved_idx:03d}.png")
            img.save(out_path)
            frame_paths.append(out_path)
            saved_idx += 1

    return frame_paths


# ============================================================
# PHI SERVER MODE
# ============================================================

def start_phi_server(infer_script, model_name, max_new_tokens):
    cmd = [
        sys.executable,
        infer_script,
        "--server",
        "--model",
        model_name,
        "--max_new_tokens",
        str(max_new_tokens),
    ]

    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )


def phi_server_infer(proc, image_paths, prompt_text):
    req = {"images": image_paths, "prompt": prompt_text}
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()

    line = proc.stdout.readline()
    if not line:
        return "ERROR: Phi server crashed"

    resp = json.loads(line)
    if resp.get("ok", False):
        return resp.get("prediction", "").strip()

    return f"ERROR: {resp.get('error', 'Unknown error')}"


# ============================================================
# QWEN3.5 SERVER MODE
# ============================================================

def start_qwen_server(infer_script, model_name, max_new_tokens):
    cmd = [
        sys.executable,
        infer_script,
        "--server",
        "--model",
        model_name,
        "--max_new_tokens",
        str(max_new_tokens),
    ]

    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        bufsize=1,
    )


def qwen_server_infer(proc, image_paths, prompt_text):
    req = {"images": image_paths, "prompt": prompt_text}
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()

    line = proc.stdout.readline()
    if not line:
        return "ERROR: Qwen server crashed"

    resp = json.loads(line)
    if resp.get("ok", False):
        return resp.get("prediction", "").strip()

    return f"ERROR: {resp.get('error', 'Unknown error')}"


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--images", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max_tokens", type=int, default=8)
    parser.add_argument("--videos_root", type=str, default=None)
    parser.add_argument("--num_video_frames", type=int, default=0)
    args = parser.parse_args()

    JSONL_INPUT = args.input
    IMAGE_FOLDER = args.images
    MODEL_NAME = args.model
    OUTPUT_DIR = args.output
    MAX_NEW_TOKENS = args.max_tokens

    INFER_SCRIPT = get_inference_script(MODEL_NAME)

    if not os.path.exists(INFER_SCRIPT):
        print(f"ERROR: Inference script '{INFER_SCRIPT}' not found")
        sys.exit(1)

    if not os.path.exists(JSONL_INPUT):
        print(f"ERROR: JSONL file '{JSONL_INPUT}' not found")
        sys.exit(1)

    if args.num_video_frames > 0 and not args.videos_root:
        print("ERROR: --videos_root is required when --num_video_frames > 0")
        sys.exit(1)

    if args.num_video_frames > 0 and VideoReader is None:
        print("ERROR: decord is required when --num_video_frames > 0")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    predictions_file = os.path.join(OUTPUT_DIR, "predictions.jsonl")
    summary_file = os.path.join(OUTPUT_DIR, "summary.json")

    with open(JSONL_INPUT, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    print(f"Model: {MODEL_NAME}")
    print(f"Inference script: {INFER_SCRIPT}")
    print(f"Processing {len(samples)} samples...\n")

    using_phi = (
        "phi" in MODEL_NAME.lower()
        or Path(INFER_SCRIPT).name.lower().startswith("infer_phi")
    )

    using_qwen35 = (
        "qwen3.5" in MODEL_NAME.lower()
        or Path(INFER_SCRIPT).name.lower().startswith("infer_qwen35")
    )

    phi_proc = None
    qwen_proc = None

    if using_phi:
        phi_proc = start_phi_server(INFER_SCRIPT, MODEL_NAME, MAX_NEW_TOKENS)
        print("Started Phi server mode.")

    if using_qwen35:
        qwen_proc = start_qwen_server(INFER_SCRIPT, MODEL_NAME, MAX_NEW_TOKENS)
        print("Started Qwen3.5 server mode.")

    results = []

    try:
        for idx, sample in enumerate(samples, 1):
            temp_frame_paths = []
            original_image_paths = []
            interp_image_paths = []
            tmp_dir = None

            try:
                images = sample.get("images", [])
                question = sample.get("question", "")
                choices = sample.get("choices", [])

                # Original prompt from your existing pipeline
                full_prompt = build_full_prompt(question, choices)

                # Original benchmark images
                original_image_paths = [os.path.join(IMAGE_FOLDER, img) for img in images]

                # Optional diffusion frame extraction
                if args.num_video_frames > 0 and len(images) in [2, 3]:
                    resolved_video_paths = find_video_paths(args.videos_root, images)

                    if resolved_video_paths:
                        tmp_dir = tempfile.mkdtemp(prefix="phi_diff_frames_")
                        temp_frame_paths = sample_frames_to_tempfiles(
                            video_paths=resolved_video_paths,
                            total_frames=args.num_video_frames,
                            tmp_dir=tmp_dir,
                        )
                        interp_image_paths = temp_frame_paths

                # Add interpolation explanation only when frames were actually added
                if len(interp_image_paths) > 0:
                    video_context = (
                        "\n\nAn interpolation video illustrating visual correspondence between the agent views "
                        "is also provided. You may use this video to support visual context when forming your answer."
                    )
                    full_prompt = full_prompt + video_context

                # Images are sent in this order:
                # original images first, interpolation frames after
                ordered_image_paths = original_image_paths + interp_image_paths

                if using_phi and phi_proc is not None:
                    prediction = phi_server_infer(phi_proc, ordered_image_paths, full_prompt)

                elif using_qwen35 and qwen_proc is not None:
                    prediction = qwen_server_infer(qwen_proc, ordered_image_paths, full_prompt)

                else:
                    with tempfile.NamedTemporaryFile(mode="w", delete=False) as tmp_in:
                        tmp_in.write(full_prompt)
                        prompt_file = tmp_in.name

                    with tempfile.NamedTemporaryFile(mode="w", delete=False) as tmp_out:
                        output_file = tmp_out.name

                    cmd = [
                        sys.executable,
                        INFER_SCRIPT,
                        "--images",
                        *ordered_image_paths,
                        "--prompt_file",
                        prompt_file,
                        "--output_file",
                        output_file,
                        "--model",
                        MODEL_NAME,
                        "--max_new_tokens",
                        str(MAX_NEW_TOKENS),
                    ]

                    subprocess.run(cmd)

                    with open(output_file, "r", encoding="utf-8") as f:
                        prediction = f.read().strip()

                    os.remove(prompt_file)
                    os.remove(output_file)

                result_entry = {
                    "id": sample.get("id"),
                    "skill": sample.get("skill"),
                    "images": sample.get("images"),
                    "choices": sample.get("choices"),
                    "ground_truth": sample.get("ground_truth"),
                    "question": sample.get("question"),
                    "prediction": prediction,
                }

                results.append(result_entry)

                print(f"[{idx}/{len(samples)}] {sample.get('skill', 'unknown')}: {prediction}")

            finally:
                for p in temp_frame_paths:
                    try:
                        os.remove(p)
                    except Exception:
                        pass

                if tmp_dir is not None:
                    try:
                        os.rmdir(tmp_dir)
                    except Exception:
                        pass

        summary = save_results(results, predictions_file, summary_file)
        print_summary(summary)

    finally:
        if phi_proc:
            try:
                phi_proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                phi_proc.stdin.flush()
            except Exception:
                pass

        if qwen_proc:
            try:
                qwen_proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                qwen_proc.stdin.flush()
            except Exception:
                pass


if __name__ == "__main__":
    main()