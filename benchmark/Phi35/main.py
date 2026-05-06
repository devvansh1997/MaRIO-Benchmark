import os
import sys
import json
import argparse
import subprocess
from pathlib import Path

from utils import build_full_prompt, save_results, print_summary, get_inference_script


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

            images = sample.get("images", [])
            question = sample.get("question", "")
            choices = sample.get("choices", [])

            full_prompt = build_full_prompt(question, choices)
            image_paths = [os.path.join(IMAGE_FOLDER, img) for img in images]

            if using_phi and phi_proc is not None:
                prediction = phi_server_infer(phi_proc, image_paths, full_prompt)

            elif using_qwen35 and qwen_proc is not None:
                prediction = qwen_server_infer(qwen_proc, image_paths, full_prompt)

            else:
                # Subprocess fallback
                import tempfile

                with tempfile.NamedTemporaryFile(mode="w", delete=False) as tmp_in:
                    tmp_in.write(full_prompt)
                    prompt_file = tmp_in.name

                with tempfile.NamedTemporaryFile(mode="w", delete=False) as tmp_out:
                    output_file = tmp_out.name

                cmd = [
                    sys.executable,
                    INFER_SCRIPT,
                    "--images",
                    *image_paths,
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

                with open(output_file, "r") as f:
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

        summary = save_results(results, predictions_file, summary_file)
        print_summary(summary)

    finally:
        if phi_proc:
            try:
                phi_proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                phi_proc.stdin.flush()
            except:
                pass

        if qwen_proc:
            try:
                qwen_proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                qwen_proc.stdin.flush()
            except:
                pass


if __name__ == "__main__":
    main()