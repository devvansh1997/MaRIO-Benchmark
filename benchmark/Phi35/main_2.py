import os
import sys
import json
import argparse
import subprocess
from pathlib import Path
from utils import build_full_prompt, save_results, print_summary, get_inference_script


def start_phi_server(infer_script: str, model_name: str, max_new_tokens: int):
    cmd = [
        sys.executable,
        infer_script,
        "--server",
        "--model",
        model_name,
        "--max_new_tokens",
        str(max_new_tokens),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    if proc.stdin is None or proc.stdout is None:
        raise RuntimeError("Failed to create pipes for Phi server process")
    return proc


def phi_server_infer(proc: subprocess.Popen, image_paths, prompt_text: str) -> str:
    if proc.stdin is None or proc.stdout is None:
        return "ERROR: Phi server pipes are not available"

    req = {
        "images": image_paths,
        "prompt": prompt_text,
    }
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()

    line = proc.stdout.readline()
    if not line:
        err = ""
        if proc.stderr is not None:
            err = proc.stderr.read() or ""
        return f"ERROR: Phi server terminated unexpectedly.\n{err}"

    try:
        resp = json.loads(line)
    except Exception:
        return f"ERROR: Failed to parse Phi server response: {line.strip()}"

    if resp.get("ok", False):
        return (resp.get("prediction") or "").strip()
    return f"ERROR: {resp.get('error', 'Unknown server error')}"


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--input", type=str, default="data/bench_full.jsonl")
    parser.add_argument("--images", type=str, default="data/images")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output", type=str, default="outputs")
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--save_every", type=int, default=50)
    args = parser.parse_args()

    JSONL_INPUT = args.input
    IMAGE_FOLDER = args.images
    MODEL_NAME = args.model
    OUTPUT_DIR = args.output
    MAX_NEW_TOKENS = args.max_tokens
    SAVE_EVERY = max(1, int(args.save_every))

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

    using_phi = ("phi" in MODEL_NAME.lower()) or (Path(INFER_SCRIPT).name.lower().startswith("infer_phi"))
    phi_proc = None
    if using_phi:
        phi_proc = start_phi_server(INFER_SCRIPT, MODEL_NAME, MAX_NEW_TOKENS)
        print("Started Phi server mode (persistent model).")

    results = []
    try:
        for idx, sample in enumerate(samples, 1):
            images = sample.get("images", [])
            question = sample.get("question", "")
            choices = sample.get("choices", [])

            full_prompt = build_full_prompt(question, choices)
            image_paths = [os.path.join(IMAGE_FOLDER, img) for img in images]

            missing_images = [p for p in image_paths if not os.path.exists(p)]
            if missing_images:
                sample["prediction"] = "ERROR: Missing images"
                results.append(sample)
                if (idx % SAVE_EVERY) == 0:
                    save_results(results, predictions_file, summary_file)
                continue

            if using_phi and phi_proc is not None:
                prediction = phi_server_infer(phi_proc, image_paths, full_prompt)
            else:
                import tempfile

                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, suffix=".txt") as tmp_file:
                    tmp_file.write(full_prompt)
                    prompt_file = tmp_file.name

                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, suffix=".txt") as tmp_out:
                    output_file = tmp_out.name

                try:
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
                    subprocess.run(cmd, check=True, text=True, capture_output=True, encoding="utf-8")
                    with open(output_file, "r", encoding="utf-8") as f:
                        prediction = f.read().strip()
                except subprocess.CalledProcessError as e:
                    prediction = f"ERROR: {e.stderr if e.stderr else str(e)}"
                except Exception as e:
                    prediction = f"ERROR: {e}"
                finally:
                    if os.path.exists(prompt_file):
                        os.remove(prompt_file)
                    if os.path.exists(output_file):
                        os.remove(output_file)

            # -------------------------------
            # NEW: Compute gt_index
            # -------------------------------
            letters = ["A", "B", "C", "D", "E"]
            try:
                gt_pos = choices.index(sample.get("ground_truth"))
                gt_letter = letters[gt_pos]
            except Exception:
                gt_letter = "INVALID"

            shared_anchor_count = sample.get("shared_anchor_count", None)

            sample["prediction"] = prediction
            sample["gt_index"] = gt_letter
            sample["shared_anchor_count"] = shared_anchor_count

            results.append(sample)

            print(f"[{idx}/{len(samples)}] {sample.get('skill', 'unknown')}: {prediction}")

            if (idx % SAVE_EVERY) == 0:
                save_results(results, predictions_file, summary_file)

        summary = save_results(results, predictions_file, summary_file)
        print_summary(summary)
        print(f"\nSaved: {predictions_file}, {summary_file}")

    finally:
        if phi_proc is not None:
            try:
                if phi_proc.stdin is not None:
                    phi_proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                    phi_proc.stdin.flush()
            except Exception:
                pass
            try:
                phi_proc.terminate()
            except Exception:
                pass


if __name__ == "__main__":
    main()