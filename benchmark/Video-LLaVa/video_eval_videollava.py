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

The answer MUST be based strictly on the visual evidence in the provided images/frames.
If more than one option appears plausible, select the single most consistent option with the given views.
""".strip()

VIDEO_HINT = (
    "An interpolation video illustrating visual correspondence between the agent views is also provided. "
    "You may use this video to support visual context when forming your answer."
)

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


def build_prompt(question: str, choices: list[str], add_video_hint: bool) -> tuple[str, str]:
    if not isinstance(choices, list) or len(choices) < 2:
        raise ValueError(f"Expected >=2 choices, got: {choices}")
    if len(choices) > len(LETTERS):
        raise ValueError(f"Too many choices ({len(choices)}). Max supported: {len(LETTERS)}")

    valid_letters = LETTERS[: len(choices)]
    letters_list = ", ".join(valid_letters)

    choice_lines = [f"{valid_letters[i]}) {c}" for i, c in enumerate(choices)]
    choices_str = "\n".join(choice_lines)

    prefix = SYSTEM_PROMPT + "\n\n"
    if add_video_hint:
        prefix += VIDEO_HINT + "\n\n"

    prompt = (
        prefix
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
    if not text:
        return None
    s = text.strip().upper()
    if s and s[0] in valid_letters:
        return s[0]
    pat = r"(?:^|\s)([" + re.escape(valid_letters) + r"])(?:\s|$|[\).,:;])"
    m = re.search(pat, s)
    return m.group(1) if m else None


def load_image_tensor(path: str, image_processor, model) -> torch.Tensor:
    t = image_processor.preprocess(path, return_tensors="pt")["pixel_values"][0]
    return t.to(dtype=torch.float16, device=model.device)


def load_video_tensor_native(
    video_path: str, video_processor, model, fps: float, max_pixels: int
) -> torch.Tensor:
    try:
        out = video_processor.preprocess(
            video_path,
            return_tensors="pt",
            fps=fps,
            max_pixels=max_pixels,
        )
    except TypeError:
        out = video_processor.preprocess(video_path, return_tensors="pt")
    t = out["pixel_values"][0]
    return t.to(dtype=torch.float16, device=model.device)


def sample_video_frames_decord(video_path: str, num_frames: int):
    """
    Returns a list of PIL images sampled uniformly across the video.
    Requires decord.
    """
    import decord
    from PIL import Image

    vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
    n = len(vr)
    if n <= 0:
        raise RuntimeError(f"Empty video: {video_path}")
    if num_frames <= 0:
        return []

    if num_frames >= n:
        idxs = list(range(n))
    else:
        idxs = [int(round(i * (n - 1) / (num_frames - 1))) for i in range(num_frames)]

    frames = []
    for i in idxs:
        arr = vr[i].asnumpy()
        frames.append(Image.fromarray(arr))
    return frames


def resolve_diffusion_videos(videos_root: str, img_paths: list[str]) -> list[str]:
    """
    For N=2: look for "<a>_<b>/diffusion.mp4" where order may be ANY permutation.
    For N=3: look for "<a>_<b>_<c>/diffusion.mp4" where order may be ANY permutation.
    Also supports pairwise folders for N=3 if the triple folder doesn't exist by falling back.

    Your dataset example:
      folder: "1SYUSZ48_RdrqmkM1_hmDB65a4"
      images: ["RdrqmkM1.png", "hmDB65a4.png", "1SYUSZ48.png"]
    So we must sort stems and join with "_".
    """
    stems = [os.path.splitext(os.path.basename(p))[0] for p in img_paths]

    found = []

    # Try N-way folder first (2-way or 3-way), using sorted stems to be order-invariant
    if len(stems) in (2, 3):
        folder = "_".join(sorted(stems))
        vp = os.path.join(videos_root, folder, "diffusion.mp4")
        if os.path.exists(vp):
            found.append(vp)
            return found

    # Fallback for 3-way: try all pairwise folders
    if len(stems) == 3:
        pairs = [(stems[0], stems[1]), (stems[0], stems[2]), (stems[1], stems[2])]
        for a, b in pairs:
            folder2 = "_".join(sorted([a, b]))
            vp2 = os.path.join(videos_root, folder2, "diffusion.mp4")
            if os.path.exists(vp2):
                found.append(vp2)

    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--images", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--videos-root", type=str, required=True)
    parser.add_argument("--video-mode", type=str, default="native", choices=["native", "frames"])
    parser.add_argument("--num-video-frames", type=int, default=8)
    parser.add_argument("--video-fps", type=float, default=8.0)
    parser.add_argument("--video-max-pixels", type=int, default=360 * 420)
    parser.add_argument("--video-policy", type=str, default="append", choices=["append", "prepend"])
    parser.add_argument("--strict-video", action="store_true", help="Skip if video missing/error instead of fallback.")

    parser.add_argument("--limit", type=int, default=0, help="0 means run all")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--resume", action="store_true")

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

    # Resume support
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

    if not isinstance(processor, dict) or "image" not in processor or "video" not in processor:
        raise RuntimeError(f"Unexpected processor keys: {list(processor.keys()) if isinstance(processor, dict) else type(processor)}")

    image_processor = processor["image"]
    video_processor = processor["video"]

    # Conv mode inference
    if "llama-2" in model_name.lower():
        auto_conv_mode = "llava_llama_2"
    elif "v1" in model_name.lower():
        auto_conv_mode = "llava_v1"
    elif "mpt" in model_name.lower():
        auto_conv_mode = "mpt"
    else:
        auto_conv_mode = "llava_v0"

    if args.conv_mode is not None and args.conv_mode != auto_conv_mode:
        print(f"[WARNING] auto conv_mode={auto_conv_mode}, but using --conv-mode={args.conv_mode}")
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

            key = (skill, tuple(images), question)
            if key in done_keys:
                continue

            # Skip any sample with 4 images, only 2 & 3 are processed
            if isinstance(images, list) and len(images) == 4:
                total_skipped += 1
                skipped_reasons["skip_4_images"] += 1
                continue

            # Validate images count
            if not images or not isinstance(images, list) or len(images) not in (2, 3):
                total_skipped += 1
                skipped_reasons["unsupported_num_images"] += 1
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

            # Shuffle choices
            choices = list(base_choices)
            random.shuffle(choices)

            # Resolve absolute image paths
            img_paths = [os.path.join(args.images, p) for p in images]

            # Resolve diffusion video(s) for this sample (order-invariant)
            video_paths = resolve_diffusion_videos(args.videos_root, img_paths)

            used_video = False
            video_error = None

            # Load still-image tensors
            try:
                img_tensors = [load_image_tensor(p, image_processor, model) for p in img_paths]
                img_tokens = [DEFAULT_IMAGE_TOKEN for _ in img_tensors]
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

            # Load video input(s)
            vid_tensors = []
            vid_tokens = []

            if not video_paths:
                if args.strict_video:
                    total_skipped += 1
                    skipped_reasons["video_missing"] += 1
                    continue
            else:
                try:
                    if args.video_mode == "native":
                        # Native: append each mp4 as a single "video tensor"
                        for vp in video_paths:
                            vt = load_video_tensor_native(
                                vp, video_processor, model, fps=args.video_fps, max_pixels=args.video_max_pixels
                            )
                            vid_tensors.append(vt)
                            vid_tokens.append(DEFAULT_IMAGE_TOKEN)
                        used_video = True if vid_tensors else False
                    else:
                        # Frames: sample K frames per video and treat as extra images
                        for vp in video_paths:
                            frames = sample_video_frames_decord(vp, args.num_video_frames)
                            for im in frames:
                                t = image_processor.preprocess(im, return_tensors="pt")["pixel_values"][0]
                                t = t.to(dtype=torch.float16, device=model.device)
                                vid_tensors.append(t)
                                vid_tokens.append(DEFAULT_IMAGE_TOKEN)
                        used_video = True if vid_tensors else False
                except Exception as e:
                    video_error = f"{type(e).__name__}: {e}"
                    if args.strict_video:
                        total_skipped += 1
                        skipped_reasons[f"video_error:{type(e).__name__}"] += 1
                        continue
                    used_video = False
                    vid_tensors = []
                    vid_tokens = []

            # Merge visual inputs
            if args.video_policy == "prepend":
                tensors = vid_tensors + img_tensors
                special_tokens = vid_tokens + img_tokens
            else:
                tensors = img_tensors + vid_tensors
                special_tokens = img_tokens + vid_tokens

            # Prompt + valid letters (add hint only if video actually used)
            try:
                prompt_text, valid_letters = build_prompt(question, choices, add_video_hint=used_video)
            except Exception as e:
                total_skipped += 1
                skipped_reasons[f"prompt_build_error:{type(e).__name__}"] += 1
                continue

            gt_letter = valid_letters[choices.index(gt)]

            # Build conversation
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

            conv.append_message(roles[0], vision_prefix + "\n" + prompt_text)
            conv.append_message(roles[1], None)
            full_prompt = conv.get_prompt()

            if args.debug:
                print("\n" + "=" * 100)
                print(f"[DEBUG] SAMPLE line={line_no} skill={skill}")
                print(f"[DEBUG] images={images}")
                print(f"[DEBUG] used_video={used_video} video_mode={args.video_mode} video_policy={args.video_policy}")
                print(f"[DEBUG] resolved_video_paths={video_paths}")
                if video_error:
                    print(f"[DEBUG] video_error={video_error}")
                print("\n[DEBUG] --- full_prompt (EXACT, with special tokens) ---")
                print(full_prompt)
                readable = full_prompt.replace(DEFAULT_IM_START_TOKEN, "<IM_START>")
                readable = readable.replace(DEFAULT_IM_END_TOKEN, "<IM_END>")
                readable = readable.replace(DEFAULT_IMAGE_TOKEN, "<IMAGE_TOKEN>")
                print("\n[DEBUG] --- full_prompt (READABLE tokens) ---")
                print(readable)
                try:
                    _tmp_ids = tokenizer_image_token(
                        full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
                    )
                    print(f"\n[DEBUG] tokenized_input_len={_tmp_ids.shape[-1]}")
                except Exception as e:
                    print(f"\n[DEBUG] tokenization_debug_failed: {type(e).__name__}: {e}")
                print("\n[DEBUG] --- visual inputs ---")
                print(f"[DEBUG] n_visual_inputs={len(tensors)} n_special_tokens={len(special_tokens)}")
                for i, t in enumerate(tensors):
                    print(f"[DEBUG] visual[{i}] shape={tuple(t.shape)} dtype={t.dtype} device={t.device}")
                print("=" * 100 + "\n")

            input_ids = (
                tokenizer_image_token(full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
                .unsqueeze(0)
                .to(model.device)
            )

            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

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
                "used_video": bool(used_video),
                "video_paths": video_paths,
                "video_mode": args.video_mode,
                "video_policy": args.video_policy,
                "video_fps": args.video_fps if args.video_mode == "native" else None,
                "num_video_frames": args.num_video_frames if args.video_mode == "frames" else None,
                "video_error": video_error,
            }
            pred_f.write(json.dumps(record) + "\n")
            pred_f.flush()

    elapsed = time.time() - t0

    overall_total = total_pred
    overall_correct = total_correct
    overall_acc = (overall_correct / overall_total) if overall_total else 0.0

    per_skill_out = {}
    skill_accs = []
    for skill_name, st in sorted(per_skill.items()):
        tot = st["total"]
        cor = st["correct"]
        acc = (cor / tot) if tot else 0.0
        per_skill_out[skill_name] = {"accuracy": acc, "correct": cor, "total": tot}
        if tot > 0:
            skill_accs.append(acc)

    macro_skill_accuracy = (sum(skill_accs) / len(skill_accs)) if skill_accs else 0.0

    summary = {
        "overall": {"accuracy": overall_acc, "correct": overall_correct, "total": overall_total},
        "macro_skill_accuracy": macro_skill_accuracy,
        "per_skill": per_skill_out,
        "meta": {
            "input": args.input,
            "images_dir": args.images,
            "videos_root": args.videos_root,
            "video_mode": args.video_mode,
            "video_policy": args.video_policy,
            "video_fps": args.video_fps if args.video_mode == "native" else None,
            "num_video_frames": args.num_video_frames if args.video_mode == "frames" else None,
            "strict_video": bool(args.strict_video),
            "time_seconds": elapsed,
            "total_rows_seen": total_seen,
            "total_skipped": total_skipped,
            "skipped_reasons": dict(sorted(skipped_reasons.items(), key=lambda x: (-x[1], x[0]))),
        },
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote: {pred_path}")
    print(f"Wrote: {summary_path}")
    print(f"Overall accuracy: {overall_acc:.4f} ({overall_correct}/{overall_total})")
    print(f"Macro-skill accuracy: {macro_skill_accuracy:.4f}")
    if total_skipped:
        print(f"Skipped: {total_skipped} (see summary.json meta.skipped_reasons)")


if __name__ == "__main__":
    main()