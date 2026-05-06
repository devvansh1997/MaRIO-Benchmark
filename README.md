# MaRIO: Multi-agent Collaborative Reasoning via Shared Observations in MLLMs

This repository contains the annotation tooling and benchmarking code accompanying the MaRIO benchmark. It is organized into two sections:

- **Section A — Annotation code** (`annotator_tool.py`, `prompts.py`)
- **Section B — Benchmarking code** (`benchmark/`)

The benchmark dataset itself is hosted on HuggingFace at
[`mariobench2026/MaRiO`](https://huggingface.co/datasets/mariobench2026/MaRiO). The inference scripts in this repo consume a JSONL view of that dataset; a converter is provided under `benchmark/data/` (see [Dataset](#dataset)).

---

## Repository layout

```
MaRIO-Benchmark/
├── annotator_tool.py                 # Section A: Tk GUI for QA annotation/review
├── prompts.py                        # Shared MCQ system prompt
├── README.md
└── benchmark/                        # Section B
    ├── data/                         # HF -> JSONL conversion (see "Dataset")
    │
    │   # Self-hosted models (require upstream env)
    ├── OVIS/
    ├── Oryx/
    ├── VILA/
    ├── Video-LLaVa/
    │
    │   # HF-card / direct-load models
    ├── InternVL/
    ├── LLaVa-OneVision/
    ├── LLaVa-Video/
    ├── LLaVa-NeXT-Video/
    ├── MiniCPM-V/
    ├── Molmo/
    ├── mPLUG-Owl3/
    ├── Phi35/
    ├── Qwen/
    │
    │   # Proprietary (API)
    ├── Gemini/
    └── GPT/
```

---

## Section A — Annotation

`annotator_tool.py` is a Tkinter GUI used to author and curate the MCQ samples that comprise MaRIO. It reads a JSONL file where each line is one QA sample, displays the agent images side-by-side, and lets the annotator edit the question, the four choices, the ground truth, and image ordering. `prompts.py` contains the system prompt fed to every evaluated model, so that all inference scripts share an identical instruction.

### Input format

Each line of the input JSONL is an object of the form:

```json
{
  "skill": "navigation",
  "images": ["scene42_a.png", "scene42_b.png"],
  "choices": ["Turn left then walk forward",
              "Turn right then walk forward",
              "Walk backward then turn left",
              "Walk forward then turn right"],
  "ground_truth": "B",
  "question": "From Agent 1's perspective, what sequence reaches the marked object?"
}
```

`skill` is one of: `distance_awareness`, `egocentric_motion`, `navigation`, `occlusion_visibility`, `relative_agents`.

### Running the annotator

```bash
pip install Pillow

python annotator_tool.py \
  --input  data/bench_full.jsonl \
  --images data/images \
  --output annotated.jsonl
```

Optional flags:

| Flag        | Description                                                                                    |
|-------------|------------------------------------------------------------------------------------------------|
| `--skills`  | Restrict display to a subset of skills, space-separated (e.g. `--skills navigation occlusion_visibility`). |
| `--flip`    | Display images horizontally flipped (visual only — saved filenames remain original).            |

The output JSONL is written incrementally as samples are accepted, and is fully compatible with every inference script under `benchmark/`.

---

## Section B — Benchmarking

All inference scripts read the JSONL produced above (or the canonical release JSONL — see [Dataset](#dataset)) and write per-sample predictions. We ship three classes of scripts, reflecting how each model family is consumed.

### Model categories

| Category                    | Models                                                                                                                                | How it runs                                                                                                                            |
|-----------------------------|---------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------|
| **Self-hosted (clone+env)** | Oryx, Ovis2.5, VILA / NVILA, Video-LLaVA                                                                                              | Clone the upstream model repository, install its environment per the authors' instructions, then place our script inside it and invoke. |
| **HF-card / direct load**   | Qwen2-VL, Qwen2.5-VL, LLaVA-OneVision, LLaVA-Video, LLaVA-NeXT-Video, InternVL3, MiniCPM-V, Molmo, mPLUG-Owl3, Phi-3.5-Vision         | A `transformers`-driven harness that downloads the HF card and runs zero-shot inference. A single environment serves all of them.       |
| **Proprietary (API)**       | GPT-4o, GPT-5.1, Gemini-2.5-Flash, Gemini-2.5-Pro                                                                                     | Provider SDK calls; an `API_KEY` environment variable is required at run time.                                                          |

---

### B.1 — Self-hosted models (clone-and-setup workflow)

Because Oryx, Ovis, VILA, and Video-LLaVA each depend on bespoke patches to `transformers`, custom CUDA kernels, or vendor-specific pre-processing, we **do not bundle their dependencies**. The reproducibility contract is:

> **For each self-hosted model:**
> 1. Clone the upstream repository (links below).
> 2. Create the environment exactly as the original authors specify (their `conda env`, `requirements.txt`, or install script — pin versions accordingly).
> 3. Verify the upstream demo / quick-start runs end-to-end.
> 4. Copy our script from `benchmark/<MODEL>/` into the upstream repo root (or any path on `PYTHONPATH`).
> 5. Run from inside that environment.

#### Upstream sources

| Model        | Upstream repo                                                  |
|--------------|----------------------------------------------------------------|
| Oryx         | https://github.com/Oryx-mllm/Oryx                              |
| Ovis2.5      | https://github.com/AIDC-AI/Ovis                                |
| VILA / NVILA | https://github.com/NVlabs/VILA                                 |
| Video-LLaVA  | https://github.com/PKU-YuanGroup/Video-LLaVA                   |

#### Common arguments

The self-hosted scripts share the same data-facing arguments. Differences are mostly cosmetic (`--jsonl` vs. `--input`, `--images_dir` vs. `--image-root`, `--out_dir` vs. `--output`); see each script's `--help`.

| Argument                                       | Meaning                                                       |
|------------------------------------------------|---------------------------------------------------------------|
| `--jsonl` / `--input`                          | Path to MaRIO JSONL.                                          |
| `--images_dir` / `--image-root` / `--images`   | Directory of agent images referenced by the JSONL.            |
| `--out_dir` / `--output` / `--output_dir`      | Output directory or output JSONL path.                        |
| `--limit`                                      | Cap on number of samples (debug / smoke tests).               |
| `--seed`                                       | Sampling seed (deterministic by default).                     |
| `--resume`                                     | (Where supported) skip samples already present in the output. |

#### Example invocations

> All examples assume you have already prepared the JSONL via the [Dataset](#dataset) section, and that you are inside the upstream model's activated environment.

**Ovis2.5:**

```bash
python infer_ovis.py \
  --jsonl       data/bench_full.jsonl \
  --images_dir  data/images \
  --out_dir     outputs/ovis25
```

**VILA / NVILA:**

```bash
python run_vila_fast.py \
  --jsonl       data/bench_full.jsonl \
  --images_dir  data/images \
  --output_dir  outputs/vila \
  --model_path  Efficient-Large-Model/NVILA-8B
```

**Oryx:**

```bash
python infer_oryx.py \
  --model-path THUdyh/Oryx-7b \
  --input      data/bench_full.jsonl \
  --image-root data/images \
  --output     outputs/oryx.jsonl
```

**Video-LLaVA:**

```bash
python eval_videollava.py \
  --input  data/bench_full.jsonl \
  --images data/images \
  --output outputs/videollava \
  --model-path LanguageBind/Video-LLaVA-7B
```

---

### B.2 — HF-card / direct-load models

These models are simple `transformers` loads — no upstream cloning is required. A single environment serves all of them.

#### Environment

```bash
conda create -n mario-hf python=3.10 -y
conda activate mario-hf

pip install --upgrade transformers accelerate torch torchvision \
                       sentencepiece pillow einops timm
```

Some HF cards request additional pinned dependencies (e.g. `flash-attn`, `decord`, `qwen-vl-utils`); install per the model card the first time you load it.

#### Common interface

The HF-card scripts (`InternVL/infer_internvl.py`, `LLaVa-OneVision/infer_llava.py`, `Molmo/infer_molmo.py`, `Qwen/infer_qwen.py`, `Phi35/main.py`) operate on **one sample at a time** — they take an explicit list of image paths plus a prompt file, rather than iterating a JSONL internally. This keeps the per-model wrapper minimal, and a thin driver loops over the JSONL externally.

| Argument            | Meaning                                                                       |
|---------------------|-------------------------------------------------------------------------------|
| `--images`          | One or more agent image paths (space-separated).                              |
| `--prompt_file`     | Path to a text file containing the full question prompt for this sample.      |
| `--output_file`     | Path to write the model's textual response.                                   |
| `--model`           | HF model id. Defaults to the variant evaluated in the paper.                  |
| `--max_new_tokens`  | Generation cap (default `128`).                                               |

#### Example

```bash
python Qwen/infer_qwen.py \
  --images       data/images/scene42_a.png data/images/scene42_b.png \
  --prompt_file  data/prompts/scene42.txt \
  --output_file  outputs/qwen25vl_7b/scene42.txt \
  --model        Qwen/Qwen2.5-VL-7B-Instruct
```

To target a different scale or family, change `--model` to any HF id within the same family (e.g. `Qwen/Qwen2-VL-2B-Instruct`, `OpenGVLab/InternVL3-2B`, `microsoft/Phi-3.5-vision-instruct`).

---

### B.3 — Proprietary models (API)

`benchmark/Gemini/infer_gemini.py` follows the same per-sample interface as the HF-card scripts. GPT-4o and GPT-5.1 are accessed via the OpenAI Python SDK with the same prompt template (`benchmark/GPT/`).

```bash
export GOOGLE_API_KEY=...                                # for Gemini
export OPENAI_API_KEY=...                                # for GPT-4o / GPT-5.1

python Gemini/infer_gemini.py \
  --images      data/images/scene42_a.png data/images/scene42_b.png \
  --prompt_file data/prompts/scene42.txt \
  --output_file outputs/gemini25pro/scene42.txt \
  --model       gemini-2.5-pro
```

API keys are **never** committed to this repository; supply them via environment variables only.

---

## Dataset

The MaRIO benchmark is released on HuggingFace at
[`mariobench2026/MaRiO`](https://huggingface.co/datasets/mariobench2026/MaRiO).

The inference scripts in this repository consume a JSONL view of that dataset. A conversion script is provided under `benchmark/data/`:

```bash
pip install datasets pillow

python benchmark/data/hf_to_jsonl.py \
  --hf-dataset  mariobench2026/MaRiO \
  --out-jsonl   data/bench_full.jsonl \
  --out-images  data/images
```

This will:

1. Stream the dataset from HuggingFace.
2. Decode each agent image (stored inline as `image_1` / `image_2` / `image_3`) and save it into `data/images/` under its original filename from `image_paths`.
3. Emit one JSONL line per QA sample, conforming to the schema in [Section A](#input-format).

---

## Output format

All inference scripts emit predictions as JSONL (or one prediction file per sample, in the per-sample HF-card scripts). Each prediction record contains, at minimum, the original sample id, the raw model response, and the parsed answer letter (`A`/`B`/`C`/`D`).

---

## License

This dataset is released under **Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)**. The non-commercial restriction reflects the licensing of the underlying real-world sources, in particular RealEstate10K, whose video-frame redistribution terms are restrictive.

### Source asset licenses

| Source        | License                                                                  |
|---------------|--------------------------------------------------------------------------|
| RealEstate10K | See https://google.github.io/realestate10k/                              |
| NAVI          | CC-BY-4.0                                                                |
| VirtualHome   | MIT                                                                      |
| Habitat-Sim   | MIT (scenes used inside have separate licenses)                          |
| AI2-THOR      | Apache 2.0                                                               |

All evaluations reported in the paper were run zero-shot, with no model parameters updated as part of this work. No human subjects data is used.
