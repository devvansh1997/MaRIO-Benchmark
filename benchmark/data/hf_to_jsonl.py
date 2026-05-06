"""Convert the MaRIO HuggingFace dataset into the JSONL + images layout
consumed by the inference scripts under benchmark/.

The HF dataset stores PNG bytes inline in the image_1 / image_2 / image_3
columns and the original filenames in image_paths. This script writes each
PIL image to --out-images using its original filename, then emits one JSONL
record per QA sample with the schema expected by every infer_*/run_*/eval_*
script in this repository.
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def pick_split(ds):
    if hasattr(ds, "keys"):
        splits = list(ds.keys())
        if len(splits) != 1:
            raise SystemExit(
                f"Expected exactly one split, found {splits}. "
                f"Pass --split to disambiguate."
            )
        return ds[splits[0]]
    return ds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-dataset", default="mariobench2026/MaRiO",
                   help="HF dataset id (default: mariobench2026/MaRiO).")
    p.add_argument("--split", default=None,
                   help="Optional split name; auto-detected when the dataset has only one.")
    p.add_argument("--out-jsonl", required=True, type=Path,
                   help="Path to write the consolidated JSONL.")
    p.add_argument("--out-images", required=True, type=Path,
                   help="Directory to write decoded agent images into.")
    p.add_argument("--overwrite-images", action="store_true",
                   help="Re-write images even if a file with the same name already exists.")
    p.add_argument("--limit", type=int, default=None,
                   help="Only convert the first N rows (smoke-test).")
    args = p.parse_args()

    ds = load_dataset(args.hf_dataset, split=args.split) if args.split else load_dataset(args.hf_dataset)
    if args.split is None:
        ds = pick_split(ds)

    args.out_images.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    seen_images: set[str] = set()
    n_rows = 0
    n_images_written = 0

    image_cols = ("image_1", "image_2", "image_3")

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for idx, row in enumerate(ds):
            if args.limit is not None and idx >= args.limit:
                break
            num_agents = int(row["num_agents"])
            paths = list(row["image_paths"])

            if len(paths) != num_agents:
                raise SystemExit(
                    f"Row id={row.get('id')}: image_paths length {len(paths)} "
                    f"does not match num_agents {num_agents}."
                )

            for i, fname in enumerate(paths):
                col = image_cols[i]
                img = row.get(col)
                if img is None:
                    raise SystemExit(
                        f"Row id={row.get('id')}: column {col} is empty but "
                        f"num_agents={num_agents} expects it populated."
                    )

                dest = args.out_images / fname
                if dest.exists() and not args.overwrite_images:
                    seen_images.add(fname)
                    continue
                if fname in seen_images and not args.overwrite_images:
                    continue

                img.save(dest)
                seen_images.add(fname)
                n_images_written += 1

            record = {
                "id": int(row["id"]),
                "skill": row["skill"],
                "images": paths,
                "choices": list(row["choices"]),
                "ground_truth": row["ground_truth"],
                "question": row["question"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_rows += 1

    print(f"Wrote {n_rows} JSONL rows to {args.out_jsonl}")
    print(f"Wrote {n_images_written} new images to {args.out_images} "
          f"({len(seen_images)} unique filenames total)")


if __name__ == "__main__":
    main()
