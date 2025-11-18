#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Split the original JSONL dataset into train/validation, 
and write them as Verl-specific parquet files.

Additionally, extract the source SMILES from the line “### Input SMILES:” 
and store it in extra_info["input_smiles"],
for use by subsequent reward functions.
"""
import os
import re
import argparse
import datasets


# ──────────────────────────────────────────────────────────────────────
_SMI_RE = re.compile(r"Input SMILES\s*:\s*([^\s]+)", re.I)


def make_map_fn(split_name: str):
    """
    Returns map(example, idx) → dict

    * For the train split, ground_truth = example["output"]
    * For the validation split, ground_truth is set to empty
    * extra_info additionally includes:
        - split / index
        - input_smiles  (parsed from example["input"])
        - raw_output    (only for train split, for debugging)
    """
    def fn(example, idx):
        # —— prompt =（instruction + input） ——
        prompt = f'{example["instruction"]}\n{example["input"]}'

        # —— extract SMILES；left empty if none ——
        m = _SMI_RE.search(example["input"])
        input_smi = m.group(1).strip() if m else ""

        # —— ground‑truth ——
        if split_name == "train":
            gt = example.get("output", "").strip()
        else:
            gt = ""

        return {
            "data_source": "custom_molecule",
            "prompt": [{
                "role": "user",
                "content": prompt
            }],
            "ability": "drug_design",
            "reward_model": {
                "style": "function",
                "ground_truth": gt
            },
            "extra_info": {
                "split": split_name,
                "index": idx,
                "input_smiles": input_smi,
                "raw_output": example.get("output", "") if split_name == "train" else ""
            }
        }
    return fn


def main():
    ap = argparse.ArgumentParser(description="Prepare Verl parquet with input_smiles")
    ap.add_argument("--train_jsonl", required=True,
                    help="Path to train data in jsonl")
    ap.add_argument("--test_jsonl", required=True,
                    help="Path to test data in jsonl")
    ap.add_argument("--out_dir", required=True,
                    help="Directory for train.parquet & validation.parquet")
    args = ap.parse_args()

    # ——— load two json files ———
    ds = datasets.load_dataset(
        "json",
        data_files={"train": args.train_jsonl, "validation": args.test_jsonl}
    )

    # ——— into parquet format ———
    os.makedirs(args.out_dir, exist_ok=True)
    for split in ("train", "validation"):
        mapped = ds[split].map(
            make_map_fn(split),
            with_indices=True,
            remove_columns=ds[split].column_names
        )
        out_path = os.path.join(args.out_dir, f"{split}.parquet")
        mapped.to_parquet(out_path)
        print(f"Wrote {split}  →  {out_path}")


if __name__ == "__main__":
    main()
