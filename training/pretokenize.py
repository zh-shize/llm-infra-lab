#!/usr/bin/env python3
"""
pretokenize.py — pack FineWeb-Edu into fixed-length blocks ONCE, offline, save to disk.

Why: the training dataloader was tokenizing on the fly inside a single-process streaming
generator (num_workers=0), starving the GPU ~568 ms/step at the step boundary (incident 0003).
Pre-tokenizing turns the training-time dataloader into a near-free disk read, so
dataloader_num_workers parallelizes trivially and the per-step tokenize cost disappears.

Run once on a CPU box (no GPU needed):
    python training/pretokenize.py \
        --model HuggingFaceTB/SmolLM3-3B-Base \
        --seq-len 2048 \
        --target-blocks 200000 \
        --out ./data/fineweb_packed_2048
"""

import argparse
from datasets import load_dataset, Dataset, Features, Sequence, Value
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--target-blocks", type=int, default=200_000,
                    help="how many packed blocks to materialize (caps the stream)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-proc", type=int, default=8,
                    help="parallel workers for the one-time tokenize (CPU cores)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    seq = args.seq_len

    # Stream the source, tokenize+pack into fixed blocks, stop at target.
    stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                          split="train", streaming=True)

    def gen():
        buffer = []
        produced = 0
        for ex in stream:
            buffer.extend(tok.encode(ex["text"]))
            while len(buffer) >= seq:
                block = buffer[:seq]
                buffer = buffer[seq:]
                yield {"input_ids": block, "labels": block[:]}
                produced += 1
                if produced >= args.target_blocks:
                    return

    # Materialize to an in-memory map-style Dataset, then save_to_disk (Arrow on disk).
    feats = Features({
        "input_ids": Sequence(Value("int64"), length=seq),
        "labels":    Sequence(Value("int64"), length=seq),
    })
    ds = Dataset.from_generator(gen, features=feats)
    ds.save_to_disk(args.out)
    print(f"wrote {len(ds)} packed blocks of {seq} tokens to {args.out}")
    print(f"approx tokens: {len(ds) * seq:,}")


if __name__ == "__main__":
    main()
