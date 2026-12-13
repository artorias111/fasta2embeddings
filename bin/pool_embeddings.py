#!/usr/bin/env python3
import argparse
from safetensors.torch import load_file, save_file

parser = argparse.ArgumentParser(description="Mean-pool per-position embeddings into one vector per sequence.")
parser.add_argument("--safetensor", nargs="+", required=True, help="Per-position safetensors files")
parser.add_argument("--skip", type=int, default=10, help="Leading positions to leave out of the mean")
parser.add_argument("--output", required=True, help="Output safetensors file, one vector per sequence")
args = parser.parse_args()

pooled = {}
short = 0
for path in args.safetensor:
    for seq_id, emb in load_file(path).items():
        if emb.dim() == 3:
            emb = emb[0]
        if emb.shape[0] > args.skip:
            emb = emb[args.skip:]
        else:
            short += 1
        pooled[seq_id] = emb.float().mean(dim=0).contiguous()

save_file(pooled, args.output)
print(f"pooled {len(pooled)} sequences, skip {args.skip}, dim {next(iter(pooled.values())).shape[0]}")
if short:
    print(f"warning: {short} sequences had <= {args.skip} positions, pooled over all positions")
