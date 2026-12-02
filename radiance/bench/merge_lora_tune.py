#!/usr/bin/env python3
"""Merge the graph-timed LoRA kernel sweep results into the runtime JSON configs.

Writes ``{gpu}_SHRINK.json`` and ``{gpu}_EXPAND_TRUE.json`` in the tune folder
(the files ``vllm/lora/ops/triton_ops/utils.py`` loads via
``VLLM_TUNED_CONFIG_FOLDER``), for max_loras 3 and 4, keeping every existing
entry and only replacing the measured (num_slices, m, k, n) leaves.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

GPU = "AMD_Radeon_AI_PRO_R9700"
RANK = 128


def load(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parent / "lora_tune.jsonl"))
    ap.add_argument("--tune-dir", default=os.environ.get("VLLM_TUNED_CONFIG_FOLDER", "."))
    ap.add_argument("--backup-suffix", default=".orig")
    ap.add_argument("--out-dir", default="", help="optional second copy location")
    ap.add_argument("--max-loras-keys", default="3",
                    help="comma separated max_loras buckets to write; the kernel tile choice does not"
                         " depend on max_loras, so one bucket plus the nearest-key fallback in"
                         " get_lora_op_configs() preserves the prefill entries of the others")
    args = ap.parse_args()

    shrink_path = Path(args.tune_dir) / f"{GPU}_SHRINK.json"
    expand_path = Path(args.tune_dir) / f"{GPU}_EXPAND_TRUE.json"

    for p in (shrink_path, expand_path):
        bak = p.with_suffix(p.suffix + args.backup_suffix)
        if not bak.exists():
            shutil.copy2(p, bak)
        else:  # start from the pristine file so re-runs are idempotent
            shutil.copy2(bak, p)

    shrink = load(shrink_path)
    expand = load(expand_path)

    rows = [json.loads(line) for line in open(args.results) if line.strip()]
    for r in rows:
        for ml in args.max_loras_keys.split(","):
            if r["kind"] == "shrink":
                # [max_loras][num_slices][m][k=hidden][n=rank]
                node = shrink.setdefault(ml, {}).setdefault(str(r["slices"]), {}) \
                    .setdefault(str(r["m"]), {}).setdefault(str(r["hidden"]), {})
                node[str(RANK)] = r["cfg"]
            else:
                # [max_loras][num_slices][m][k=rank][n=MAX_N]
                node = expand.setdefault(ml, {}).setdefault(str(r["slices"]), {}) \
                    .setdefault(str(r["m"]), {}).setdefault(str(RANK), {})
                node[str(r["hidden"])] = r["cfg"]

    # Fill the m entries of every leaf this sweep created from the shape's
    # previously tuned "donor" leaf, so prefill keeps exactly the configs the old
    # nearest-k/n fallback would have selected instead of a decode-tuned tile.
    def fill_from_donor(data, ns, k, n, donor_k, donor_n):
        for m, by_m in data.get(str(ns), {}).items():
            donor = by_m.get(donor_k, {}).get(donor_n)
            if donor is None:
                continue
            if by_m.get(k, {}).get(n) is None:
                by_m.setdefault(k, {})[n] = dict(donor)

    for r in rows:
        for ml in args.max_loras_keys.split(","):
            if r["kind"] == "shrink":
                fill_from_donor(shrink[ml], r["slices"], str(r["hidden"]), str(RANK),
                                "5376", str(RANK))
            else:
                fill_from_donor(expand[ml], r["slices"], str(RANK), str(r["hidden"]),
                                str(RANK), "5376")

    out_dirs = [Path(args.tune_dir)]
    if args.out_dir:
        out_dirs.append(Path(args.out_dir))
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        with open(d / shrink_path.name, "w") as f:
            json.dump(shrink, f, indent=4)
            f.write("\n")
        with open(d / expand_path.name, "w") as f:
            json.dump(expand, f, indent=4)
            f.write("\n")
        print(f"wrote {d}/{shrink_path.name} and {d}/{expand_path.name}")


if __name__ == "__main__":
    main()
