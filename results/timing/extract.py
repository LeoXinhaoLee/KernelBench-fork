#!/usr/bin/env python3
"""
Reads per-task mean runtimes from:
  ./H100_Modal_{i}/baseline_time_torch.json
  ./H100_Modal_{i}/baseline_time_torch_compile_inductor_default.json
for i = 1..5, and writes a TSV:

task_name    algo    run_1 ... run_5

- algo = "torch" for baseline_time_torch.json
- algo = "torch-compile" for baseline_time_torch_compile_inductor_default.json
"""

import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, Optional

RUNS = [1, 2, 3, 4, 5]
INPUTS = [
    ("torch", "baseline_time_torch.json"),
    ("torch-compile", "baseline_time_torch_compile_inductor_default.json"),
]


def safe_get_mean(obj: Any) -> Optional[float]:
    """
    Expects obj like: {"mean": <number>, ...}
    Returns float(mean) or None if missing/invalid.
    """
    if not isinstance(obj, dict):
        return None
    mean = obj.get("mean", None)
    if mean is None:
        return None
    try:
        return float(mean)
    except (TypeError, ValueError):
        return None


def load_level2_means(path: str) -> Dict[str, float]:
    """
    Loads JSON and returns {task_name: mean} from top-level key "level2".
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    level2 = data.get("level2", {})
    if not isinstance(level2, dict):
        raise ValueError(f'"level2" is not a dict in {path}')

    out: Dict[str, float] = {}
    for task_name, task_obj in level2.items():
        mean = safe_get_mean(task_obj)
        if mean is not None:
            out[str(task_name)] = mean
    return out


def tsv_escape(s: str) -> str:
    # Keep it simple; task names should ideally not contain tabs/newlines.
    return s.replace("\t", " ").replace("\n", " ").replace("\r", " ")


def main() -> int:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "baseline_means.tsv"

    # table[(task_name, algo)][run_idx] = mean
    table: Dict[tuple, Dict[int, Optional[float]]] = defaultdict(lambda: {r: None for r in RUNS})

    missing_files = 0
    for run in RUNS:
        run_dir = f"H100_Modal_{run}"
        for algo, filename in INPUTS:
            in_path = os.path.join(".", run_dir, filename)
            if not os.path.exists(in_path):
                print(f"WARNING: missing file: {in_path}", file=sys.stderr)
                missing_files += 1
                continue

            try:
                means = load_level2_means(in_path)
            except Exception as e:
                print(f"WARNING: failed reading {in_path}: {e}", file=sys.stderr)
                continue

            for task_name, mean in means.items():
                table[(task_name, algo)][run] = mean

    # Write TSV
    header = ["task_name", "algo"] + [f"run_{r}" for r in RUNS]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for (task_name, algo) in sorted(table.keys(), key=lambda x: (x[0], x[1])):
            row = [tsv_escape(task_name), algo]
            for r in RUNS:
                v = table[(task_name, algo)].get(r, None)
                row.append("" if v is None else str(v))
            f.write("\t".join(row) + "\n")

    if missing_files:
        print(f"Done (with {missing_files} missing input files). Wrote: {out_path}", file=sys.stderr)
    else:
        print(f"Done. Wrote: {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
