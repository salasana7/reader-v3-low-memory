"""Compare original V3, depth tiling and row tiling in fresh processes on one Zarr patch."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parent
CONFIGS = {"stock": ["--planes", "0"], "depth": ["--planes", "2"],
           "rows": ["--planes", "2", "--rows", "64"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("array", type=Path)
    parser.add_argument("--origin", type=int, nargs=3, required=True, metavar=("Z", "Y", "X"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--villa-source", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Write the measurements to this JSON file.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output filename.")
    env = dict(os.environ)
    env.setdefault("VECLIB_MAXIMUM_THREADS", "2")
    runs = {name: [] for name in CONFIGS}
    names = list(CONFIGS)
    with tempfile.TemporaryDirectory() as scratch:
        for offset in range(3):
            for mode in names[offset:] + names[:offset]:
                result = Path(scratch) / f"{mode}-{offset}.npy"
                cmd = [sys.executable, str(BASE / "run_roi.py"), str(args.checkpoint), str(args.array),
                       str(result), "--origin", *map(str, args.origin), "--threads", str(args.threads),
                       *CONFIGS[mode]]
                if args.villa_source:
                    cmd.extend(["--villa-source", str(args.villa_source)])
                subprocess.run(cmd, env=env, check=True)
                runs[mode].append(json.loads(result.with_suffix(".json").read_text()))
    signatures = {(r["input_sha256"], r["output_sha256"]) for series in runs.values() for r in series}
    exact = len(signatures) == 1
    medians = {}
    for mode, series in runs.items():
        peaks = [r["peak_bytes"] for r in series]
        medians[mode] = {"peak_bytes": statistics.median(peaks) if None not in peaks else None,
                         "seconds": statistics.median(r["inference_seconds"] for r in series)}
    summary = {"identical_inputs_and_outputs": exact, "median": medians, "runs": runs}
    args.output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(medians, indent=2))
    if not exact:
        raise SystemExit("Differing bytes detected. Inspect the saved per-run hashes.")

if __name__ == "__main__":
    main()
