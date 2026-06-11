#!/usr/bin/env python3
"""Inspect a dataset directory and emit a human- and machine-readable report.

This script makes no assumptions about the dataset layout. It walks the given
directory, inventories every file, and -- for recognized formats -- peeks inside
a small sample to report shapes, columns, dtypes, and basic structure. It is the
first step of the pipeline: understand what we actually have before modeling it.

Usage
-----
    python scripts/inspect_data.py \
        --data-dir "/content/drive/MyDrive/EchoNext - 1.1.1" \
        --output-dir outputs

Outputs
-------
    <output-dir>/data_report.json   machine-readable inventory + previews
    <output-dir>/data_report.md     human-readable summary

Design notes
------------
* Heavy/optional dependencies (pandas, numpy, pyarrow, PIL, wfdb) are imported
  lazily so the script still runs and reports a file inventory even in a bare
  environment -- it just skips the richer per-file previews.
* Only a small sample of each file type is opened, so this stays fast on large
  datasets. Tune with --sample-per-type and --max-preview-rows.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Optional dependencies -- imported lazily, degrade gracefully if missing.
# ---------------------------------------------------------------------------

def _try_import(name):
    try:
        return __import__(name)
    except Exception:
        return None


pd = _try_import("pandas")
np = _try_import("numpy")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def human_size(num_bytes: int) -> str:
    """Render a byte count as a human-readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def gather_inventory(data_dir: Path):
    """Walk the directory tree and collect (relpath, ext, size_bytes) per file."""
    files = []
    for root, _dirs, filenames in os.walk(data_dir):
        for fn in filenames:
            full = Path(root) / fn
            try:
                size = full.stat().st_size
            except OSError:
                size = -1
            rel = full.relative_to(data_dir)
            ext = full.suffix.lower() or "<none>"
            files.append({"path": str(rel), "ext": ext, "size_bytes": size})
    return files


# ---------------------------------------------------------------------------
# Per-format preview functions. Each returns a small dict or an {"error": ...}.
# ---------------------------------------------------------------------------

def preview_table(path: Path, max_rows: int):
    if pd is None:
        return {"note": "pandas not installed; skipped preview"}
    try:
        sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
        df = pd.read_csv(path, sep=sep, nrows=max_rows)
        # Re-read just the header cheaply to get the true column count.
        n_cols = df.shape[1]
        return {
            "rows_previewed": int(df.shape[0]),
            "n_columns": int(n_cols),
            "columns": list(map(str, df.columns))[:200],
            "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
            "head": df.head(min(5, max_rows)).to_dict(orient="records"),
        }
    except Exception as e:  # noqa: BLE001 - report any read failure, keep going
        return {"error": f"{type(e).__name__}: {e}"}


def preview_parquet(path: Path):
    if pd is None:
        return {"note": "pandas not installed; skipped preview"}
    try:
        df = pd.read_parquet(path)
        return {
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
            "columns": list(map(str, df.columns))[:200],
            "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
        }
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def preview_json(path: Path):
    try:
        with open(path, "r") as f:
            obj = json.load(f)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    if isinstance(obj, dict):
        return {"type": "object", "top_level_keys": list(obj.keys())[:100]}
    if isinstance(obj, list):
        sample = obj[0] if obj else None
        return {
            "type": "array",
            "length": len(obj),
            "first_item_type": type(sample).__name__,
            "first_item_keys": list(sample.keys())[:100]
            if isinstance(sample, dict)
            else None,
        }
    return {"type": type(obj).__name__}


def preview_numpy(path: Path):
    if np is None:
        return {"note": "numpy not installed; skipped preview"}
    try:
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as z:
                return {
                    "arrays": {
                        k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)}
                        for k in z.files[:50]
                    }
                }
        arr = np.load(path, allow_pickle=False, mmap_mode="r")
        return {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def preview_image(path: Path):
    PIL = _try_import("PIL")
    if PIL is None:
        return {"note": "Pillow not installed; skipped preview"}
    try:
        from PIL import Image

        with Image.open(path) as im:
            return {"size": list(im.size), "mode": im.mode, "format": im.format}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def preview_wfdb_header(path: Path):
    """Parse a WFDB .hea header (PhysioNet signal format) without extra deps."""
    try:
        with open(path, "r") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        if not lines:
            return {"error": "empty header"}
        # First line: "<record> <n_signals> <fs> <n_samples>"
        parts = lines[0].split()
        info = {"record": parts[0]}
        if len(parts) > 1:
            info["n_signals"] = parts[1]
        if len(parts) > 2:
            info["sampling_freq"] = parts[2]
        if len(parts) > 3:
            info["n_samples"] = parts[3]
        return info
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


# Map extensions to the preview function that handles them.
PREVIEW_DISPATCH = {
    ".csv": lambda p, mr: preview_table(p, mr),
    ".tsv": lambda p, mr: preview_table(p, mr),
    ".parquet": lambda p, mr: preview_parquet(p),
    ".json": lambda p, mr: preview_json(p),
    ".npy": lambda p, mr: preview_numpy(p),
    ".npz": lambda p, mr: preview_numpy(p),
    ".png": lambda p, mr: preview_image(p),
    ".jpg": lambda p, mr: preview_image(p),
    ".jpeg": lambda p, mr: preview_image(p),
    ".hea": lambda p, mr: preview_wfdb_header(p),
}


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def build_report(data_dir: Path, files, sample_per_type: int, max_rows: int):
    by_ext = defaultdict(lambda: {"count": 0, "total_bytes": 0, "examples": []})
    for f in files:
        bucket = by_ext[f["ext"]]
        bucket["count"] += 1
        bucket["total_bytes"] += max(f["size_bytes"], 0)
        if len(bucket["examples"]) < sample_per_type:
            bucket["examples"].append(f["path"])

    # Preview a sample of files for each recognized extension.
    previews = {}
    for ext, bucket in by_ext.items():
        if ext not in PREVIEW_DISPATCH:
            continue
        previews[ext] = []
        for rel in bucket["examples"]:
            full = data_dir / rel
            result = PREVIEW_DISPATCH[ext](full, max_rows)
            previews[ext].append({"path": rel, "preview": result})

    total_bytes = sum(max(f["size_bytes"], 0) for f in files)
    report = {
        "data_dir": str(data_dir),
        "n_files": len(files),
        "total_size_bytes": total_bytes,
        "total_size_human": human_size(total_bytes),
        "by_extension": {
            ext: {
                "count": b["count"],
                "total_size_human": human_size(b["total_bytes"]),
                "examples": b["examples"],
            }
            for ext, b in sorted(by_ext.items(), key=lambda kv: -kv[1]["count"])
        },
        "previews": previews,
    }
    return report


def render_markdown(report: dict) -> str:
    lines = ["# Dataset inspection report", ""]
    lines.append(f"- **Data dir:** `{report['data_dir']}`")
    lines.append(f"- **Files:** {report['n_files']}")
    lines.append(f"- **Total size:** {report['total_size_human']}")
    lines.append("")
    lines.append("## File types")
    lines.append("")
    lines.append("| Extension | Count | Total size |")
    lines.append("|---|---:|---:|")
    for ext, b in report["by_extension"].items():
        lines.append(f"| `{ext}` | {b['count']} | {b['total_size_human']} |")
    lines.append("")
    if report["previews"]:
        lines.append("## Previews")
        lines.append("")
        for ext, items in report["previews"].items():
            lines.append(f"### `{ext}`")
            for item in items:
                lines.append(f"- `{item['path']}`")
                pv = item["preview"]
                if isinstance(pv, dict):
                    for k, v in pv.items():
                        if k in ("head",):  # too verbose for markdown
                            continue
                        lines.append(f"  - {k}: `{v}`")
            lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Directory to inspect")
    parser.add_argument(
        "--output-dir", default="outputs", help="Where to write the report files"
    )
    parser.add_argument(
        "--sample-per-type",
        type=int,
        default=3,
        help="How many files of each type to open for a preview",
    )
    parser.add_argument(
        "--max-preview-rows",
        type=int,
        default=100,
        help="Max rows to read when previewing tabular files",
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).expanduser()
    if not data_dir.exists():
        print(f"ERROR: data dir does not exist: {data_dir}", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Inspecting: {data_dir}")
    files = gather_inventory(data_dir)
    report = build_report(
        data_dir, files, args.sample_per_type, args.max_preview_rows
    )

    json_path = output_dir / "data_report.json"
    md_path = output_dir / "data_report.md"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    with open(md_path, "w") as f:
        f.write(render_markdown(report))

    # Console summary so the Colab cell output is informative on its own.
    print(f"\nFiles: {report['n_files']}  Total: {report['total_size_human']}")
    print("By extension:")
    for ext, b in report["by_extension"].items():
        print(f"  {ext:>10}  x{b['count']:<6}  {b['total_size_human']}")
    print(f"\nWrote:\n  {json_path}\n  {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
