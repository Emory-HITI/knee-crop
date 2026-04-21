import argparse
import os
from typing import Optional

from .pipeline import run_pipeline
from .config import CropConfig 


def positive_int(s: str) -> int:
    try:
        v = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Expected integer, got {s!r}")
    if v <= 0:
        raise argparse.ArgumentTypeError("Value must be > 0")
    return v


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="knee-crop",
        description="Deterministic knee radiograph cropping (bilateral or unilateral)."
    )
    mx = parser.add_mutually_exclusive_group(required=True)
    mx.add_argument("--input-csv", help="Path to CSV with 'png_path' column (or use --path-col).")
    mx.add_argument("--images", nargs="+", help="One or more image paths to process (space-separated).")
    parser.add_argument("--base-path", required=True, help="Base directory that contains the PNGs.")
    parser.add_argument("--output-dir", required=True, help="Directory to write cropped outputs.")
    parser.add_argument("--n-processes", type=positive_int, default=4, help="Number of worker processes (default: 4).")
    parser.add_argument("--log-to", choices=("console", "file", "both"), default="console",
                        help="Logging destination (default: console).")
    parser.add_argument("--input-mode", choices=("bilateral", "unilateral"), default="bilateral",
                        help="Bilateral (split & crop both) or unilateral (single-knee image).")
    parser.add_argument("--unilateral-laterality", choices=("right", "left"),
                        help="Required when --input-mode unilateral.")
    parser.add_argument("--path-col", default="png_path",
                        help="CSV column name that contains image paths (default: png_path).")

    args = parser.parse_args()

    if args.input_mode == "unilateral" and args.unilateral_laterality is None:
        parser.error("--unilateral-laterality is required when --input-mode unilateral")

    # Normalize/expand paths
    # Normalize/expand paths
    input_csv = (os.path.abspath(os.path.expanduser(args.input_csv))
                 if args.input_csv is not None else None)
    base_path = os.path.abspath(os.path.expanduser(args.base_path))
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))

    # Run (defaults match original pipeline)
    run_pipeline(
        input_csv=input_csv,
        base_path=base_path,
        output_dir=output_dir,
        n_processes=args.n_processes,
        log_to=args.log_to,
        input_mode=args.input_mode,
        unilateral_laterality=args.unilateral_laterality,
        path_col=args.path_col,
        images=args.images
    )


if __name__ == "__main__":
    main()
