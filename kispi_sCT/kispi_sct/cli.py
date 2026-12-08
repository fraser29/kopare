"""Command line for the bias, mask, and pseudo-CT chain."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kispi_sct import __version__
from kispi_sct.parameters import ParameterError, default_parameters_path, load_parameters
from kispi_sct.pipeline import PipelineError, resolve_config, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kispi_sct",
        description=(
            "Run zteBias, then zteMask, then zte_sCT. "
            "The bias-corrected DICOM series is the mask input, and that series "
            "plus the mask is the pseudo-CT input. Tuning lives in parameters.json."
        ),
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Raw ZTE DICOM directory. Overrides parameters.json input.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Directory for bias/, mask/, and sct/. Overrides parameters.json output.",
    )
    parser.add_argument(
        "--params",
        default=None,
        help=f"Parameters file (default {default_parameters_path()}).",
    )
    parser.add_argument(
        "--plots",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write zteMask and zte_sCT figures. Overrides parameters.json plots.",
    )
    parser.add_argument(
        "--stages",
        default=None,
        help="Comma-separated subset to run: bias,mask,sct. Overrides the file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the three commands and do not run them.",
    )
    parser.add_argument("--version", action="version", version=f"kispi_sct {__version__}")
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    params_path = Path(args.params) if args.params else default_parameters_path()
    parameters = load_parameters(params_path)
    config = resolve_config(
        parameters,
        input_dir=args.input,
        output_dir=args.output,
        plots=args.plots,
        stages=args.stages,
        base=params_path.parent,
    )
    return run_pipeline(config, dry_run=args.dry_run)


def main() -> None:
    try:
        sys.exit(run())
    except (ParameterError, PipelineError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
