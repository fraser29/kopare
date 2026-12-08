"""Chain zteBias, zteMask, and zte_sCT. Each stage reads the previous stage's output."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from kispi_sct.parameters import ParameterError


class PipelineError(RuntimeError):
    """A stage failed, or a selected stage has nothing to read."""


def workspace_root() -> Path:
    """Directory that contains zteBias, zteMask, zte_sCT, and kispi_sCT."""
    override = os.environ.get("KISPI_WORKSPACE")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2]


def project_directories(workspace: Path | None = None) -> dict[str, Path]:
    root = workspace if workspace is not None else workspace_root()
    found = {
        "zte_bias": root / "zteBias",
        "ztemask": root / "zteMask",
        "zte_sct": root / "zte_sCT",
    }
    missing = [f"{name} ({path})" for name, path in found.items() if not (path / name).is_dir()]
    if missing:
        raise PipelineError(
            "Sibling projects were not found next to kispi_sCT: " + ", ".join(missing)
        )
    return found


def resolve_config(
    parameters: dict,
    *,
    input_dir: str | None = None,
    output_dir: str | None = None,
    plots: bool | None = None,
    stages: str | None = None,
    base: Path | None = None,
) -> dict:
    """Apply command-line overrides onto a loaded parameters file.

    Paths written in the file are relative to ``base`` (the file's directory).
    Paths passed on the command line are relative to the current directory.
    """
    config = {
        "plots": parameters["plots"] if plots is None else plots,
        "stages": dict(parameters["stages"]),
        "zte_bias": dict(parameters["zte_bias"]),
        "ztemask": dict(parameters["ztemask"]),
        "zte_sct": dict(parameters["zte_sct"]),
    }
    if stages is not None:
        selected = _parse_stages(stages)
        config["stages"] = {name: name in selected for name in ("bias", "mask", "sct")}
    file_base = base if base is not None else Path.cwd()
    config["input"] = _pick_path(input_dir, parameters["input"], file_base, "input")
    config["output"] = _pick_path(output_dir, parameters["output"], file_base, "output")
    if config["ztemask"]["json"] is not None:
        config["ztemask"]["json"] = _pick_path(None, config["ztemask"]["json"], file_base, "ztemask.json")
    return config


def stage_commands(config: dict, projects: dict[str, Path] | None = None) -> list[dict]:
    """Argv for each selected stage. Does not run them."""
    del projects  # discovery happens at run time; the commands are `python -m`.
    output = Path(config["output"])
    bias_dir = output / "bias"
    mask_path = output / "mask" / "mask.nii.gz"
    sct_dir = output / "sct"
    series = bias_dir if config["stages"]["bias"] else Path(config["input"])
    commands = []
    if config["stages"]["bias"]:
        commands.append(
            {
                "name": "bias",
                "module": "zte_bias",
                "argv": _bias_argv(config, bias_dir),
                "reads": str(Path(config["input"])),
                "writes": str(bias_dir),
            }
        )
    if config["stages"]["mask"]:
        commands.append(
            {
                "name": "mask",
                "module": "ztemask",
                "argv": _mask_argv(config, series, mask_path),
                "reads": str(series),
                "writes": str(mask_path),
            }
        )
    if config["stages"]["sct"]:
        commands.append(
            {
                "name": "sct",
                "module": "zte_sct",
                "argv": _sct_argv(config, series, mask_path, sct_dir),
                "reads": str(series),
                "writes": str(sct_dir),
            }
        )
    return commands


def run_pipeline(
    config: dict,
    *,
    dry_run: bool = False,
    python: str | None = None,
) -> int:
    """Run the selected stages. Return 0, or 2 when the pseudo-CT rim check fails."""
    projects = project_directories()
    commands = stage_commands(config)
    if not dry_run:
        _check_inputs(config, commands)
    _print_plan(commands)
    if dry_run:
        for stage in commands:
            print(" ".join(stage["argv"]))
        return 0

    env = _child_env(projects, Path(config["output"]))
    executable = python or sys.executable
    codes: dict[str, int] = {}
    for index, stage in enumerate(commands, start=1):
        print(f"\n[{index}/{len(commands)}] {stage['module']}")
        completed = subprocess.run([executable, "-m", *stage["argv"]], env=env, check=False)
        codes[stage["name"]] = int(completed.returncode)
        if completed.returncode not in (0, 2) or (stage["name"] != "sct" and completed.returncode != 0):
            _write_run_record(config, commands, codes)
            raise PipelineError(f"{stage['module']} exited with status {completed.returncode}")
    _write_run_record(config, commands, codes)
    if codes.get("sct") == 2:
        print("Pseudo-CT was written. The external-air rim check did not pass.")
        return 2
    print(f"\nWrote {config['output']}")
    return 0


def _bias_argv(config: dict, bias_dir: Path) -> list[str]:
    bias = config["zte_bias"]
    argv = [
        "zte_bias",
        str(Path(config["input"])),
        str(bias_dir),
        "--sigma-mm",
        _num(bias["sigma_mm"]),
        "--levels",
        ",".join(str(level) for level in bias["levels"]),
        "--nbins",
        str(int(bias["nbins"])),
        "--nmin",
        str(int(bias["nmin"])),
        "--factor",
        _num(bias["factor"]),
    ]
    if bias["series_number"] is not None:
        argv.extend(["--series-number", str(int(bias["series_number"]))])
    if bias["normalize"]:
        argv.append("--normalize")
    return argv


def _mask_argv(config: dict, series: Path, mask_path: Path) -> list[str]:
    mask = config["ztemask"]
    argv = [
        "ztemask",
        str(series),
        "--output",
        str(mask_path),
        "--min-internal-mm3",
        _num(mask["min_internal_mm3"]),
    ]
    if mask["t_air"] is not None:
        argv.extend(["--t-air", _num(mask["t_air"])])
    if mask["save_volume"]:
        argv.append("--save-volume")
    if mask["json"] is not None:
        argv.extend(["--json", mask["json"]])
    if config["plots"]:
        argv.extend(["--plots", str(mask_path.parent / "plots")])
    return argv


def _sct_argv(config: dict, series: Path, mask_path: Path, sct_dir: Path) -> list[str]:
    sct = config["zte_sct"]
    argv = [
        "zte_sct",
        str(series),
        str(mask_path),
        "--output",
        str(sct_dir),
        "--external-mm",
        _num(sct["external_mm"]),
        "--internal-mm",
        _num(sct["internal_mm"]),
        "--bone-value",
        _num(sct["bone_value"]),
        "--bone-cap",
        _num(sct["bone_cap"]),
        "--bone-percentile",
        _num(sct["bone_percentile"]),
        "--interior-mm",
        _num(sct["interior_mm"]),
        "--smooth-mm",
        _num(sct["smooth_mm"]),
    ]
    if sct["series_number"] is not None:
        argv.extend(["--series-number", str(int(sct["series_number"]))])
    if sct["series_description"] is not None:
        argv.extend(["--series-description", sct["series_description"]])
    if config["plots"]:
        argv.extend(["--plots", str(sct_dir / "plots")])
    return argv


def _check_inputs(config: dict, commands: list[dict]) -> None:
    source = Path(config["input"])
    if not source.is_dir():
        raise PipelineError(f"Input directory does not exist: {source}")
    names = {stage["name"] for stage in commands}
    if "sct" in names and "mask" not in names:
        mask_path = Path(config["output"]) / "mask" / "mask.nii.gz"
        if not mask_path.is_file():
            raise PipelineError(
                f"stages.mask is false and {mask_path} does not exist. "
                "Run the mask stage first, or leave stages.mask true."
            )


def _print_plan(commands: list[dict]) -> None:
    print("kispi_sCT")
    for index, stage in enumerate(commands, start=1):
        print(f"  {index}. {stage['module']}  {stage['reads']}  ->  {stage['writes']}")


def _child_env(projects: dict[str, Path], output: Path) -> dict[str, str]:
    env = os.environ.copy()
    prior = env.get("PYTHONPATH", "")
    roots = [str(path) for path in projects.values()]
    env["PYTHONPATH"] = os.pathsep.join(roots + ([prior] if prior else []))
    if not env.get("MPLCONFIGDIR"):
        cache = output / ".mpl"
        cache.mkdir(parents=True, exist_ok=True)
        env["MPLCONFIGDIR"] = str(cache)
    return env


def _write_run_record(config: dict, commands: list[dict], codes: dict[str, int]) -> None:
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "input": str(Path(config["input"])),
        "output": str(output),
        "plots": config["plots"],
        "stages": config["stages"],
        "parameters": {
            "zte_bias": config["zte_bias"],
            "ztemask": config["ztemask"],
            "zte_sct": config["zte_sct"],
        },
        "commands": [{"name": stage["name"], "argv": stage["argv"]} for stage in commands],
        "exit_codes": codes,
    }
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")


def _parse_stages(text: str) -> set[str]:
    names = {part.strip() for part in text.split(",") if part.strip()}
    unknown = names - {"bias", "mask", "sct"}
    if unknown or not names:
        raise ParameterError("--stages must be a comma-separated list of bias, mask, sct")
    return names


def _pick_path(override: str | None, from_file: str | None, file_base: Path, name: str) -> str:
    if override is not None:
        return str(Path(override).expanduser().resolve())
    if from_file is None:
        raise ParameterError(f"Set {name} in the parameters file or pass it on the command line")
    path = Path(from_file).expanduser()
    if not path.is_absolute():
        path = file_base / path
    return str(path.resolve())


def _num(value: float) -> str:
    return format(float(value), ".12g")
