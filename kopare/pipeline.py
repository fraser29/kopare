"""Run zteBias, zteMask, and zte_sCT as one kopare job.

kopare is the entry point. It calls the three projects in process, then
folds the existing sinus detector into the mask before the pseudo-CT.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from zte_bias.__main__ import main as run_bias
from zte_sct.cli import run as run_sct
from ztemask.histogram import estimate_thresholds
from ztemask.io_dicom import load_volume, save_nifti
from ztemask.segment import LABEL_NAMES, segment_volume


class ParameterError(ValueError):
    """A pipeline setting is missing or out of range."""


class PipelineError(RuntimeError):
    """A stage failed, or a selected stage has nothing to read."""


_STAGE_NAMES = ("bias", "mask", "sct")

_BIAS_DEFAULTS = {
    "series_number": None,
    "sigma_mm": 6.0,
    "levels": [1, 2, 4, 8, 16],
    "nbins": 32,
    "nmin": 80,
    "factor": 2.5,
    "normalize": False,
}
_MASK_DEFAULTS = {
    "t_air": None,
    "min_component_fraction": 0.01,
    "min_internal_mm3": 50.0,
    "min_internal_width_mm": 4.0,
    "border_bone_mm": 16.0,
    "save_volume": False,
    "json": None,
}
_SCT_DEFAULTS = {
    "external_mm": 8.0,
    "internal_mm": 2.0,
    "bone_value": 1000.0,
    "bone_cap": 1.5,
    "bone_percentile": 2.0,
    "interior_mm": 8.0,
    "smooth_mm": 0.35,
    "series_number": None,
    "series_description": "Kopare PseudoCT",
}


def runtime_config(app) -> dict:
    """Merge the parameter file with command-line overrides."""
    parameters = app.parameters
    stages = {name: True for name in _STAGE_NAMES}
    file_stages = parameters.get("stages") or {}
    if not isinstance(file_stages, dict):
        raise ParameterError("stages must be a table of bias, mask, and sct")
    unknown = set(file_stages) - set(_STAGE_NAMES)
    if unknown:
        raise ParameterError("unknown stages: " + ", ".join(sorted(unknown)))
    for name in _STAGE_NAMES:
        if name in file_stages:
            if not isinstance(file_stages[name], bool):
                raise ParameterError(f"stages.{name} must be true or false")
            stages[name] = file_stages[name]
    if app.stages_arg:
        selected = _parse_stages(app.stages_arg)
        stages = {name: name in selected for name in _STAGE_NAMES}
    if not any(stages.values()):
        raise ParameterError("at least one of bias, mask, sct must be selected")

    plots = bool(parameters.get("plots", False))
    if app.plots_arg is not None:
        plots = bool(app.plots_arg)

    return {
        "input": str(Path(app.input_directory).expanduser().resolve()),
        "output": str(Path(app.output_dir).expanduser().resolve()),
        "plots": plots,
        "stages": stages,
        "zte_bias": _merge_section(parameters.get("zte_bias"), _BIAS_DEFAULTS, "zte_bias"),
        "ztemask": _merge_section(parameters.get("ztemask"), _MASK_DEFAULTS, "ztemask"),
        "zte_sct": _merge_section(parameters.get("zte_sct"), _SCT_DEFAULTS, "zte_sct"),
    }


def stage_commands(config: dict) -> list[dict]:
    """The selected stages, in order, with the arguments each one receives."""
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


def run_pipeline(app) -> int:
    """Run the selected stages. Return 0, or 2 when the pseudo-CT rim check fails."""
    config = runtime_config(app)
    commands = stage_commands(config)
    if not app.dry_run:
        _check_inputs(config, commands)
    _print_plan(app, commands)
    if app.dry_run:
        for stage in commands:
            print("python -m " + " ".join(stage["argv"]))
        return 0

    codes: dict[str, int] = {}
    for index, stage in enumerate(commands, start=1):
        app.logger.info("[%s/%s] %s", index, len(commands), stage["module"])
        if stage["name"] == "bias":
            code = int(run_bias(stage["argv"][1:]))
        elif stage["name"] == "mask":
            code = _run_mask(app, stage)
        else:
            code = int(run_sct(stage["argv"][1:]))
        codes[stage["name"]] = code
        if code not in (0, 2) or (stage["name"] != "sct" and code != 0):
            _write_run_record(config, commands, codes)
            raise PipelineError(f"{stage['module']} exited with status {code}")
    _write_run_record(config, commands, codes)
    if codes.get("sct") == 2:
        app.logger.error("Pseudo-CT was written. The external-air rim check did not pass.")
        return 2
    app.logger.info("Wrote %s", config["output"])
    return 0


def _run_mask(app, stage: dict) -> int:
    """Segment with zteMask, then let the sinus detector claim internal air."""
    mask_cfg = _mask_options(stage["argv"])
    series = stage["reads"]
    mask_path = Path(stage["writes"])
    app.logger.info("Loading %s", series)
    volume = load_volume(series)
    app.logger.info(
        "shape %s  spacing (mm) %s",
        tuple(int(value) for value in volume.data.shape),
        tuple(round(value, 4) for value in volume.spacing),
    )
    thresholds = estimate_thresholds(volume.data)
    air = mask_cfg["t_air"] if mask_cfg["t_air"] is not None else thresholds.air_fraction
    app.logger.info(
        "soft-tissue peak %.4g  air/tissue fraction %.3f",
        thresholds.soft_tissue_peak,
        air,
    )
    result = segment_volume(
        volume.data,
        volume.spacing,
        thresholds,
        air_fraction=mask_cfg["t_air"],
        min_component_fraction=mask_cfg["min_component_fraction"],
        min_internal_mm3=mask_cfg["min_internal_mm3"],
        min_internal_width_mm=mask_cfg["min_internal_width_mm"],
        border_bone_mm=mask_cfg["border_bone_mm"],
    )
    folded = app.fold_sinus_into_mask(volume, result.mask)
    if folded is not result.mask:
        changed = int(np.count_nonzero(folded != result.mask))
        result.mask = np.asarray(folded)
        result.notes.append(f"Sinus detection relabelled {changed} voxels as internal air.")
        _refresh_volumes(result, volume.spacing)
    for name, ml in result.volumes_ml.items():
        app.logger.info("  %-16s %8.2f ml", name, ml)

    descrip = "0 ext-air, 1 int-air, 2 tissue"
    save_nifti(mask_path, result.mask, volume.affine, descrip=descrip)
    app.logger.info("Wrote %s", mask_path)
    if mask_cfg["save_volume"]:
        volume_path = mask_path.parent / "volume.nii.gz"
        save_nifti(volume_path, volume.data.astype("float32"), volume.affine, descrip="bias-corrected ZTE")
        app.logger.info("Wrote %s", volume_path)

    sidecar = {
        "input": volume.source,
        "mask": str(mask_path),
        "shape": [int(value) for value in result.mask.shape],
        "spacing_mm": [float(value) for value in volume.spacing],
        "metadata": _jsonable(volume.metadata),
        **result.as_dict(),
    }
    json_path = Path(mask_cfg["json"]) if mask_cfg["json"] else _sidecar_path(mask_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(sidecar, indent=2) + "\n")
    app.logger.info("Wrote %s", json_path)

    if mask_cfg["plots"]:
        from ztemask.plots import write_plots

        for plot_path in write_plots(mask_cfg["plots"], volume.data, result.mask, volume.spacing, result.thresholds):
            app.logger.info("Wrote %s", plot_path)
    return 0


def _refresh_volumes(result, spacing) -> None:
    voxel_ml = float(np.prod(np.asarray(spacing, dtype=float)) / 1000.0)
    result.volumes_ml = {
        name: float(np.count_nonzero(result.mask == label) * voxel_ml) for label, name in LABEL_NAMES.items()
    }
    result.internal_air_present = result.volumes_ml.get("air_internal", 0.0) >= 0.05


def _mask_options(argv: list[str]) -> dict:
    """Read the mask flags back out of the argv the plan already built."""
    options = {
        "t_air": None,
        "min_component_fraction": 0.01,
        "min_internal_mm3": 50.0,
        "min_internal_width_mm": 4.0,
        "border_bone_mm": 16.0,
        "save_volume": False,
        "json": None,
        "plots": None,
    }
    index = 0
    while index < len(argv):
        flag = argv[index]
        if flag == "--t-air":
            options["t_air"] = float(argv[index + 1])
            index += 2
        elif flag == "--min-component-fraction":
            options["min_component_fraction"] = float(argv[index + 1])
            index += 2
        elif flag == "--min-internal-mm3":
            options["min_internal_mm3"] = float(argv[index + 1])
            index += 2
        elif flag == "--min-internal-width-mm":
            options["min_internal_width_mm"] = float(argv[index + 1])
            index += 2
        elif flag == "--border-bone-mm":
            options["border_bone_mm"] = float(argv[index + 1])
            index += 2
        elif flag == "--json":
            options["json"] = argv[index + 1]
            index += 2
        elif flag == "--plots":
            options["plots"] = argv[index + 1]
            index += 2
        elif flag == "--save-volume":
            options["save_volume"] = True
            index += 1
        else:
            index += 1
    return options


def _bias_argv(config: dict, bias_dir: Path) -> list[str]:
    bias = config["zte_bias"]
    argv = [
        "zte_bias",
        str(Path(config["input"])),
        str(bias_dir),
        "--sigma-mm",
        _num(bias["sigma_mm"]),
        "--levels",
        ",".join(str(int(level)) for level in bias["levels"]),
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
        "--min-component-fraction",
        _num(mask["min_component_fraction"]),
        "--min-internal-mm3",
        _num(mask["min_internal_mm3"]),
        "--min-internal-width-mm",
        _num(mask["min_internal_width_mm"]),
        "--border-bone-mm",
        _num(mask["border_bone_mm"]),
    ]
    if mask["t_air"] is not None:
        argv.extend(["--t-air", _num(mask["t_air"])])
    if mask["save_volume"]:
        argv.append("--save-volume")
    if mask["json"] is not None:
        argv.extend(["--json", str(mask["json"])])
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
        argv.extend(["--series-description", str(sct["series_description"])])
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


def _print_plan(app, commands: list[dict]) -> None:
    app.logger.info("kopare")
    for index, stage in enumerate(commands, start=1):
        app.logger.info("  %s. %s  %s  ->  %s", index, stage["module"], stage["reads"], stage["writes"])
    method = app.parameters.get("Sinus_detection_method") or ""
    if method and any(stage["name"] == "mask" for stage in commands):
        app.logger.info("  sinus detector %s runs inside the mask stage", method)


def _write_run_record(config: dict, commands: list[dict], codes: dict[str, int]) -> None:
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "input": config["input"],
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


def _merge_section(raw, defaults: dict, name: str) -> dict:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ParameterError(f"{name} must be a table")
    unknown = sorted(set(raw) - set(defaults))
    if unknown:
        raise ParameterError(f"unknown {name}: " + ", ".join(unknown))
    merged = dict(defaults)
    merged.update(raw)
    _validate_section(merged, name)
    return merged


def _validate_section(section: dict, name: str) -> None:
    if name == "zte_bias":
        _optional_int(section["series_number"], "zte_bias.series_number")
        _positive("zte_bias.sigma_mm", section["sigma_mm"])
        section["levels"] = _levels(section["levels"])
        _int_at_least("zte_bias.nbins", section["nbins"], 8)
        _int_at_least("zte_bias.nmin", section["nmin"], 1)
        factor = section["factor"]
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or float(factor) <= 1:
            raise ParameterError("zte_bias.factor must be a number greater than 1")
        if not isinstance(section["normalize"], bool):
            raise ParameterError("zte_bias.normalize must be true or false")
        return
    if name == "ztemask":
        if section["t_air"] is not None:
            _unit_fraction("ztemask.t_air", section["t_air"])
        _unit_fraction("ztemask.min_component_fraction", section["min_component_fraction"])
        _non_negative("ztemask.min_internal_mm3", section["min_internal_mm3"])
        _non_negative("ztemask.min_internal_width_mm", section["min_internal_width_mm"])
        _non_negative("ztemask.border_bone_mm", section["border_bone_mm"])
        if not isinstance(section["save_volume"], bool):
            raise ParameterError("ztemask.save_volume must be true or false")
        if section["json"] is not None and not isinstance(section["json"], str):
            raise ParameterError("ztemask.json must be a string or omitted")
        return
    _positive("zte_sct.external_mm", section["external_mm"])
    _positive("zte_sct.internal_mm", section["internal_mm"])
    _positive("zte_sct.bone_value", section["bone_value"])
    cap = section["bone_cap"]
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or float(cap) < 1:
        raise ParameterError("zte_sct.bone_cap must be a number of at least 1")
    percentile = section["bone_percentile"]
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)) or not 0 < float(percentile) < 50:
        raise ParameterError("zte_sct.bone_percentile must be between 0 and 50")
    _non_negative("zte_sct.interior_mm", section["interior_mm"])
    _non_negative("zte_sct.smooth_mm", section["smooth_mm"])
    _optional_int(section["series_number"], "zte_sct.series_number")
    description = section["series_description"]
    if description is not None and not isinstance(description, str):
        raise ParameterError("zte_sct.series_description must be a string")
    if isinstance(description, str) and len(description) > 64:
        raise ParameterError("zte_sct.series_description must be at most 64 characters")


def _parse_stages(text: str) -> set[str]:
    names = {part.strip() for part in text.split(",") if part.strip()}
    unknown = names - set(_STAGE_NAMES)
    if unknown or not names:
        raise ParameterError("--stages must be a comma-separated list of bias, mask, sct")
    return names


def _optional_int(value, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParameterError(f"{name} must be an integer")


def _positive(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
        raise ParameterError(f"{name} must be a number greater than 0")


def _non_negative(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0:
        raise ParameterError(f"{name} must be a number of at least 0")


def _int_at_least(name: str, value, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ParameterError(f"{name} must be an integer of at least {minimum}")


def _unit_fraction(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) < 1:
        raise ParameterError(f"{name} must be a fraction between 0 and 1")


def _levels(value) -> list[int]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ParameterError("zte_bias.levels must be a non-empty list of integers")
    levels = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ParameterError("zte_bias.levels must be positive integers")
        levels.append(int(item))
    return levels


def _sidecar_path(mask_path: Path) -> Path:
    name = mask_path.name
    if name.endswith(".nii.gz"):
        name = name[: -len(".nii.gz")] + ".json"
    elif name.endswith(".nii"):
        name = name[: -len(".nii")] + ".json"
    else:
        name = name + ".json"
    return mask_path.parent / name


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (float, int, str, bool)) or value is None:
        return value
    return str(value)


def _num(value: float) -> str:
    return format(float(value), ".12g")
