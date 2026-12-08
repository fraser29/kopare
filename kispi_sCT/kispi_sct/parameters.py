"""Load the pipeline parameters file and check that every option is present."""

from __future__ import annotations

import json
from pathlib import Path

# Keys the loader ignores. They are notes inside parameters.json.
_NOTE = "_comment"

_STAGE_NAMES = ("bias", "mask", "sct")


class ParameterError(ValueError):
    """The parameters file is missing a key, has an unknown key, or has a bad value."""


def default_parameters_path() -> Path:
    return Path(__file__).resolve().parents[1] / "parameters.json"


def load_parameters(path: str | Path) -> dict:
    """Read a parameters file. Every tuning key must be present. No extras."""
    file_path = Path(path)
    try:
        raw = json.loads(file_path.read_text())
    except json.JSONDecodeError as exc:
        raise ParameterError(f"{file_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ParameterError(f"{file_path} must contain a JSON object")
    return _validate(raw, file_path)


def _validate(raw: dict, file_path: Path) -> dict:
    body = _without_notes(raw)
    _require_keys(body, {"input", "output", "plots", "stages", "zte_bias", "ztemask", "zte_sct"}, file_path, "")
    stages = _section(body["stages"], file_path, "stages")
    _require_keys(stages, set(_STAGE_NAMES), file_path, "stages")
    for name in _STAGE_NAMES:
        if not isinstance(stages[name], bool):
            raise ParameterError(f"{file_path}: stages.{name} must be true or false")
    if not any(stages.values()):
        raise ParameterError(f"{file_path}: at least one of stages.bias, stages.mask, stages.sct must be true")

    bias = _section(body["zte_bias"], file_path, "zte_bias")
    _require_keys(
        bias,
        {"series_number", "sigma_mm", "levels", "nbins", "nmin", "factor", "normalize"},
        file_path,
        "zte_bias",
    )
    mask = _section(body["ztemask"], file_path, "ztemask")
    _require_keys(mask, {"t_air", "min_internal_mm3", "save_volume", "json"}, file_path, "ztemask")
    sct = _section(body["zte_sct"], file_path, "zte_sct")
    _require_keys(
        sct,
        {
            "external_mm",
            "internal_mm",
            "bone_value",
            "bone_cap",
            "bone_percentile",
            "interior_mm",
            "smooth_mm",
            "series_number",
            "series_description",
        },
        file_path,
        "zte_sct",
    )

    if not isinstance(body["plots"], bool):
        raise ParameterError(f"{file_path}: plots must be true or false")
    _optional_string(body["input"], file_path, "input")
    _optional_string(body["output"], file_path, "output")

    _optional_int(bias["series_number"], file_path, "zte_bias.series_number")
    _positive_float(bias["sigma_mm"], file_path, "zte_bias.sigma_mm")
    bias["levels"] = _levels(bias["levels"], file_path)
    _int_at_least(bias["nbins"], 8, file_path, "zte_bias.nbins")
    _int_at_least(bias["nmin"], 1, file_path, "zte_bias.nmin")
    if not isinstance(bias["factor"], (int, float)) or isinstance(bias["factor"], bool) or float(bias["factor"]) <= 1:
        raise ParameterError(f"{file_path}: zte_bias.factor must be a number greater than 1")
    if not isinstance(bias["normalize"], bool):
        raise ParameterError(f"{file_path}: zte_bias.normalize must be true or false")

    if mask["t_air"] is not None:
        _unit_fraction(mask["t_air"], file_path, "ztemask.t_air")
    _non_negative_float(mask["min_internal_mm3"], file_path, "ztemask.min_internal_mm3")
    if not isinstance(mask["save_volume"], bool):
        raise ParameterError(f"{file_path}: ztemask.save_volume must be true or false")
    _optional_string(mask["json"], file_path, "ztemask.json")

    _positive_float(sct["external_mm"], file_path, "zte_sct.external_mm")
    _positive_float(sct["internal_mm"], file_path, "zte_sct.internal_mm")
    _positive_float(sct["bone_value"], file_path, "zte_sct.bone_value")
    if not isinstance(sct["bone_cap"], (int, float)) or isinstance(sct["bone_cap"], bool) or float(sct["bone_cap"]) < 1:
        raise ParameterError(f"{file_path}: zte_sct.bone_cap must be a number of at least 1")
    if (
        not isinstance(sct["bone_percentile"], (int, float))
        or isinstance(sct["bone_percentile"], bool)
        or not 0 < float(sct["bone_percentile"]) < 50
    ):
        raise ParameterError(f"{file_path}: zte_sct.bone_percentile must be between 0 and 50")
    _non_negative_float(sct["interior_mm"], file_path, "zte_sct.interior_mm")
    _non_negative_float(sct["smooth_mm"], file_path, "zte_sct.smooth_mm")
    _optional_int(sct["series_number"], file_path, "zte_sct.series_number")
    _optional_string(sct["series_description"], file_path, "zte_sct.series_description")
    if isinstance(sct["series_description"], str) and len(sct["series_description"]) > 64:
        raise ParameterError(f"{file_path}: zte_sct.series_description must be at most 64 characters")

    return {
        "input": body["input"],
        "output": body["output"],
        "plots": body["plots"],
        "stages": {name: stages[name] for name in _STAGE_NAMES},
        "zte_bias": bias,
        "ztemask": mask,
        "zte_sct": sct,
    }


def _without_notes(value: dict) -> dict:
    return {key: item for key, item in value.items() if key != _NOTE}


def _section(value, file_path: Path, name: str) -> dict:
    if not isinstance(value, dict):
        raise ParameterError(f"{file_path}: {name} must be an object")
    return _without_notes(value)


def _require_keys(body: dict, expected: set[str], file_path: Path, prefix: str) -> None:
    missing = sorted(expected - set(body))
    extra = sorted(set(body) - expected)
    extra = [key for key in extra if not key.startswith("_")]
    where = f"{prefix}." if prefix else ""
    if missing:
        raise ParameterError(f"{file_path}: missing {where}{', '.join(missing)}")
    if extra:
        raise ParameterError(f"{file_path}: unknown {where}{', '.join(extra)}")


def _optional_string(value, file_path: Path, name: str) -> None:
    if value is not None and not isinstance(value, str):
        raise ParameterError(f"{file_path}: {name} must be a string or null")


def _optional_int(value, file_path: Path, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParameterError(f"{file_path}: {name} must be an integer or null")


def _positive_float(value, file_path: Path, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
        raise ParameterError(f"{file_path}: {name} must be a number greater than 0")


def _non_negative_float(value, file_path: Path, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0:
        raise ParameterError(f"{file_path}: {name} must be a number of at least 0")


def _int_at_least(value, minimum: int, file_path: Path, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ParameterError(f"{file_path}: {name} must be an integer of at least {minimum}")


def _unit_fraction(value, file_path: Path, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) < 1:
        raise ParameterError(f"{file_path}: {name} must be a fraction between 0 and 1")


def _levels(value, file_path: Path) -> list[int]:
    if not isinstance(value, list) or not value:
        raise ParameterError(f"{file_path}: zte_bias.levels must be a non-empty list of integers")
    levels: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ParameterError(f"{file_path}: zte_bias.levels must be positive integers")
        levels.append(item)
    return levels
