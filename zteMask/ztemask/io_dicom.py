"""Load a bias-corrected ZTE series from DICOM or NIfTI.

DICOM series are read and written with spydcmtk. NIfTI files are read and
written with ``ngawari.fIO``. The NIfTI sform is the RAS affine of the array
in ``(slice, row, column)`` order, so a mask overlays the DICOM grid.
"""

from __future__ import annotations

import gzip
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ngawari import fIO, vtkfilters
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from spydcmtk import spydcm

_PEAK_RE = re.compile(r"Soft-tissue peak\s+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass
class Volume:
    """Scalar image in array order (slice, row, column) with a RAS affine."""

    data: np.ndarray
    affine: np.ndarray
    spacing: tuple[float, float, float]
    source: str
    metadata: dict = field(default_factory=dict)
    patient_meta: object = None


def load_volume(path: str | Path) -> Volume:
    """Load a NIfTI file or a directory containing one DICOM series."""
    path = Path(path)
    if path.is_dir():
        return load_dicom_series(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input not found: {path}")
    return load_nifti(path)


def load_nifti(path: str | Path) -> Volume:
    path = Path(path)
    data, affine = read_nifti(path)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got shape {data.shape}")
    spacing = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
    return Volume(
        data=data,
        affine=affine,
        spacing=spacing,  # type: ignore[arg-type]
        source=str(path),
        metadata={"format": "nifti"},
    )


def load_dicom_series(directory: str | Path) -> Volume:
    """Stack one DICOM series into a float volume and a NIfTI RAS affine.

    Voxel (0, 0, 0) is the first slice in spydcmtk stack order, row 0, column 0.
    Stored values include rescale slope and intercept. Axis spacing is
    (slice, row, column) in millimetres.
    """
    volume, _datasets, spacing, affine, patient_meta, metadata = load_dicom_volume(
        directory, apply_rescale=True
    )
    return Volume(
        data=volume,
        affine=affine,
        spacing=spacing,
        source=str(Path(directory)),
        metadata=metadata,
        patient_meta=patient_meta,
    )


def save_nifti(path: str | Path, data: np.ndarray, affine: np.ndarray, descrip: str = "") -> None:
    """Write ``data`` with ``ngawari.fIO`` and store ``affine`` as the sform."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gzip_out = path.name.endswith(".gz")
    nii_path = path.with_suffix("") if gzip_out else path
    image = _vtk_image(np.asarray(data))
    written = Path(fIO.writeNifti(image, str(nii_path), GZIP_COMPRESS=False))
    _patch_nifti_header(written, np.asarray(affine, dtype=np.float64), descrip)
    if gzip_out:
        fIO.nii_to_niigz(str(written))


def read_nifti(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a NIfTI file. Returns the array and its RAS affine."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI not found: {path}")
    image = fIO.readNifti(str(path))
    data = vtkfilters.getScalarsAsNumpy(image, RETURN_3D=True)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got shape {data.shape}")
    affine = _affine_from_nifti_header(path)
    # VTK mirrors axis 2 when the sform determinant is negative, and leaves the
    # header affine describing the unmirrored array. Put the voxels back.
    if np.linalg.det(affine[:3, :3]) < 0:
        data = np.flip(data, axis=2)
    return np.ascontiguousarray(data), affine


def load_dicom_volume(
    directory: str | Path,
    *,
    apply_rescale: bool,
) -> tuple[np.ndarray, list, tuple[float, float, float], np.ndarray, object, dict]:
    """Read one series with spydcmtk.

    Returns the float volume ``(slice, row, column)``, the datasets in that
    order, spacing in millimetres, the RAS affine, the patient meta, and a
    metadata dict.
    """
    folder = Path(directory)
    if not folder.is_dir():
        raise FileNotFoundError(f"DICOM directory not found: {folder}")
    try:
        series = spydcm.dcmTK.DicomSeries.setFromDirectory(str(folder), HIDE_PROGRESSBAR=True)
    except ValueError as exc:
        if "no dicom" in str(exc).lower():
            raise FileNotFoundError(f"No DICOM files in {folder}") from exc
        raise
    if len(series) == 0:
        raise FileNotFoundError(f"No DICOM files in {folder}")
    _ensure_slice_locations(series)
    array, patient_meta = series.getPixelDataAsNumpy()
    if array.ndim != 4 or int(array.shape[3]) != 1:
        raise ValueError(
            f"{folder} does not contain a single 3D series (pixel shape {tuple(int(v) for v in array.shape)})"
        )
    raw = np.array(array[:, :, :, 0], dtype=np.float32, copy=True)
    if apply_rescale:
        for index, dataset in enumerate(series):
            slope = float(getattr(dataset, "RescaleSlope", 1) or 1)
            intercept = float(getattr(dataset, "RescaleIntercept", 0) or 0)
            if slope != 1.0 or intercept != 0.0:
                raw[:, :, index] = raw[:, :, index] * slope + intercept
    volume = np.transpose(raw, (2, 1, 0))
    spacing = _spacing_mm(patient_meta)
    affine = _affine_ras(patient_meta)
    first = series[0]
    comment = str(getattr(first, "ImageComments", "") or "")
    peak_match = _PEAK_RE.search(comment)
    metadata = {
        "format": "dicom",
        "n_slices": int(volume.shape[0]),
        "rows": int(volume.shape[1]),
        "columns": int(volume.shape[2]),
        "series_description": str(getattr(first, "SeriesDescription", "") or ""),
        "series_number": str(getattr(first, "SeriesNumber", "") or ""),
        "protocol_name": str(getattr(first, "ProtocolName", "") or ""),
        "image_comments": comment,
        "dicom_soft_tissue_peak": float(peak_match.group(1)) if peak_match else None,
        "max_slice_position_error_mm": _slice_position_error(series, patient_meta),
    }
    return volume, list(series), spacing, affine, patient_meta, metadata


def write_dicom_slices(datasets: list, directory: str | Path) -> Path:
    """Write datasets into ``directory`` with spydcmtk, one series, flat layout."""
    folder = Path(directory)
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.is_dir():
        for stale in folder.glob("*.dcm"):
            stale.unlink()
    series = spydcm.dcmTK.DicomSeries(list(datasets), HIDE_PROGRESSBAR=True)
    series.writeToOrganisedFileStructure(str(folder.parent), seriesOutDirName=folder.name)
    return folder


def _ensure_slice_locations(series) -> None:
    """Give spydcmtk a unique SliceLocation when the tag cannot order the stack."""
    locations = []
    missing = False
    for dataset in series:
        value = getattr(dataset, "SliceLocation", None)
        if value is None:
            missing = True
            locations.append(None)
        else:
            locations.append(float(value))
    known = {item for item in locations if item is not None}
    if not missing and len(known) == len(series):
        return
    if len(series) == 1:
        series[0].SliceLocation = 0.0
        return
    orientation = np.asarray(series[0].ImageOrientationPatient, dtype=np.float64)
    normal = np.cross(orientation[:3], orientation[3:])
    norm = float(np.linalg.norm(normal))
    if norm == 0.0:
        raise ValueError("slice orientation is degenerate")
    normal = normal / norm
    for dataset in series:
        position = np.asarray(dataset.ImagePositionPatient, dtype=np.float64)
        dataset.SliceLocation = float(position @ normal)


def _spacing_mm(patient_meta) -> tuple[float, float, float]:
    # PatientMeta.Spacing is (row, column, slice) in metres.
    row_mm, col_mm, slice_mm = (float(value) * 1000.0 for value in patient_meta.Spacing)
    return (slice_mm, row_mm, col_mm)


def _affine_ras(patient_meta) -> np.ndarray:
    """RAS affine for array axes (slice, row, column)."""
    row_mm, col_mm, slice_mm = (float(value) * 1000.0 for value in patient_meta.Spacing)
    orientation = np.asarray(patient_meta.ImageOrientationPatient, dtype=np.float64)
    column_direction = orientation[:3]
    row_direction = orientation[3:6]
    slice_direction = np.asarray(patient_meta.SliceVector, dtype=np.float64)
    origin_mm = np.asarray(patient_meta.ImagePositionPatient, dtype=np.float64) * 1000.0
    affine_lps = np.eye(4, dtype=np.float64)
    affine_lps[:3, 0] = slice_direction * slice_mm
    affine_lps[:3, 1] = row_direction * row_mm
    affine_lps[:3, 2] = column_direction * col_mm
    affine_lps[:3, 3] = origin_mm
    return _LPS_TO_RAS @ affine_lps


def _slice_position_error(series, patient_meta) -> float:
    origin = np.asarray(patient_meta.ImagePositionPatient, dtype=np.float64) * 1000.0
    step = np.asarray(patient_meta.SliceVector, dtype=np.float64) * (float(patient_meta.Spacing[2]) * 1000.0)
    worst = 0.0
    for index, dataset in enumerate(series):
        position = np.asarray(dataset.ImagePositionPatient, dtype=np.float64)
        worst = max(worst, float(np.linalg.norm(origin + index * step - position)))
    return worst


def _vtk_image(data: np.ndarray):
    array = np.asarray(data)
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D array, got shape {array.shape}")
    image = vtkfilters.buildRawImageData(list(array.shape), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    vtkfilters.setArrayFromNumpy(image, array, "PixelData", SET_SCALAR=True, IS_3D=True)
    return image


def _patch_nifti_header(path: Path, affine: np.ndarray, descrip: str) -> None:
    """Record the RAS affine in the sform. ngawari's writer stores origin and spacing only."""
    blob = bytearray(path.read_bytes())
    endian = _header_endian(blob[:348])
    struct.pack_into(endian + "h", blob, 252, 0)  # qform_code
    struct.pack_into(endian + "h", blob, 254, 1)  # sform_code = scanner anatomical
    matrix = np.asarray(affine, dtype=np.float64)
    for row in range(3):
        struct.pack_into(endian + "4f", blob, 280 + 16 * row, *[float(value) for value in matrix[row, :4]])
    if descrip:
        raw = descrip.encode("ascii", errors="ignore")[:79]
        blob[148:228] = raw + b"\x00" * (80 - len(raw))
    path.write_bytes(blob)


def _affine_from_nifti_header(path: Path) -> np.ndarray:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as handle:
        header = handle.read(348)
    endian = _header_endian(header)
    sform_code = struct.unpack_from(endian + "h", header, 254)[0]
    if sform_code != 0:
        affine = np.eye(4, dtype=np.float64)
        for row in range(3):
            affine[row, :] = struct.unpack_from(endian + "4f", header, 280 + 16 * row)
        return affine
    return _affine_from_qform(header, endian)


def _affine_from_qform(header: bytes, endian: str) -> np.ndarray:
    pixdim = struct.unpack_from(endian + "8f", header, 76)
    quaternion = struct.unpack_from(endian + "3f", header, 256)
    offset = struct.unpack_from(endian + "3f", header, 268)
    b_coef, c_coef, d_coef = quaternion
    remainder = 1.0 - (b_coef * b_coef + c_coef * c_coef + d_coef * d_coef)
    a_coef = np.sqrt(remainder) if remainder > 0.0 else 0.0
    rotation = np.array(
        [
            [
                a_coef * a_coef + b_coef * b_coef - c_coef * c_coef - d_coef * d_coef,
                2 * b_coef * c_coef - 2 * a_coef * d_coef,
                2 * b_coef * d_coef + 2 * a_coef * c_coef,
            ],
            [
                2 * b_coef * c_coef + 2 * a_coef * d_coef,
                a_coef * a_coef + c_coef * c_coef - b_coef * b_coef - d_coef * d_coef,
                2 * c_coef * d_coef - 2 * a_coef * b_coef,
            ],
            [
                2 * b_coef * d_coef - 2 * a_coef * c_coef,
                2 * c_coef * d_coef + 2 * a_coef * b_coef,
                a_coef * a_coef + d_coef * d_coef - b_coef * b_coef - c_coef * c_coef,
            ],
        ],
        dtype=np.float64,
    )
    qfac = float(pixdim[0]) if float(pixdim[0]) != 0.0 else 1.0
    scale = np.diag([float(pixdim[1]), float(pixdim[2]), qfac * float(pixdim[3])])
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rotation @ scale
    affine[:3, 3] = offset
    return affine


def _header_endian(header: bytes) -> str:
    if struct.unpack("<i", header[:4])[0] == 348:
        return "<"
    if struct.unpack(">i", header[:4])[0] == 348:
        return ">"
    raise ValueError("not a NIfTI-1 header")


def prepare_derived_dataset(source, pixels: np.ndarray, *, series_uid: str, instance: int) -> object:
    """Copy one source slice and replace its pixels. Geometry and SOP class stay."""
    dataset = source.copy()
    dataset.Rows, dataset.Columns = int(pixels.shape[0]), int(pixels.shape[1])
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 1
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    for name in ("FloatPixelData", "DoubleFloatPixelData"):
        if name in dataset:
            del dataset[name]
    stored = np.ascontiguousarray(pixels, dtype=np.int16)
    dataset.PixelData = stored.tobytes()
    dataset.SmallestImagePixelValue = int(stored.min())
    dataset.LargestImagePixelValue = int(stored.max())
    dataset.SOPInstanceUID = generate_uid()
    dataset.InstanceNumber = int(instance)
    dataset.SeriesInstanceUID = series_uid
    dataset.file_meta.MediaStorageSOPInstanceUID = dataset.SOPInstanceUID
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    return dataset
