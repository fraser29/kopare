# ZTE bias correction

Histogram-based bias correction for proton-density zero echo time (ZTE) MRI.

ZTE of the head and neck has three broad classes of signal: air (dark), cortical bone (dark), and soft tissue (bright). Contrast between soft tissues is low, and so is the contrast between bone and air. Coil shading moves the soft-tissue intensity smoothly across the field of view without creating new tissue peaks. This tool estimates that shading and divides it out.

The method follows Wiesinger et al., *Magnetic Resonance in Medicine* 2016;75:107–114 (“Zero TE MR bone imaging in the head”).

## Algorithm

1. Histogram each region on an inverse-log axis, `tmp = -log(intensity)`. Bins are uniform in `-log`, so they are wider at bright intensities. The soft-tissue mode then dominates the histogram. On a linear histogram the air spike is the tallest bin, and the bias-broadened soft-tissue peak is not.
2. The winning bin is the local soft-tissue intensity. That intensity is the bias scale for the region.
3. The global reference is the mode of the bright lobe: the histogram above 0.4 of the 99.8th percentile. On a head series the inverse-log mode and this lobe agree. On a body series a background integer (often 1) can outvote soft tissue, and the lobe mode is the one that stays on soft tissue.
4. Start with one region covering the whole volume, then repeat on a 2×2×2, 4×4×4, 8×8×8, and 16×16×16 grid. A block is updated only when its soft-tissue bin has enough counts and the peak lies within a factor of 2.5 of the global reference. Air and noise blocks keep the coarser estimate.
5. Those settings are the reference for a volume that is about half tissue, such as a head. The tissue fraction is the share of voxels at or above half the soft-tissue peak. When the fraction is lower, the finest grid is doubled for each factor of two below one half, the count floor is multiplied by that ratio, and the smooth is multiplied by its square root. A knee in a large field of view therefore uses a 32³ grid and a tighter smooth. A head does not.
6. Gaussian-smooth the piecewise field (default 6 mm at the reference fraction) to remove the block edges.
7. Divide the original image by the smoothed field. Soft tissue is restored to the global soft-tissue peak. Bone and air stay dark because the field is smooth and multiplicative.

## Example data

`data/` contains one sagittal ZTE jaw study:

| Series | Directory | Role |
| --- | --- | --- |
| 18100 | `data/SE18100_NOT_DIAGNOSTIC_Sag_ZTEbone_DL_DL100` | Uncorrected magnitude |
| 28100 | `data/SE28100_NOT_DIAGNOSTIC_Sag_ZTEbone_DL_DL100` | Bias-corrected reference |

Both are 240 single-frame DICOM slices, 512×512, pixel size 0.3125 mm, slice spacing 0.5 mm.

## Install

Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Dependencies are NumPy, SciPy, spydcmtk, and ngawari. DICOM series are read and written with spydcmtk.

## Run

```bash
.venv/bin/python -m zte_bias \
  data/SE18100_NOT_DIAGNOSTIC_Sag_ZTEbone_DL_DL100 \
  output/SE38100_bias_corrected
```

The output directory must differ from the input directory. Slices are stacked along the slice normal, corrected as one volume, and written as a new series under the same study. The default series number is the input series number plus 10000 (18100 becomes 28100). Pass `--series-number` to choose another. Geometry, slice spacing, and the frame of reference are copied from the source. Pixels are 16-bit integers in the original intensity units.

On series 18100 the soft-tissue peak is 43. Compared with series 28100, soft-tissue spread falls from about 6.1 to about 4.1 gray levels (the reference is about 3.8), and the modes differ by one gray level (43 vs 42).

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--series-number` | input + 10000 | DICOM series number |
| `--sigma-mm` | 6 | Gaussian low-pass of the bias field, in millimetres |
| `--levels` | `1,2,4,8,16` | Block subdivisions per axis, coarse to fine |
| `--nbins` | 32 | Inverse-log histogram bins inside each block |
| `--nmin` | 80 | Minimum counts in the soft-tissue bin required to update a block |
| `--factor` | 2.5 | Accept a local peak only inside `[global/factor, global*factor]` |
| `--normalize` | off | Scale soft tissue to 1 |

`--normalize` stores `round(image × 1000)` with `RescaleSlope = 0.001`, so the real-world soft-tissue value is 1.

## Use as a library

```python
from zte_bias import correct_zte_bias

result = correct_zte_bias(volume, spacing=(0.5, 0.3125, 0.3125))
corrected = result.image                 # same units as volume
field = result.soft_tissue_field         # local soft-tissue peak, smoothed
peak = result.soft_tissue_peak           # global soft-tissue peak
```

`volume` is a 3D `float` array shaped `(slice, row, column)`. `spacing` is the voxel size in millimetres along those axes. Positive voxels are corrected by

```text
corrected = volume * soft_tissue_peak / soft_tissue_field
```

Non-positive voxels stay zero. Set `normalize=True` to put soft tissue at 1 instead of `soft_tissue_peak`.

DICOM directories are handled by `zte_bias.dicom_io.load_series` and `correct_series`, using spydcmtk.

## Tests

```bash
.venv/bin/python -m unittest tests.test_correct -v
```

The tests use synthetic volumes: a flat soft-tissue image stays flat, a smooth gain ramp is flattened, bone remains darker than soft tissue, and air stays zero.
