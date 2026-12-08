# zte_sCT

Pseudo-CT from a bias-corrected zero-echo-time (ZTE) MRI and a tissue/air mask.

The output is still an MR series. The series description is `ZTE pseudo-CT`, which is a name only. Pixels are display units, not Hounsfield units, and the modality stays MR.

ZTE of the head is proton-density weighted. After bias correction, soft tissue is bright, cortical bone is dark, and air is at the floor. Inverting the volume makes bone bright. Air, and the partial-volume voxels where air meets tissue, would invert even brighter. The mask holds labelled air at zero. The skin boundary is then crushed, because external air meets skin and not bone. The airway and sinuses keep a shorter feather, because cortex can face that air.

The inputs are the series already produced by the sibling projects:

| Role | Location |
| --- | --- |
| Bias-corrected ZTE | `zteMask/data/` DICOM series |
| Tissue / air mask | `zteMask/output/<series>/mask.nii.gz` |

Mask labels, from zteMask:

| Label | Name |
| --- | --- |
| 0 | Air outside the head |
| 1 | Air inside the head (sinuses, airway). May be absent |
| 2 | Tissue, including marrow, cartilage, and bone |

Both example series are oblique sagittal ZTE acquisitions of the temporomandibular joint. SE38100 is 240 × 512 × 512 at 0.50 × 0.3125 × 0.3125 mm, soft-tissue peak 43. SE23100 is 250 × 512 × 512 at the same spacing, soft-tissue peak about 6270. The conversion does not assume a common intensity scale. Each volume is scaled from its own soft-tissue peak and bone level, so both land on the same display range.

## Steps

### 1. Interior bone level

Tissue voxels further than 8 mm from any air voxel are the interior. The histogram mode of that sample is the soft-tissue peak. The 2nd percentile is the bone level: the dark tail that remains once the air boundary has been left behind.

On these series the air-boundary band is much darker than that interior tail. Median ZTE intensity, as a fraction of the soft-tissue peak:

| Distance inside the tissue mask | SE38100 | SE23100 |
| --- | --- | --- |
| 0–0.4 mm | 0.14 | 0.13 |
| 0.4–0.8 mm | 0.21 | 0.18 |
| 0.8–1.2 mm | 0.37 | 0.29 |
| 1.2–1.6 mm | 0.58 | 0.45 |
| 2–2.5 mm | 0.79 | 0.70 |
| 4–5 mm | 0.98 | 0.94 |
| beyond 10 mm | 1.00 | 1.00 |

The first millimetre is partial volume and mask-edge air. It is not the cortical signal the scale should be tied to.

### 2. Inverse-log inversion

On tissue voxels the bias-corrected intensity `I` becomes a display value. `I_peak` is the soft-tissue peak and `I_bone` is the bone level. The reference sits 15% above the peak, so both sides of the soft-tissue lobe stay positive and the lobe is not flattened to one number:

```
d = -log(I / (1.15 I_peak))
signal = d / d_bone * 1000
```

`d_bone` is that same expression at `I_bone`, so the bone level lands on 1000. Soft tissue, clustered around the peak, lands far below 1000, and a darker patch of tissue lands higher than a brighter patch. That is the remaining tissue contrast. Signal darker than the bone level may rise further, up to 1500 (`--bone-cap 1.5`). Air is not inverted.

### 3. Crush the external-air boundary

External air meets skin. There is no external-air / bone interface, so partial volume and missed air on that surface are destroyed rather than feathered gently.

Distance to the nearest external-air voxel sets a smoothstep over 8 mm, and that ramp is squared:

```
x = clip(distance_external / 8 mm, 0, 1)
w_ext = (x² (3 - 2x))²
```

At 4 mm the weight is 0.25. At 2 mm it is about 0.04. A 2 mm Gaussian then blurs the ramp. The blur is not allowed to exceed the ramp, so smoothing cannot put signal back on the skin edge.

Internal air can face cortex (sinus wall, airway, teeth). Its weight is a plain smoothstep over 2 mm, with a 0.5 mm blur. The voxel weight is the smaller of the two ramps. The stored value on tissue is `w * signal`. Both air labels stay 0.

`--external-mm` widens the skin ramp. `--internal-mm` widens the airway ramp.

### 4. Optional Gaussian

`--smooth-mm` is a Gaussian sigma in millimetres, applied to the finished display volume before the DICOM series, the NIfTI, and the plots are written. The width is physical, so a coarser slice axis is blurred by fewer voxels than the in-plane axes. The default is 0, which skips the filter. Labelled air is set back to 0 afterwards, and the result is clipped to the bone cap.

### 5. Write an MR series named pseudo-CT

Each source slice is written as a new slice in the same study. Patient identity, frame of reference, image position, orientation, and pixel spacing are copied. The series and SOP instance UIDs are new. The default series number is the source number plus 10000 (38100 becomes 48100). The series description is `ZTE pseudo-CT (<source>)`.

Modality stays MR. The SOP class stays MR Image Storage. Pixels are signed 16-bit display units with slope 1 and intercept 0. There is no Hounsfield rescale. The window covers 0 to 1500 (centre 675, width 1500) so tissue and bone are both on screen.

## Install

From this directory, with Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies are `numpy`, `scipy`, `spydcmtk`, `ngawari`, and `matplotlib` (plots only). DICOM is read and written with spydcmtk. NIfTI is written with `ngawari.fIO`. Run the commands below from this directory so that `python -m zte_sct` can import the package.

## Run

Both example series:

```bash
python -m zte_sct \
  ../zteMask/data/SE38100_bias_corrected \
  ../zteMask/output/SE38100/mask.nii.gz \
  -o output/SE38100 \
  --plots output/SE38100/plots

python -m zte_sct \
  ../zteMask/data/Data2_1874_20250814/SE23100_ZTE_bias_corrected_hist_inv-log \
  ../zteMask/output/SE23100/mask.nii.gz \
  -o output/SE23100 \
  --plots output/SE23100/plots
```

`--plots` is optional. The mask has to be the NIfTI written for that series: the command checks that the shape and the affine match the DICOM grid, and stops if they do not.

A wider skin ramp:

```bash
python -m zte_sct \
  ../zteMask/data/SE38100_bias_corrected \
  ../zteMask/output/SE38100/mask.nii.gz \
  -o output/SE38100_wide \
  --external-mm 10
```

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--external-mm` | 8 | Width of the squared external-air ramp, in millimetres |
| `--internal-mm` | 2 | Width of the internal-air ramp, in millimetres |
| `--bone-value` | 1000 | Display value of the interior bone level |
| `--bone-cap` | 1.5 | Darker bone stops at this multiple of `--bone-value` |
| `--bone-percentile` | 2 | Interior percentile mapped to `--bone-value` |
| `--interior-mm` | 8 | Distance from air required for a voxel to vote on the bone level |
| `--smooth-mm` | 0 | Gaussian sigma in millimetres on the finished volume. 0 skips it |
| `--series-number` | source + 10000 | DICOM series number |
| `--series-description` | `ZTE pseudo-CT (<source>)` | At most 64 characters |

## Outputs

```
output/SE38100/
  IM-48100-00001.dcm ...     MR slices, one per source slice
  sct.nii.gz                 the same display volume, RAS affine
  sct.json                   levels, parameters, and the boundary check
  plots/                     only with --plots
```

`sct.json` records the soft-tissue peak, the bone level, the display scale, both ramp widths, and signal versus distance to external air and to internal air. The command prints the same summary.

The run ends with a boundary check. In the outer half of the external ramp, the 99th percentile has to stay below half the bone display value. If it does not, the process exits with status 2 and the series is still written. Raise `--external-mm` when that happens.

### Plots

Written only with `--plots`:

- `orthogonal.png` — three sections through the largest tissue cross-section. The top row is the bias-corrected ZTE. The bottom row is the pseudo-CT, windowed from 0 to the bone display value.
- `boundary.png` — the combined weight on the slice axis, and median and 99th-percentile signal against distance to external air and to internal air. The bone display value is drawn on the curves.

## Results on the example series

Default run: external ramp 8 mm (squared), internal ramp 2 mm, bone display value 1000, cap 1500. Both series stayed MR (SOP class MR Image Storage, slope 1, intercept 0, no rescale type). SE38100 is series 48100 (240 slices). SE23100 is series 33100 (250 slices).

| | SE38100 | SE23100 |
| --- | ---: | ---: |
| Soft-tissue peak (ZTE) | 43 | 6277 |
| Bone level (ZTE, 2nd percentile) | 25 (0.58 of peak) | 3981 (0.63 of peak) |
| Deep soft tissue, median / p10 / p90 | 205 / 106 / 275 | 227 / 139 / 316 |
| Deep bone, median | 1187 | 1264 |
| External rim (≤ 4 mm), median / p99 / max | 8 / 247 / 375 | 13 / 288 / 373 |
| Internal rim (≤ 2 mm), median / p99 / max | 261 / 1384 / 1435 | 234 / 1390 / 1431 |
| Labelled air, median / max | 0 / 0 | 0 / 0 |

Deep tissue still spans about 100 to 300, so the inverse log keeps contrast around the soft-tissue peak. Interior bone sits near 1200, about four to six times the soft-tissue median. The outer 4 mm of the skin ramp stays under half the bone display value (the 99th percentile is 247 and 288). The boundary check passed on both series.

Signal against distance inside the tissue mask (median / 99th percentile):

| Distance | SE38100 external | SE38100 internal | SE23100 external | SE23100 internal |
| --- | ---: | ---: | ---: | ---: |
| 0–0.5 mm | 0 / 0 | 98 / 234 | 0 / 0 | 98 / 187 |
| 0.5–1 mm | 0.5 / 3 | 314 / 740 | 0.5 / 3 | 282 / 737 |
| 1–2 mm | 6 / 34 | 515 / 1400 | 7 / 34 | 629 / 1403 |
| 2–3 mm | 27 / 138 | 311 / 1498 | 39 / 142 | 365 / 1498 |
| 3–4 mm | 58 / 318 | 227 / 1500 | 82 / 343 | 252 / 1500 |
| 4–6 mm | 123 / 759 | 194 / 1500 | 147 / 732 | 212 / 1500 |
| 6–8 mm | 179 / 1166 | 182 / 1500 | 189 / 1058 | 212 / 1500 |
| 8–12 mm | 203 / 1395 | 204 / 1421 | 214 / 1086 | 229 / 1500 |

On the sections, the skin edge is black and the calvarium is still a bright inner table. Sinus and airway walls stay bright because the internal ramp is only 2 mm. The weight image shows an 8 mm dark band under the skin and a thin band around the sinuses.

## Tests

```bash
python -m unittest tests.test_convert -v
```

The tests build a numeric head: a soft-tissue ball, a darker soft-tissue patch, a darker core, an internal airway, a near-zero skin rim, and a near-zero ring around the airway. They check that the bone level lands on 1000, that it is more than four times the soft-tissue value, that the darker patch stays above the brighter patch and below bone, that both air labels stay at 0, and that the skin rim is crushed below the airway rim. A second test writes a two-slice series and checks that it is still MR, with slope 1 and intercept 0, and that the stored values read back unchanged.

## Limitations

- This is a display inversion for research. It is not a CT, not a Hounsfield image, and not a map for dose calculation.
- Fat and muscle are not separate classes. Their contrast is whatever contrast the bias-corrected ZTE still has around the soft-tissue peak, stretched by the inverse log.
- The external ramp removes signal for several millimetres under the skin. Scalp and any cortex that sits inside that band are dimmed with it. That is the cost of destroying the skin edge. Narrow `--external-mm` if the calvarium is being eaten.
- The internal ramp still lowers cortex within 2 mm of a sinus or the airway. Teeth and thin sinus walls are dimmer than interior bone.
- Air that the mask calls tissue, and that sits deeper than the ramp, is inverted up toward the bone cap.
- The interior sample has to contain a dark tail. A volume whose tissue is flat will be rejected rather than assigned a bone level.
- Signal darker than the bone level is held at the cap (1500 by default), so enamel is not brighter than that cap.

## Layout

```
zte_sct/           package
  convert.py       inverse-log inversion and the two air ramps
  io_dicom.py      DICOM via spydcmtk, NIfTI via ngawari.fIO
  plots.py         optional figures
  cli.py           command line
tests/test_convert.py
```

## Reference

Wiesinger F, Sacolick LI, Menini A, et al. Zero TE MR bone imaging in the head. *Magnetic Resonance in Medicine*, 2016. The input series already carry the histogram-based inverse-log bias correction from that paper. The pseudo-CT inverts the corrected intensities again, with the zteMask tissue/air labels, and writes an MR series. It does not repeat the bias correction or the segmentation.
