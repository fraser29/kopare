# zteMask

Segment a bias-corrected zero-echo-time (ZTE) MRI volume into three classes and write the mask as NIfTI. Bone is grouped with tissue.

| Label | Name | Meaning |
| --- | --- | --- |
| 0 | air external | Air outside the head (background) |
| 1 | air internal | Air enclosed in the head (sinuses, airway, ear canal). Empty when the volume has none |
| 2 | tissue | Soft tissue, marrow, cartilage, and bone |

The two example series live under `data/`. Both are oblique sagittal ZTE acquisitions of the temporomandibular joint, already bias-corrected. The DICOM `ImageComments` on each series read: histogram-based inverse-log ZTE bias correction (Wiesinger et al., MRM 2016).

| Series | Directory | Slices | Voxel size | Stored soft-tissue peak |
| --- | --- | --- | --- | --- |
| 38100 | `data/SE38100_bias_corrected` | 240 × 512 × 512 | 0.50 × 0.3125 × 0.3125 mm | 43 |
| 23100 | `data/Data2_1874_20250814/SE23100_ZTE_bias_corrected_hist_inv-log` | 250 × 512 × 512 | 0.50 × 0.3125 × 0.3125 mm | 6268 |

The two series are on very different intensity scales. Thresholds are found from each volume's own histogram, as a fraction of its soft-tissue peak, so the same code runs on both.

## How the classes are separated

Bias-corrected ZTE is proton-density weighted. Air is at the intensity floor. Soft tissue is bright, and bone sits between them but is labelled tissue along with marrow and cartilage. Internal and external air share the floor, so intensity alone cannot tell them apart.

### 1. Soft-tissue peak

The histogram has a spike at zero (air) and a second mode at the soft-tissue intensity. That mode is the soft-tissue peak `I_soft`. The air threshold is a fraction of it. On these two series the measured peaks are 42.99 and 6284, against DICOM comments of 43 and 6268.

### 2. Air versus tissue, from the log-count elbow

Counts are smoothed with a Gaussian of width 0.03 × `I_soft` (wide enough to remove the integer comb on the peak-43 series). On a log-count plot the air spike drops steeply and then flattens. That corner is the air/tissue threshold.

The search for the corner runs from 0.01 of `I_soft` out to the valley of the histogram. Inverse-log scaling of the counts makes that valley easy to see:

```
y = 1 / log(count + 1)
```

High-count bins are suppressed, so the low-count valley becomes a peak. The valley is only the right-hand end of the search. It is not a class boundary. The threshold itself is the point on the log-count curve farthest from the straight chord joining the two ends of the search (both axes scaled to a unit square so the count range does not dominate).

Voxels below the threshold are air. Voxels at or above it are tissue, including bone. On both example series the cut lands at about 0.11 of the soft-tissue peak.

### 3. The same cut on an inverse-log intensity axis

The Wiesinger inverse-log intensity

```
u = -log(I / I_soft)
```

stretches the dark end of the scale: soft tissue sits at `u ≈ 0`, and air sits at large `u`. It is monotonic, so the threshold labels the same voxels. The histogram figure draws it on this axis as well.

### 4. Internal versus external air

Air below the threshold is split geometrically:

1. Keep every connected component of voxels at or above the air threshold that is at least 1% of the largest component. A head stays one piece. An arm beside the torso is kept as well. Smaller fragments are labelled external air.
2. Fill holes on every 2D cross-section, along each array axis, for two passes. A pharynx that leaves through the bottom of the field of view is still a hole on an axial section, so it is closed. A wide concavity such as the space under the chin is not a hole on any section and stays outside.
3. Air inside the closed tissue is internal. Air outside it is external.
4. Internal-air components smaller than 50 mm³ are relabelled tissue. That removes cortical-bone islands. An airway or a sinus, including in an infant, is larger than this. `--min-internal-mm3 0` keeps every component.
5. An internal-air component thinner than 4 mm everywhere is relabelled tissue. The test is an erosion of 2 mm: if nothing remains, the region is a sheet, such as cortex. A component that survives is kept whole, so an airway or a sinus is not shrunk. `--min-internal-width-mm 0` disables the check.
6. Dark signal lying between the image border and the body, up to 16 mm and without a black gap, is cut-face bone and is labelled tissue. Leading black voxels are skipped. A black voxel after the signal has started is a real opening, so an open mouth, or an airway that leaves the bottom of the field of view, stays air.

If the closed head contains no air, label 1 is unused. The JSON sidecar sets `internal_air_present` to false when the internal-air volume is below 0.05 ml. Both example series contain internal air (airway and sinuses).

## Install

From the repository root, with Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies are `numpy`, `scipy`, `spydcmtk`, `ngawari`, and `matplotlib` (plots only). DICOM is read with spydcmtk and NIfTI is written with `ngawari.fIO`. Run the commands below from the repository root so that `python -m ztemask` can import the package.

## Run

Masks for both example series, with histogram and overlay figures:

```bash
python -m ztemask data/SE38100_bias_corrected \
    -o output/SE38100/mask.nii.gz \
    --plots output/SE38100/plots

python -m ztemask data/Data2_1874_20250814/SE23100_ZTE_bias_corrected_hist_inv-log \
    -o output/SE23100/mask.nii.gz \
    --plots output/SE23100/plots
```

`--plots` is optional. Omit it and no figures are written. A NIfTI file can be passed instead of a DICOM directory. `--save-volume` also writes the input intensities as `volume.nii.gz` beside the mask, in the same geometry, which is useful for overlay.

Override a threshold (fractions of the soft-tissue peak) when the histogram corner is not the boundary you want:

```bash
python -m ztemask data/SE38100_bias_corrected \
    -o output/SE38100_custom/mask.nii.gz \
    --t-air 0.08
```

`--min-internal-mm3 0` keeps single-voxel internal air.

## Outputs

`mask.nii.gz` is `uint8`. The NIfTI `descrip` field is `0 ext-air, 1 int-air, 2 tissue`. Label 2 is tissue and includes bone. Older four-class masks used 2 for bone and 3 for tissue, so they do not match this encoding.

The affine is RAS. Voxel `(0, 0, 0)` is the first DICOM slice, row 0, column 0. Axis 0 steps along the slice normal, axis 1 along rows, axis 2 along columns. Spacing is millimetres. On these series the slice positions reconstructed from the affine agree with the DICOM positions to under 0.001 mm, so the mask overlays the original slices in a viewer that honours the affine (3D Slicer, ITK-SNAP).

`mask.json` records the soft-tissue peak, both thresholds in normalised and stored units, the class volumes in ml, whether internal air is present, and the DICOM series description. The command also prints these values.

### Plots

Written only with `--plots`:

- `histograms.png` — linear counts, log counts, inverse-log scaled counts `1/log(count)`, and log counts against inverse-log intensity `-log(I/I_soft)`. Thresholds are drawn on each panel.
- `overlay_orthogonal.png` — three sections through the largest tissue cross-section. Blue is external air, cyan is internal air, green is tissue (bone included), blended with the underlying ZTE.
- `overlay_montage.png` — eight sections along axis 0 (the sagittal slice direction for these series).

## Results on the example series

Thresholds came out in the same place on both intensity scales.

| | SE38100 | SE23100 |
| --- | --- | --- |
| Soft-tissue peak | 42.99 (DICOM comment 43) | 6284 (DICOM comment 6268) |
| Air/tissue fraction (intensity) | 0.107 (4.62) | 0.113 (707) |
| External air | 926 ml | 920 ml |
| Internal air | 54.5 ml | 22.1 ml |
| Tissue (bone included) | 2092 ml | 2258 ml |
| Internal air present | yes | yes |

SE38100 has a larger airway and sinus volume. SE23100 has a smaller enclosed air space. Neither series needed a manual threshold.

Midline sections show the oral and pharyngeal airway and the nasal cavity as internal air, and the rest of the head — muscle, marrow, and bone — as tissue. The background and the space under the chin stay external air.

## Tests

```bash
python -m unittest tests.test_segment -v
```

The tests build a numeric head: a soft-tissue ellipsoid, a darker shell where bone would sit, an enclosed cavity, and a flat cut on the front surface. They check the soft-tissue peak, that the air threshold falls in the expected fraction of that peak, that the cavity is internal air, that the shell is tissue, that the cut face stays external, and that a head with no cavity reports internal air as absent.

## Limitations

- Bone is not a separate class. Cortical bone, teeth, marrow, and soft tissue share label 2.
- Very dense cortex and enamel sit close to the air threshold. Some of the darkest dental voxels can be labelled internal air rather than tissue.
- An airway that is open on every cross-section, such as a widely open mouth, stays connected to external air and is labelled external.
- Hole filling seals tunnels that are enclosed on a 2D section. A narrow-mouthed skin fold can be sealed the same way and a few millilitres of outside air can be called internal. On these series, internal air within 2 mm of the outer surface is a few millilitres, and the rest is airway and sinus.
- Solid fragments smaller than 1% of the largest component are labelled external air. A second body part of similar size is kept.
- The volume needs a clear soft-tissue peak. These inputs are already bias-corrected. A raw ZTE with a strong bias field will move the peak and the valley.
- This is a research segmentation, not a diagnostic device.

## Layout

```
ztemask/          package
  histogram.py    soft-tissue peak and the two histogram thresholds
  segment.py      three-class mask, including internal versus external air
  io_dicom.py     DICOM via spydcmtk, NIfTI via ngawari.fIO
  plots.py        optional figures
  cli.py          command line
tests/test_segment.py
data/             example DICOM series
```

## Reference

Wiesinger F, Sacolick LI, Menini A, et al. Zero TE MR bone imaging in the head. *Magnetic Resonance in Medicine*, 2016. The example series cite this paper for the histogram-based inverse-log bias correction already stored in the pixels. The segmentation uses the same kind of inverse-log histogram scaling to place the air/tissue boundary on that corrected volume. Bone is included in the tissue label.
