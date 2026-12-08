# kispi_sCT

Run the ZTE pseudo-CT chain as one command. Each stage is a separate project. This one only orders them and passes the output of one in as the input of the next.

| Order | Project | What it does | Detail |
| --- | --- | --- | --- |
| 1 | [zteBias](../zteBias/README.md) | Histogram inverse-log bias correction of a raw ZTE DICOM series | `../zteBias/README.md` |
| 2 | [zteMask](../zteMask/README.md) | Tissue and air mask from the bias-corrected series | `../zteMask/README.md` |
| 3 | [zte_sCT](../zte_sCT/README.md) | Pseudo-CT from that series and that mask, written as MR | `../zte_sCT/README.md` |

The bias-corrected DICOM directory is the mask input. The same directory plus `mask.nii.gz` is the pseudo-CT input. The pseudo-CT stays MR. The name is only in the series description.

## Chain

```
raw ZTE DICOM
    |  zteBias
    v
output/bias/            bias-corrected DICOM series
    |  zteMask
    v
output/mask/mask.nii.gz  0 external air, 1 internal air, 2 tissue (bone included)
    |  zte_sCT   (reads output/bias and the mask)
    v
output/sct/             MR DICOM series, sct.nii.gz, sct.json
```

## Install

Python 3.10 or newer. The interpreter has to be able to import all three projects (`numpy`, `scipy`, `pydicom`, `nibabel`, `matplotlib`). From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The projects themselves are not installed as packages. `kispi_sct` adds `../zteBias`, `../zteMask`, and `../zte_sCT` to `PYTHONPATH` for the three child processes. Keep this directory beside those three.

The `zteMask` virtualenv already has the dependencies:

```bash
../zteMask/.venv/bin/python -m kispi_sct --help
```

## Run

From this directory, on the uncorrected example series:

```bash
python -m kispi_sct \
  ../zteBias/data/SE18100_NOT_DIAGNOSTIC_Sag_ZTEbone_DL_DL100 \
  -o output/SE18100 \
  --plots
```

`--plots` writes the zteMask and zte_sCT figures. Omit it and no figures are written.

Every tuning option is in [`parameters.json`](parameters.json). The command above uses that file's defaults and only replaces the input and the output. To change a threshold, a ramp width, or the bias-field smoothness, edit `parameters.json` and pass it explicitly if you are not using the copy in this directory:

```bash
python -m kispi_sct --params parameters.json
```

`input` and `output` inside the file are used when the command line does not set them. Paths in the file are relative to the file. Paths on the command line are relative to the current directory.

Print the three commands without running them:

```bash
python -m kispi_sct \
  ../zteBias/data/SE18100_NOT_DIAGNOSTIC_Sag_ZTEbone_DL_DL100 \
  -o output/SE18100 \
  --dry-run
```

Run a subset, for example when the bias-corrected series already exists and you only want a new mask and pseudo-CT. With `stages.bias` false, zteMask reads the input directory itself:

```bash
python -m kispi_sct \
  ../zteMask/data/SE38100_bias_corrected \
  -o output/SE38100 \
  --stages mask,sct
```

## Outputs

```
output/SE18100/
  bias/                  DICOM series from zteBias
  mask/mask.nii.gz       three-class mask
  mask/mask.json         thresholds and class volumes
  mask/plots/            only with --plots
  sct/IM-*.dcm           MR pseudo-CT
  sct/sct.nii.gz
  sct/sct.json
  sct/plots/             only with --plots
  run.json               the parameters and the commands that were run
```

Series numbers follow each project unless `parameters.json` sets them. zteBias defaults to the source number plus 10000. zte_sCT then adds another 10000, so an input series of 18100 becomes bias series 28100 and pseudo-CT series 38100.

zte_sCT exits 2 when the external-air rim is still bright relative to bone, and it still writes the series. This command returns that same status.

## Parameters

[`parameters.json`](parameters.json) lists every option these three command lines accept. A key set to `null` omits that flag and leaves the stage's own default. Keys named `_comment` are notes and are ignored.

| Section | Key | Default | Passed as | Meaning |
| --- | --- | --- | --- | --- |
| | `input` | null | positional | Raw ZTE DICOM directory |
| | `output` | null | | Directory that receives `bias/`, `mask/`, and `sct/` |
| | `plots` | false | `--plots` on zteMask and zte_sCT | Histogram, overlay, and pseudo-CT figures |
| `stages` | `bias`, `mask`, `sct` | true | | Which projects to run |
| `zte_bias` | `series_number` | null | `--series-number` | null keeps source + 10000 |
| `zte_bias` | `sigma_mm` | 6 | `--sigma-mm` | Gaussian low-pass of the bias field, mm |
| `zte_bias` | `levels` | 1, 2, 4, 8, 16 | `--levels` | Block subdivisions per axis, coarse to fine |
| `zte_bias` | `nbins` | 32 | `--nbins` | Inverse-log histogram bins in each block |
| `zte_bias` | `nmin` | 80 | `--nmin` | Counts required before a block updates the field |
| `zte_bias` | `factor` | 2.5 | `--factor` | Accept a local peak only inside this factor of the global peak |
| `zte_bias` | `normalize` | false | `--normalize` | Scale soft tissue to 1 |
| `ztemask` | `t_air` | null | `--t-air` | Air/tissue cut as a fraction of the soft-tissue peak. null keeps the histogram elbow |
| `ztemask` | `min_internal_mm3` | 2 | `--min-internal-mm3` | Internal-air components smaller than this become tissue |
| `ztemask` | `save_volume` | false | `--save-volume` | Also write the bias-corrected intensities as NIfTI |
| `ztemask` | `json` | null | `--json` | Sidecar path. null writes `mask.json` beside the mask |
| `zte_sct` | `external_mm` | 8 | `--external-mm` | Squared ramp that crushes the skin / external-air edge, mm |
| `zte_sct` | `internal_mm` | 2 | `--internal-mm` | Ramp at sinus and airway, mm |
| `zte_sct` | `bone_value` | 1000 | `--bone-value` | Display value of the interior bone level |
| `zte_sct` | `bone_cap` | 1.5 | `--bone-cap` | Ceiling as a multiple of the bone value |
| `zte_sct` | `bone_percentile` | 2 | `--bone-percentile` | Interior percentile mapped to the bone value |
| `zte_sct` | `interior_mm` | 8 | `--interior-mm` | Tissue this far from air votes on the bone level |
| `zte_sct` | `smooth_mm` | 0 | `--smooth-mm` | Gaussian sigma on the finished volume, mm. 0 skips it |
| `zte_sct` | `series_number` | null | `--series-number` | null keeps the bias-corrected series number + 10000 |
| `zte_sct` | `series_description` | null | `--series-description` | null keeps `ZTE pseudo-CT (<source>)` |

A few constants stay inside the stage projects and are not in this file: the zteMask histogram bin width and elbow search, and the zte_sCT inverse-log reference at 1.15 times the soft-tissue peak. Those are described in the project READMEs linked above.

## Tests

```bash
python -m unittest tests.test_pipeline -v
```

The tests check that `parameters.json` contains every option, that the three commands are wired output-to-input, and that a small synthetic series runs through bias, mask, and pseudo-CT.

## Layout

```
parameters.json        every tuning option
kispi_sct/
  parameters.py        load and check the file
  pipeline.py          build and run the three commands
  cli.py               command line
tests/test_pipeline.py
```
