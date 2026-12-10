# kopare
Mask and inversion of head MRI

Kōpare is Māori for "facial mask". 

## Main role

Mask external and internal air and invert MRI to generate pseudoCT DICOM images.

kopare is the entry point. It runs three sibling projects in order:

1. `zteBias` — histogram inverse-log bias correction
2. `zteMask` — external air, internal air, and tissue (bone stays with tissue)
3. `zte_sCT` — inverse-log pseudo-CT, with the skin ramp and optional smoothing

The sinus detector in this repository is unchanged. When `Sinus_detection_method` is set, its voxels are added to the internal-air label before the pseudo-CT. DICOM IO uses spydcmtk. NIfTI IO uses `ngawari.fIO`. 

## Installation

Clone this repository: 
```bash
git clone https://github.com/fraser29/kopare.git
```

Activate your virtual envirmonment and then install the project and requirements
```bash
cd kopare
pip install -e .
```

## Run 

To see help information run:
```bash
kopare -h
```

## Parameters file

Parameters live in `kopare/kopare_parameters.toml`. The `[zte_bias]`, `[ztemask]`, and `[zte_sct]` tables are the tuning for those stages. The sinus tables are the experimental detector. Pass another file with `-p`; `.toml` is preferred and `.json` is still accepted.

```bash
kopare -i /path/to/raw_zte -o /path/to/output
kopare -i /path/to/raw_zte -o /path/to/output --stages mask,sct
kopare -i /path/to/raw_zte -o /path/to/output --dry-run
```

Outputs land in `<output>/bias`, `<output>/mask`, and `<output>/sct`.

## Status

Production, first release. 

## Roadmap: 

- [ ] Clean up redundancies
    - [ ] ngawari for IO operations
    - [ ] spydcmtk for all DICOM operations. 
    - [ ] improve code sharing (utils)
    - [ ] improve kopare overall management (output format)
    - [ ] improve cli param passing (general format, option to list with current)

- [ ] Prefer an improved "wrapping" 
    - [ ] Descision - single or multiple body part (99% single - ... maybe accept cutting of a foot occasionally - params option - manual choice. )
    - [ ] rays boundary to inner - choose a "whole_body_part" mask (per ray descision)
    - [ ] use mask already in bias correction - 



