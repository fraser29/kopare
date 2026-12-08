# kopare
Mask and inversion of head MRI

Kōpare is Māori for "facial mask". 

## Main role

Mask external and internal air and invert MRI to generate pseudoCT DICOM images. 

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

Parameters live in `kopare/kopare_parameters.toml`. The file is TOML so each setting can have a comment: what it does, a sensible range, and the default. Pass another file with `-p`; `.toml` is preferred and `.json` is still accepted.

## Status

Production, first release. 

## Roadmap: 

- [x] Bias correction
- [x] Advanced masking
    - [x] Denoising - e.g. non-local means (in sci-kit image)
- [x] Inversion
- [x] Boundary smoothing
- [x] Write out DICOMS



