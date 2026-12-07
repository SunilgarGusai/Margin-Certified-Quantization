<p align="center"><img src="docs/assets/hero.gif" width="100%" alt="Certified Progressive Feature Quantization: research method schematic and key findings"></p>

# Certified Progressive Feature Quantization

**Decision-preserving receiver-side inference**

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/) · [Method](#mathematical-framework) · [Reproduction](#reproduction) · [Results](#results) · [Citation](#citation)

## Overview

Transmit quantized feature prefixes to a fixed linear classifier. A receiver-side affine-box certificate identifies when every possible original vector in the received cell has the same predicted class, permitting early stopping.

## Key findings

| Quantity | Result |
|---|---|
| Ideal payload ratio | **56.14%** |
| Byte-padded ratio | **71.47%** |
| Certified decisions | **90.23%** |

## Mathematical framework

A reconstructed class wins throughout the cell when every pairwise score gap exceeds the weighted sum of coordinate radii. Nested dyadic refinement preserves a certificate. Greedy bit allocation optimizes the stated separable surrogate, not general classification accuracy.

## Results

- [prefix_consistency.csv](results/prefix_consistency.csv)
- [receiver_trials.csv](results/receiver_trials.csv)
- [progressive_trials.csv](results/progressive_trials.csv)

[Research figure](figures/receiver_certificate.png) · [Complete result tables](results/)

## Additional result summaries

- [Quantization dataset summary](results/quantization_dataset_summary.csv)
- [Quantization paired payload](results/quantization_paired_payload.csv)

Regenerate these summaries from the included result tables by running summarize_results.py.

## Data and environment

Scikit-learn Digits, Wine and Breast Cancer datasets; [UCI Dry Bean](https://doi.org/10.24432/C50S4B). Acquisition is implemented in run.py; raw archives are not included.

Use Python 3.11 and the supplied dependency file. The source-data instructions are also in [data/README.md](data/README.md).

## Reproduction

From the repository root:

```bash
python -m pip install -r requirements.txt
python verify_snapshot.py
python run.py
python receiver_audit.py
python progressive.py
python prefix_consistency.py
python make_figures.py
```

The checksum verifier checks the distributed snapshot before experiments modify output files. Full experiments can require dataset downloads and substantial computation. See [the detailed protocol](docs/reproduction.md).

## Repository structure

- Research scripts: Python files in the repository root
- results/: machine-readable numerical results and provenance
- figures/: research visualizations
- docs/: reproduction instructions and bibliographic metadata
- data/: source acquisition instructions; raw datasets excluded


## Limitations

Compared with fixed eight-bit accounting. No measured network latency or energy. Range validity is required; mathematical certification is in exact arithmetic, not formally verified floating-point interval arithmetic. Weight-range allocation is competitive.

## Authors

**Associated manuscript:** Certified Progressive Feature Transmission for Communication-Efficient Edge Inference (prepared for INDIACom 2027).

1. **Mahadityasinh Sarvaiya** — corresponding author
2. **Sunilgar Gusai**
3. **Vivek Gondalia**
4. **Tirth Bhadesiya**
5. **Tejas Chauhan**
6. **Hardik Chavda**

Affiliations: Faculty of Computer Applications, Marwadi University, Rajkot, India; Mahadityasinh Sarvaiya — Department of Mathematics, Marwadi University, Rajkot, India.

## Citation

Cite the repository and exact commit used. [CITATION.cff](CITATION.cff) records the research companion citation and author order. Bibliographic sources are listed in [references.json](docs/references.json).

## Contact

Manuscript corresponding author: Mahadityasinh Sarvaiya.

Repository maintainer: Sunilgar Gusai — Marwadi University, Rajkot, India. Research correspondence: dr.sunilgargusai@gmail.com.

## Access and reuse

The original datasets remain subject to their respective terms. No license to redistribute third-party data is granted by this repository.
