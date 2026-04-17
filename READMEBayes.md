# Bayesian Quantification Artifact

This repository contains the code for the Bayesian quantification experiments and the artifact used to reproduce the results reported in the paper.

The main scripts are:

- `BayesianKDEy/full_experiments.py`: entry point for the Bayesian experiment pipeline.
- `BayesianKDEy/map_experiments.py`: entry point for the point-estimation experiment pipeline.
- `BayesianKDEy/plots_and_tables.sh`: script used to generate the final plots and tables from the produced result files.

The main components are:
- `BayesianKDEy/_bayesian_kdey.py`: implementation of the proposed Bayesian KDE-based quantifier.
- `BayesianKDEy/_bayesian_mapls.py`: Bayesian MAPLS baseline used in the experiments.
- `BayesianKDEy/datasets.py`: declarations and handlers for the datasets used in the experiments.
- `BayesianKDEy/methods.py`: declarations of the quantification methods included in the study.
- `BayesianKDEy/logit_calibration.py`: Bias-Corrected Temperature Scaling for neural generated logits
- `BayesianKDEy/temperature_calibration.py`: Implements our proposed Winkler-score based temperature calibration.

Additional project code is organized as follows:

- `BayesianKDEy/commons.py`: shared utilities and helper classes.
- `BayesianKDEy/diagnosis/`: scripts for diagnostics, plotting, and post-processing of LaTeX tables.
- `BayesianKDEy/visual_embeddings`: generate neural embeddings for image datasets (see below)
- `quapy/`: local copy of the quantification framework used by the experiments, with some unofficial modifications.
- `result_table/`: local utility for LaTeX table generation and formatting.


## Reproducibility

File `environment.yml` provides a snapshot of the Conda environment we used.

While textual and tabular datasets are downloaded automatically by quapy, the image datasets are not. Use the available scripts in `BayesianKDEy/visual_embeddings` for generating visual embeddings, and place them in `BayesianKDEy/data/`. This can be automatically achieved with:

```bash
bash BayesianKDEy/visual_embeddings/train_and_extract.sh
```

This script creates the expected folder structure under `BayesianKDEy/data/<dataset>_<model>/`.