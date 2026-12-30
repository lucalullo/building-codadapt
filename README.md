# Building CodAdapt

A fifteen-version educational exploration of the ideas underlying CodAdapt, starting from simple bucket memories and progressing toward additive score corrections, adaptive coding, multilevel learning, constrained capacity and validation-guided selection.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) [![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/lucalullo/building-codadapt)

[Kaggle notebook](https://www.kaggle.com/code/lucalullo/building-codadapt) · [Technical report](project-report.pdf)

[![Project roadmap and architecture](project-infographic.png)](project-infographic.png)

## Overview

Using the Titanic Age and Fare features, the notebooks explore discrete representations that address small learned memory tables. Instead of recreating the production package, the series isolates mechanisms of the author’s [CodAdapt library](https://github.com/lucalullo/codadapt) so the score updates and trade-offs remain inspectable.

## Current capabilities

- Construct quantile-based buckets and map them to discrete memory addresses.
- Share memory cells using adaptive codes and modular joint addressing.
- Learn residual corrections on probability and then logit scales with regularization.
- Combine feature main effects and shared interactions across nested resolutions.
- Select effects using gain and collision-aware coding, allocate a correction-read budget, and retain levels through validation.

## Architecture

The final version is summarized below.

```text
Age / Fare → quantile buckets → nested 4 / 8 / 16 resolutions
    → candidate main effects → select by gain
    → shared coded memory → collision-aware configuration
    → additive score updates under lookup budget
    → validate improvement before retaining each level
    → sigmoid(total score) → survival probability
```

## Version guide

The sequence is organized by version. Each original export has its own detailed report and visual explanation.

| Version | Focus | Notebook | Report | Infographic |
| --- | --- | --- | --- | --- |
| V01 | **Bucket memory** - Estimate Titanic survival probability through an Age-based lookup table. | [Notebook](v01-bucket-memory/building-codadapt.ipynb) | [PDF](v01-bucket-memory/version-report.pdf) | [PNG](v01-bucket-memory/version-infographic.png) |
| V02 | **Coded memory** - Introduce explicit bucket-to-address mapping without changing the model predictions. | [Notebook](v02-coded-memory/building-codadapt.ipynb) | [PDF](v02-coded-memory/version-report.pdf) | [PNG](v02-coded-memory/version-infographic.png) |
| V03 | **Adaptive codes** - Share fewer memory addresses across buckets based on target behavior. | [Notebook](v03-adaptive-codes/building-codadapt.ipynb) | [PDF](v03-adaptive-codes/version-report.pdf) | [PNG](v03-adaptive-codes/version-infographic.png) |
| V04 | **Shared coded memory** - Combine adaptive codes from Age and Fare into a single lookup representation. | [Notebook](v04-shared-coded-memory/building-codadapt.ipynb) | [PDF](v04-shared-coded-memory/version-report.pdf) | [PNG](v04-shared-coded-memory/version-infographic.png) |
| V05 | **Residual learning** - Learn corrections to a global target average rather than direct target values. | [Notebook](v05-residual-learning/building-codadapt.ipynb) | [PDF](v05-residual-learning/version-report.pdf) | [PNG](v05-residual-learning/version-infographic.png) |
| V06 | **Score-based learning** - Represent predictions on the logit scale and translate scores back to probabilities. | [Notebook](v06-score-based-learning/building-codadapt.ipynb) | [PDF](v06-score-based-learning/version-report.pdf) | [PNG](v06-score-based-learning/version-infographic.png) |
| V07 | **Regularized memory** - Shrink learned score corrections to reduce extreme estimates in smaller groups. | [Notebook](v07-regularized-memory/building-codadapt.ipynb) | [PDF](v07-regularized-memory/version-report.pdf) | [PNG](v07-regularized-memory/version-infographic.png) |
| V08 | **Main effects** - Learn feature-specific effects before fitting a shared interaction correction. | [Notebook](v08-main-effects/building-codadapt.ipynb) | [PDF](v08-main-effects/version-report.pdf) | [PNG](v08-main-effects/version-infographic.png) |
| V09 | **Modular coded memory** - Use a fixed shared address space formed by modular combination of feature codes. | [Notebook](v09-modular-coded-memory/building-codadapt.ipynb) | [PDF](v09-modular-coded-memory/version-report.pdf) | [PNG](v09-modular-coded-memory/version-infographic.png) |
| V10 | **Multi-resolution encoding** - Derive coarser bucket indices from a finer representation to prepare multilevel learning. | [Notebook](v10-multi-resolution-encoding/building-codadapt.ipynb) | [PDF](v10-multi-resolution-encoding/version-report.pdf) | [PNG](v10-multi-resolution-encoding/version-infographic.png) |
| V11 | **Multi-level learning** - Fit successive score corrections from coarse through fine resolution. | [Notebook](v11-multi-level-learning/building-codadapt.ipynb) | [PDF](v11-multi-level-learning/version-report.pdf) | [PNG](v11-multi-level-learning/version-infographic.png) |
| V12 | **Gain-based selection** - Select the most useful main-effect candidate within each resolution before fitting shared effects. | [Notebook](v12-gain-based-selection/building-codadapt.ipynb) | [PDF](v12-gain-based-selection/version-report.pdf) | [PNG](v12-gain-based-selection/version-infographic.png) |
| V13 | **Collision-aware selection** - Compare code configurations using gain adjusted by a penalty for address collisions. | [Notebook](v13-collision-aware-selection/building-codadapt.ipynb) | [PDF](v13-collision-aware-selection/version-report.pdf) | [PNG](v13-collision-aware-selection/version-infographic.png) |
| V14 | **Lookup budget** - Limit the number of correction reads used by the multilevel model. | [Notebook](v14-lookup-budget/building-codadapt.ipynb) | [PDF](v14-lookup-budget/version-report.pdf) | [PNG](v14-lookup-budget/version-infographic.png) |
| V15 | **Early stopping** - Use a development validation split to decide whether additional levels should be retained. | [Notebook](v15-early-stopping/building-codadapt.ipynb) | [PDF](v15-early-stopping/version-report.pdf) | [PNG](v15-early-stopping/version-infographic.png) |

## Observed results

V15 retains **five correction lookups** and records a validation log loss of 0.588600 on the split used to select levels.

In V08 through V15, `preds[:10]` shows probabilities for training rows. The first value in V15 is 0.377454, rounded to six decimal places. The submission preview shows binary `Survived` labels for the test rows after applying a 0.5 threshold.

## Getting started

### Requirements

Python 3, Jupyter, NumPy and pandas. The notebooks implement simplified concepts directly; installation of the production CodAdapt package is not required.

Install the main dependencies in a suitable Python environment if running locally. The requirements are indicative, not a version lock.

```bash
pip install jupyter numpy pandas
```

### Data and execution

Attach the [Titanic competition data](https://www.kaggle.com/competitions/titanic) on Kaggle. The input files are read from `/kaggle/input/competitions/titanic/` and are not redistributed here.

For the hosted environment, open the Kaggle notebook linked above and attach any required inputs. For local study, clone or download the repository and start Jupyter in the project directory:

```bash
jupyter notebook
```

For example, open:

```text
v15-early-stopping/building-codadapt.ipynb
```

Read the cells in order. If local paths, dependencies or runtime settings need adjustment for execution, work on a separate copy of the notebook; keep the original export intact.

## Repository structure

The structure below follows the standardized project files. Each version folder keeps the original notebook filename unchanged.

```text
building-codadapt/
├── README.md
├── project-report.pdf
├── project-infographic.png
├── v01-bucket-memory/
│   ├── building-codadapt.ipynb
│   ├── version-report.pdf
│   └── version-infographic.png
├── ...
└── v15-early-stopping/
    ├── building-codadapt.ipynb
    ├── version-report.pdf
    └── version-infographic.png
```

## Documentation

- [Project report](project-report.pdf) - technical explanation, evidence and interpretation.
- [Project infographic](project-infographic.png) - visual overview of the series.
- Version-specific reports and infographics are linked individually in the version guide.
- Reports and figures interpret the original saved outputs. Cell references use one-based notebook positions, including Markdown cells. The local export is the exact archived version; the Kaggle series link may show a newer revision.

## Limitations

- The notebooks use only a small feature set and deliberately simplified coding and score-update rules.
- Gain and collision penalties are heuristic selection proxies, not evidence of global optimality.
- The five-read budget constrains correction lookups, not total memory bytes, latency or runtime.
- The held-out development split guides selection; no independently scored Kaggle test result is asserted.

## Project status

The current fifteen-version educational roadmap concludes at V15 with validation-guided early stopping. Development of the production library is separate. The supplied Kaggle notebook exports are preserved byte-for-byte; code, metadata and outputs have not been edited or rerun.

## Related projects

- [CodAdapt library](https://github.com/lucalullo/codadapt)
- [CodAdapt on PyPI](https://pypi.org/project/codadapt/)

## License

This project is licensed under the [MIT License](LICENSE). Third-party datasets, models and dependencies remain subject to their own terms.

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)
