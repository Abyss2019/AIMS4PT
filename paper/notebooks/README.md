# AIMS4PT_cpx paper notebooks

For routine P–T calculations, use the [calculator notebook](../../calculator.ipynb). The notebooks below reproduce manuscript analyses.

## GEOROC data for the dataset comparison

If you downloaded the code from GitHub, download the source ZIP from the [AIMS4PT_cpx Zenodo archive](https://doi.org/10.5281/zenodo.21833423). Copy `GEOROC_cpx.csv` and `GEOROC_liq.csv` from its `paper/data/` directory into `paper/data/` in your checkout before running the GEOROC comparison in notebook 00. If you are using the Zenodo source ZIP directly, the files are already in place.

## Main workflow

| Notebook | Purpose |
| --- | --- |
| [00_independent_dataset.ipynb](00_independent_dataset.ipynb) | Prepare the independent experimental dataset, check clinopyroxene-liquid equilibrium, and compare compositional coverage. |
| [01_build_AIMS4PT_cpx_pressure_workflow.ipynb](01_build_AIMS4PT_cpx_pressure_workflow.ipynb) | Build the pressure-model out-of-distribution (OOD) detectors, deviation predictors, and ranking inputs. |
| [02_build_AIMS4PT_cpx_temperature_workflow.ipynb](02_build_AIMS4PT_cpx_temperature_workflow.ipynb) | Build the corresponding temperature-model resources and ranking inputs. |
| [03_reproduce_AIMS4PT_cpx_figures.ipynb](03_reproduce_AIMS4PT_cpx_figures.ipynb) | Use outputs from the preceding workflows to reproduce the SHAP, OOD, residual, and regression figures. |

Notebooks 01 and 02 can overwrite trained resources and intermediate results. Use a separate working copy when rebuilding them.

## Supplementary analyses

| Notebook | Purpose |
| --- | --- |
| [sensitivity_test_train_test_split.ipynb](sensitivity_test_train_test_split.ipynb) | Refit deviation predictors across ten pressure-stratified 80/20 splits and evaluate the sensitivity of held-out RMSE and model recommendations. |
| [uncertainty_tests.ipynb](uncertainty_tests.ipynb) | Calculate the effects of analytical uncertainty on P–T estimates and summarize signed residuals by Fe–Mg partition coefficient (Kd). |
