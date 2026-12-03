# From synthetic pores to real rocks: Few-shot permeability calibration via critical path clearance

Code for Fengrui Wang and Qing Lin’s study of permeability prediction in synthetic pore structures and real rocks. The workflow compares Image-only, Structure-informed, and Physics-regularized flow-field CNNs (PRF-CNN) and uses directional critical-path clearance diameter $d_c$ for few-shot Ridge calibration.

## Quick start

From the repository root, create a Python 3.12 environment.

```console
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Install dependencies and run the three pretrained CNNs on three held-out synthetic images.

```console
python -m pip install -r requirements.txt
python -m scripts.evaluate.evaluate_permeability --checkpoint-seed 2026 --limit 3 --batch-size 1 --device cpu --no-figures --table-dir outputs/quickstart
```

The command writes `synthetic_test_predictions.csv` and the evaluation metrics to `outputs/quickstart/`. Predictions are reported as log₁₀(k / m²). [Checkpoint manifest](checkpoints/manifest.csv)

## Data

- [Synthetic data](data/synthetic/) include 2,000 binary 400 × 400 PNGs with 2.5 µm pixels, permeability labels in m², and the fixed 1,600/200/200 split. White denotes pore space.
- [Real-rock data](data/real_rock/) include labels, descriptors, and split plans for 370 directional cases from 197 sources. Extract the upstream collection to `outputs/rock_source/` with `rock images/` as a subdirectory. [Source images](https://github.com/gengshaoyang/2D-porous-media-images/tree/1f5b79e392e5580fb73bb8d3eb6f0ea582fefc5a)

<details>
<summary>Check the split and prepare real-rock inputs</summary>

```console
python -m scripts.data.fixed_split
python -m scripts.data.prepare_real_rock --source-dir outputs/rock_source --output-dir outputs/real_rock --save-source-masks
python -m scripts.data.extract_descriptors --domain real-rock --images-dir outputs/real_rock/images --output outputs/real_rock/descriptors.csv
```

Preprocessing writes aligned masks to `outputs/real_rock/images/` and source masks to `outputs/real_rock/source_masks/`. Use a fresh output directory for each run. The descriptor table reports pore and throat diameters in µm and rock $d_c$ in mm.

</details>

## Reproduce the results

Generate Figure 7 from the synthetic labels. The panel below covers Figures 8–16 and Tables 1–2.

```console
python -m scripts.plot.structure_results --kind dataset --output-dir outputs/figures/dataset
```

<details>
<summary>Prediction tables, Ridge calibration, and figures</summary>

Generate the synthetic test plots and Table 1. For Table 2, use `--domain real-rock`, pass the five tables from `results/zero_shot/`, and set a separate output directory. Pass `--timing-csv` for the synthetic plots only.

```console
python -m scripts.plot.permeability_results --domain synthetic --predictions 2026 results/synthetic/predictions_seed_2026.csv --predictions 2027 results/synthetic/predictions_seed_2027.csv --predictions 2028 results/synthetic/predictions_seed_2028.csv --predictions 2029 results/synthetic/predictions_seed_2029.csv --predictions 2030 results/synthetic/predictions_seed_2030.csv --timing-csv results/synthetic/training_time.csv --output-dir outputs/figures/synthetic
```

Refit the 50-shot Ridge models with the 100 shared source-disjoint splits. Select `--protocol shared-curve` for the learning curve and write it to a separate directory.

```console
python -m scripts.analysis.ridge_calibration --protocol shared-ablation --predictions 2026 results/zero_shot/predictions_seed_2026.csv --predictions 2027 results/zero_shot/predictions_seed_2027.csv --predictions 2028 results/zero_shot/predictions_seed_2028.csv --predictions 2029 results/zero_shot/predictions_seed_2029.csv --predictions 2030 results/zero_shot/predictions_seed_2030.csv --output-dir outputs/calibration/ablation
```

Draw the structural, flow, and calibration figures. The matched-geometry plot reads the real-rock masks prepared above. Recompute structural tables with `scripts.analysis.descriptor_correlations` and `scripts.analysis.structural_domain_shift`.

```console
python -m scripts.plot.structure_results --kind correlation --analysis-dir results/correlation --output-dir outputs/figures/correlation
python -m scripts.plot.flow_results --metrics-csv results/flow/field_metrics.csv --examples-npz results/flow/field_examples_seed_2026.npz --output-dir outputs/figures/flow
python -m scripts.plot.structure_results --kind domain-shift --analysis-dir results/domain_shift --output-dir outputs/figures/domain_shift
python -m scripts.plot.matched_geometry --pairs-csv results/domain_shift/porosity_matched_pairs.csv --rock-source-masks-dir outputs/real_rock/source_masks --rock-images-dir outputs/real_rock/images --output-dir outputs/figures/matched_geometry
python -m scripts.plot.calibration_results --kind ablation --repeats-csv results/calibration/ablation_50shot_repeats.csv --output-dir outputs/figures/ablation
python -m scripts.plot.calibration_results --kind learning --repeats-csv results/calibration/learning_curve_repeats.csv --output-dir outputs/figures/learning
```

</details>

## Train and evaluate

<details>
<summary>Train the three CNNs and extract model features</summary>

Training uses the fixed synthetic split and writes weights to `outputs/models/`. Use `--seed` and separate output paths for each additional run. `model_features.csv` supplies the throat-size proxy (mm), two directional interface densities, and left-to-right connected porosity. Feature standardization uses the training split.

```console
python -m scripts.train.train_cnn --model-type image-only --seed 2026
python -m scripts.train.train_cnn --model-type physics-features --seed 2026
python -m scripts.train.train_prf_cnn --fields-dir data/synthetic/fields --require-all-fields --seed 2026
python -m scripts.data.extract_descriptors --domain synthetic --model-features --output outputs/synthetic_model_features.csv
```

Use `--domain real-rock --images-dir outputs/real_rock/images` to extract the model features from aligned rock masks. Pass a custom feature table with `--metrics-csv`.

Place PRF-CNN reference fields in `data/synthetic/fields/<sample_id>.npz` or set `--fields-dir`. Each file contains aligned 400 × 400 arrays for `pressure` (Pa), `velocity_x` and `velocity_y` (m/s), `pressure_grad_x` and `pressure_grad_y` (Pa/m), and `valid_mask`.

For new COMSOL solves, run `python -m scripts.data.generate_synthetic` with `--field-model-dir` set to the directory containing `circle_field_base.mph`, `voronoi_field_base.mph`, and `irregular_field_base.mph`. Use `--comsol-model` to select a single template with geometry import, a study, and regular-grid field export.

</details>

<details>
<summary>Evaluate the full test sets and reference flow fields</summary>

```console
python -m scripts.evaluate.evaluate_permeability --domain synthetic --checkpoint-seed 2026 --no-figures
python -m scripts.evaluate.evaluate_permeability --domain real-rock --images-dir outputs/real_rock/images --checkpoint-seed 2026 --no-figures
python -m scripts.evaluate.evaluate_flow_fields --fields-dir data/synthetic/fields --checkpoint 2026 checkpoints/prf_cnn/seed_2026.pth --device cpu --batch-size 4 --output-dir outputs/evaluation/flow
```

Permeability evaluation writes to `outputs/evaluation/tables/`. Select seeds 2026–2030 with `--checkpoint-seed` and use a distinct `--output-stem` for each run. Select `--device cuda` for GPU inference. Repeat `--checkpoint SEED PATH` to evaluate several flow-field checkpoints.

</details>

## Repository

[Data](data/) · [Model architectures](models/) · [Shared modules](modules/) · [Scripts](scripts/) · [Checkpoints](checkpoints/) · [Result tables and figure inputs](results/)

## License and citation

The synthetic images, labels, and fixed split are licensed under CC BY 4.0. [License](LICENSE) · [Synthetic dataset citation](data/synthetic/CITATION.cff)

The source rock images are from Geng, Zhai, and Li (2024), *Computers and Geotechnics*, 168, 106177. [Source paper](https://doi.org/10.1016/j.compgeo.2024.106177)
