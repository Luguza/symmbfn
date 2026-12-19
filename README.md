# SymmBFN

Generative modeling of crystal structures using **Bayesian Flow Networks (BFN)** with explicit crystallographic symmetry constraints. SymmBFN learns to generate realistic crystal structures that respect space group symmetry by jointly modeling fractional coordinates, atom types, site-symmetries and lattice parameters.

The framework supports two tasks:
- **DNG** (De Novo Generation): unconditional generation of novel crystal structures.
- **CSP** (Crystal Structure Prediction): conditional generation given a composition.

---


## Installation

We recommend [micromamba](https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html) for environment management. If `micromamba activate` reports `Shell not initialized`, run `micromamba shell init --shell bash` once and open a new shell.

```bash
micromamba env create -f env_symmbfn.yml
micromamba activate symmbfn
pip install -e .
pre-commit install
```

`pre-commit install` sets up a git hook that runs ruff (lint and format) on every commit. Run `pre-commit run --all-files` to check the whole repo.

### Environment variables

Copy or create a `.env` file in the project root and set the following paths:

```bash
PROJECT_ROOT=/path/to/symmbfn
HYDRA_JOBS=/path/to/hydra/outputs
WANDB_DIR=/path/to/wandb
```

These are loaded automatically at runtime.

---

## Data

Preprocessed datasets are stored under `data/`. Each dataset directory contains CSV splits (`train.csv`, `val.csv`, `test.csv`) with structure representations and target properties. On first use, the dataloader preprocesses structures into cached `.pt` graph tensors.

---

## Training

Training is managed by Hydra. The main entry point is:

```bash
python symmbfn/model/symmbfn_train.py
```

By default this trains a DNG model on MP-20. Common overrides:

```bash
# Train on a different dataset
python symmbfn/model/symmbfn_train.py data=perov

# Train the CSP variant
python symmbfn/model/symmbfn_train.py model=csp

# DNG conditioned on the property `data.prop`, with classifier-free guidance
python symmbfn/model/symmbfn_train.py model.bfn.cspnet.property_conditioning=True

# Adjust loss weights
python symmbfn/model/symmbfn_train.py model.cost_sym=15 model.cost_atom_type=5

# Multi-run hyperparameter sweep (uses joblib launcher)
python symmbfn/model/symmbfn_train.py -m \
  model.bfn.beta1=0.5,0.75,1.0 \
  model.bfn.beta1_sym=1.5,2.0
```

### Key hyperparameters

| Parameter | DNG | CSP | Description |
|---|---|---|---|
| `model.bfn.sigma1_coord` | 0.02 | 0.02 | Coordinate noise schedule end-point |
| `model.bfn.sigma1_lattice` | 0.02 | 0.02 | Lattice noise schedule end-point |
| `model.bfn.beta1` | 0.75 | — | Discrete atom type noise parameter (CSP gets the types as input) |
| `model.bfn.beta1_sym` | 1.5 | 2 | Symmetry noise parameter |
| `model.bfn.sample_steps` | 100 | 500 | Steps used during generation |
| `model.cost_coord` | 1 | 1 | Coordinate loss weight |
| `model.cost_lattice` | 0.1 | 0.1 | Lattice loss weight |
| `model.cost_atom_type` | 3 | — | Atom type loss weight (CSP gets the types as input) |
| `model.cost_sym` | 10 | 10 | Symmetry loss weight |
| `optim.optimizer.lr` | 1e-3 | 1e-3 | Learning rate |

Values are the defaults in `conf/model/{dng,csp}.yaml` and `conf/model/bfn/bfn_{dng,csp}.yaml`.

Training uses `ReduceLROnPlateau` (factor 0.6, patience 100) and early stopping (dataset-specific patience). Checkpoints and WandB logs are written to the paths set in `.env`.

---

## Generation

To generate new crystal structures from a trained model:

```bash
python symmbfn/scripts/generation.py \
  --model_path <path/to/model_dir> \
  --n_samples <number_of_structures> \
  --dist_path <path/to/data/dist.pt>
```

- `--model_path` — directory containing the Hydra run output (subfolders are scanned automatically).
- `--n_samples` — number of structures to generate.
- `--dist_path` — path to the `dist.pt` distribution file for the target dataset (e.g. `data/mp_20/dist.pt`).
- `--target_property` — property value to condition on, in the units of `data.prop`. Needs a model trained with `property_conditioning=True`; omit it to sample without a property.
- `--guidance_weight` — classifier-free guidance weight (default 1, plain conditioning). Larger values follow the target more strongly; any value other than 1 doubles the network calls.

---

## Evaluation

### Metrics

```bash
python symmbfn/scripts/compute_metrics.py \
  --root_path <path/to/model_dir> \
  --gt_path <path/to/ground_truth.csv>
```

Reports validity, diversity, and coverage (recall/precision) of generated structures against the test set. Results are written to `eval_metrics.json` inside `--root_path`.

### Energy relaxation

```bash
python symmbfn/scripts/energy_relaxation.py \
  --root_path <path/to/model_dir> \
  --n_samples <number_of_structures>
```

Relaxes generated structures and reports post-relaxation energies.

### Formation energy

The pretrained energy models (M3GNet, CHGNet) need a newer Python and torch than SymmBFN, so they share their own environment:

```bash
micromamba env create -f env_postprocessing.yml
micromamba activate symmbfn-postprocessing
python symmbfn/scripts/predict_formation_energy.py \
  --input_path <path/to/structures.csv> \
  --output_path <path/to/output.csv>
```

Copies the input CSV and adds the column `formation_energy_m3gnet` (eV/atom), predicted from the `cif` column.

### CSP generation

```bash
python symmbfn/scripts/evaluate.py --model_path <path/to/model_dir>
```

Runs structure generation conditioned on the test set compositions (CSP task) and saves the predicted structures for downstream analysis.

---

## Project Structure

```
symmbfn/
├── symmbfn/
│   ├── common/          # Constants, data utilities, env helpers
│   ├── data/            # CrystDataset, CrystDataModule
│   ├── model/
│   │   ├── bfn/         # BFN core (bfn_dng.py, bfn_csp.py)
│   │   ├── cspnet/      # CSPNet message-passing architecture
│   │   ├── callbacks/   # Lightning callbacks (EMA, gradient clipping)
│   │   ├── model.py     # CrystalDNG and CrystalCSP Lightning modules
│   │   └── symmbfn_train.py
│   └── scripts/         # generation.py, compute_metrics.py, evaluate.py
├── conf/                # Hydra config tree (data/, model/, optim/, train/, logging/)
├── data/                # Dataset splits and cached graph tensors
├── env_symmbfn.yml      # Conda environment for training and generation
├── env_postprocessing.yml # Conda environment for the pretrained energy models (M3GNet, CHGNet)
└── setup.py
```

---

## Acknowledgements

This work is partly based on [SymmCD](https://github.com/SymmCD), [CDVAE](https://github.com/txie-93/cdvae), and [GeoBFN](https://github.com/GeoBFN). We thank the authors for their work and for open-sourcing their code.
