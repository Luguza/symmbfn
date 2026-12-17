# Code inventory: removed and unused code

Check this before you write a new helper: it may have existed here, or may exist unused.
To recover deleted code: `git log -S 'def <name>' --oneline` finds the commit that removed it,
then `git show <commit>^:<path>` prints the old file.

## Removed (December 2026 audit cleanup)

Most of this came from CDVAE → DiffCSP → DiffCSP++ and was never wired into SymmBFN.
The upstream repos (txie-93/cdvae, jiaor17/DiffCSP, jiaor17/DiffCSP-PP) still have it.

| What | Was in | Did | Removed in |
|---|---|---|---|
| `min_distance_sqr_pbc`, `get_pbc_distances` | `common/data_utils.py` | atom distances under periodic boundaries (3×3 lattices) | `bbfec95` |
| `radius_graph_pbc_wrapper`, `radius_graph_pbc_`, `OFFSET_LIST` | `common/data_utils.py` | alternative kNN graph builders | `bbfec95` |
| `compute_volume`, `lengths_angles_to_volume`, `lattice_matrix_to_params` | `common/data_utils.py` | cell volume; 3×3 matrix → lengths/angles | `bbfec95` |
| `frac_to_cart_coords`, `cart_to_frac_coords` | `common/data_utils.py` | batched coordinate conversion | `bbfec95` |
| `refine_spacegroup` | `common/data_utils.py` | spglib-refined structure + space group | `bbfec95` |
| `add_scaled_lattice_prop`, `get_scaler_from_data_list` | `common/data_utils.py` | CDVAE lattice/property normalisation | `bbfec95` |
| `mard`, `batch_accuracy_precision_recall` | `common/data_utils.py` | property and atom-type metrics | `bbfec95` |
| `preprocess_tensors`, `TensorCrystDataset` | `common/data_utils.py`, `data/dataset.py` | dataset from in-memory tensors (was broken: unpacked 7 of 8 values) | `407b425` |
| `prop_model_eval`, `get_model_path` | `scripts/eval_utils.py` | score samples with a pretrained property model (broken) | `407b425` |
| `compute_metrics.main`, `get_file_paths` | `scripts/compute_metrics.py` | old CLI entry point (read undefined args) | `407b425` |
| `Percentiles`, `train_dist`, `recommand_step_lr` | `scripts/` | unused tables (percentiles, atom-count priors, step sizes) | `407b425` |
| `test_step` (DNG and CSP) | `model/model.py` | molecule-BFN sampling trajectory dump, never adapted | `859b937` |
| `data_augmentation`, `scaling` options | `data/dataset.py`, `conf/data/*.yaml` | shifted `frac_coords` / scaled `lengths`, which the model never reads | `ae927fb` |
| kNN edges: `edge_style`/`cutoff`/`max_neighbors`, `gen_edges` knn branch, `reorder_symmetric_edges`, `select_symmetric_edges`; `radius_graph_pbc`, `get_max_neighbors_mask`, `repeat_blocks`, `lattice_params_to_matrix_torch` | `model/cspnet/cspnet.py`, `common/data_utils.py`, `conf/model/bfn/cspnet/cspnet.yaml` | nearest-neighbour graph under PBC from DiffCSP; never worked with `ks` (expected 3×3 lattices) and its `torch_scatter` import was commented out | `f0a7f0b` |
| `ip` flag of `CSPLayer` and `CSPNet` | `model/cspnet/cspnet.py`, `conf/model/bfn/cspnet/cspnet.yaml` | DiffCSP's lattice inner products L Lᵀ on edges and L-equivariant lattice output; needs 3×3 lattices, unused with ks and crashed when `True` | uncommitted |

## Present but unused (kept on purpose)

- `model/callbacks/basic.py`: never imported. `EMACallback` (weight EMA) and `Gradient_clip`
  (adaptive clipping from recent grad norms) are worth trying; `RecoverCallback`,
  `DebugCallback`; `NormalizerCallback` is molecule-only.
- `compute_metrics.run_csp`: CSP metrics. No CLI entry; the script's `__main__` only calls `run` (DNG).
- `compute_metrics.save_results`, `SITE_SYMM_DIM`: no callers.
- `model/bfn/bfn_base.py`, **commented out**: `discrete_time_loss_for_continuous_data`
  (n-step loss, never debugged), `continuous_time_loss_for_discretised_data` (same formula as the
  continuous loss), `discrete_time_loss_for_discrete_data` (empty stub),
  `continuous_cyclic_var_bayesian_update` (buggy: wraps only the noise, not the mean).

## Ideas not implemented

- Volume-per-atom normalisation of `ks`: `k₆ = ln(V)/3`, so `k₆ − ln(N)/3` halves its spread on
  MP-20 (std 0.237 → 0.125). Needs an inverse at sampling and an ablation.
