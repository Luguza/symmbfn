# Repo audit — 2026-11-17

**Scope:** whole repo. **Load assumed:** one person, single-GPU Slurm jobs on kcist plus offline eval scripts.

**Verdict:** fix 1 first (then delete the kcist cache and retrain), then 2 and 3.
**Lean:** about -1,500 lines possible (about 1,190 to delete, about 300 from merging CSP/DNG).

**Not checked:**
- the network internals (`CSPLayer`, `radius_graph_pbc`)
- `energy_relaxation.py`
- most of `GenEval`'s metric code
- the other three dataset configs beyond a skim
- kcist's `.env` and caches

Nothing was run on the GPU. Finding 1 was tested on the first 300 MP-20 training crystals only.

---

## Must fix

- [x] **1. The lattice code `ks` is wrong for monoclinic, triclinic and hexagonal crystals**
  ([symmbfn/common/data_utils.py:116-123](symmbfn/common/data_utils.py#L116-L123))
  - **What this is:** `lattice_to_ks` turns the 3×3 lattice into the 6 numbers the model learns, and `lattice_from_ks` turns them back.
  - **Problem:** It takes `logm(L)` of pymatgen's lattice matrix, which is not symmetric. The 6 symmetric basis matrices drop part of that log. On the first 300 MP-20 training crystals:
    - Converting to `ks` and back changes the lattice by up to **13.6° and 1.96 Å** for monoclinic, 7.4° and 0.83 Å for triclinic, and **0.78 Å** and 0.54° for hexagonal crystals. It is exact for orthorhombic, tetragonal and cubic.
    - **69/300** crystals break their own `sg_to_ks_mask`: exactly the 69 hexagonal-family ones. They get `k0 = -0.268` instead of `-log(3)/4 = -0.275`, and `k3 = 0.072` instead of 0. Monoclinic `ks` pass the mask but decode to the wrong lattice.
  - **Fix (tested):** use the symmetric factor of the polar decomposition:
    ```python
    S = scipy.linalg.logm(L @ L.T) / 2
    ```
    On the same 300 crystals, the round-trip error drops to 1.6e-13, and 0/300 break their mask. Afterwards, delete the cached `data/*/*_ori.pt` files wherever they exist, **including kcist**. None are cached locally now.
  - **If we skip it:** Every model trained so far learned distorted lattices for these crystal systems, and the generation and CSP metrics carry the error.

- [x] **2. CSP evaluation scores only the first 3 batches**
  ([symmbfn/scripts/evaluate.py:53-54](symmbfn/scripts/evaluate.py#L53-L54))
  - **What this is:** `csp()` loops over the test loader and reconstructs each crystal.
  - **Problem:** A leftover `if idx > 1: break` stops after 3 batches × 256 = 768 of the 9,046 MP-20 test crystals.
  - **Fix:** Delete those two lines.
  - **If we skip it:** The reported match rate and RMS come from a subset.

- [x] **3. Generation, evaluation and metrics crash on import**
  ([symmbfn/model/symmbfn_train.py:5](symmbfn/model/symmbfn_train.py#L5))
  - **What this is:** The setuptools shim that torch 1.9's tensorboard import needs.
  - **Problem:** Only the training script loads the shim. Without it, `import pytorch_lightning` fails with `AttributeError: module 'distutils' has no attribute 'version'` (reproduced in the `symmbfn` env).
  - **Fix:** Add `import setuptools._distutils.version  # noqa: F401` to `symmbfn/__init__.py`. `evaluate.py`, `generation.py` and `compute_metrics.py` import `symmbfn` before `pytorch_lightning`, so this covers them (checked: all three import cleanly with the shim loaded first). The training script imports `pytorch_lightning` first and keeps its own shim.
  - **If we skip it:** You cannot evaluate any model.

- [x] **4. Renamed `WANDB_DIR` breaks old `.env` files** — *already fine:* README fixed in `256a9ac`; kcist's `.env` uses `WANDB_DIR` (checked 2026-12-14).
  ([README.md:32](README.md#L32), [conf/default.yaml:30](conf/default.yaml#L30))
  - **What this is:** Hydra reads `${oc.env:WANDB_DIR}` at startup and fails if the variable is not set.
  - **Problem:** The README and possibly kcist's `.env` still use `WABDB_DIR`.
  - **Fix:** Rename it in the README. On kcist, run `sed -i s/WABDB_DIR/WANDB_DIR/ ~/Masterthesis/symmbfn/.env`.
  - **If we skip it:** The next cluster job dies at startup.

## Should fix

- [x] **5. The dataset cache never notices code or setting changes** — *not needed:* preprocessing rarely changes, so a manual `rm data/*/*_ori.pt` on kcist before the retrain is enough.
  ([symmbfn/data/dataset.py:53-54](symmbfn/data/dataset.py#L53-L54))
  - **What this is:** Preprocessing results are saved to `train_ori.pt` and reused.
  - **Problem:** The code checks only that the file exists. After fix 1, or a change to `niggli`, `tol` or `primitive`, it silently trains on the old data.
  - **Fix:** Put a version tag in `save_path` (e.g. `train_ks2.pt`) in the data configs, and change it whenever preprocessing changes.
  - **If we skip it:** Fix 1 has no effect on kcist until someone deletes the files by hand.

- [x] **6. Evaluation loads the last checkpoint, not the best one**
  ([symmbfn/scripts/eval_utils.py:106-108](symmbfn/scripts/eval_utils.py#L106-L108))
  - **What this is:** `load_model` picks which `.ckpt` file to load.
  - **Problem:** It prefers `last.ckpt`. Early stopping waits 500 validation checks (every 5 epochs), so `last` can be up to 2,500 epochs past the best `val_loss`.
  - **Fix:** Skip `last` and load the `ModelCheckpoint` top-1 file.
  - **If we skip it:** The metrics describe a worse model than the one you trained.

- [ ] **7. Wrong weights load without an error** — *skipped for now:* no checkpoint mismatch exists today; revisit with the next change to `load_model`.
  ([symmbfn/scripts/eval_utils.py:120](symmbfn/scripts/eval_utils.py#L120))
  - **What this is:** `load_from_checkpoint(..., strict=False)`.
  - **Problem:** If the config and checkpoint disagree (e.g. a renamed layer), the missing layers stay random and nothing warns you.
  - **Fix:** Remove `strict=False`. Also, `load_from_checkpoint` is a classmethod: the model instantiated just above it is built and thrown away.
  - **If we skip it:** You get garbage samples that look like a bad model.

- [x] **8. Nothing is seeded**
  ([conf/train/default.yaml:3](conf/train/default.yaml#L3))
  - **What this is:** The config sets `random_seed: 42`.
  - **Problem:** No code reads it. These all change from run to run:
    - training
    - the space-group and atom-count sampling in generation ([generation.py:122-133](symmbfn/scripts/generation.py#L122-L133)), and the sampler noise itself
    - the 1,000-sample draw in `GenEval` ([compute_metrics.py:312](symmbfn/scripts/compute_metrics.py#L312))
  - **Fix:** Call `pl.seed_everything(cfg.train.random_seed)` in `main`. Call it with a fixed seed in the generation and metrics scripts.
  - **If we skip it:** You cannot reproduce a number in the thesis.

- [x] **9. MP-20 is hard-coded in the generation metrics**
  ([compute_metrics.py:676](symmbfn/scripts/compute_metrics.py#L676))
  - **What this is:** `GenEval` picks its coverage cutoffs (`COV_Cutoffs`) by dataset name.
  - **Problem:** `run` always passes `'mp20'`. The README offers `data=perov`, but carbon/perov models are then scored with MP-20 cutoffs (struc 0.4 and comp 10 instead of 0.2 and 4).
    - The `'mp_20'` strings in [generation.py:165](symmbfn/scripts/generation.py#L165) and [generation.py:180](symmbfn/scripts/generation.py#L180) have no effect: nothing reads `is_carbon` or `eval_setting`.
    - Generation also needs a `dist.pt`, and only `mp_20` and `mpts_52` have one.
  - **Fix:** In `run`, load the model folder's config with `load_config` and pass `cfg.data.eval_model_name`. Only `mp_20.yaml` and `perov.yaml` set that key: add `eval_model_name: carbon` to `carbon_24.yaml`, and decide on cutoffs for `mpts_52`, which has no `COV_Cutoffs` entry.
  - **If we skip it:** Coverage numbers for other datasets are wrong.

- [x] **10. `data_augmentation` and `scaling` do nothing**
  ([symmbfn/data/dataset.py:88-91](symmbfn/data/dataset.py#L88-L91))
  - **What this is:** Two dataset options: shift the coordinates, and scale the lengths by `num_atoms^(1/3)`.
  - **Problem:** Training reads `asym_coords` and `ks`, not `frac_coords` or `lengths`. Turning either option on changes nothing.
  - **Fix:** Delete both options and their config keys.
  - **If we skip it:** An "augmentation" ablation would really be the same run twice.

- [x] **11. The CSP and DNG copies must change together** — *won't merge (decided 2026-12-14):* the two variants stay separate on purpose. Since 2026-12-16 the shared `__init__` and the Bayesian updates live in `bfnBase`; every other fix to shared logic (e.g. findings 20, 21) must still be applied to both files.
  ([bfn_csp.py](symmbfn/model/bfn/bfn_csp.py), [bfn_dng.py](symmbfn/model/bfn/bfn_dng.py), [model.py:34-455](symmbfn/model/model.py#L34-L455))
  - **What this is:** The two tasks share about 90% of the sampler, the loss and the Lightning code.
  - **Problem:** Any sampler fix must be made twice, and the two copies already differ: DNG `forward` reads `num_atoms`, CSP reads `asym_num_atoms`.
  - **Fix:** Move `interdependency_modeling`, the coordinate/lattice/symmetry update steps and `validation_step` into `bfnBase`/`BaseModule`. Keep only the atom-type parts in DNG.
  - **If we skip it:** The two variants drift apart.

- [x] **12. The lattice encoding has no test**
  ([symmbfn/common/data_utils.py:116-159](symmbfn/common/data_utils.py#L116-L159))
  - **What this is:** The `ks` math is the core of the symmetry handling.
  - **Problem:** Finding 1 went unnoticed because nothing checks it.
  - **Fix:** Add one test over about 50 MP-20 crystals: the lattice parameters survive the round trip, and `mask_ks` leaves `ks` unchanged. This sketch was used to verify fix 1:
    ```python
    for _, row in pd.read_csv("data/mp_20/train.csv", nrows=50).iterrows():
        crystal, info = get_symmetry_info(build_crystal(row["cif"]))
        ks = lattice_to_ks(crystal.lattice.matrix)
        rebuilt = Lattice(lattice_from_ks(ks).numpy())
        assert np.allclose(rebuilt.parameters, crystal.lattice.parameters, atol=1e-6)
        ks_mask, ks_add = sg_to_ks_mask(torch.tensor([info["spacegroup"]]))
        ks_tensor = torch.tensor(ks)[None]
        assert torch.allclose(
            mask_ks(ks_tensor, ks_mask.double(), ks_add.double()), ks_tensor, atol=1e-4
        )
    ```
  - **If we skip it:** The next lattice change can break it again without a warning.

- [x] **13. Dead, broken `test_step`**
  ([model.py:131-170](symmbfn/model/model.py#L131-L170), [model.py:343-382](symmbfn/model/model.py#L343-L382))
  - **What this is:** Code copied from a molecule BFN.
  - **Problem:** It uses `self.cfg`, `batch.charges` and `self.charge_decode`, none of which exist. It crashes if `trainer.test` is ever called.
  - **Fix:** Delete it (80 lines).
  - **If we skip it:** It misleads anyone who reads it.

- [x] **14. About 1,100 lines of unused code** (no callers found by grep)
  - [symmbfn/model/callbacks/basic.py](symmbfn/model/callbacks/basic.py): never imported (489 lines). *Kept on purpose:* `EMACallback` and `Gradient_clip` may be wired in later.
  - 12 functions in `data_utils.py` (419 lines): `min_distance_sqr_pbc`, `mard`, `batch_accuracy_precision_recall`, `refine_spacegroup`, `lengths_angles_to_volume`, `lattice_matrix_to_params`, `cart_to_frac_coords`, `radius_graph_pbc_wrapper`, `radius_graph_pbc_`, `preprocess_tensors`, `add_scaled_lattice_prop`, `get_scaler_from_data_list`.
  - `TensorCrystDataset` + `prop_model_eval`: would crash anyway. They unpack 7 values, but `build_crystal_graph` now returns 8. `prop_model_eval` also passes 6 positional arguments to `TensorCrystDataset.__init__`, which takes 5 ([eval_utils.py:299](symmbfn/scripts/eval_utils.py#L299)).
  - `compute_metrics.main(args)` + `get_file_paths`: they read `args.tasks`, `args.label` and `args.gt_file`, but the parser defines none of them. `get_file_paths` also reads the global `args`, not its `label` parameter ([compute_metrics.py:521-522](symmbfn/scripts/compute_metrics.py#L521-L522)).
  - `train_dist` in [generation.py:23](symmbfn/scripts/generation.py#L23), `recommand_step_lr` in [eval_utils.py:40](symmbfn/scripts/eval_utils.py#L40).
  - `bfnBase`: `discrete_time_loss_for_continuous_data`, `continuous_time_loss_for_discretised_data`, `discrete_time_loss_for_discrete_data`, and `continuous_cyclic_var_bayesian_update`, which wraps only the noise, not the mean.
  - The unused final `crystal = Structure(...)` in `get_symmetry_info`.
  - The `Percentiles` table in `compute_metrics.py`: nothing reads it.
  - **Fix:** Delete them.

- [x] **15. The kNN edge path crashes with `NameError`** — *resolved by deletion (2026-12-14):* only `edge_style: fc` is used, so the kNN path, its helpers and the `edge_style`/`cutoff`/`max_neighbors` options were removed.
  ([symmbfn/common/data_utils.py:19](symmbfn/common/data_utils.py#L19))
  - **What this is:** `CSPNet` builds its edges either fully connected (`edge_style: fc`) or by nearest neighbours (`edge_style: knn`).
  - **Problem:** The import `from torch_scatter import segment_coo, segment_csr` is commented out. `radius_graph_pbc`, `get_max_neighbors_mask` and `repeat_blocks` still call both functions. Found by Pylance (`reportUndefinedVariable`).
  - **Fix:** Restore the import. `torch_scatter` is installed, and `cspnet.py` already imports `scatter` from it.
  - **If we skip it:** The current config uses `fc`, so nothing breaks today. Setting `edge_style: knn` crashes on the first batch.
  - **Restoring the import is not enough (checked 2026-12-14):** kNN then crashes in `gen_edges` ([cspnet.py:333](symmbfn/model/cspnet/cspnet.py#L333)). Its `einsum` expects 3×3 lattice matrices, as in DiffCSP, but SymmBFN passes the 6 `ks`. Either adapt it (convert `ks` to matrices first) or delete the kNN path with finding 14.

- [ ] **20. The coordinate noise prediction is shifted by its own input**
  ([bfn_dng.py:134](symmbfn/model/bfn/bfn_dng.py#L134), [bfn_csp.py:85](symmbfn/model/bfn/bfn_csp.py#L85); found 2026-12-14 while writing docstrings)
  - **What this is:** `interdependency_modeling` turns the network's noise estimate into a data prediction: `x_pred = mu / gamma - sqrt((1 - gamma) / gamma) * eps_pred`.
  - **Problem:** The lattice uses the network output as `eps_pred` directly. The coordinates use `coord_final + mu_pos_t`, the output plus the current input mean. That is inconsistent with the lattice and with the formula. It may be a deliberate residual parameterisation, but nothing documents it.
  - **Fix:** First find out whether it is intended (ask Laura, or check the paper). If not, use `eps_coord_pred = coord_final`, retrain and compare. Apply it to both `bfn_dng.py` and `bfn_csp.py`.
  - **If we skip it:** The coordinate head may learn a harder target than needed. No crash, so it stays invisible.

## Nice to have

- [x] **16. Duplicate epoch-loss tracking**
  ([model.py:113](symmbfn/model/model.py#L113), [model.py:241-248](symmbfn/model/model.py#L241-L248))
  - `train_losses` collects every step's loss with its autograd graph attached and prints the mean. `log_dict(on_epoch=True)` already logs the same value.
  - **Fix:** Delete the list and `on_train_epoch_end` in both models.

- [x] **17. The README defaults table is wrong**
  ([README.md:77](README.md#L77))
  - It says `beta1` is 0.25 and `beta1_sym` is 2.5. The DNG config has 0.75 and 1.5. CSP differs again: `beta1_sym` 2 and `sample_steps` 500, not 100.

- [x] **18. No Slurm log folder in fresh copies**
  ([slurm/train.sbatch:9](slurm/train.sbatch#L9))
  - `logs/` is gitignored, and Slurm does not create the `--output` folder. On a new machine, the first job fails and writes no log.
  - **Fix:** Add `mkdir -p slurm/logs` to the usage comment.

- [x] **19. Trim the setuptools shim comment**
  ([symmbfn/model/symmbfn_train.py:1-4](symmbfn/model/symmbfn_train.py#L1-L4))
  - Make it one line. The history belongs in the commit message.

- [ ] **21. Misleading parameters and names in the BFN classes**
  ([bfn_dng.py](symmbfn/model/bfn/bfn_dng.py), [bfn_csp.py](symmbfn/model/bfn/bfn_csp.py); found 2026-12-14 while writing docstrings)
  - `smooth`, `pred_type` (constructor) and `inference` (`interdependency_modeling`) are never read.
  - ~~`segment_ids` defaults to `None`, but every method needs it: `t.index_select(0, None)` crashes.~~ *Done 2026-12-16: required in all methods.*
  - ~~`forward` returns the final coordinate and ks *predictions* under the names `mu_pos_final` and `mu_lattice_final`.~~ *Kept (decided 2026-12-16): the names hold the sample.*
  - `forward` is the sampler; `sample` would say so. It is what `self.bfn(...)` calls, so rename it together with those calls.
  - **Fix:** Drop the unused parameters in both `bfn_dng.py` and `bfn_csp.py`. Rename `forward` only together with its callers in `model.py`.

Left out as minor:
- `RecEval` passes a validity list that `process_one` ignores.
- `.squeeze()` in the samplers breaks for a 1-atom batch.
- `view(-1, 15, 13)` ignores `max_axes`/`max_syms`.
- ~~`load_model` raises `NameError` on `ckpt` when the model folder has no `.ckpt` file, not a clear error.~~ Fixed with finding 6.
