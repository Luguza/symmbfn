# Adapted from github.com/jiaor17/DiffCSP, scripts/eval_utils.py.

from __future__ import annotations

import itertools
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import numpy as np
import numpy.typing as npt
import smact
import torch
from hydra import initialize_config_dir
from hydra.experimental import compose
from pymatgen.core.structure import Structure
from pytorch_lightning import seed_everything as seed_everything  # re-export
from scipy.spatial.distance import cdist, pdist
from smact.screening import pauling_test

sys.path.append(".")


from symmbfn.common.constants import CompScalerMeans, CompScalerStds
from symmbfn.common.data_utils import StandardScaler, chemical_symbols
from symmbfn.common.utils import load_envs

if TYPE_CHECKING:
    from symmbfn.scripts.compute_metrics import Crystal

DEFAULT_SEED = 42

CompScaler = StandardScaler(
    means=np.array(CompScalerMeans),
    stds=np.array(CompScalerStds),
    replace_nan_token=0.0,
)

import os


def lattices_to_params_shape(lattices: torch.Tensor):

    lengths = torch.sqrt(torch.sum(lattices**2, dim=-1))
    angles = torch.zeros_like(lengths)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        angles[..., i] = torch.clamp(
            torch.sum(lattices[..., j, :] * lattices[..., k, :], dim=-1)
            / (lengths[..., j] * lengths[..., k]),
            -1.0,
            1.0,
        )
    angles = torch.arccos(angles) * 180.0 / np.pi

    return lengths, angles


def load_data(file_path: str):
    if file_path[-3:] == "npy":
        data = np.load(file_path, allow_pickle=True).item()
        for k, v in data.items():
            if k == "input_data_batch":
                for k1, v1 in data[k].items():
                    data[k][k1] = torch.from_numpy(v1)
            else:
                data[k] = torch.from_numpy(v).unsqueeze(0)
    else:
        data = torch.load(file_path, map_location="cpu")
    return data


def load_config(model_path: str | Path):
    load_envs()  # hparams.yaml resolves ${oc.env:...} paths
    with initialize_config_dir(str(model_path)):
        cfg = compose(config_name="hparams")
    return cfg


def load_model(model_path: Path, load_data: bool = False, testing: bool = True):
    load_envs()  # hparams.yaml resolves ${oc.env:...} paths
    with initialize_config_dir(str(model_path)):
        cfg = compose(config_name="hparams")
        model = hydra.utils.instantiate(
            cfg.model,
            optim=cfg.optim,
            data=cfg.data,
            logging=cfg.logging,
            _recursive_=False,
        )
        # ModelCheckpoint keeps last.ckpt plus the top-1 checkpoint by val_loss.
        best_ckpts = [ck for ck in model_path.glob("*.ckpt") if "last" not in ck.name]
        if len(best_ckpts) != 1:
            raise FileNotFoundError(
                f"Expected one best checkpoint in {model_path}, found {best_ckpts}"
            )
        ckpt = str(best_ckpts[0])
        hparams = os.path.join(model_path, "hparams.yaml")
        print(ckpt)
        model = model.load_from_checkpoint(ckpt, hparams_file=hparams, strict=False)
        try:
            model.lattice_scaler = torch.load(model_path / "lattice_scaler.pt")
            model.scaler = torch.load(model_path / "prop_scaler.pt")
        except:
            pass

        if load_data:
            datamodule = hydra.utils.instantiate(
                cfg.data.datamodule, _recursive_=False, scaler_path=model_path
            )
            if testing:
                datamodule.setup("test")
                test_loader = datamodule.test_dataloader()[0]
            else:
                datamodule.setup()
                train_loader = datamodule.train_dataloader(shuffle=False)
                val_loader = datamodule.val_dataloader()[0]
                test_loader = (train_loader, val_loader)
        else:
            test_loader = None

    return model, test_loader, cfg


def get_crystals_list(
    frac_coords: torch.Tensor,
    atom_types: torch.Tensor,
    syms: torch.Tensor,
    ks: torch.Tensor,
    spacegroups: torch.Tensor,
    num_atoms: torch.Tensor,
):
    """
    args:
        frac_coords: (num_atoms, 3)
        atom_types: (num_atoms)
        lengths: (num_crystals)
        angles: (num_crystals)
        num_atoms: (num_crystals)
    """
    # assert frac_coords.size(0) == atom_types.size(0) == num_atoms.sum()
    # assert lengths.size(0) == angles.size(0) == num_atoms.size(0)

    start_idx = 0
    crystal_array_list = []

    for batch_idx, num_atom in enumerate(num_atoms.tolist()):
        cur_frac_coords = frac_coords.narrow(0, start_idx, num_atom)
        cur_atom_types = atom_types.narrow(0, start_idx, num_atom)
        cur_syms = syms.narrow(0, start_idx, num_atom)
        cur_spacegroup = spacegroups[batch_idx]
        cur_ks = ks[batch_idx]

        crystal_array_list.append(
            {
                "frac_coords": cur_frac_coords.detach().cpu(),
                "atom_types": cur_atom_types.detach().cpu(),  # .astype('int32'),
                "syms": cur_syms.detach().cpu(),
                "ks": cur_ks.detach().cpu(),
                "spacegroup": cur_spacegroup.detach().cpu(),
            }
        )
        start_idx = start_idx + num_atom
    return crystal_array_list


def get_data_crystals_list(
    frac_coords: torch.Tensor,
    atom_types: torch.Tensor,
    lengths: torch.Tensor,
    angles: torch.Tensor,
    num_atoms: torch.Tensor,
):
    """
    args:
        frac_coords: (num_atoms, 3)
        atom_types: (num_atoms)
        lengths: (num_crystals)
        angles: (num_crystals)
        num_atoms: (num_crystals)
    """
    assert frac_coords.size(0) == atom_types.size(0) == num_atoms.sum()
    assert lengths.size(0) == angles.size(0) == num_atoms.size(0)

    start_idx = 0
    crystal_array_list = []
    for batch_idx, num_atom in enumerate(num_atoms.tolist()):
        cur_frac_coords = frac_coords.narrow(0, start_idx, num_atom)
        cur_atom_types = atom_types.narrow(0, start_idx, num_atom)
        cur_lengths = lengths[batch_idx]
        cur_angles = angles[batch_idx]

        crystal_array_list.append(
            {
                "frac_coords": cur_frac_coords.detach().cpu().numpy(),
                "atom_types": cur_atom_types.detach().cpu().numpy(),
                "lengths": cur_lengths.detach().cpu().numpy(),
                "angles": cur_angles.detach().cpu().numpy(),
            }
        )
        start_idx = start_idx + num_atom
    return crystal_array_list


def smact_validity(
    comp: Sequence[int],
    count: Sequence[int],
    use_pauling_test: bool = True,
    include_alloys: bool = True,
):
    elem_symbols = tuple([chemical_symbols[elem] for elem in comp])
    space = smact.element_dictionary(elem_symbols)
    smact_elems = [e[1] for e in space.items()]
    electronegs = [e.pauling_eneg for e in smact_elems]
    ox_combos = [e.oxidation_states for e in smact_elems]
    if len(set(elem_symbols)) == 1:
        return True
    if include_alloys:
        is_metal_list = [elem_s in smact.metals for elem_s in elem_symbols]
        if all(is_metal_list):
            return True

    threshold = np.max(count)
    compositions = []
    # if len(list(itertools.product(*ox_combos))) > 1e5:
    #     return False
    oxn = 1
    for oxc in ox_combos:
        oxn *= len(oxc)
    if oxn > 1e7:
        return False
    for ox_states in itertools.product(*ox_combos):
        stoichs = [(c,) for c in count]
        # Test for charge balance
        cn_e, cn_r = smact.neutral_ratios(
            ox_states, stoichs=stoichs, threshold=threshold
        )
        # Electronegativity test
        if cn_e:
            if use_pauling_test:
                try:
                    electroneg_OK = pauling_test(ox_states, electronegs)
                except TypeError:
                    # if no electronegativity data, assume it is okay
                    electroneg_OK = True
            else:
                electroneg_OK = True
            if electroneg_OK:
                return True
    return False


def structure_validity(crystal: Structure, cutoff: float = 0.5):
    dist_mat = crystal.distance_matrix
    # Pad diagonal with a large number
    dist_mat = dist_mat + np.diag(np.ones(dist_mat.shape[0]) * (cutoff + 10.0))
    if dist_mat.min() < cutoff or crystal.volume < 0.1:
        return False
    else:
        return True


def get_fp_pdist(fp_array: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]]):
    if isinstance(fp_array, list):
        fp_array = np.array(fp_array)
    fp_pdists = pdist(fp_array)
    return fp_pdists.mean()


def filter_fps(
    struc_fps: Sequence[npt.NDArray[np.float64] | None],
    comp_fps: Sequence[list[float] | None],
):
    assert len(struc_fps) == len(comp_fps)

    filtered_struc_fps, filtered_comp_fps = [], []

    for struc_fp, comp_fp in zip(struc_fps, comp_fps):
        if struc_fp is not None and comp_fp is not None:
            filtered_struc_fps.append(struc_fp)
            filtered_comp_fps.append(comp_fp)
    return filtered_struc_fps, filtered_comp_fps


def compute_cov(
    crys: Sequence[Crystal],
    gt_crys: Sequence[Crystal],
    struc_cutoff: float,
    comp_cutoff: float,
    num_gen_crystals: int | None = None,
):
    struc_fps = [c.struct_fp for c in crys]
    comp_fps = [c.comp_fp for c in crys]
    gt_struc_fps = [c.struct_fp for c in gt_crys]
    gt_comp_fps = [c.comp_fp for c in gt_crys]

    assert len(struc_fps) == len(comp_fps)
    assert len(gt_struc_fps) == len(gt_comp_fps)

    # Use number of crystal before filtering to compute COV
    if num_gen_crystals is None:
        num_gen_crystals = len(struc_fps)

    struc_fps, comp_fps = filter_fps(struc_fps, comp_fps)

    comp_fps = CompScaler.transform(comp_fps)
    gt_comp_fps = CompScaler.transform(gt_comp_fps)

    struc_fps = np.array(struc_fps)
    gt_struc_fps = np.array(gt_struc_fps)
    comp_fps = np.array(comp_fps)
    gt_comp_fps = np.array(gt_comp_fps)

    struc_pdist = cdist(struc_fps, gt_struc_fps)
    comp_pdist = cdist(comp_fps, gt_comp_fps)

    struc_recall_dist = struc_pdist.min(axis=0)
    struc_precision_dist = struc_pdist.min(axis=1)
    comp_recall_dist = comp_pdist.min(axis=0)
    comp_precision_dist = comp_pdist.min(axis=1)

    cov_recall = np.mean(
        np.logical_and(
            struc_recall_dist <= struc_cutoff, comp_recall_dist <= comp_cutoff
        )
    )
    cov_precision = (
        np.sum(
            np.logical_and(
                struc_precision_dist <= struc_cutoff, comp_precision_dist <= comp_cutoff
            )
        )
        / num_gen_crystals
    )

    metrics_dict = {
        "cov_recall": cov_recall,
        "cov_precision": cov_precision,
        "amsd_recall": np.mean(struc_recall_dist),
        "amsd_precision": np.mean(struc_precision_dist),
        "amcd_recall": np.mean(comp_recall_dist),
        "amcd_precision": np.mean(comp_precision_dist),
    }

    combined_dist_dict = {
        "struc_recall_dist": struc_recall_dist.tolist(),
        "struc_precision_dist": struc_precision_dist.tolist(),
        "comp_recall_dist": comp_recall_dist.tolist(),
        "comp_precision_dist": comp_precision_dist.tolist(),
    }

    return metrics_dict, combined_dist_dict
