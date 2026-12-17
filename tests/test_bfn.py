from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from symmbfn.common.constants import NUM_AXIS_SYMMETRIES, NUM_SYMMETRY_AXES
from symmbfn.model.bfn.bfn_csp import bfn4CSP
from symmbfn.model.bfn.bfn_dng import bfn4DNG
from symmbfn.model.cspnet.cspnet import CSPNet

CPU = torch.device("cpu")
SEED = 0
NUM_ATOMS = torch.tensor([2, 3, 1])
SPACEGROUPS = torch.tensor([1, 225, 62])
NUM_CRYSTALS = len(NUM_ATOMS)
NUM_NODES = int(NUM_ATOMS.sum())
SEGMENT_IDS = torch.repeat_interleave(torch.arange(NUM_CRYSTALS), NUM_ATOMS)
TIMES = torch.tensor([[0.3], [0.00001], [0.9]])
SAMPLE_STEPS = 5
NUM_ATOM_TYPES = 100
REFERENCE_TOLERANCE = 1e-5

# Sums of the outputs of the code at the time this test was written (CPU, SEED).
CSP_LOSS_SUMS = (32.966286, 13170.238, 560.81219)
CSP_SAMPLE_SUMS = (7.7607598, -45.019268)
DNG_LOSS_SUMS = (74.314247, 113.03304, 13139.442, 418.09213)
DNG_SAMPLE_SUMS = (8.3052664, -21.742502)


def tiny_cspnet(pred_atom_type: bool, smooth: bool) -> CSPNet:
    return CSPNet(
        hidden_dim=32,
        latent_dim=16,
        num_layers=2,
        num_atom_types=NUM_ATOM_TYPES,
        num_freqs=8,
        smooth=smooth,
        pred_atom_type=pred_atom_type,
    )


def build_csp() -> bfn4CSP:
    torch.manual_seed(SEED)
    return bfn4CSP(
        cspnet=tiny_cspnet(pred_atom_type=False, smooth=False),
        beta1_sym=2.0,
        device=CPU,
    )


def build_dng() -> bfn4DNG:
    torch.manual_seed(SEED)
    return bfn4DNG(
        cspnet=tiny_cspnet(pred_atom_type=True, smooth=True),
        beta1=0.75,
        beta1_sym=1.5,
        device=CPU,
    )


def training_batch() -> dict[str, torch.Tensor]:
    torch.manual_seed(SEED)
    return {
        "x": torch.randint(1, NUM_ATOM_TYPES, (NUM_NODES,)),
        "pos": torch.rand(NUM_NODES, 3),
        "ks": torch.randn(NUM_CRYSTALS, 6),
        "num_atoms": NUM_ATOMS,
        "spacegroup": SPACEGROUPS,
        "site_syms": F.one_hot(
            torch.randint(0, NUM_AXIS_SYMMETRIES, (NUM_NODES, NUM_SYMMETRY_AXES)),
            NUM_AXIS_SYMMETRIES,
        ).float(),
        "segment_ids": SEGMENT_IDS,
    }


def sample(bfn: bfn4CSP | bfn4DNG, **known: torch.Tensor):
    torch.manual_seed(SEED)
    with torch.no_grad():
        return bfn(
            n_nodes=NUM_NODES,
            num_atoms=NUM_ATOMS,
            num_crystals=NUM_CRYSTALS,
            spacegroup=SPACEGROUPS,
            prop=None,
            segment_ids=SEGMENT_IDS,
            sample_steps=SAMPLE_STEPS,
            **known,
        )[-1]


def assert_sums_match(tensors: tuple[torch.Tensor, ...], reference: tuple):
    sums = tuple(tensor.float().sum().item() for tensor in tensors)
    assert sums == pytest.approx(reference, rel=REFERENCE_TOLERANCE)


def test_csp_losses_match_reference():
    batch = training_batch()
    coord_loss, lattice_loss, sym_loss, _ = build_csp().continuous_time_losses(
        TIMES, **batch
    )
    assert coord_loss.shape == (NUM_NODES,)
    assert lattice_loss.shape == (NUM_CRYSTALS,)
    assert sym_loss.shape == (NUM_NODES * NUM_SYMMETRY_AXES,)
    assert_sums_match((coord_loss, lattice_loss, sym_loss), CSP_LOSS_SUMS)


def test_csp_sample_matches_reference():
    types = training_batch()["x"]
    coords, sampled_types, ks, site_syms = sample(build_csp(), types=types)
    assert coords.shape == (NUM_NODES, 3)
    assert torch.equal(sampled_types, types)
    assert ks.shape == (NUM_CRYSTALS, 6)
    assert site_syms.shape == (NUM_NODES, NUM_SYMMETRY_AXES, NUM_AXIS_SYMMETRIES)
    assert_sums_match((coords, ks), CSP_SAMPLE_SUMS)


def test_dng_losses_match_reference():
    batch = training_batch()
    coord_loss, type_loss, lattice_loss, sym_loss, _ = (
        build_dng().continuous_time_losses(TIMES, **batch)
    )
    assert coord_loss.shape == (NUM_NODES,)
    assert type_loss.shape == (NUM_NODES,)
    assert lattice_loss.shape == (NUM_CRYSTALS,)
    assert sym_loss.shape == (NUM_NODES * NUM_SYMMETRY_AXES,)
    assert_sums_match((coord_loss, type_loss, lattice_loss, sym_loss), DNG_LOSS_SUMS)


def test_dng_sample_matches_reference():
    coords, types, ks, site_syms = sample(build_dng())
    assert coords.shape == (NUM_NODES, 3)
    assert types.shape == (NUM_NODES, NUM_ATOM_TYPES)
    assert ks.shape == (NUM_CRYSTALS, 6)
    assert site_syms.shape == (NUM_NODES, NUM_SYMMETRY_AXES, NUM_AXIS_SYMMETRIES)
    assert_sums_match((coords, ks), DNG_SAMPLE_SUMS)
