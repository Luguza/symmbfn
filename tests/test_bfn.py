from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from symmbfn.common.constants import NUM_AXIS_SYMMETRIES, NUM_SYMMETRY_AXES
from symmbfn.model.bfn.bfn_csp import bfn4CSP
from symmbfn.model.bfn.bfn_dng import bfn4DNG
from symmbfn.model.cspnet.cspnet import CSPNet, PropertyEmbedding

CPU = torch.device("cpu")
SEED = 0
NUM_ATOMS = torch.tensor([2, 3, 1])
SPACEGROUPS = torch.tensor([1, 225, 62])
NUM_CRYSTALS = len(NUM_ATOMS)
NUM_NODES = int(NUM_ATOMS.sum())
SEGMENT_IDS = torch.repeat_interleave(torch.arange(NUM_CRYSTALS), NUM_ATOMS)
TIMES = torch.tensor([[0.3], [0.00001], [0.9]])
SAMPLE_STEPS = 5
FORMATION_ENERGIES = torch.tensor([-2.0, -1.0, 0.0])
NUM_ATOM_TYPES = 100
REFERENCE_TOLERANCE = 1e-5

# Sums of the outputs of the code at the time this test was written (CPU, SEED).
CSP_LOSS_SUMS = (32.966286, 13170.238, 560.81219)
CSP_SAMPLE_SUMS = (7.7607598, -45.019268)
DNG_LOSS_SUMS = (74.314247, 113.03304, 13139.442, 418.09213)
DNG_SAMPLE_SUMS = (8.3052664, -21.742502)


def tiny_cspnet(
    pred_atom_type: bool, smooth: bool, property_conditioning: bool = False
) -> CSPNet:
    return CSPNet(
        hidden_dim=32,
        latent_dim=16,
        num_layers=2,
        num_atom_types=NUM_ATOM_TYPES,
        num_freqs=8,
        smooth=smooth,
        pred_atom_type=pred_atom_type,
        property_conditioning=property_conditioning,
    )


def build_csp() -> bfn4CSP:
    torch.manual_seed(SEED)
    return bfn4CSP(
        cspnet=tiny_cspnet(pred_atom_type=False, smooth=False),
        beta1_sym=2.0,
        device=CPU,
    )


def build_dng(property_conditioning: bool = False) -> bfn4DNG:
    torch.manual_seed(SEED)
    return bfn4DNG(
        cspnet=tiny_cspnet(
            pred_atom_type=True,
            smooth=True,
            property_conditioning=property_conditioning,
        ),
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


def sample(
    bfn: bfn4CSP | bfn4DNG,
    prop: torch.Tensor | None = None,
    **known: torch.Tensor | float,
):
    torch.manual_seed(SEED)
    with torch.no_grad():
        return bfn(
            n_nodes=NUM_NODES,
            num_atoms=NUM_ATOMS,
            num_crystals=NUM_CRYSTALS,
            spacegroup=SPACEGROUPS,
            prop=prop,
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
    atom_types = training_batch()["x"]
    coords, sampled_atom_types, ks, site_syms = sample(
        build_csp(), atom_types=atom_types
    )
    assert coords.shape == (NUM_NODES, 3)
    assert torch.equal(sampled_atom_types, atom_types)
    assert ks.shape == (NUM_CRYSTALS, 6)
    assert site_syms.shape == (NUM_NODES, NUM_SYMMETRY_AXES, NUM_AXIS_SYMMETRIES)
    assert_sums_match((coords, ks), CSP_SAMPLE_SUMS)


def test_dng_losses_match_reference():
    batch = training_batch()
    coord_loss, atom_type_loss, lattice_loss, sym_loss, _ = (
        build_dng().continuous_time_losses(TIMES, **batch)
    )
    assert coord_loss.shape == (NUM_NODES,)
    assert atom_type_loss.shape == (NUM_NODES,)
    assert lattice_loss.shape == (NUM_CRYSTALS,)
    assert sym_loss.shape == (NUM_NODES * NUM_SYMMETRY_AXES,)
    assert_sums_match(
        (coord_loss, atom_type_loss, lattice_loss, sym_loss), DNG_LOSS_SUMS
    )


def test_dng_sample_matches_reference():
    coords, atom_types, ks, site_syms = sample(build_dng())
    assert coords.shape == (NUM_NODES, 3)
    assert atom_types.shape == (NUM_NODES, NUM_ATOM_TYPES)
    assert ks.shape == (NUM_CRYSTALS, 6)
    assert site_syms.shape == (NUM_NODES, NUM_SYMMETRY_AXES, NUM_AXIS_SYMMETRIES)
    assert_sums_match((coords, ks), DNG_SAMPLE_SUMS)


def test_property_is_dropped_per_crystal_only_in_training():
    torch.manual_seed(SEED)
    embedding = PropertyEmbedding(dim=8, drop_probability=0.1)
    num_crystals = 10_000
    prop = torch.zeros(num_crystals)

    is_null = (embedding(prop, num_crystals) == embedding.null_embedding).all(dim=1)
    assert is_null.float().mean().item() == pytest.approx(0.1, abs=0.01)

    embedding.eval()
    is_null = (embedding(prop, num_crystals) == embedding.null_embedding).all(dim=1)
    assert not is_null.any()


def test_property_losses_train_the_property_embedding():
    bfn = build_dng(property_conditioning=True)
    *losses, _ = bfn.continuous_time_losses(
        TIMES, **training_batch(), prop=FORMATION_ENERGIES
    )
    sum(loss.sum() for loss in losses).backward()
    assert bfn.cspnet.property_embedding.mlp[0].weight.grad.abs().sum() > 0


def test_zero_guidance_weight_matches_sampling_without_property():
    bfn = build_dng(property_conditioning=True).eval()
    unguided = sample(bfn, prop=FORMATION_ENERGIES, guidance_weight=0.0)
    without_property = sample(bfn, prop=None)
    for actual, expected in zip(unguided, without_property):
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


def test_guidance_extrapolates_log_probabilities():
    conditional = torch.tensor([[0.8, 0.2, 0.0]])
    unconditional = torch.tensor([[0.5, 0.5, 0.0]])
    guided = bfn4DNG.guide_probabilities(
        conditional, unconditional, guidance_weight=2.0
    )
    # p_cond^2 / p_uncond = (1.28, 0.08, 0), normalised.
    torch.testing.assert_close(guided, torch.tensor([[16 / 17, 1 / 17, 0.0]]))


def test_guided_sample_is_finite():
    bfn = build_dng(property_conditioning=True).eval()
    coords, _, ks, _ = sample(bfn, prop=FORMATION_ENERGIES, guidance_weight=3.0)
    assert coords.isfinite().all()
    assert ks.isfinite().all()
