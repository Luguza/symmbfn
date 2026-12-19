"""Add M3GNet formation energies to a CSV of crystal structures.

Runs in the `symmbfn-postprocessing` environment (env_postprocessing.yml),
not in `symmbfn`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from matgl import load_model
from matgl.models import M3GNet
from pymatgen.core import Structure
from tqdm import tqdm

CHECKPOINT = "materialyze/M3GNet-Eform-MP-2019.4.1"
CHECKPOINT_REVISION = "55f26389b987fe62674421464e8a49ae27b257ec"
CIF_COLUMN = "cif"
FORMATION_ENERGY_COLUMN = "formation_energy_m3gnet"


def load_formation_energy_model() -> M3GNet:
    """Return the pretrained M3GNet in evaluation mode."""
    model: M3GNet = load_model(CHECKPOINT, revision=CHECKPOINT_REVISION)
    return model.eval()


def predict_formation_energy(model: M3GNet, cif: str) -> float:
    """Return the formation energy of one CIF string in eV/atom."""
    structure = Structure.from_str(cif, fmt="cif")
    prediction = model.predict_structure(structure)
    assert isinstance(prediction, torch.Tensor)
    return prediction.item()


def add_formation_energies(input_path: Path, output_path: Path) -> None:
    """Copy the input CSV to output_path with a formation energy column in eV/atom."""
    with open(input_path, newline="") as input_file:
        reader = csv.DictReader(input_file)
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    if FORMATION_ENERGY_COLUMN not in columns:
        columns.append(FORMATION_ENERGY_COLUMN)

    model = load_formation_energy_model()
    for row in tqdm(rows, desc=input_path.name):
        formation_energy = predict_formation_energy(model, row[CIF_COLUMN])
        row[FORMATION_ENERGY_COLUMN] = str(formation_energy)

    with open(output_path, "w", newline="") as output_file:
        writer = csv.DictWriter(output_file, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    args = parser.parse_args()

    add_formation_energies(args.input_path, args.output_path)
