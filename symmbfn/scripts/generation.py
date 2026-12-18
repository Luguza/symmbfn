# Adapted from github.com/jiaor17/DiffCSP, scripts/generation.py.

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from symmbfn.model.model import CrystalDNG
from symmbfn.scripts.eval_utils import (
    DEFAULT_SEED,
    load_model,
    seed_everything,
)

warnings.filterwarnings("ignore")


def gen_crystals(
    loader: DataLoader,
    model: CrystalDNG,
    target_property: float | None,
    guidance_weight: float,
):

    frac_coords = []
    num_atoms = []
    atom_types = []
    ks = []
    syms = []
    spacegroups = []
    input_data_list = []
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            start = time.time()
            spacegroups.append(batch.spacegroup)
            if torch.cuda.is_available():
                batch.cuda()
            outputs, traj = model(batch, target_property, guidance_weight)
            print(time.time() - start)
            # new_frac_coords, new_num_atoms, new_atom_types, new_site_symm = modify_frac_coords_one(, , , 225)

            frac_coords.append(outputs["frac_coords"].detach().cpu())
            num_atoms.append(outputs["num_atoms"].detach().cpu())
            atom_types.append(outputs["atom_types"].detach().cpu())
            syms.append(outputs["syms"].detach().cpu())
            ks.append(outputs["ks"].detach().cpu())
            # if idx > 3:
            #    break

        spacegroups = torch.cat(spacegroups, dim=0)
        frac_coords = torch.cat(frac_coords, dim=0)
        num_atoms = torch.cat(num_atoms, dim=0)
        atom_types = torch.cat(atom_types, dim=0)
        syms = torch.cat(syms, dim=0)
        ks = torch.cat(ks, dim=0)

    return (frac_coords, atom_types, syms, ks, num_atoms, spacegroups)


class GenDataset(Dataset):
    def __init__(self, dataset: str, total_num: int, dist_path: str):
        super().__init__()
        self.total_num = total_num
        dist = torch.load(dist_path)
        self.spacegroup_distribution = dist["spacegroups"]
        self.num_atom_distribution = dist["spacegroup_to_num"]
        self.spacegroups = np.random.choice(
            len(self.spacegroup_distribution), total_num, p=self.spacegroup_distribution
        )
        self.num_atoms = []
        for i in range(0, total_num):
            self.num_atoms.append(
                np.random.choice(
                    len(self.num_atom_distribution[self.spacegroups[i]]),
                    1,
                    p=self.num_atom_distribution[self.spacegroups[i]],
                )[0]
            )
        self.is_carbon = dataset == "carbon_24"

    def __len__(self) -> int:
        return self.total_num

    def __getitem__(self, index: int):
        num_atom = self.num_atoms[index]
        # num_atom = 2
        data = Data(
            num_atoms=torch.LongTensor([num_atom]),
            num_nodes=num_atom,
            spacegroup=torch.LongTensor([self.spacegroups[index]]),
        )
        # if self.is_carbon:
        #    data.atom_types = torch.LongTensor([6] * num_atom)
        return data


def main(
    model_path: str,
    dist_path: str,
    n_samples: int,
    target_property: float | None,
    guidance_weight: float,
):

    model_Path = Path(model_path)
    model, test_loader, cfg = load_model(
        model_Path,
        load_data=False,
    )
    model.eval()
    if torch.cuda.is_available():
        model.to("cuda")

    print("Evaluate the model.")

    test_set = GenDataset("mp_20", n_samples, dist_path)
    test_loader = DataLoader(test_set, batch_size=256)

    start_time = time.time()
    (frac_coords, atom_types, syms, ks, num_atoms, spacegroups) = gen_crystals(
        test_loader, model, target_property, guidance_weight
    )

    # if args.label == '':
    gen_out_name = "eval_gen.pt"
    # else:
    #    gen_out_name = f'eval_gen_{args.label}.pt'

    torch.save(
        {
            "eval_setting": "mp_20",
            "frac_coords": frac_coords,
            "num_atoms": num_atoms,
            "atom_types": atom_types,
            "syms": syms,
            "ks": ks,
            "spacegroups": spacegroups,
        },
        str(model_path + "/" + gen_out_name),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--n_samples", required=True)
    parser.add_argument("--dist_path", required=True)
    parser.add_argument("--target_property", type=float, default=None)
    parser.add_argument("--guidance_weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    subfolders = [entry.name for entry in os.scandir(args.model_path) if entry.is_dir()]
    print(subfolders)
    for folder in subfolders:
        model_path = os.path.join(args.model_path, folder)
        print(model_path)
        seed_everything(args.seed)
        main(
            model_path,
            args.dist_path,
            int(args.n_samples),
            args.target_property,
            args.guidance_weight,
        )
