from __future__ import annotations

import hydra
import pytorch_lightning as pl
import torch
from torch_geometric.data import Batch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Adapted from github.com/jiaor17/DiffCSP, diffcsp/pl_modules/model.py.
class BaseModule(pl.LightningModule):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__()
        # populate self.hparams with args and kwargs automagically!
        self.save_hyperparameters()
        if hasattr(self.hparams, "model"):
            self._data = self.hparams.data
            self._hparams = self.hparams.model

    def configure_optimizers(self):
        opt = hydra.utils.instantiate(
            self.hparams.optim.optimizer, params=self.parameters(), _convert_="partial"
        )
        if not self.hparams.optim.use_lr_scheduler:
            return [opt]
        scheduler = hydra.utils.instantiate(
            self.hparams.optim.lr_scheduler, optimizer=opt
        )
        return {"optimizer": opt, "lr_scheduler": scheduler, "monitor": "val_loss"}


class CrystalDNG(BaseModule):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)

        # self.cfg = config
        # [ time, h_t, pos_t, edge_index]
        # self.logger.log_hyperparams(self.cfg.todict())
        self.cost_coord = self.hparams.cost_coord
        self.cost_atom_type = self.hparams.cost_atom_type
        self.cost_lattice = self.hparams.cost_lattice
        self.cost_sym = self.hparams.cost_sym
        self.val_repeats = self.hparams.val_repeats

        self.bfn = hydra.utils.instantiate(self.hparams.bfn)

    def forward(
        self,
        data: Batch,
        target_property: float | None = None,
        guidance_weight: float = 1.0,
    ):
        """Sample one crystal per entry of the batch.

        Args:
            data: Batch with the space group and atom count of each crystal.
            target_property: Property value for every crystal, or None for no
                property.
            guidance_weight: Classifier-free guidance weight; 1 is plain conditioning.

        Returns:
            The sampled variables by name, and the raw output of the BFN.
        """
        outputs = {}
        segment_ids = data.batch
        num_atoms = data.num_atoms
        num_crystals = num_atoms.size(0)
        prop = None
        if target_property is not None:
            prop = torch.full(
                (num_crystals,), target_property, device=data.batch.device
            )
        spacegroup = data.spacegroup
        n_nodes = data.batch.shape[0]
        theta_chain = self.bfn(
            n_nodes=n_nodes,
            num_atoms=num_atoms,
            num_crystals=num_crystals,
            segment_ids=segment_ids,
            spacegroup=spacegroup,
            prop=prop,
            guidance_weight=guidance_weight,
        )
        outputs["num_atoms"] = num_atoms
        outputs["frac_coords"], h, lattices, syms = theta_chain[-1]
        outputs["atom_types"] = torch.argmax(h, dim=1)
        outputs["ks"] = lattices
        outputs["syms"] = syms

        return outputs, theta_chain

    def training_step(self, data: Batch, batch_idx: int):

        segment_ids = data.batch
        frac_coords = data.asym_coords
        lengths = data.lengths
        angles = data.angles
        num_atoms = data.asym_num_atoms
        atom_types = data.asym_species
        num_crystals = num_atoms.size(0)
        spacegroup = data.spacegroup
        site_syms = data.site_syms
        ks = data.ks
        prop = data.prop

        # different time for all crystals
        t = torch.rand(
            [num_crystals, 1], dtype=frac_coords.dtype, device=atom_types.device
        )

        pos_loss, atom_type_loss, lattice_loss, sym_loss, _ = (
            self.bfn.continuous_time_losses(
                t,
                x=atom_types,
                pos=frac_coords,
                ks=ks,
                num_atoms=num_atoms,
                spacegroup=spacegroup,
                site_syms=site_syms,
                segment_ids=segment_ids,
                prop=prop,
            )
        )
        sym_loss = torch.mean(sym_loss)
        pos_loss = torch.mean(pos_loss)
        atom_type_loss = torch.mean(atom_type_loss)
        lattice_loss = torch.mean(lattice_loss)
        loss = (
            self.cost_coord * pos_loss
            + self.cost_atom_type * atom_type_loss
            + self.cost_lattice * lattice_loss
            + self.cost_sym * sym_loss
        )

        log_dict = {
            "loss": loss,
            "lattice_loss": lattice_loss,
            "coord_loss": pos_loss,
            "atom_type_loss": atom_type_loss,
            "sym_loss": sym_loss,
        }

        self.log_dict(
            log_dict,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    @torch.no_grad()
    def validation_step(self, batch: Batch, batch_idx: int):
        atom_types, frac_coords, lengths, angles, segment_ids = (
            batch.asym_species,  # [n_nodes, n_features]
            batch.asym_coords,  # [n_nodes, 3]
            batch.lengths,
            batch.angles,
            batch.batch,  # [n_nodes]
        )

        spacegroup = batch.spacegroup
        site_syms = batch.site_syms
        ks = batch.ks
        prop = batch.prop
        num_atoms = batch.asym_num_atoms
        num_crystals = num_atoms.size(0)

        batch_pos_loss = torch.tensor([], device=DEVICE)
        batch_atom_type_loss = torch.tensor([], device=DEVICE)
        batch_lattice_loss = torch.tensor([], device=DEVICE)
        batch_sym_loss = torch.tensor([], device=DEVICE)

        for _ in range(self.val_repeats):
            t = torch.rand(
                [num_crystals, 1], dtype=frac_coords.dtype, device=atom_types.device
            )
            pos_loss, atom_type_loss, lattice_loss, sym_loss, _ = (
                self.bfn.continuous_time_losses(
                    t,
                    x=atom_types,
                    pos=frac_coords,
                    ks=ks,
                    num_atoms=num_atoms,
                    spacegroup=spacegroup,
                    site_syms=site_syms,
                    segment_ids=segment_ids,
                    prop=prop,
                )
            )
            batch_pos_loss = torch.cat((batch_pos_loss, pos_loss))
            batch_atom_type_loss = torch.cat((batch_atom_type_loss, atom_type_loss))
            batch_lattice_loss = torch.cat((batch_lattice_loss, lattice_loss))
            batch_sym_loss = torch.cat((batch_sym_loss, sym_loss))

        pos_loss = torch.mean(batch_pos_loss)
        atom_type_loss = torch.mean(batch_atom_type_loss)
        lattice_loss = torch.mean(batch_lattice_loss)
        sym_loss = torch.mean(batch_sym_loss)
        loss = (
            self.cost_coord * pos_loss
            + self.cost_atom_type * atom_type_loss
            + self.cost_lattice * lattice_loss
            + self.cost_sym * sym_loss
        )

        log_dict = {
            "val_loss": loss,
            "val_lattice_loss": lattice_loss,
            "val_coord_loss": pos_loss,
            "val_atom_type_loss": atom_type_loss,
            "val_sym_loss": sym_loss,
        }
        self.log_dict(
            log_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        return loss


class CrystalCSP(BaseModule):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)

        # self.logger.log_hyperparams(self.cfg.todict())
        self.cost_coord = self.hparams.cost_coord
        self.cost_lattice = self.hparams.cost_lattice
        self.cost_sym = self.hparams.cost_sym
        self.val_repeats = self.hparams.val_repeats

        self.bfn = hydra.utils.instantiate(self.hparams.bfn)

    def forward(self, data: Batch):
        outputs = {}
        segment_ids = data.batch
        num_atoms = data.asym_num_atoms
        num_crystals = num_atoms.size(0)
        prop = data.prop
        spacegroup = data.spacegroup
        n_nodes = data.batch.shape[0]
        theta_chain = self.bfn(
            n_nodes=n_nodes,
            num_atoms=num_atoms,
            num_crystals=num_crystals,
            segment_ids=segment_ids,
            spacegroup=spacegroup,
            atom_types=data.asym_species,
            prop=prop,
        )
        outputs["num_atoms"] = num_atoms
        outputs["frac_coords"], h, lattices, syms = theta_chain[-1]
        outputs["atom_types"] = data.asym_species
        outputs["ks"] = lattices
        outputs["syms"] = syms

        return outputs, theta_chain

    def training_step(self, data: Batch, batch_idx: int):

        segment_ids = data.batch
        frac_coords = data.asym_coords
        lengths = data.lengths
        angles = data.angles
        num_atoms = data.asym_num_atoms
        atom_types = data.asym_species
        num_crystals = num_atoms.size(0)
        spacegroup = data.spacegroup
        site_syms = data.site_syms
        ks = data.ks
        prop = data.prop

        # different time for all crystals
        t = torch.rand(
            [num_crystals, 1], dtype=frac_coords.dtype, device=atom_types.device
        )

        pos_loss, lattice_loss, sym_loss, _ = self.bfn.continuous_time_losses(
            t,
            x=atom_types,
            pos=frac_coords,
            ks=ks,
            num_atoms=num_atoms,
            spacegroup=spacegroup,
            site_syms=site_syms,
            segment_ids=segment_ids,
            prop=prop,
        )
        sym_loss = torch.mean(sym_loss)
        pos_loss = torch.mean(pos_loss)
        lattice_loss = torch.mean(lattice_loss)
        loss = (
            self.cost_coord * pos_loss
            + self.cost_lattice * lattice_loss
            + self.cost_sym * sym_loss
        )

        log_dict = {
            "loss": loss,
            "lattice_loss": lattice_loss,
            "coord_loss": pos_loss,
            "sym_loss": sym_loss,
        }

        self.log_dict(
            log_dict,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    @torch.no_grad()
    def validation_step(self, batch: Batch, batch_idx: int):
        atom_types, frac_coords, lengths, angles, segment_ids = (
            batch.asym_species,  # [n_nodes, n_features]
            batch.asym_coords,  # [n_nodes, 3]
            batch.lengths,
            batch.angles,
            batch.batch,  # [n_nodes]
        )

        spacegroup = batch.spacegroup
        site_syms = batch.site_syms
        ks = batch.ks
        prop = batch.prop
        num_atoms = batch.asym_num_atoms
        num_crystals = num_atoms.size(0)

        batch_pos_loss = torch.tensor([], device=DEVICE)
        batch_lattice_loss = torch.tensor([], device=DEVICE)
        batch_sym_loss = torch.tensor([], device=DEVICE)

        for _ in range(self.val_repeats):
            t = torch.rand(
                [num_crystals, 1], dtype=frac_coords.dtype, device=atom_types.device
            )
            pos_loss, lattice_loss, sym_loss, _ = self.bfn.continuous_time_losses(
                t,
                x=atom_types,
                pos=frac_coords,
                ks=ks,
                num_atoms=num_atoms,
                spacegroup=spacegroup,
                site_syms=site_syms,
                segment_ids=segment_ids,
                prop=prop,
            )
            batch_pos_loss = torch.cat((batch_pos_loss, pos_loss))
            batch_lattice_loss = torch.cat((batch_lattice_loss, lattice_loss))
            batch_sym_loss = torch.cat((batch_sym_loss, sym_loss))

        pos_loss = torch.mean(batch_pos_loss)
        lattice_loss = torch.mean(batch_lattice_loss)
        sym_loss = torch.mean(batch_sym_loss)
        loss = (
            self.cost_coord * pos_loss
            + self.cost_lattice * lattice_loss
            + self.cost_sym * sym_loss
        )

        log_dict = {
            "val_loss": loss,
            "val_lattice_loss": lattice_loss,
            "val_coord_loss": pos_loss,
            "val_sym_loss": sym_loss,
        }
        self.log_dict(
            log_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        return loss
