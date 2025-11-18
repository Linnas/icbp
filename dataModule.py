import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

import lightning as L  # pip install lightning

import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class MultiFMPatientCellDataset(Dataset):
    def __init__(
        self,
        fm_cfgs: dict,
        patient_ids,
        labels,
        sample_cells_per_patient: int = 512,
        replace_if_few: bool = True,
    ):
        """
        fm_cfgs: dict like config["embeddings"]
        patient_ids: array/list of patient IDs (strings)
        labels: array-like of shape [N_patients]
        """
        self.fm_cfgs = fm_cfgs
        self.patient_ids = list(patient_ids)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.sample_cells = sample_cells_per_patient
        self.replace_if_few = replace_if_few

        # Build a mapping from patient_id -> file_path for each FM
        self.fm_patient_files = {}
        for fm_name, cfg in fm_cfgs.items():
            dir_path = Path(cfg["path"])
            files = list(dir_path.glob("*.npy"))
            mapping = {f.stem: str(f) for f in files}
            self.fm_patient_files[fm_name] = mapping

            # Optional: check that all patients exist for this FM
            missing = [pid for pid in self.patient_ids if pid not in mapping]
            if missing:
                raise FileNotFoundError(
                    f"{fm_name}: missing {len(missing)} patients, "
                    f"example missing: {missing[:5]}"
                )

    def __len__(self):
        return len(self.patient_ids)

    def _load_and_sample_cells(self, fm_name: str, patient_id: str) -> torch.Tensor:
        cfg = self.fm_cfgs[fm_name]
        path = self.fm_patient_files[fm_name][patient_id]
        arr = np.load(path)  # [n_cells, dim] (or [dim] if only one cell)

        if arr.ndim == 1:
            arr = arr[None, :]  # [1, dim]

        n_cells, dim = arr.shape
        if dim != cfg["dim"]:
            raise ValueError(
                f"{fm_name} for {patient_id}: expected dim {cfg['dim']}, got {dim}"
            )

        if n_cells >= self.sample_cells:
            idx = np.random.choice(n_cells, self.sample_cells, replace=False)
        else:
            idx = np.random.choice(
                n_cells,
                self.sample_cells,
                replace=self.replace_if_few,
            )

        arr_sampled = arr[idx]  # [sample_cells, dim]
        return torch.from_numpy(arr_sampled.astype("float32"))

    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        label = self.labels[idx]

        fm_dict = {}
        for fm_name in self.fm_cfgs.keys():
            fm_dict[fm_name] = self._load_and_sample_cells(fm_name, patient_id)

        # fm_dict[fm_name]: [n_cells_sampled, dim]
        return fm_dict, label


class MultiFMPatientCellDataModule(L.LightningDataModule):
    def __init__(
        self,
        fm_cfgs: dict,
        patient_ids,
        labels,
        batch_size: int = 2,
        num_workers: int = 4,
        val_split: float = 0.15,
        test_split: float = 0.15,
        sample_cells_per_patient: int = 512,
        seed: int = 42,
    ):
        super().__init__()
        self.fm_cfgs = fm_cfgs
        self.patient_ids = np.array(patient_ids)
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split
        self.test_split = test_split
        self.sample_cells_per_patient = sample_cells_per_patient
        self.seed = seed

    def setup(self, stage=None):
        N = len(self.patient_ids)
        indices = torch.arange(N)
        g = torch.Generator().manual_seed(self.seed)
        perm = indices[torch.randperm(N, generator=g)]

        test_size = int(N * self.test_split)
        val_size = int(N * self.val_split)
        train_size = N - val_size - test_size

        train_idx = perm[:train_size]
        val_idx   = perm[train_size:train_size + val_size]
        test_idx  = perm[train_size + val_size:]

        def subset(ids, labels, idx):
            idx_np = idx.numpy()
            return ids[idx_np], labels[idx_np]

        train_ids, train_labels = subset(self.patient_ids, self.labels, train_idx)
        val_ids, val_labels     = subset(self.patient_ids, self.labels, val_idx)
        test_ids, test_labels   = subset(self.patient_ids, self.labels, test_idx)

        self.train_ds = MultiFMPatientCellDataset(
            self.fm_cfgs, train_ids, train_labels,
            sample_cells_per_patient=self.sample_cells_per_patient,
        )
        self.val_ds = MultiFMPatientCellDataset(
            self.fm_cfgs, val_ids, val_labels,
            sample_cells_per_patient=self.sample_cells_per_patient,
        )
        self.test_ds = MultiFMPatientCellDataset(
            self.fm_cfgs, test_ids, test_labels,
            sample_cells_per_patient=self.sample_cells_per_patient,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )