import numpy as np
import lightning as L
import torch

from utils import load_labels_from_csv, build_fm_arrays_from_patient_dicts
from dataModule import MultiFMPatientCellDataModule
from model import FMCellEnsembleModel
import yaml
# 1) Labels
label_csv_path = "labels.csv"     # adjust if needed
patient_ids, labels, label_df = load_labels_from_csv(label_csv_path)

# 2) FM input dims from config
with open("config.yaml", "r") as f:
    fm_cfgs = yaml.load(f, Loader=yaml.FullLoader)["embeddings"]
fm_input_dims = {name: cfg["dim"] for name, cfg in fm_cfgs.items()}

# 3) DataModule
dm = MultiFMPatientCellDataModule(
    fm_cfgs=fm_cfgs,
    patient_ids=patient_ids,
    labels=labels,
    batch_size=4,                 # start small (cells × dims is big)
    num_workers=8,
    val_split=0.15,
    test_split=0.15,
    sample_cells_per_patient=512, # tune based on memory
)

# 4) Class imbalance handling
# num_pos = int((labels == 1).sum())
# num_neg = int((labels == 0).sum())
# pos_weight = num_neg / max(num_pos, 1)

# 5) Model
model = FMCellEnsembleModel(
    fm_input_dims=fm_input_dims,
    proj_dim=256,
    attn_dim=128,
    hidden_dims=(512, 256),
    lr=1e-3,
    weight_decay=1e-4,
    pos_weight=None,
)

# 6) Trainer
trainer = L.Trainer(
    max_epochs=5,
    accelerator="gpu",
    devices=1,
    precision="16-mixed",
    log_every_n_steps=10,
)

trainer.fit(model, datamodule=dm)
trainer.test(model, datamodule=dm)
