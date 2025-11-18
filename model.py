import torch
from torch import nn

import lightning as L
from torchmetrics.classification import BinaryAUROC, BinaryAccuracy


class AttentionPool(nn.Module):
    def __init__(self, input_dim: int, attn_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, attn_dim),
            nn.Tanh(),
        )
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, x: torch.Tensor):
        """
        x: [B, C, D]  (B=batch, C=cells, D=features)
        returns:
            pooled: [B, D]
            attn_weights: [B, C] (useful for interpretability)
        """
        # [B, C, attn_dim]
        u = self.proj(x)
        # [B, C, 1] -> [B, C]
        scores = self.v(u).squeeze(-1)
        # [B, C]
        alpha = torch.softmax(scores, dim=-1)
        # [B, C, 1] * [B, C, D] -> sum over cells
        pooled = torch.sum(alpha.unsqueeze(-1) * x, dim=1)
        return pooled, alpha

class FMCellEnsembleModel(L.LightningModule):
    def __init__(
        self,
        fm_input_dims: dict,        # {"scFoundation": 3072, "scbert": 192, ...}
        proj_dim: int = 256,
        attn_dim: int = 128,
        hidden_dims=(512, 256),
        dropout_proj: float = 0.2,
        dropout_mlp: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        pos_weight: float | None = None,   # handle class imbalance
    ):
        super().__init__()
        self.save_hyperparameters()

        # ---- Per-FM encoders & attention pools ----
        self.fm_encoders = nn.ModuleDict()
        self.fm_pools = nn.ModuleDict()

        for name, in_dim in fm_input_dims.items():
            self.fm_encoders[name] = nn.Sequential(
                nn.Linear(in_dim, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout_proj),
            )
            self.fm_pools[name] = AttentionPool(proj_dim, attn_dim=attn_dim)

        fusion_dim = proj_dim * len(fm_input_dims)

        # ---- Classifier MLP (on fused patient embedding) ----
        mlp_layers = []
        prev_dim = fusion_dim
        for h in hidden_dims:
            mlp_layers.extend([
                nn.Linear(prev_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout_mlp),
            ])
            prev_dim = h
        mlp_layers.append(nn.Linear(prev_dim, 1))
        self.classifier = nn.Sequential(*mlp_layers)

        # ---- Loss & metrics ----
        if pos_weight is not None:
            pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32)
        else:
            pos_weight_tensor = None

        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        self.train_auc = BinaryAUROC()
        self.val_auc = BinaryAUROC()
        self.test_auc = BinaryAUROC()

        self.train_acc = BinaryAccuracy()
        self.val_acc = BinaryAccuracy()
        self.test_acc = BinaryAccuracy()

    def forward(self, fm_dict: dict[str, torch.Tensor]):
        """
        fm_dict[fm_name]: [B, C, dim_i]
        returns logits: [B]
        """
        patient_reprs = []
        self.last_attn = {}  # for optional inspection

        for name, encoder in self.fm_encoders.items():
            x = fm_dict[name]                 # [B, C, dim_i]
            B, C, D = x.shape
            # flatten cells for encoder
            x_flat = x.view(B * C, D)
            h_flat = encoder(x_flat)         # [B*C, proj_dim]
            h = h_flat.view(B, C, -1)        # [B, C, proj_dim]

            pooled, alpha = self.fm_pools[name](h)  # pooled: [B, proj_dim]
            patient_reprs.append(pooled)
            self.last_attn[name] = alpha     # [B, C]

        fused = torch.cat(patient_reprs, dim=-1)  # [B, fusion_dim]
        logits = self.classifier(fused).squeeze(-1)
        return logits

    def _step(self, batch, stage: str):
        fm_dict, y = batch      # y: [B]
        logits = self(fm_dict)  # [B]
        y = y.float()
        loss = self.criterion(logits, y)

        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).int()

        if stage == "train":
            self.train_auc.update(probs, y.int())
            self.train_acc.update(preds, y.int())
            self.log("train_loss", loss, prog_bar=True)
        elif stage == "val":
            self.val_auc.update(probs, y.int())
            self.val_acc.update(preds, y.int())
            self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        elif stage == "test":
            self.test_auc.update(probs, y.int())
            self.test_acc.update(preds, y.int())
            self.log("test_loss", loss, prog_bar=True, sync_dist=True)

        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def on_train_epoch_end(self):
        self.log("train_auc", self.train_auc.compute(), prog_bar=True)
        self.log("train_acc", self.train_acc.compute(), prog_bar=True)
        self.train_auc.reset()
        self.train_acc.reset()

    def on_validation_epoch_end(self):
        self.log("val_auc", self.val_auc.compute(), prog_bar=True)
        self.log("val_acc", self.val_acc.compute(), prog_bar=True)
        self.val_auc.reset()
        self.val_acc.reset()

    def on_test_epoch_end(self):
        self.log("test_auc", self.test_auc.compute(), prog_bar=True)
        self.log("test_acc", self.test_acc.compute(), prog_bar=True)
        self.test_auc.reset()
        self.test_acc.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            verbose=False,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }