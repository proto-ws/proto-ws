# =========================================================
# snorkel_ptbxl_qrs_annotator/models/qrs_embedder.py
# =========================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class BeatEncoder(nn.Module):
    def __init__(self, embed_dim=128, mode="full"):
        super().__init__()

        assert mode in ["full", "no_mask", "mask_only"]
        self.mode = mode

        # =====================================================
        # ECG BRANCH
        # =====================================================
        self.ecg_encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
        )

        # =====================================================
        # MASK BRANCH (only built if needed)
        # =====================================================
        if mode in ["full", "mask_only"]:
            self.mask_encoder = nn.Sequential(
                nn.Conv1d(3, 32, kernel_size=7, padding=3),
                nn.BatchNorm1d(32),
                nn.ReLU(),

                nn.Conv1d(32, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(),

                nn.Conv1d(64, 128, kernel_size=5, padding=2),
                nn.BatchNorm1d(128),
                nn.ReLU()
            )
            self.mask_pool = nn.AdaptiveAvgPool1d(1)

        # =====================================================
        # FUSION
        # =====================================================
        if mode == "full":
            fusion_dim = 256
        else:
            fusion_dim = 128

        self.shared_proj = nn.Linear(fusion_dim, embed_dim)

        # =====================================================
        # TASK HEADS
        # =====================================================
        self.rbbb_head   = nn.Linear(embed_dim, embed_dim)
        self.lbbb_head   = nn.Linear(embed_dim, embed_dim)
        self.narrow_head = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        # =====================================================
        # NO MASK → STRICT ECG ONLY
        # =====================================================
        if self.mode == "no_mask":

            ecg = x  # 🔥 x is already (B,1,T)
            h_ecg = self.ecg_encoder(ecg).squeeze(-1)
            h = F.layer_norm(h_ecg, h_ecg.shape[1:])

        # =====================================================
        # FULL
        # =====================================================
        elif self.mode == "full":

            ecg = x[:, :1, :]
            masks = x[:, 1:, :]

            h_ecg = self.ecg_encoder(ecg).squeeze(-1)

            h_mask = self.mask_encoder(masks)
            h_mask = self.mask_pool(h_mask).squeeze(-1)

            h = torch.cat([
                F.layer_norm(h_ecg, h_ecg.shape[1:]),
                F.layer_norm(h_mask, h_mask.shape[1:])
            ], dim=1)

        # =====================================================
        # MASK ONLY
        # =====================================================
        elif self.mode == "mask_only":

            masks = x
            h_mask = self.mask_encoder(masks)
            h_mask = self.mask_pool(h_mask).squeeze(-1)

            h = F.layer_norm(h_mask, h_mask.shape[1:])

        # =====================================================
        # SHARED
        # =====================================================
        z_shared = self.shared_proj(h)

        z_rbbb   = self.rbbb_head(z_shared)
        z_lbbb   = self.lbbb_head(z_shared)
        z_narrow = self.narrow_head(z_shared)

        return z_shared, z_rbbb, z_lbbb, z_narrow


class MultiLeadQRSEmbedder(nn.Module):
    def __init__(self, embed_dim=128, n_leads=12, mode="full"):
        super().__init__()

        self.encoder = BeatEncoder(embed_dim, mode=mode)
        self.lead_embed = nn.Embedding(n_leads, embed_dim)

    def forward(self, x, lead):

        z_shared, z_rbbb, z_lbbb, z_narrow = self.encoder(x)

        lead_z = 0.3 * self.lead_embed(lead)

        return (
            z_shared + lead_z,
            z_rbbb + lead_z,
            z_lbbb + lead_z,
            z_narrow + lead_z
        )