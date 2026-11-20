# =========================================================
# snorkel_ptbxl_annotator/models/st_embedder.py
# =========================================================
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, k, padding=k // 2)
        self.bn   = nn.BatchNorm1d(c_out)

        self.skip = (
            nn.Conv1d(c_in, c_out, 1)
            if c_in != c_out else nn.Identity()
        )

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)) + self.skip(x))

# ---------------------------------------------------------

class STEncoder(nn.Module):
    def __init__(self, embed_dim=128, proj_dim=128, mode="full"):
        super().__init__()

        assert mode in ["full", "no_mask", "mask_only"]
        self.mode = mode

        # ---------------- ECG ----------------
        self.ecg_encoder = nn.Sequential(
            ConvBlock(1, 32, 7),
            ConvBlock(32, 64, 5),
            ConvBlock(64, 128, 5),
            ConvBlock(128, 128, 3),
            nn.AdaptiveAvgPool1d(1),
        )

        # ---------------- MASK ----------------
        self.mask_encoder = nn.Sequential(
            ConvBlock(3, 32, 5),
            ConvBlock(32, 64, 5),
            nn.AdaptiveAvgPool1d(1),
        )

        self.gate_fc = nn.Linear(64, 128)

        # ---------------- FUSION ----------------
        if mode == "full":
            fusion_dim = 128 + 64
        elif mode == "no_mask":
            fusion_dim = 128
        else:
            fusion_dim = 64

        self.embedding = nn.Linear(fusion_dim, embed_dim)

        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, proj_dim)
        )

        self.apply_mode_freeze()

    # -------------------------------------------------
    def apply_mode_freeze(self):

        for p in self.parameters():
            p.requires_grad = False

        if self.mode == "full":
            modules = [
                self.ecg_encoder,
                self.mask_encoder,
                self.gate_fc,
                self.embedding,
                self.projector
            ]

        elif self.mode == "no_mask":
            modules = [
                self.ecg_encoder,
                self.embedding,
                self.projector
            ]

        else:  # mask_only
            modules = [
                self.mask_encoder,
                self.embedding,
                self.projector
            ]

        for m in modules:
            for p in m.parameters():
                p.requires_grad = True

    # -------------------------------------------------
    def forward(self, x, return_projection=True):

        # =================================================
        # 🔥 HARD INPUT ISOLATION (NEW)
        # =================================================
        if self.mode == "no_mask":
            x = x.clone()
            x[:, 1:, :] = 0.0

        elif self.mode == "mask_only":
            x = x.clone()
            x[:, :1, :] = 0.0

        if self.mode == "full":
            ecg = x[:, :1, :]
            mask = x[:, 1:, :]

            h_ecg = self.ecg_encoder(ecg).squeeze(-1)
            h_mask = self.mask_encoder(mask).squeeze(-1)

            gate = torch.sigmoid(self.gate_fc(h_mask))
            #h_ecg = h_ecg * gate

            h = torch.cat([h_ecg, h_mask], dim=1)
            
            #h = F.layer_norm(h, h.shape[1:])
            
            h = torch.cat([
                F.layer_norm(h_ecg, h_ecg.shape[1:]),
                F.layer_norm(h_mask, h_mask.shape[1:])
            ], dim=1)

        elif self.mode == "no_mask":
            ecg = x
            h = self.ecg_encoder(ecg).squeeze(-1)

        else:  # mask_only
            mask = x
            h = self.mask_encoder(mask).squeeze(-1)

        z = self.embedding(h)
        #z = F.normalize(
        #    z,
        #    dim=1,
        #)

        if return_projection:
            p = self.projector(z)
            return z, p

        return z

# ---------------------------------------------------------

class MultiLeadSTEmbedder(nn.Module):
    def __init__(self, embed_dim=128, proj_dim=128, n_leads=12, mode="full"):
        super().__init__()

        self.encoder = STEncoder(embed_dim, proj_dim, mode=mode)
        self.lead_embed = nn.Embedding(n_leads, embed_dim)

    def forward(self, x, lead):

        z, p = self.encoder(x)

        lead_vec = 0.3 * self.lead_embed(lead)
        z = z + lead_vec

        return z, p