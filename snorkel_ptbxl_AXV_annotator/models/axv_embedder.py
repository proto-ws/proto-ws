# =========================================================
# snorkel_ptbxl_AXV_annotator/models/axv_embedder.py
# =========================================================
# AXV embedder (Axis/Voltage) -- same architecture as BeatEncoder in
# snorkel_ptbxl_QRS_annotator/models/qrs_embedder.py, with three differences:
#
#   1. input: one beat = 12 leads at once (17 x 60 in full mode: 12 ECG + 5 mask channels),
#      so there is no lead embedding -- the first convolution mixes the leads (axis, R progression)
#   2. the pooled ECG features are normalised over the BATCH (BatchNorm1d), not per sample
#      (F.layer_norm): a per-sample normalisation would divide out the overall QRS size,
#      which is exactly the voltage information this family has to keep
#   3. one head per AXV predicate (+ "normal", the analogue of "narrow" in the QRS family)
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LEADS = 12
N_MASKS = 5
HEADS = ["lad", "rad", "lvh_voltage", "low_voltage", "prwp", "normal"]


class AXVBeatEncoder(nn.Module):
    def __init__(self, embed_dim=128, mode="full", n_leads=N_LEADS, n_masks=N_MASKS, heads=HEADS):
        super().__init__()

        assert mode in ["full", "no_mask", "mask_only"]
        self.mode = mode
        self.n_leads = n_leads
        self.heads_order = list(heads)

        # =====================================================
        # ECG BRANCH (12 leads in mV)
        # =====================================================
        if mode in ["full", "no_mask"]:
            self.ecg_encoder = nn.Sequential(
                nn.Conv1d(n_leads, 32, kernel_size=7, padding=3),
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
            # batch-wise normalisation of the pooled features: keeps the size differences between beats
            self.ecg_norm = nn.BatchNorm1d(128)

        # =====================================================
        # MASK BRANCH (only built if needed)
        # =====================================================
        if mode in ["full", "mask_only"]:
            self.mask_encoder = nn.Sequential(
                nn.Conv1d(n_masks, 32, kernel_size=7, padding=3),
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
        fusion_dim = 256 if mode == "full" else 128
        self.shared_proj = nn.Linear(fusion_dim, embed_dim)

        # =====================================================
        # TASK HEADS
        # =====================================================
        self.heads = nn.ModuleDict({name: nn.Linear(embed_dim, embed_dim) for name in self.heads_order})

    def _ecg(self, ecg):
        return self.ecg_norm(self.ecg_encoder(ecg).squeeze(-1))

    def _mask(self, masks):
        h_mask = self.mask_pool(self.mask_encoder(masks)).squeeze(-1)
        return F.layer_norm(h_mask, h_mask.shape[1:])

    def forward(self, x):
        if self.mode == "no_mask":            # x: (B, 12, T)
            h = self._ecg(x)
        elif self.mode == "full":             # x: (B, 17, T)
            h = torch.cat([self._ecg(x[:, :self.n_leads, :]),
                           self._mask(x[:, self.n_leads:, :])], dim=1)
        else:                                 # mask_only, x: (B, 5, T)
            h = self._mask(x)

        z_shared = self.shared_proj(h)
        return (z_shared,) + tuple(self.heads[name](z_shared) for name in self.heads_order)


class AXVEmbedder(nn.Module):
    """Same call signature for every mode: model(x) -> (z_shared, z_lad, z_rad, z_lvh_voltage,
    z_low_voltage, z_prwp, z_normal). z_shared is the embedding used for the vector store / prototypes."""

    def __init__(self, embed_dim=128, mode="full"):
        super().__init__()
        self.encoder = AXVBeatEncoder(embed_dim, mode=mode)

    def forward(self, x):
        return self.encoder(x)