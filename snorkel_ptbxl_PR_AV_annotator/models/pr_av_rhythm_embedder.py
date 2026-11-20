# snorkel_ptbxl_PR_AV_annotator/models/pr_av_rhythm_embedder.py

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# RESIDUAL TEMPORAL BLOCK
# =========================================================

class ResidualTemporalBlock(nn.Module):

    def __init__(
        self,
        c_in,
        c_out,
        kernel_size=7,
        dilation=1,
        stride=1,
        dropout=0.1,
    ):
        super().__init__()

        padding = dilation * (kernel_size - 1) // 2

        self.conv1 = nn.Conv1d(
            c_in,
            c_out,
            kernel_size,
            padding=padding,
            dilation=dilation,
            stride=stride,
            bias=False,
        )

        self.bn1 = nn.BatchNorm1d(c_out)

        self.conv2 = nn.Conv1d(
            c_out,
            c_out,
            kernel_size,
            padding=padding,
            dilation=dilation,
            bias=False,
        )

        self.bn2 = nn.BatchNorm1d(c_out)

        self.dropout = nn.Dropout(dropout)

        if c_in != c_out or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv1d(
                    c_in,
                    c_out,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(c_out),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):

        residual = self.skip(x)

        y = self.conv1(x)
        y = self.bn1(y)
        y = F.relu(y)

        y = self.dropout(y)

        y = self.conv2(y)
        y = self.bn2(y)

        y = y + residual

        return F.relu(y)


# =========================================================
# ATTENTION POOLING
# =========================================================

class AttentionPooling(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.attn = nn.Sequential(
            nn.Conv1d(channels, channels // 2, 1),
            nn.ReLU(),
            nn.Conv1d(channels // 2, 1, 1),
        )

    def forward(self, x):

        weights = torch.softmax(
            self.attn(x),
            dim=-1
        )

        pooled = (x * weights).sum(dim=-1)

        return pooled


# =========================================================
# TEMPORAL BRANCH
# =========================================================

class TemporalBranch(nn.Module):

    def __init__(self, in_channels):

        super().__init__()

        self.stem = nn.Sequential(

            nn.Conv1d(
                in_channels,
                32,
                kernel_size=15,
                padding=7,
                bias=False,
            ),

            nn.BatchNorm1d(32),

            nn.ReLU(),
        )

        self.backbone = nn.Sequential(

            ResidualTemporalBlock(
                32,
                64,
                kernel_size=7,
                dilation=1,
                stride=2,
            ),

            ResidualTemporalBlock(
                64,
                64,
                kernel_size=7,
                dilation=2,
            ),

            ResidualTemporalBlock(
                64,
                128,
                kernel_size=5,
                dilation=2,
                stride=2,
            ),

            ResidualTemporalBlock(
                128,
                128,
                kernel_size=5,
                dilation=4,
            ),
        )

        self.pool = AttentionPooling(128)

    def forward(self, x):

        h = self.stem(x)

        h = self.backbone(h)

        h = self.pool(h)

        return h


# =========================================================
# RHYTHM ENCODER
# =========================================================

class PRAVRhythmEncoder(nn.Module):

    def __init__(
        self,
        embed_dim=128,
        proj_dim=128,
        mode="full",
        n_leads=12,
        use_lead_embedding=True,
    ):

        super().__init__()

        assert mode in ["full", "no_mask", "mask_only"]

        self.mode = mode
        self.use_lead_embedding = use_lead_embedding

        # =================================================
        # ECG BRANCH
        # =================================================

        self.ecg_encoder = TemporalBranch(1)

        # =================================================
        # MASK BRANCH
        # =================================================

        self.mask_encoder = TemporalBranch(6)
        
        self.gate_fc = nn.Linear(128, 128)

        # =================================================
        # FUSION DIM
        # =================================================

        if mode == "full":
            fusion_dim = 256

        else:
            fusion_dim = 128

        # =================================================
        # EMBEDDING HEAD
        # =================================================

        self.embedding = nn.Sequential(

            nn.Linear(
                fusion_dim,
                256,
            ),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(
                256,
                embed_dim,
            )
        )

        # =================================================
        # PROJECTION HEAD
        # =================================================

        self.projector = nn.Sequential(

            nn.Linear(
                embed_dim,
                embed_dim,
            ),

            nn.ReLU(),

            nn.Linear(
                embed_dim,
                proj_dim,
            )
        )

        # =================================================
        # LEAD EMBEDDING
        # =================================================

        if use_lead_embedding:

            self.lead_embed = nn.Embedding(
                n_leads,
                embed_dim,
            )

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(
        self,
        x,
        lead=None,
        return_projection=True,
    ):

        # -------------------------------------------------
        # FULL
        # -------------------------------------------------

        if self.mode == "full":

            ecg = x[:, :1, :]
            masks = x[:, 1:, :]

            h_ecg = self.ecg_encoder(ecg)

            h_mask = self.mask_encoder(masks)
            
                        
            gate = torch.sigmoid(self.gate_fc(h_mask))

            h_ecg = h_ecg * gate

            h = torch.cat(
                [h_ecg, h_mask],
                dim=1,
            )
            
            h = F.layer_norm(h, h.shape[1:])


        # -------------------------------------------------
        # ECG ONLY
        # -------------------------------------------------

        elif self.mode == "no_mask":

            h = self.ecg_encoder(x)

        # -------------------------------------------------
        # MASK ONLY
        # -------------------------------------------------

        else:

            h = self.mask_encoder(x)

        # -------------------------------------------------
        # EMBEDDING
        # -------------------------------------------------

        z = self.embedding(h)

        z = F.normalize(
            z,
            dim=1,
        )

        # -------------------------------------------------
        # LEAD EMBEDDING
        # -------------------------------------------------

        if (
            self.use_lead_embedding
            and lead is not None
        ):

            lead_vec = F.normalize(
                self.lead_embed(lead),
                dim=1,
            )

            z = z + 0.15 * lead_vec

            z = F.normalize(
                z,
                dim=1,
            )

        # -------------------------------------------------
        # PROJECTION
        # -------------------------------------------------

        if return_projection:

            p = self.projector(z)

            p = F.normalize(
                p,
                dim=1,
            )

            return z, p

        return z


# =========================================================
# SIMPLE CLASSIFIER HEAD
# =========================================================

class PRAVRhythmClassifier(nn.Module):

    def __init__(
        self,
        encoder,
        embed_dim=128,
        n_classes=6,
    ):

        super().__init__()

        self.encoder = encoder

        self.classifier = nn.Sequential(

            nn.Linear(
                embed_dim,
                128,
            ),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(
                128,
                n_classes,
            )
        )

    def forward(
        self,
        x,
        lead=None,
    ):

        z = self.encoder(
            x,
            lead=lead,
            return_projection=False,
        )

        logits = self.classifier(z)

        return logits