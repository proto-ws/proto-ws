# =========================================================
# snorkel_ptbxl_QRS_annotator/train_qrs_embedder.py
# =========================================================

import os
import sys
import inspect
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, SubsetRandomSampler

# =========================================================
# PATH SETUP
# =========================================================
current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from models.qrs_embedder import MultiLeadQRSEmbedder

# =========================================================
# CONFIG
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 100
BATCH_SIZE = 256
LR = 5e-3
MAX_GRAD_NORM = 1.0

BEATS_PER_EPOCH = 40_000
EMBED_DIM = 128
TEMP = 0.2

SIGNAL_FILE = "snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_dataset.npy"
META_FILE   = "snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_metadata.csv"

BASE_OUT_DIR = "snorkel_ptbxl_QRS_annotator/outputs"
CKPT_EVERY = 5

TRAIN_FOLDS = set(range(1, 9))
MODES = ["full", "no_mask", "mask_only"]

torch.manual_seed(42)
np.random.seed(42)

# =========================================================
# LOAD DATA
# =========================================================
print("📦 Loading dataset")

signals_all = np.load(SIGNAL_FILE, mmap_mode="r")[:, :4, :]
meta = pd.read_csv(META_FILE)

mask = meta.strat_fold.isin(TRAIN_FOLDS).values
signals_all = signals_all[mask]
meta = meta[mask].reset_index(drop=True)

print(meta.is_narrow.value_counts(dropna=False))
print(f"Training beats: {len(signals_all):,}")

# =========================================================
# STATIC LABELS (shared across modes)
# =========================================================
lead_all = torch.tensor(meta.lead.values, dtype=torch.long)
y_rbbb_all   = torch.tensor(meta.is_rbbb.values, dtype=torch.long)
y_lbbb_all   = torch.tensor(meta.is_lbbb.values, dtype=torch.long)
y_narrow_all = torch.tensor(meta.is_narrow.values, dtype=torch.long)

# =========================================================
# PROBE INDEX (shared)
# =========================================================
PROBE_SIZE = 2048
rng = np.random.RandomState(123)
probe_idx = rng.choice(len(signals_all), size=min(PROBE_SIZE, len(signals_all)), replace=False)

# =========================================================
# CLASS WEIGHTS
# =========================================================
w_rbbb = 1.0 / (meta.is_rbbb >= 0).mean()
w_lbbb = 1.0 / (meta.is_lbbb >= 0).mean()
w_narrow = 1.0 / (meta.is_narrow >= 0).mean()

# =========================================================
# AUGMENTATION (MODE-AWARE)
# =========================================================
def augment(batch, mode):
    batch = batch.clone()

    for i in range(batch.size(0)):
        shift = torch.randint(-4, 5, (1,)).item()

        if mode == "no_mask":
            ecg = batch[i]
            ecg = torch.roll(ecg, shift, dims=1)
            noise = 0.01 * ecg.std()
            ecg = ecg + noise * torch.randn_like(ecg)
            batch[i] = ecg

        elif mode == "mask_only":
            masks = batch[i]
            masks = torch.roll(masks, shift, dims=1)
            batch[i] = masks

        else:  # full
            ecg = batch[i, 0:1]
            masks = batch[i, 1:]

            ecg = torch.roll(ecg, shift, dims=1)
            masks = torch.roll(masks, shift, dims=1)

            noise = 0.01 * ecg.std()
            ecg = ecg + noise * torch.randn_like(ecg)

            batch[i, 0:1] = ecg
            batch[i, 1:] = masks

    return batch

# =========================================================
# LOSSES (UNCHANGED)
# =========================================================
def nt_xent(z1, z2, temp=0.2):
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = z @ z.T / temp

    mask = torch.eye(2 * B, device=z.device).bool()
    sim.masked_fill_(mask, -1e9)

    positives = torch.cat([
        torch.arange(B, 2 * B),
        torch.arange(0, B)
    ]).to(z.device)

    return F.cross_entropy(sim, positives)


def supervised_contrastive(z, labels, temp=0.2):
    valid = labels >= 0
    if valid.sum() < 2:
        return None

    z = F.normalize(z[valid], dim=1)
    labels = labels[valid]

    sim = (z @ z.T) / temp
    sim.fill_diagonal_(-1e9)

    labels = labels.view(-1, 1)
    pos_mask = labels.eq(labels.T)
    pos_mask.fill_diagonal_(False)

    if pos_mask.sum() == 0:
        return None

    logsumexp_all = torch.logsumexp(sim, dim=1)
    logsumexp_pos = torch.logsumexp(sim.masked_fill(~pos_mask, -1e9), dim=1)

    return -(logsumexp_pos - logsumexp_all).mean()


def vicreg_loss(z):
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = torch.mean(F.relu(1 - std))

    z = z - z.mean(dim=0)
    cov = (z.T @ z) / (z.size(0) - 1)

    off_diag = cov.flatten()[:-1].view(z.size(1) - 1, z.size(1) + 1)[:, 1:].flatten()
    cov_loss = off_diag.pow(2).mean()

    return 25 * var_loss + cov_loss

# =========================================================
# PROBE FUNCTIONS
# =========================================================
@torch.no_grad()
def probe_stats(z, y, name):
    valid = y >= 0
    if valid.sum() < 2:
        print(f"{name}: insufficient labeled pairs")
        return

    z = F.normalize(z[valid], dim=1)
    y = y[valid]

    sim = z @ z.T
    sim.fill_diagonal_(float("nan"))

    pos = y[:, None] == y[None, :]
    neg = ~pos

    print(
        f"{name}: "
        f"pos_sim={sim[pos].nanmean():.3f}, "
        f"neg_sim={sim[neg].nanmean():.3f}"
    )


@torch.no_grad()
def save_checkpoint(epoch, model, CKPT_DIR, probe_x, probe_lead,
                    probe_y_rbbb, probe_y_lbbb, probe_y_narrow):

    model.eval()

    z, zr, zl, zn = model(probe_x, probe_lead)

    z  = F.normalize(z,  dim=1)
    zr = F.normalize(zr, dim=1)
    zl = F.normalize(zl, dim=1)
    zn = F.normalize(zn, dim=1)

    print(f"\n📊 Probe @ epoch {epoch}")

    probe_stats(zr, probe_y_rbbb, "RBBB")
    probe_stats(zl, probe_y_lbbb, "LBBB")
    probe_stats(zn, probe_y_narrow, "NARROW")

    os.makedirs(CKPT_DIR, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"model_{epoch:03d}.pt"))

# =========================================================
# SAMPLER
# =========================================================
meta["rec_lead"] = meta.record.astype(str) + "_" + meta.lead.astype(str)
groups = meta.groupby("rec_lead").indices

def make_loader(dataset):
    chosen = []

    for gidx in groups.values():
        chosen.extend(np.random.choice(gidx, size=1, replace=False))

    chosen = np.array(chosen)

    if len(chosen) > BEATS_PER_EPOCH:
        chosen = np.random.choice(chosen, BEATS_PER_EPOCH, replace=False)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=SubsetRandomSampler(chosen),
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

# =========================================================
# 🚀 TRAIN ALL MODES
# =========================================================
for MODE in MODES:

    print(f"\n==============================")
    print(f"🚀 Training mode: {MODE}")
    print(f"==============================")

    # =====================================================
    # SIGNAL SELECTION
    # =====================================================
    if MODE == "no_mask":
        signals = signals_all[:, :1, :]
    elif MODE == "mask_only":
        signals = signals_all[:, 1:, :]
    else:
        signals = signals_all[:, :4, :]

    # tensors
    x = torch.tensor(signals, dtype=torch.float32)
    lead = lead_all
    y_rbbb = y_rbbb_all
    y_lbbb = y_lbbb_all
    y_narrow = y_narrow_all

    dataset = TensorDataset(x, lead, y_rbbb, y_lbbb, y_narrow)

    # =====================================================
    # PROBE (MODE-CONSISTENT)
    # =====================================================
    probe_x = x[probe_idx].to(DEVICE)
    probe_lead = lead[probe_idx].to(DEVICE)

    probe_y_rbbb = y_rbbb[probe_idx].to(DEVICE)
    probe_y_lbbb = y_lbbb[probe_idx].to(DEVICE)
    probe_y_narrow = y_narrow[probe_idx].to(DEVICE)

    OUT_PATH = f"{BASE_OUT_DIR}/embeddings/qrs_embedder_{MODE}.pt"
    CKPT_DIR = f"{BASE_OUT_DIR}/checkpoints/qrs_embedder_{MODE}"

    model = MultiLeadQRSEmbedder(embed_dim=EMBED_DIM, mode=MODE).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    for epoch in range(1, EPOCHS + 1):

        model.train()
        loader = make_loader(dataset)

        running = 0.0
        steps = 0

        for xb, leadb, yr, yl, yn in loader:

            xb = xb.to(DEVICE)
            leadb = leadb.to(DEVICE)
            yr = yr.to(DEVICE)
            yl = yl.to(DEVICE)
            yn = yn.to(DEVICE)

            x1 = augment(xb, MODE)
            x2 = augment(xb, MODE)

            z1, zr1, zl1, zn1 = model(x1, leadb)
            z2, zr2, zl2, zn2 = model(x2, leadb)

            z1 = F.normalize(z1, dim=1)
            z2 = F.normalize(z2, dim=1)

            loss_ssl = nt_xent(z1, z2, TEMP)

            loss_sup = 0

            if MODE != "no_mask":

                l_rbbb = supervised_contrastive(torch.cat([zr1, zr2]), torch.cat([yr, yr]), TEMP)
                l_lbbb = supervised_contrastive(torch.cat([zl1, zl2]), torch.cat([yl, yl]), TEMP)
                l_narrow = supervised_contrastive(torch.cat([zn1, zn2]), torch.cat([yn, yn]), TEMP)

                if l_rbbb is not None:
                    loss_sup += w_rbbb * l_rbbb
                if l_lbbb is not None:
                    loss_sup += w_lbbb * l_lbbb
                if l_narrow is not None:
                    loss_sup += w_narrow * l_narrow


            loss_reg = 0.1 * (vicreg_loss(z1) + vicreg_loss(z2))
            if MODE == "no_mask":
                loss = loss_ssl + loss_reg
            else:
                loss = 0.7 * loss_ssl + 0.5 * loss_sup + loss_reg


            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            running += loss.item()
            steps += 1

        if epoch % CKPT_EVERY == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | loss={running/max(1,steps):.4f}")
            save_checkpoint(
                epoch, model, CKPT_DIR,
                probe_x, probe_lead,
                probe_y_rbbb, probe_y_lbbb, probe_y_narrow
            )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    torch.save(model.state_dict(), OUT_PATH)

    print(f"\n✅ Saved final QRS embedder ({MODE}) → {OUT_PATH}")
