# =========================================================
# snorkel_ptbxl_AXV_annotator/train_axv_embedder.py
# =========================================================
# AXV embedder training -- same recipe as snorkel_ptbxl_QRS_annotator/train_qrs_embedder.py:
#   NT-Xent between two augmented views + supervised contrastive loss per predicate head + VICReg,
#   modes full / no_mask / mask_only, no_mask purely self-supervised.
#
# Differences to the QRS trainer:
#   - input 17 x 60 (12 leads in mV + 5 constant mask channels), no lead index
#   - 6 heads (lad, rad, lvh_voltage, low_voltage, prwp, normal); their SupCon losses are
#     AVERAGED (as in the PR/AV embedder), so the supervised term has the same weight as in the
#     QRS family although there are twice as many heads
#   - sampler: BEATS_PER_RECORD beats per record per epoch (the QRS sampler took one beat per
#     record AND lead; with 12-lead beats one per record would give only ~17k beats per epoch)
#   - augmentation exactly as in QRS (shift +-4 samples, 1% noise) -- no amplitude scaling
#
# Run from the project root (one GPU is enough):
#   CUDA_VISIBLE_DEVICES=0 python snorkel_ptbxl_AXV_annotator/train_axv_embedder.py --smoke   # 1 short epoch per mode
#   CUDA_VISIBLE_DEVICES=0 python snorkel_ptbxl_AXV_annotator/train_axv_embedder.py
#   CUDA_VISIBLE_DEVICES=0 python snorkel_ptbxl_AXV_annotator/train_axv_embedder.py --modes full
import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, SubsetRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.axv_embedder import AXVEmbedder, HEADS, N_LEADS   # noqa: E402

# =========================================================
# CONFIG
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 100
BATCH_SIZE = 256
LR = 5e-3
MAX_GRAD_NORM = 1.0

BEATS_PER_RECORD = 2
BEATS_PER_EPOCH = 40_000
EMBED_DIM = 128
TEMP = 0.2

SIGNAL_FILE = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_dataset.npy"
META_FILE = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_metadata.csv"

BASE_OUT_DIR = "snorkel_ptbxl_AXV_annotator/outputs"
CKPT_EVERY = 5

TRAIN_FOLDS = set(range(1, 9))
MODES = ["full", "no_mask", "mask_only"]
LABEL_COLS = {"lad": "is_lad", "rad": "is_rad", "lvh_voltage": "is_lvh_voltage",
              "low_voltage": "is_low_voltage", "prwp": "is_prwp", "normal": "is_axv_normal"}

ap = argparse.ArgumentParser()
ap.add_argument("--modes", default=",".join(MODES))
ap.add_argument("--smoke", action="store_true", help="1 short epoch per mode, separate output names")
args = ap.parse_args()
if args.smoke:
    EPOCHS, BEATS_PER_EPOCH, CKPT_EVERY = 1, 2048, 1
SUFFIX = "_smoke" if args.smoke else ""

torch.manual_seed(42)
np.random.seed(42)

# =========================================================
# LOAD DATA
# =========================================================
print("📦 Loading dataset")
meta = pd.read_csv(META_FILE)
train = meta.strat_fold.isin(TRAIN_FOLDS).values
signals_all = np.load(SIGNAL_FILE, mmap_mode="r")
assert signals_all.shape[0] == len(meta), f"{signals_all.shape[0]} signals vs {len(meta)} metadata rows"
assert signals_all.shape[1] == N_LEADS + 5, f"expected 17 channels, got {signals_all.shape[1]}"
signals_all = torch.from_numpy(np.ascontiguousarray(signals_all[train]))       # one copy in RAM (~0.85 GB)
meta = meta[train].reset_index(drop=True)
print(f"Training beats: {len(meta):,} from {meta.record.nunique():,} records")

# =========================================================
# STATIC LABELS (shared across modes)
# =========================================================
Y_all = torch.tensor(np.stack([meta[LABEL_COLS[h]].values for h in HEADS], axis=1), dtype=torch.long)
for h in HEADS:
    v = meta[LABEL_COLS[h]]
    print(f"   {h:12s} labelled {(v >= 0).mean():.3f} | positive among labelled {(v[v >= 0] == 1).mean():.3f}")

# class weights as in QRS: 1 / fraction of labelled beats
W = torch.tensor([1.0 / max(1e-6, (meta[LABEL_COLS[h]] >= 0).mean()) for h in HEADS], dtype=torch.float32)

# =========================================================
# PROBE INDEX (shared)
# =========================================================
PROBE_SIZE = 2048
rng = np.random.RandomState(123)
probe_idx = rng.choice(len(meta), size=min(PROBE_SIZE, len(meta)), replace=False)


# =========================================================
# AUGMENTATION (MODE-AWARE, as in QRS; masks are only shifted)
# =========================================================
def augment(batch, mode):
    batch = batch.clone()
    for i in range(batch.size(0)):
        shift = torch.randint(-4, 5, (1,)).item()
        if mode == "no_mask":
            ecg = torch.roll(batch[i], shift, dims=1)
            batch[i] = ecg + 0.01 * ecg.std() * torch.randn_like(ecg)
        elif mode == "mask_only":
            batch[i] = torch.roll(batch[i], shift, dims=1)
        else:
            ecg = torch.roll(batch[i, :N_LEADS], shift, dims=1)
            batch[i, :N_LEADS] = ecg + 0.01 * ecg.std() * torch.randn_like(ecg)
            batch[i, N_LEADS:] = torch.roll(batch[i, N_LEADS:], shift, dims=1)
    return batch


# =========================================================
# LOSSES (unchanged from QRS)
# =========================================================
def nt_xent(z1, z2, temp=0.2):
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = z @ z.T / temp
    sim.masked_fill_(torch.eye(2 * B, device=z.device).bool(), -1e9)
    positives = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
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
    return 25 * var_loss + off_diag.pow(2).mean()


# =========================================================
# PROBE
# =========================================================
@torch.no_grad()
def probe_stats(z, y, name):
    valid = y >= 0
    if valid.sum() < 2 or y[valid].unique().numel() < 2:
        print(f"   {name:12s} insufficient labeled pairs")
        return
    z = F.normalize(z[valid], dim=1)
    y = y[valid]
    sim = z @ z.T
    sim.fill_diagonal_(float("nan"))
    pos = y[:, None] == y[None, :]
    print(f"   {name:12s} pos_sim={sim[pos].nanmean():.3f}, neg_sim={sim[~pos].nanmean():.3f}")


@torch.no_grad()
def save_checkpoint(epoch, model, ckpt_dir, probe_x, probe_y):
    model.eval()
    out = model(probe_x)
    print(f"\n📊 Probe @ epoch {epoch}")
    for k, h in enumerate(HEADS):
        probe_stats(out[1 + k], probe_y[:, k], h.upper())
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, f"model_{epoch:03d}.pt"))


# =========================================================
# SAMPLER: BEATS_PER_RECORD beats per record per epoch
# =========================================================
groups = meta.groupby("record").indices


def make_loader(dataset):
    chosen = []
    for gidx in groups.values():
        chosen.extend(np.random.choice(gidx, size=min(BEATS_PER_RECORD, len(gidx)), replace=False))
    chosen = np.array(chosen)
    if len(chosen) > BEATS_PER_EPOCH:
        chosen = np.random.choice(chosen, BEATS_PER_EPOCH, replace=False)
    return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=SubsetRandomSampler(chosen),
                      num_workers=4, pin_memory=True, drop_last=True)


# =========================================================
# 🚀 TRAIN ALL MODES
# =========================================================
for MODE in [m.strip() for m in args.modes.split(",")]:
    print("\n==============================")
    print(f"🚀 Training mode: {MODE}")
    print("==============================")

    if MODE == "no_mask":
        x = signals_all[:, :N_LEADS, :]
    elif MODE == "mask_only":
        x = signals_all[:, N_LEADS:, :]
    else:
        x = signals_all
    dataset = TensorDataset(x, Y_all)

    probe_x = x[probe_idx].to(DEVICE)
    probe_y = Y_all[probe_idx].to(DEVICE)
    w = W.to(DEVICE)

    OUT_PATH = f"{BASE_OUT_DIR}/embeddings/axv_embedder_{MODE}{SUFFIX}.pt"
    CKPT_DIR = f"{BASE_OUT_DIR}/checkpoints/axv_embedder_{MODE}{SUFFIX}"

    model = AXVEmbedder(embed_dim=EMBED_DIM, mode=MODE).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loader = make_loader(dataset)
        running, steps = 0.0, 0

        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out1 = model(augment(xb, MODE))
            out2 = model(augment(xb, MODE))

            z1 = F.normalize(out1[0], dim=1)
            z2 = F.normalize(out2[0], dim=1)
            loss_ssl = nt_xent(z1, z2, TEMP)
            loss_reg = 0.1 * (vicreg_loss(z1) + vicreg_loss(z2))

            if MODE == "no_mask":
                loss = loss_ssl + loss_reg                              # purely self-supervised
            else:
                terms = []
                for k in range(len(HEADS)):
                    l_k = supervised_contrastive(torch.cat([out1[1 + k], out2[1 + k]]),
                                                 torch.cat([yb[:, k], yb[:, k]]), TEMP)
                    if l_k is not None:
                        terms.append(w[k] * l_k)
                loss_sup = torch.stack(terms).mean() if terms else z1.new_zeros(())
                loss = 0.7 * loss_ssl + 0.5 * loss_sup + loss_reg

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            running += loss.item()
            steps += 1
            if args.smoke and steps >= 5:
                break

        if epoch % CKPT_EVERY == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | loss={running / max(1, steps):.4f}")
            save_checkpoint(epoch, model, CKPT_DIR, probe_x, probe_y)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    torch.save(model.state_dict(), OUT_PATH)
    print(f"\n✅ Saved final AXV embedder ({MODE}) → {OUT_PATH}")