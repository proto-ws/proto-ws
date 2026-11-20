# =========================================================
# snorkel_ptbxl_PR_AV_annotator/train_pr_av_rhythm_embedder.py
#
# The shared embedding z is the embedder that gets evaluated, so the weak
# predicates act directly on z. Every predicate is independent evidence:
#
#   projection p = projector(z)   NT-Xent (instance discrimination)
#   embedding  z                  one SupCon term per predicate:
#                                 samples POSITIVE for that predicate pull
#                                 together; 0 is only a negative, -1 ignored
#                                 + VICReg (keeps z spread out)
#
# A segment positive for several predicates (e.g. Wenckebach and high-grade
# block) is an anchor in each of those terms. No exclusive classes anywhere.
# =========================================================

import os
import sys
import inspect
import argparse

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset,
    WeightedRandomSampler,
)

# =========================================================
# PATH SETUP
# =========================================================

current_dir = os.path.dirname(
    os.path.abspath(
        inspect.getfile(inspect.currentframe())
    )
)

parent_dir = os.path.dirname(current_dir)

sys.path.insert(0, parent_dir)

from models.pr_av_rhythm_embedder import (
    PRAVRhythmEncoder
)

# =========================================================
# CONFIG
# =========================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

EPOCHS = 40

BATCH_SIZE = 256

LR = 2e-3

MAX_GRAD_NORM = 1.0

EMBED_DIM = 128

TEMP = 0.2

CKPT_EVERY = 5

SEED = 42

# --- supervision (per predicate, as in the QRS embedder) ---
SUP_WEIGHT = 0.5
SUP_IN_NO_MASK = False     # False = no_mask purely self-supervised

# ---------------------------------------------------------
# PTB-XL folds
# ---------------------------------------------------------

TRAIN_FOLDS = {1,2,3,4,5,6,7,8}

VAL_FOLDS = {9}

TEST_FOLDS = {10}

# =========================================================
# DATA
# =========================================================

SIGNAL_FILE = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/pr_rhythm_dataset.npy"
)

META_FILE = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/pr_rhythm_metadata.csv"
)

OUT_DIR = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs"
)

# =========================================================
# RANDOMNESS
# =========================================================

torch.manual_seed(SEED)

np.random.seed(SEED)

# =========================================================
# LOAD DATA
# =========================================================

print("📦 Loading PR/AV rhythm dataset")

signals_all = np.load(
    SIGNAL_FILE,
    mmap_mode="r"
)
signals_all = np.nan_to_num(
    signals_all,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)
print("NaNs in dataset:", np.isnan(signals_all).sum())
print("signals_all shape:", signals_all.shape)

meta = pd.read_csv(META_FILE)

# "noweak" = ECG only and NO weak label anywhere: label-free loss, uniformly shuffled segments (no weak-label
# sampler), checkpoint chosen by the label-free validation loss. Same architecture as no_mask.
# Run it alone so the existing embedders are not retrained:   python .../train_pr_av_rhythm_embedder.py --modes noweak
ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="full,no_mask,mask_only")
ap.add_argument("--epochs", type=int, default=EPOCHS, help="e.g. 1 for a smoke run")
_args = ap.parse_args()
MODES = [m.strip() for m in _args.modes.split(",") if m.strip()]
EPOCHS = _args.epochs
assert set(MODES) <= {"full", "no_mask", "mask_only", "noweak"}, MODES
# =========================================================
# LABEL COLUMNS
# =========================================================

LABEL_COLS = [

    "y_normal",

    "y_first_deg_avb",

    "y_wenckebach",

    "y_mobitz_ii",

    "y_high_grade_block",

    "y_short_pr",
]

N_PRED = len(LABEL_COLS)

# =========================================================
# SPLITS
# =========================================================

train_mask = meta.strat_fold.isin(
    TRAIN_FOLDS
).values

val_mask = meta.strat_fold.isin(
    VAL_FOLDS
).values

test_mask = meta.strat_fold.isin(
    TEST_FOLDS
).values

# -----------------------------------------------------
# SAMPLE COUNTS (record × lead)
# -----------------------------------------------------

print(f"Train samples: {train_mask.sum():,}")
print(f"Val samples:   {val_mask.sum():,}")
print(f"Test samples:  {test_mask.sum():,}")

# -----------------------------------------------------
# UNIQUE RECORD COUNTS
# -----------------------------------------------------

train_records = meta.loc[train_mask, "record"].unique()
val_records   = meta.loc[val_mask, "record"].unique()
test_records  = meta.loc[test_mask, "record"].unique()

print(f"\nTrain unique records: {len(train_records):,}")
print(f"Val unique records:   {len(val_records):,}")
print(f"Test unique records:  {len(test_records):,}")


# =========================================================
# BUILD TENSORS
# =========================================================

def build_subset(mask):

    x = torch.tensor(
        signals_all[mask],
        dtype=torch.float32
    )

    lead = torch.tensor(
        meta.loc[mask, "lead"].values,
        dtype=torch.long
    )

    y = torch.tensor(
        meta.loc[mask, LABEL_COLS].values,
        dtype=torch.float32
    )

    return x, lead, y

x_train, lead_train, y_train = build_subset(train_mask)

x_val, lead_val, y_val = build_subset(val_mask)

# =========================================================
# BALANCED SAMPLING (per predicate, no exclusive classes)
# =========================================================
# Predicates are counted independently: a segment that is positive for
# Wenckebach and high-grade block counts for both. Each segment is then
# weighted by the rarest predicate it is positive for, so the rare
# predicates still get enough positives per batch for their SupCon term.

pos_train = (y_train == 1).numpy()                     # [N, N_PRED]
lab = (y_train != -1).any(dim=1).numpy()               # has any weak label

cnt = pos_train.sum(axis=0)
w_pred = 1.0 / np.maximum(cnt, 1) ** 0.5               # sqrt-balanced (use ** 1.0 for full balance)

seg_w = np.where(pos_train, w_pred[None, :], 0.0).max(axis=1)
no_pos = lab & ~pos_train.any(axis=1)                  # labelled, but no positive predicate
seg_w[no_pos] = w_pred.min()                           # weight like the most common predicate

weights = np.zeros(len(seg_w))
weights[lab] = seg_w[lab] / seg_w[lab].sum() * 0.8     # 80% of draws are labeled
weights[~lab] = 0.2 / max(int((~lab).sum()), 1)        # 20% unlabeled, still useful for SSL

print("positives per predicate:", dict(zip(LABEL_COLS, cnt.tolist())))
print("labelled without any positive:", int(no_pos.sum()))
print("expected labeled share:", weights[lab].sum())

sampler = WeightedRandomSampler(
    torch.as_tensor(weights, dtype=torch.double),
    num_samples=len(weights),
    replacement=True,
)

# =========================================================
# AUGMENTATION
# =========================================================

def augment(batch, mode, mask_dropout_p=0.3, mask_noise_std=0.05):
    """
    batch: tensor of shape [B, C, T]
        - mode == "no_mask":   C == 1  (ECG only)
        - mode == "mask_only": C == 6  (prob-mask channels only)
        - mode == "full":      C == 7  (ECG + 6 prob-mask channels)
    mask_dropout_p: probability of zeroing out the mask channels entirely
        for a given sample in this view, forcing the model to fall back
        on the ECG signal.
    mask_noise_std: std of additive gaussian noise applied to mask
        channels when not dropped out, so the two augmented views of
        the same sample aren't bit-identical on those channels.
    """

    batch = batch.clone()

    for i in range(batch.size(0)):

        shift = np.random.randint(-10, 11)

        if mode in ("no_mask", "noweak"):

            ecg = batch[i]

            scale = np.random.uniform(0.9, 1.1)
            ecg = ecg * scale

            noise_std = 0.01 * ecg.std()
            ecg = ecg + noise_std * torch.randn_like(ecg)

            ecg = torch.roll(
                ecg,
                shifts=shift,
                dims=-1
            )

            batch[i] = ecg

        elif mode == "mask_only":

            masks = batch[i]

            # random full dropout: sometimes hide weak labels entirely
            if np.random.rand() < mask_dropout_p:
                masks = torch.zeros_like(masks)
            else:
                noise = mask_noise_std * torch.randn_like(masks)
                masks = (masks + noise).clamp(0.0, 1.0)

            masks = torch.roll(
                masks,
                shifts=shift,
                dims=-1
            )

            batch[i] = masks

        else:  # mode == "full"

            ecg = batch[i, 0:1]
            masks = batch[i, 1:]

            # --- ECG augmentation ---
            scale = np.random.uniform(0.9, 1.1)
            ecg = ecg * scale

            noise_std = 0.01 * ecg.std()
            ecg = ecg + noise_std * torch.randn_like(ecg)

            ecg = torch.roll(
                ecg,
                shifts=shift,
                dims=-1
            )

            # --- mask-channel augmentation ---
            if np.random.rand() < mask_dropout_p:
                masks = torch.zeros_like(masks)
            else:
                noise = mask_noise_std * torch.randn_like(masks)
                masks = (masks + noise).clamp(0.0, 1.0)

            masks = torch.roll(
                masks,
                shifts=shift,
                dims=-1
            )

            batch[i, 0:1] = ecg
            batch[i, 1:] = masks

    return batch

# =========================================================
# LOSSES
# =========================================================

def nt_xent(p1, p2, temp=0.2):
    """NT-Xent on the projection p (not on z), so instance discrimination
    does not push same-predicate segments apart in the embedding z."""

    B = p1.size(0)

    p = torch.cat([p1, p2], dim=0)

    sim = (p @ p.T) / temp

    mask = torch.eye(2 * B, device=p.device, dtype=torch.bool)

    sim = sim.masked_fill(mask, -1e9)

    positives = torch.cat([
        torch.arange(B, 2 * B),
        torch.arange(0, B)
    ]).to(p.device)

    return F.cross_entropy(sim, positives)


def predicate_supcon(z, y_p, temp=0.2):
    """SupCon for ONE predicate on the shared embedding z.
    y_p: 1 / 0 / -1 per sample.
      anchors   = samples with y_p == 1
      positives = the other samples with y_p == 1
      negatives = every other labelled sample (y_p == 0)
      y_p == -1 is left out entirely.
    Pulls each anchor towards ALL its positives (SupCon L_out)."""

    valid = y_p >= 0
    if valid.sum() < 2:
        return None

    z = F.normalize(z[valid], dim=1)
    y = y_p[valid]

    sim = (z @ z.T) / temp
    sim.fill_diagonal_(-1e9)

    pos_mask = (y[:, None] == 1) & (y[None, :] == 1)
    pos_mask.fill_diagonal_(False)

    anchors = pos_mask.any(dim=1)
    if not anchors.any():
        return None

    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    loss = -(log_prob * pos_mask).sum(1) / pos_mask.sum(1).clamp(min=1)

    return loss[anchors].mean()


def vicreg_loss(z):

    std = torch.sqrt(
        z.var(dim=0) + 1e-4
    )

    var_loss = torch.mean(
        F.relu(1 - std)
    )

    z = z - z.mean(dim=0)

    cov = (
        z.T @ z
    ) / (z.size(0) - 1)

    off_diag = cov.flatten()[:-1].view(
        z.size(1) - 1,
        z.size(1) + 1
    )[:, 1:].flatten()

    cov_loss = off_diag.pow(2).mean()

    return 25 * var_loss + cov_loss


def training_loss(z1, z2, p1, p2, yb, mode):
    """z1/z2: embeddings of the two views (evaluated space);
    p1/p2: their projections."""

    z1n, z2n = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    p1n, p2n = F.normalize(p1, dim=1), F.normalize(p2, dim=1)

    loss_ssl = nt_xent(p1n, p2n, TEMP)
    loss_reg = 0.1 * (vicreg_loss(z1n) + vicreg_loss(z2n))

    if mode == "noweak" or (mode == "no_mask" and not SUP_IN_NO_MASK):
        return loss_ssl + loss_reg

    z_both = torch.cat([z1n, z2n])
    terms = []
    for p in range(N_PRED):
        y_p = yb[:, p].long()
        l_p = predicate_supcon(z_both, torch.cat([y_p, y_p]), TEMP)
        if l_p is not None:
            terms.append(l_p)

    # every predicate present in the batch counts equally,
    # so the rare predicates are not drowned by "normal"
    loss_sup = torch.stack(terms).mean() if terms else z1n.new_zeros(())

    return 0.7 * loss_ssl + SUP_WEIGHT * loss_sup + loss_reg

# =========================================================
# VALIDATION
# =========================================================
@torch.no_grad()
def evaluate(model, val_loader, mode):
    model.eval()
    losses = []
    for xb, leadb, yb in val_loader:
        xb, leadb, yb = xb.to(DEVICE), leadb.to(DEVICE), yb.to(DEVICE)
        z1, p1 = model(augment(xb, mode), leadb)
        z2, p2 = model(augment(xb, mode), leadb)
        losses.append(training_loss(z1, z2, p1, p2, yb, mode).item())
    return float(np.mean(losses))

@torch.no_grad()
def embedding_stats(model, loader, mode):

    zs = []

    for xb, leadb, _ in loader:

        xb = xb.to(DEVICE)
        leadb = leadb.to(DEVICE)

        z, _ = model(xb, leadb)

        z = F.normalize(z, dim=1)

        zs.append(z.cpu())

    z = torch.cat(zs)

    std = z.std(dim=0)

    sim = z[:512] @ z[:512].T

    mask = ~torch.eye(
        len(sim),
        dtype=torch.bool
    )

    return {
        "embedding_std": std.mean().item(),
        "pair_sim_mean": sim[mask].mean().item(),
        "pair_sim_std": sim[mask].std().item(),
    }
# =========================================================
# TRAIN
# =========================================================

for MODE in MODES:

    # same starting point for every mode -> fair ablation
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("\n==============================")
    print(f"🚀 Training mode: {MODE}")
    print("==============================")

    if MODE in ("no_mask", "noweak"):

        x_train_mode = x_train[:, :1, :]
        x_val_mode   = x_val[:, :1, :]

    elif MODE == "mask_only":

        x_train_mode = x_train[:, 1:, :]
        x_val_mode   = x_val[:, 1:, :]

    else:

        x_train_mode = x_train
        x_val_mode   = x_val

    train_dataset = TensorDataset(
        x_train_mode,
        lead_train,
        y_train
    )

    val_dataset = TensorDataset(
        x_val_mode,
        lead_val,
        y_val
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=None if MODE == "noweak" else sampler,
        shuffle=(MODE == "noweak"),
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    model = PRAVRhythmEncoder(
        embed_dim=EMBED_DIM,
        proj_dim=EMBED_DIM,
        mode="no_mask" if MODE == "noweak" else MODE      # noweak: same 1-channel architecture as no_mask
    ).to(DEVICE)

    params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        params,
        lr=LR,
        weight_decay=1e-4
    )

    best_val = 1e9

    ckpt_dir = (
        f"{OUT_DIR}/checkpoints/"
        f"pr_av_rhythm_embedder"
    )

    os.makedirs(
        ckpt_dir,
        exist_ok=True
    )

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running = 0.0

        steps = 0

        for xb, leadb, yb in train_loader:

            xb = xb.to(DEVICE)

            leadb = leadb.to(DEVICE)

            yb = yb.to(DEVICE)

            # -------------------------------------------------
            # augmentations
            # -------------------------------------------------

            x1 = augment(xb, MODE)

            x2 = augment(xb, MODE)

            # -------------------------------------------------
            # forward
            # -------------------------------------------------

            z1, p1 = model(
                x1,
                leadb
            )

            z2, p2 = model(
                x2,
                leadb
            )

            loss = training_loss(z1, z2, p1, p2, yb, MODE)

            # -------------------------------------------------
            # optimize
            # -------------------------------------------------

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                params,
                MAX_GRAD_NORM
            )

            optimizer.step()

            running += loss.item()

            steps += 1

        # =====================================================
        # VALIDATION
        # =====================================================

        val_loss = evaluate(
            model,
            val_loader,
            MODE
        )
        stats = embedding_stats(
            model,
            val_loader,
            MODE
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train={running/max(steps,1):.4f} | "
            f"val={val_loss:.4f} | "
            f"emb_std={stats['embedding_std']:.6f} | "
            f"pair_sim={stats['pair_sim_mean']:.6f} ± {stats['pair_sim_std']:.6f}"
        )

        # =====================================================
        # CHECKPOINT
        # =====================================================

        if val_loss < best_val:

            best_val = val_loss

            torch.save(
                model.state_dict(),
                os.path.join(ckpt_dir, f"{MODE}_best_model.pt")
            )

            print("✅ Saved best model")

        if epoch % CKPT_EVERY == 0:

            torch.save(
                model.state_dict(),
                os.path.join(ckpt_dir, f"{MODE}_epoch_{epoch:03d}.pt")
            )

    # =========================================================
    # SAVE FINAL
    # =========================================================
    # Saved exactly as before, so the vector-store and purity scripts
    # work unchanged.

    final_path = (
        f"{OUT_DIR}/embeddings/"
        f"pr_av_rhythm_embedder_{MODE}.pt"
    )

    os.makedirs(
        os.path.dirname(final_path),
        exist_ok=True
    )

    model.load_state_dict(
        torch.load(
            os.path.join(ckpt_dir, f"{MODE}_best_model.pt"),
            map_location=DEVICE
        )
    )

    torch.save(
        model.state_dict(),
        final_path
    )

    print(
        f"\n✅ Saved final model -> {final_path}"
    )