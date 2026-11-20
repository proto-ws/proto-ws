# =========================================================
# snorkel_ptbxl_annotator/train_st_embedder_multilead.py
# =========================================================
import os, random, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, BatchSampler

from models.st_embedder import MultiLeadSTEmbedder

# =========================================================
# CONFIG
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 50
BATCH_SIZE = 256
LR = 1e-3
TEMP_INST = 0.3

EPISODE_LEN_SEC = 1.50
FS = 100
EPISODE_LEN = int(EPISODE_LEN_SEC * FS)

EMBED_DIM = 128

SIGNAL_FILE = "snorkel_ptbxl_annotator/outputs/st_episode_dataset.npy"
META_FILE   = "snorkel_ptbxl_annotator/outputs/st_episode_metadata.csv"

OUT_PATH = "snorkel_ptbxl_annotator/outputs/embeddings/st_embedder_multilead.pt"
CKPT_DIR = "snorkel_ptbxl_annotator/outputs/checkpoints/st_embedder"
CKPT_EVERY = 10

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

# =========================================================
# LOAD DATA (WITH VALIDATION SPLIT)
# =========================================================
print("📦 Loading ST episode dataset")

raw = np.load(SIGNAL_FILE)
meta = pd.read_csv(META_FILE)

train_mask = meta.strat_fold.isin(range(1, 9))
val_mask   = meta.strat_fold == 9

train_idx = np.where(train_mask)[0]
val_idx   = np.where(val_mask)[0]

meta_train = meta.iloc[train_idx].reset_index(drop=True)
meta_val   = meta.iloc[val_idx].reset_index(drop=True)

raw_train = raw[train_idx]
raw_val   = raw[val_idx]

# noweak: every train/val episode, as if the weak labels never existed (kept BEFORE the label filter below)
meta_train_all, raw_train_all = meta_train.copy(), raw_train
meta_val_all,   raw_val_all   = meta_val.copy(),   raw_val

mask_train = meta_train.label.isin(["up", "down", "none"])
mask_val   = meta_val.label.isin(["up", "down", "none"])

meta_train = meta_train[mask_train].reset_index(drop=True)
raw_train  = raw_train[mask_train.values]

meta_val = meta_val[mask_val].reset_index(drop=True)
raw_val  = raw_val[mask_val.values]

print("Train:", meta_train.label.value_counts())
print("Val:", meta_val.label.value_counts())

# =========================================================
# BUILD SIGNALS
# =========================================================
def build_signals(meta, raw):
    N, T = raw.shape
    signals = np.zeros((N, 4, EPISODE_LEN), np.float32)
    signals[:, 0, :] = raw

    for i, r in meta.iterrows():
        st_start = int(r.episode_st_start_sample)
        st_end   = int(r.episode_st_end_sample)

        signals[i, 1, st_start:st_end] = r.p_up
        signals[i, 2, st_start:st_end] = r.p_down
        signals[i, 3, st_start:st_end] = r.p_none

    return signals

signals_train = build_signals(meta_train, raw_train)
signals_val   = build_signals(meta_val, raw_val)

# =========================================================
# LABELS
# =========================================================
def build_labels(meta):
    lead = torch.tensor(meta.lead.values, dtype=torch.long)
    y = torch.tensor(meta.label.map({"up": 0, "down": 1, "none": 2}).values, dtype=torch.long)
    record = torch.tensor(meta.groupby("record").ngroup().values, dtype=torch.long)
    return lead, y, record

lead_train, y_train, record_train = build_labels(meta_train)
lead_val,   y_val,   record_val   = build_labels(meta_val)

# =========================================================
# DATASET
# =========================================================
class StratifiedRecordBatchSampler(BatchSampler):
    def __init__(self, y, record, batch_size):
        self.y = y.cpu().numpy()
        self.record = record.cpu().numpy()
        self.batch_size = batch_size

        self.class_indices = {
            c: np.where(self.y == c)[0].tolist()
            for c in np.unique(self.y)
        }

        self.num_classes = len(self.class_indices)
        assert batch_size >= self.num_classes
        self.per_class = batch_size // self.num_classes

    def __iter__(self):

        pools = {
            c: random.sample(v, len(v))
            for c, v in self.class_indices.items()
        }

        ptrs = {c: 0 for c in pools}

        while True:
            batch = []
            used_records = set()

            for c, pool in pools.items():
                added = 0
                while added < self.per_class:

                    if ptrs[c] >= len(pool):
                        return

                    idx = pool[ptrs[c]]
                    ptrs[c] += 1

                    rec = self.record[idx]
                    if rec in used_records:
                        continue

                    batch.append(idx)
                    used_records.add(rec)
                    added += 1

            if len(batch) == 0:
                return

            yield batch

    def __len__(self):
        return len(self.y) // self.batch_size


class RecordBatchSampler(BatchSampler):
    """Label-free version of StratifiedRecordBatchSampler: episodes in random order, at most one episode per
    record in a batch (an episode whose record is already in the batch is skipped, as there). No classes."""
    def __init__(self, record, batch_size):
        self.record = record.cpu().numpy()
        self.batch_size = batch_size

    def __iter__(self):
        batch, used = [], set()
        for idx in np.random.permutation(len(self.record)):
            rec = self.record[idx]
            if rec in used:
                continue
            batch.append(int(idx))
            used.add(rec)
            if len(batch) == self.batch_size:
                yield batch
                batch, used = [], set()

    def __len__(self):
        return len(self.record) // self.batch_size


class EpisodeDataset(Dataset):
    def __init__(self, x, lead, y, record):
        self.x = x
        self.lead = lead
        self.y = y
        self.record = record

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.lead[idx], self.y[idx], self.record[idx]

# =========================================================
# AUGMENTATION (UNCHANGED)
# =========================================================
def augment(batch, mode):
    batch = batch.clone()

    for i in range(batch.size(0)):
        shift = torch.randint(-20, 21, (1,)).item()

        if mode in ("no_mask", "noweak"):
            ecg = batch[i]
            ecg = torch.roll(ecg, shift, dims=1)
            noise = 0.01 * ecg.std()
            ecg = ecg + noise * torch.randn_like(ecg)
            batch[i] = ecg

        elif mode == "mask_only":
            masks = batch[i]
            masks = torch.roll(masks, shift, dims=1)
            batch[i] = masks

        else:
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
def nt_xent(z1, z2, temp=0.15):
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


def supervised_contrastive(z, y, temp=0.1):
    sim = z @ z.T / temp
    same = torch.eq(y[:, None], y[None, :])

    mask = same.float()
    logits_mask = torch.ones_like(mask) - torch.eye(len(y), device=z.device)

    mask = mask * logits_mask
    exp_sim = torch.exp(sim) * logits_mask
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

    denom = torch.clamp(mask.sum(1), min=1)
    mean_log_prob_pos = (mask * log_prob).sum(1) / denom

    return -mean_log_prob_pos.mean()


def vicreg_loss(z):
    B, D = z.shape
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = torch.mean(F.relu(1 - std))

    z = z - z.mean(dim=0)
    cov = (z.T @ z) / (B - 1)

    off_diag = cov.flatten()[:-1].view(D - 1, D + 1)[:, 1:].flatten()
    cov_loss = off_diag.pow(2).mean()

    return 25 * var_loss + cov_loss


def polarity_margin_loss(z, y, margin=0.4):
    sim = z @ z.T
    up_mask = y == 0
    down_mask = y == 1

    if up_mask.sum() == 0 or down_mask.sum() == 0:
        return torch.tensor(0.0, device=z.device)

    cross_sim = sim[up_mask][:, down_mask]
    return torch.relu(cross_sim - margin).mean()


def flat_margin_loss(z, y, margin=0.3):
    sim = z @ z.T

    flat_mask = y == 2
    up_mask   = y == 0
    down_mask = y == 1

    if flat_mask.sum() == 0:
        return torch.tensor(0.0, device=z.device)

    loss = 0.0
    if up_mask.sum() > 0:
        loss += torch.relu(sim[up_mask][:, flat_mask] - margin).mean()
    if down_mask.sum() > 0:
        loss += torch.relu(sim[down_mask][:, flat_mask] - margin).mean()

    return loss

# =========================================================
# CHECKPOINT (UNCHANGED)
# =========================================================
def save_checkpoint_and_embeddings(epoch, MODE, model, probe_x, probe_lead, probe_y, CKPT_DIR):
    print(f"[{MODE}] Epoch {epoch} | saving checkpoint...")
    os.makedirs(CKPT_DIR, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"{MODE}_model_epoch_{epoch:03d}.pt"))

    with torch.no_grad():
        model.eval()
        z, _ = model(probe_x, probe_lead)
        z = F.normalize(z, dim=1)

    torch.save(
        {"epoch": epoch, "embeddings": z.cpu(), "labels": probe_y.cpu(), "lead": probe_lead.cpu()},
        os.path.join(CKPT_DIR, f"{MODE}_embeddings_epoch_{epoch:03d}.pt")
    )

# =========================================================
# VALIDATION
# =========================================================
@torch.no_grad()
def evaluate(model, loader, mode):

    model.eval()

    total_loss = 0.0
    steps = 0

    with torch.no_grad():

        for xb, lb, yb, rb in loader:

            xb = xb.to(DEVICE)
            lb = lb.to(DEVICE)
            yb = yb.to(DEVICE)

            # =====================================================
            # 🔥 CRITICAL FIX: use TWO augmented views (like training)
            # =====================================================
            x1 = augment(xb, mode)
            x2 = augment(xb, mode)

            z1_raw, p1 = model(x1, lb)
            z2_raw, p2 = model(x2, lb)

            # =====================================================
            # NORMALIZATION
            # =====================================================
            z1 = F.normalize(z1_raw, dim=1)
            z2 = F.normalize(z2_raw, dim=1)
            p1 = F.normalize(p1, dim=1)
            p2 = F.normalize(p2, dim=1)

            # =====================================================
            # LOSS (UNCHANGED)
            # =====================================================
            if mode in ("no_mask", "noweak"):
                loss = (
                    nt_xent(z1, z2, TEMP_INST) +
                    0.1 * (vicreg_loss(z1_raw) + vicreg_loss(z2_raw))
                )
            else:
                loss = (
                    0.3 * nt_xent(z1, z2, TEMP_INST) +
                    #0.1 * supervised_contrastive(z1, yb) +
                    0.1 * (vicreg_loss(z1_raw) + vicreg_loss(z2_raw)) +
                    0.5 * polarity_margin_loss(z1, yb) +
                    0.5 * flat_margin_loss(z1, yb)
                )

            total_loss += loss.item()
            steps += 1

    return total_loss / max(1, steps)

# =========================================================
# PROBE
# =========================================================
PROBE_SIZE = 2048
rng = np.random.RandomState(123)
probe_idx = rng.choice(len(signals_train), PROBE_SIZE, replace=False)

# =========================================================
# TRAIN
# =========================================================
# "noweak" = ECG only and NO weak label anywhere: all episodes (no up/down/none filter), label-free batches
# (RecordBatchSampler), label-free loss. Same architecture as no_mask.
# Run it alone so the existing embedders are not retrained:   python train_st_embedder_multilead.py --modes noweak
ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="full,no_mask,mask_only")
ap.add_argument("--epochs", type=int, default=EPOCHS, help="e.g. 1 for a smoke run")
_args = ap.parse_args()
MODES = [m.strip() for m in _args.modes.split(",") if m.strip()]
EPOCHS = _args.epochs
assert set(MODES) <= {"full", "no_mask", "mask_only", "noweak"}, MODES

for MODE in MODES:

    print(f"\n==============================")
    print(f"🚀 Training mode: {MODE}")
    print(f"==============================")

    if MODE == "noweak":
        train_signals_mode = raw_train_all[:, None, :].astype(np.float32)    # channel 0 = raw ECG, as in build_signals
        val_signals_mode   = raw_val_all[:, None, :].astype(np.float32)
    elif MODE == "no_mask":
        train_signals_mode = signals_train[:, :1, :]
        val_signals_mode   = signals_val[:, :1, :]
    elif MODE == "mask_only":
        train_signals_mode = signals_train[:, 1:, :]
        val_signals_mode   = signals_val[:, 1:, :]
    else:
        train_signals_mode = signals_train[:, :, :]
        val_signals_mode   = signals_val[:, :, :]

    x_train = torch.tensor(train_signals_mode, dtype=torch.float32)
    x_val   = torch.tensor(val_signals_mode, dtype=torch.float32)

    if MODE == "noweak":                       # lead / record only; y is a dummy (never used by the noweak loss)
        m_lead_tr = torch.tensor(meta_train_all.lead.values, dtype=torch.long)
        m_rec_tr  = torch.tensor(meta_train_all.groupby("record").ngroup().values, dtype=torch.long)
        m_lead_va = torch.tensor(meta_val_all.lead.values, dtype=torch.long)
        m_rec_va  = torch.tensor(meta_val_all.groupby("record").ngroup().values, dtype=torch.long)
        m_y_tr, m_y_va = torch.zeros(len(m_lead_tr), dtype=torch.long), torch.zeros(len(m_lead_va), dtype=torch.long)
        m_probe = np.random.RandomState(123).choice(len(x_train), min(PROBE_SIZE, len(x_train)), replace=False)
        make_sampler = lambda: RecordBatchSampler(m_rec_tr, BATCH_SIZE)
        val_sampler = RecordBatchSampler(m_rec_va, BATCH_SIZE)
    else:
        m_lead_tr, m_y_tr, m_rec_tr = lead_train, y_train, record_train
        m_lead_va, m_y_va, m_rec_va = lead_val, y_val, record_val
        m_probe = probe_idx
        make_sampler = lambda: StratifiedRecordBatchSampler(y_train, record_train, BATCH_SIZE)
        val_sampler = StratifiedRecordBatchSampler(y_val, record_val, BATCH_SIZE)

    train_dataset = EpisodeDataset(x_train, m_lead_tr, m_y_tr, m_rec_tr)
    val_dataset   = EpisodeDataset(x_val, m_lead_va, m_y_va, m_rec_va)

    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler)

    probe_x = x_train[m_probe].to(DEVICE)
    probe_lead = m_lead_tr[m_probe].to(DEVICE)
    probe_y = m_y_tr[m_probe].to(DEVICE)

    model = MultiLeadSTEmbedder(EMBED_DIM, mode="no_mask" if MODE == "noweak" else MODE).to(DEVICE)

    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=1e-4
    )

    for epoch in range(1, EPOCHS + 1):

        model.train()
        sampler = make_sampler()
        loader = DataLoader(train_dataset, batch_sampler=sampler)

        running = 0.0
        steps = 0

        for xb, lb, yb, rb in loader:

            xb, lb, yb = xb.to(DEVICE), lb.to(DEVICE), yb.to(DEVICE)

            x1 = augment(xb, MODE)
            x2 = augment(xb, MODE)

            z1_raw, p1 = model(x1, lb)
            z2_raw, p2 = model(x2, lb)

            z1 = F.normalize(z1_raw, dim=1)
            z2 = F.normalize(z2_raw, dim=1)
            p1 = F.normalize(p1, dim=1)
            p2 = F.normalize(p2, dim=1)

            if MODE in ("no_mask", "noweak"):
                loss = nt_xent(z1, z2, TEMP_INST) + 0.1 * (vicreg_loss(z1_raw) + vicreg_loss(z2_raw))
            else:
                loss = (
                    0.3 * nt_xent(z1, z2, TEMP_INST) +
                    #0.1 * supervised_contrastive(z1, yb) +
                    0.1 * (vicreg_loss(z1_raw) + vicreg_loss(z2_raw)) +
                    0.5 * polarity_margin_loss(z1, yb) +
                    0.5 * flat_margin_loss(z1, yb)
                )
                
            if epoch % 500 == 0:
                print(
                        f"ssl={nt_xent(z1,z2,TEMP_INST).item():.3f} "
                        f"sup={supervised_contrastive(z1,yb).item():.3f} "
                        f"pol={polarity_margin_loss(z1,yb).item():.3f} "
                        f"flat={flat_margin_loss(z1,yb).item():.3f}"
                    )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.parameters()), 1.0
            )
            opt.step()

            running += loss.item()
            steps += 1

        val_loss = evaluate(model, val_loader, MODE)

        if epoch % CKPT_EVERY == 0 or epoch == 1:

            print(f"[{MODE}] Epoch {epoch} | train={running/max(1,steps):.4f} | val={val_loss:.4f}")

            save_checkpoint_and_embeddings(
                epoch,
                MODE,
                model,
                probe_x,
                probe_lead,
                probe_y,
                CKPT_DIR
            )

    torch.save(model.state_dict(), OUT_PATH.replace(".pt", f"_{MODE}.pt"))

    print(f"\n✅ Saved final model ({MODE})")