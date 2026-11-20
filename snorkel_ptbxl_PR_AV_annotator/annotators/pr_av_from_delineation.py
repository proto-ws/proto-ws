# snorkel_ptbxl_PR_AV_annotator/annotators/pr_av_from_delineation.py

import numpy as np
from snorkel.labeling import labeling_function
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression
from scipy.signal import butter, filtfilt

# =========================================================
# LABEL SPACE (TEMPORAL PR/AV)
# =========================================================

ABSTAIN = -1

NORMAL             = 0
FIRST_DEG_AVB      = 1
WENCKEBACH         = 2
MOBITZ_II          = 3
HIGH_GRADE_BLOCK   = 4
SHORT_PR           = 5

CARDINALITY = 6
# =========================================================
# DELINEATION CHANNELS (PTB-XL order)
# =========================================================
P_ON     = 0
P_OFF    = 4
QRS_ON   = 6
R_PEAK   = 10

FS = 100
EPS = 1e-6
# =========================================================
# 🔧 FIXES (see diagnostic run + explanation):
#
# 1) extract_centers_dynamic now MERGES delineation blobs that are closer
#    together than MERGE_GAP_SAMPLES. On confirmed-normal hearts, channel 0
#    (P_ON) was producing ~2.4 separate blobs per true beat (87% of beats
#    had >=2 candidates) -- a single true event splitting into multiple
#    contiguous clusters due to mask-threshold noise. This was the root
#    cause of several downstream problems: `nearest_before_within` always
#    grabs the CLOSEST candidate, so a spurious blob nearer to QRS than the
#    true P-onset silently shortens the measured PR interval (explains why
#    short_pr_fraction tracked AV-block severity instead of being flat),
#    and leftover unmatched duplicate blobs were being counted as dropped
#    beats on NORMAL hearts (has_drop=0.42 on NORM, HIGHER than on 1AVB).
#
# 2) PR_MATCH_MAX_MS widens the P->QRS pairing window from 320ms to 600ms.
#    True 1AVB can exceed 320ms; the old window silently excluded exactly
#    the most severe (most diagnostic) 1AVB beats from the PR average,
#    which is why confirmed-1AVB hearts measured a median PR of 190ms --
#    under the 200ms clinical threshold that defines the condition.
#
# 3) extract_temporal_pr_features no longer calls np.mean/np.std on an
#    empty pr_values array (this was throwing "Mean of empty slice" /
#    "invalid value encountered" RuntimeWarnings whenever a segment had
#    zero conducted beats but >=3 dropped beats, e.g. likely 2AVB/3AVB
#    cases). Those stats are now explicit NaN instead of a noisy warning.
#
# 4) A new `pr_physiologically_valid` field is returned. In true complete
#    heart block (3AVB), atria and ventricles are dissociated, so "nearest
#    preceding P" pairs two causally UNRELATED events -- any PR-derived
#    feature (pr_mean_ms, long/short_pr_fraction) is not measuring what it
#    claims to measure for those segments. This flag lets downstream code
#    (labeling functions, feature consumers) ignore PR-based features when
#    conduction is too sparse/irregular for the pairing assumption to hold,
#    while still trusting drop-count/conduction-ratio features.
# =========================================================
MERGE_GAP_SAMPLES = 8     # ~40ms at FS=100: merges split blobs from one true
                          # event, without merging two genuinely separate beats
PR_MATCH_MAX_MS = 600     # widened from 320ms; see note (2) above
RR_CV_MAX = 0.10   # provisional
# =========================================================
# SIGNAL HELPERS
# =========================================================

def extract_centers(mask_column, percentile=90):
    """Legacy / simple version (no blob-merging). Not called by
    extract_pr_beats -- kept only for backward compatibility with any
    external callers. Prefer extract_centers_dynamic."""
    if np.all(mask_column == 0):
        return np.array([], dtype=int)

    thresh = np.percentile(mask_column, percentile)
    binary = mask_column > thresh
    idx = np.where(binary)[0]
    if len(idx) == 0:
        return np.array([], dtype=int)

    centers = []
    start = idx[0]
    for i in range(1, len(idx)):
        if idx[i] != idx[i-1] + 1:
            centers.append((start + idx[i-1]) // 2)
            start = idx[i]
    centers.append((start + idx[-1]) // 2)
    return np.array(centers, dtype=int)


# =========================================================
# SIGNAL HELPERS
# =========================================================

def extract_centers_dynamic(mask_column, percentile=95, merge_gap=MERGE_GAP_SAMPLES):
    """
    Threshold `mask_column` at the given percentile, cluster contiguous
    above-threshold runs, then MERGE clusters that are closer together than
    `merge_gap` samples (these are almost always one true event split by
    threshold noise, not two separate events -- see the diagnostic data in
    the module docstring above). Each merged cluster's center is the
    confidence-weighted centroid of its samples, rather than the plain
    index midpoint, so a merged cluster's center still reflects where the
    mask was strongest.
    """

    if np.all(mask_column == 0):
        return np.array([], dtype=int)

    thresh = np.percentile(mask_column, percentile)

    binary_mask = mask_column > thresh
    idx = np.where(binary_mask)[0]

    if len(idx) == 0:
        return np.array([], dtype=int)

    # ---- raw contiguous clusters -> (start, end) ----
    raw_clusters = []
    start = idx[0]
    for i in range(1, len(idx)):
        if idx[i] != idx[i - 1] + 1:
            raw_clusters.append((start, idx[i - 1]))
            start = idx[i]
    raw_clusters.append((start, idx[-1]))

    # ---- merge clusters separated by a small gap (split-blob fix) ----
    merged = [list(raw_clusters[0])]
    for s, e in raw_clusters[1:]:
        if s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e   # swallow this cluster into the previous one
        else:
            merged.append([s, e])

    # ---- confidence-weighted center per merged cluster ----
    centers = []
    for s, e in merged:
        seg = mask_column[s:e + 1]
        w = seg - seg.min()
        if w.sum() <= 0:
            c = (s + e) // 2
        else:
            c = int(round(s + np.average(np.arange(e - s + 1), weights=w)))
        centers.append(c)

    return np.array(centers, dtype=int)


def highpass(signal, fs, low=8, high=25):

    b, a = butter(
        2,
        [low / (fs / 2), high / (fs / 2)],
        btype="band"
    )

    return filtfilt(b, a, signal)


def nearest_before_within(
    arr,
    x,
    min_dist,
    max_dist,
    used=None
):

    if arr.size == 0:
        return None

    candidates = arr[arr < x]

    if len(candidates) == 0:
        return None

    dists = x - candidates

    valid = (
        (dists >= min_dist)
        & (dists <= max_dist)
    )

    candidates = candidates[valid]

    if len(candidates) == 0:
        return None

    # prefer nearest previous
    candidates = candidates[::-1]

    for c in candidates:

        if used is None or c not in used:
            return c

    return None
# =====================================================================================
# PATCH for snorkel_ptbxl_PR_AV_annotator/annotators/pr_av_from_delineation.py
#
#   1) paste the CONSTANTS block directly below `PR_MATCH_MAX_MS = 600`
#   2) paste the HELPER + the whole FUNCTION in place of the old `extract_pr_beats`
#      (everything else in the file stays unchanged)
#
# What changed (all switchable, defaults = new behaviour):
#   * debug=None hook: pass a dict and it is filled with the R peaks / P / QRS-onset centres / drop counters
#   * a "dropped beat" now needs EVIDENCE FROM THE SIGNAL:  no R peak (found without the RR filter)
#     within DROP_R_WINDOW_MS after the P onset.  The old rule used the delineation only: when the delineation
#     missed ONE QRS-onset blob, the "RR gap" doubled and a normal beat was counted as dropped.
#   * extra guards against false drops: duplicate P blob next to an already used P, P too close to the end of the
#     record to decide, and (REQUIRE_PAUSE) a real ventricular pause around the P.
#   * the old rule is kept as DROP_MODE = "legacy" so diag.py can compare old vs new on the same ECGs.
#   * the RR-consistency filter can be switched off (APPLY_RR_FILTER); it removes the R peak that FOLLOWS a pause,
#     i.e. exactly the evidence of a dropped beat.  Default stays ON (unchanged behaviour of beat matching).
#   * np.NaN -> np.nan (np.NaN was removed in NumPy 2.0)
# =====================================================================================

# ---------------------------------- CONSTANTS (paste below PR_MATCH_MAX_MS) ---------------------------------
DROP_MODE = "raw_r"                          # "raw_r" = new rule | "legacy" = old delineation-only rule
DROP_R_WINDOW_MS = PR_MATCH_MAX_MS + 150     # a P followed by an R peak within this window is NOT a dropped beat
P_DUP_GUARD_MS = 200                         # unmatched P within this distance of a used P = split blob, not a P wave
REQUIRE_PAUSE = False                         # dropped beat must create a ventricular pause (> PAUSE_FACTOR * median RR)
PAUSE_FACTOR = 1.5                           # (REQUIRE_PAUSE=False also finds persistent 2:1 block, but more false drops)
APPLY_RR_FILTER = True                       # old behaviour; set False to keep R peaks that follow a pause
RR_CONSISTENCY_FRAC = 0.3                    # old hard-coded 0.3
ENERGY_DROP_PCT = 0


# ---------------------------------- HELPER (paste above extract_pr_beats) ----------------------------------
def _collapse_r_candidates(cands, ecg, slope_energy, fs):
    """energy filter (drop the weakest 5 %) + refractory collapse -> one R index per QRS complex
    (identical to the code that used to be inline in extract_pr_beats)"""
    cands = np.asarray(cands, dtype=int)
    if len(cands) == 0:
        return np.array([], dtype=int)
    T = len(ecg)
    slope_window = int(0.03 * fs)
    energies = np.array([
        np.sum(slope_energy[max(0, i - slope_window):min(T, i + slope_window)]) for i in cands
    ])
    keep = np.sort(cands[energies >= np.percentile(energies, ENERGY_DROP_PCT)])
    if len(keep) == 0:
        return np.array([], dtype=int)

    refractory = int(0.18 * fs)
    out = []
    cluster = [keep[0]]
    for idx in keep[1:]:
        if idx - cluster[-1] < refractory:
            cluster.append(idx)
        else:
            out.append(max(cluster, key=lambda i: abs(ecg[i])))
            cluster = [idx]
    out.append(max(cluster, key=lambda i: abs(ecg[i])))
    return np.array(out, dtype=int)


# ---------------------------------- FUNCTION (replaces the old extract_pr_beats) ---------------------------
def extract_pr_beats(ecg, delineation, fs=FS, lead=None, debug=None):
    """
    Returns the list of beat dicts (conducted / unconducted / dropped), as before.

    debug : optional dict that is filled with intermediate results:
        status      "ok" or the reason for an early exit
        raw_r       R peaks AFTER the RR-consistency filter (used for beat matching)
        all_r       R peaks WITHOUT the RR-consistency filter (used as QRS evidence for drops)
        p_on        P-onset centres from the delineation
        qrs_on      QRS-onset centres from the delineation
        r_seg       R-peak centres from the delineation
        median_rr   median RR of the raw peak list (legacy definition)
        drop_stats  counters: how many unmatched P's were accepted / rejected, and why
    """
    if debug is None:
        debug = {}

    T = len(ecg)
    beats = []
    debug.update(status="ok", T=T, fs=fs, drop_mode=DROP_MODE)

    # =====================================================
    # PREPROCESS
    # =====================================================
    d_ecg = np.diff(ecg, prepend=ecg[0])
    slope_energy = d_ecg ** 2
    ecg_hp = highpass(ecg.copy(), fs)

    # =====================================================
    # INITIAL PEAK DETECTION
    # =====================================================
    candidates, _ = find_peaks(
        np.abs(ecg_hp),
        distance=int(0.25 * fs),
        height=np.percentile(np.abs(ecg_hp), 90)
    )

    if len(candidates) < 3:
        debug["status"] = "fewer_than_3_peaks"
        return []

    median_rr = float(np.median(np.diff(candidates)))          # legacy definition (raw peak list)

    # QRS evidence WITHOUT the RR filter: every QRS complex that exists in the signal
    all_r_idx = _collapse_r_candidates(candidates, ecg, slope_energy, fs)

    # =====================================================
    # RR CONSISTENCY FILTER (unchanged behaviour when APPLY_RR_FILTER=True)
    # =====================================================
    if APPLY_RR_FILTER:
        rr = np.diff(candidates)
        valid = np.where(np.abs(rr - median_rr) < RR_CONSISTENCY_FRAC * median_rr)[0]
        candidates = candidates[valid + 1]

    if len(candidates) == 0:
        debug["status"] = "no_peak_after_rr_filter"
        return []

    # =====================================================
    # ENERGY SCORING + REFRACTORY COLLAPSE
    # =====================================================
    raw_r_idx = _collapse_r_candidates(candidates, ecg, slope_energy, fs)

    if len(raw_r_idx) < 3:
        debug["status"] = "fewer_than_3_R"
        return []

    # =====================================================
    # DELINEATION EXTRACTION
    # =====================================================
    p_on_idx = extract_centers_dynamic(delineation[:, P_ON], percentile=90)
    qrs_on_idx = extract_centers_dynamic(delineation[:, QRS_ON], percentile=90)
    r_seg_idx = extract_centers_dynamic(delineation[:, R_PEAK], percentile=95)

    used_p = set()
    used_q = set()

    # =====================================================
    # MAIN MATCHING LOOP (unchanged)
    # =====================================================
    pr_max_dist = int(PR_MATCH_MAX_MS / 1000 * fs)

    for beat_idx, r_raw in enumerate(raw_r_idx):

        q = nearest_before_within(
            qrs_on_idx, r_raw,
            min_dist=int(0.01 * fs), max_dist=int(0.12 * fs), used=used_q
        )

        if q is None:
            beats.append({
                "beat_index": beat_idx, "r_sample": int(r_raw), "pr_interval_ms": np.nan,
                "is_conducted": False, "is_dropped": False,
                "p_on_sample": None, "qrs_on_sample": None
            })
            continue

        p = nearest_before_within(
            p_on_idx, q,
            min_dist=int(0.06 * fs), max_dist=pr_max_dist, used=used_p
        )

        if p is None:
            beats.append({
                "beat_index": beat_idx, "r_sample": int(r_raw), "pr_interval_ms": np.nan,
                "is_conducted": False, "is_dropped": False,
                "p_on_sample": None, "qrs_on_sample": int(q)
            })
            continue

        pr_ms = (q - p) / fs * 1000

        if pr_ms is None or not np.isfinite(pr_ms):
            beats.append({
                "beat_index": beat_idx, "r_sample": int(r_raw), "pr_interval_ms": np.nan,
                "is_conducted": False, "is_dropped": False,
                "p_on_sample": int(p), "qrs_on_sample": int(q)
            })
            continue

        used_p.add(p)
        used_q.add(q)

        beats.append({
            "beat_index": beat_idx, "r_sample": int(r_raw), "pr_interval_ms": float(pr_ms),
            "is_conducted": True, "is_dropped": False,
            "p_on_sample": int(p), "qrs_on_sample": int(q)
        })

    # =====================================================
    # DROPPED BEATS
    # =====================================================
    stats = dict(n_unmatched_p=0, accepted=0,
                 rej_dup=0, rej_edge=0, rej_r_in_window=0, rej_no_pause=0,     # new rule
                 acc_no_future_qrs=0, acc_long_gap=0, rej_delin_qrs=0)                            # legacy rule

    if DROP_MODE == "legacy":
        # ---------- old rule: delineation only (kept verbatim for A/B comparison) ----------
        for p in p_on_idx:
            if p in used_p:
                continue
            stats["n_unmatched_p"] += 1

            future_qrs = qrs_on_idx[qrs_on_idx > p]

            if len(future_qrs) == 0:
                stats["acc_no_future_qrs"] += 1
                stats["accepted"] += 1
                beats.append({
                    "beat_index": len(beats), "r_sample": None, "pr_interval_ms": np.nan,
                    "is_conducted": False, "is_dropped": True,
                    "p_on_sample": int(p), "qrs_on_sample": None
                })
                continue

            nearest_q = future_qrs[0]
            pr_ms = (nearest_q - p) / fs * 1000

            if PR_MATCH_MAX_MS < pr_ms < 2000:
                prev_qrs = qrs_on_idx[qrs_on_idx < p]
                if len(prev_qrs) > 0:
                    rr_gap = nearest_q - prev_qrs[-1]
                    if rr_gap > 1.5 * median_rr:
                        stats["acc_long_gap"] += 1
                        stats["accepted"] += 1
                        beats.append({
                            "beat_index": len(beats), "r_sample": None, "pr_interval_ms": np.nan,
                            "is_conducted": False, "is_dropped": True,
                            "p_on_sample": int(p), "qrs_on_sample": None
                        })
    else:
        # ---------- new rule: a drop needs a P wave WITHOUT a QRS complex in the signal ----------
        r_win = int(DROP_R_WINDOW_MS / 1000 * fs)
        dup_guard = int(P_DUP_GUARD_MS / 1000 * fs)
        used_p_arr = np.array(sorted(used_p), dtype=int)
        median_rr_all = float(np.median(np.diff(all_r_idx))) if len(all_r_idx) >= 2 else median_rr
        qrs_delin = np.unique(np.concatenate([qrs_on_idx, r_seg_idx])).astype(int)
        qrs_any = np.unique(np.concatenate([all_r_idx, qrs_delin])).astype(int)

        for p in p_on_idx:
            if p in used_p:
                continue
            stats["n_unmatched_p"] += 1

            # (1) split blob of an already used P wave, not a separate atrial event
            if used_p_arr.size and np.min(np.abs(used_p_arr - p)) < dup_guard:
                stats["rej_dup"] += 1
                continue

            # (2) too close to the end of the record: the QRS may simply lie beyond the end -> undecidable
            if p + r_win >= T:
                stats["rej_edge"] += 1
                continue

            # (3) any QRS complex after this P?
            if ((all_r_idx > p) & (all_r_idx <= p + r_win)).any():
                stats["rej_r_in_window"] += 1
                continue
            # (3b) a beat the R detector missed is still visible in the delineation
            if ((qrs_delin > p) & (qrs_delin <= p + r_win)).any():
                stats["rej_delin_qrs"] += 1
                continue

            # (4) a dropped beat leaves a ventricular pause around the P wave
            if REQUIRE_PAUSE:
                prev_r = qrs_any[qrs_any <= p]
                next_r = qrs_any[qrs_any > p]
                if (prev_r.size == 0 or next_r.size == 0
                        or (next_r[0] - prev_r[-1]) <= PAUSE_FACTOR * median_rr_all):
                    stats["rej_no_pause"] += 1
                    continue

            stats["accepted"] += 1
            beats.append({
                "beat_index": len(beats), "r_sample": None, "pr_interval_ms": np.nan,
                "is_conducted": False, "is_dropped": True,
                "p_on_sample": int(p), "qrs_on_sample": None
            })

    # =====================================================
    # SORT TEMPORALLY + RE-INDEX (unchanged)
    # =====================================================
    beats = sorted(
        beats,
        key=lambda x: (
            x["p_on_sample"] if x["p_on_sample"] is not None
            else x["r_sample"] if x["r_sample"] is not None
            else 1e9
        )
    )
    for i, b in enumerate(beats):
        b["beat_index"] = i
    rr_all = np.diff(all_r_idx)
    rr_cv_all = float(np.std(rr_all) / np.mean(rr_all)) if len(rr_all) >= 3 else float("nan")
    for b in beats:
        b["rr_cv_all"] = rr_cv_all

    debug.update(raw_r=raw_r_idx, all_r=all_r_idx, p_on=p_on_idx, qrs_on=qrs_on_idx, r_seg=r_seg_idx,
                 median_rr=median_rr, drop_stats=stats)
    return beats
def extract_temporal_pr_features(beats, fs=FS):

    # =====================================================
    # FILTER BEATS
    # =====================================================

    conducted = [
        b for b in beats
        if b["is_conducted"]
        and np.isfinite(b["pr_interval_ms"])
    ]

    dropped = [
        b for b in beats
        if b["is_dropped"] and b["p_on_sample"] is not None
    ]

    if (len(conducted) + len(dropped)) < 3:
        return None

    pr_values = np.array([
        b["pr_interval_ms"]
        for b in conducted
    ])

    # 🔧 fix (3): guard against zero conducted beats (e.g. likely 2AVB/3AVB
    # segments with >=3 dropped beats but no clean conduction) so we never
    # call np.mean/np.std on an empty array.
    HAVE_PR = len(pr_values) > 0

    # =====================================================
    # INIT CAUSAL STORAGE
    # =====================================================

    causal = {
        "wenckebach": [],
        "mobitz_ii": [],
        "first_degree": [],
        "short_pr": [],
        "high_grade": [],
        "normal": []
    }

    # =====================================================
    # DELTA PR
    # =====================================================

    delta_pr = np.diff(pr_values)

    progressive_pairs = delta_pr > 8

    n_progressive_pairs = int(progressive_pairs.sum())

    # longest progressive run
    max_progressive_run = 0
    run = 0

    for p in progressive_pairs:
        if p:
            run += 1
            max_progressive_run = max(max_progressive_run, run)
        else:
            run = 0

    # =====================================================
    # DROP DETECTION
    # =====================================================

    dropped_positions = [
        i for i, b in enumerate(beats)
        if b["is_dropped"]
    ]

    has_drop = len(dropped_positions) > 0

    # =====================================================
    # STABLE PR BEFORE DROP
    # =====================================================

    stable_pr_before_drop = False

    if has_drop:

        for drop_idx in dropped_positions:

            prev_pr = []
            i = drop_idx - 1

            while i >= 0 and len(prev_pr) < 3:
                b = beats[i]
                if b["is_conducted"] and np.isfinite(b["pr_interval_ms"]):
                    prev_pr.append(b["pr_interval_ms"])
                i -= 1

            if len(prev_pr) >= 3 and np.std(prev_pr) < 12:
                stable_pr_before_drop = True
                break

    # =====================================================
    # LONG / SHORT PR
    # =====================================================

    # 🔧 fix (3): explicit NaN instead of np.mean(empty array)
    long_pr_fraction = float(np.mean(pr_values > 200)) if HAVE_PR else float("nan")
    short_pr_fraction = float(np.mean(pr_values < 120)) if HAVE_PR else float("nan")

    # =====================================================
    # CONDUCTION RATIO
    # =====================================================

    n_conducted = len(conducted)
    n_dropped = len(dropped)

    valid_cycles = n_conducted + n_dropped

    conduction_ratio = n_conducted / max(valid_cycles, 1)

    # =====================================================
    # ================= CAUSAL EXTRACTION ==================
    # =====================================================

    # -------------------------
    # WENCKEBACH
    # -------------------------
    if len(pr_values) > 1:

        progressive = delta_pr > 8

        run = []
        best_run = []

        for i, p in enumerate(progressive):
            if p:
                run.append(i)
                if len(run) > len(best_run):
                    best_run = run.copy()
            else:
                run = []

        if len(best_run) >= 2 and has_drop:

            idxs = set()

            for i in best_run:
                idxs.add(conducted[i]["beat_index"])
                idxs.add(conducted[i + 1]["beat_index"])

            # attach nearest drop AFTER run
            last_idx = conducted[best_run[-1] + 1]["beat_index"]

            drop_idx = None
            for b in beats:
                if b["beat_index"] > last_idx and b["is_dropped"]:
                    drop_idx = b["beat_index"]
                    break

            if drop_idx is not None:
                idxs.add(drop_idx)

            causal["wenckebach"] = sorted(list(idxs))

    # -------------------------
    # MOBITZ II
    # -------------------------
    if has_drop and stable_pr_before_drop:

        for drop_idx in dropped_positions:

            prev = []
            i = drop_idx - 1

            while i >= 0 and len(prev) < 3:
                b = beats[i]
                if b["is_conducted"] and np.isfinite(b["pr_interval_ms"]):
                    prev.append(b)
                i -= 1

            if len(prev) >= 3:

                prs = [b["pr_interval_ms"] for b in prev]

                if np.std(prs) < 10:

                    causal["mobitz_ii"] = sorted(
                        [b["beat_index"] for b in prev] + [drop_idx]
                    )
                    break

    # -------------------------
    # FIRST DEGREE
    # -------------------------
    long_idxs = [
        b["beat_index"]
        for b in beats
        if b["is_conducted"]
        and np.isfinite(b["pr_interval_ms"])
        and b["pr_interval_ms"] > 200
    ]

    if len(long_idxs) >= 3 and not has_drop:
        causal["first_degree"] = long_idxs

    # -------------------------
    # SHORT PR
    # -------------------------
    short_idxs = [
        b["beat_index"]
        for b in beats
        if b["is_conducted"]
        and np.isfinite(b["pr_interval_ms"])
        and b["pr_interval_ms"] < 120
    ]

    if len(short_idxs) >= 3 and not has_drop:
        causal["short_pr"] = short_idxs

    # -------------------------
    # HIGH GRADE BLOCK
    # -------------------------
    drop_idxs = [
        b["beat_index"]
        for b in beats
        if b["is_dropped"]
    ]

    if (
            len(drop_idxs) >= 2
            and conduction_ratio < 0.3
            and len(beats) >= 6
            and has_drop
        ):
        causal["high_grade"] = drop_idxs

    # -------------------------
    # NORMAL
    # -------------------------
    if (
        conduction_ratio > 0.95
        and long_pr_fraction < 0.2
        and short_pr_fraction < 0.2
        and not has_drop
    ):
        causal["normal"] = [
            b["beat_index"]
            for b in beats
            if b["is_conducted"]
        ]
    p_samples = np.array([
        b["p_on_sample"]
        for b in beats
        if b["p_on_sample"] is not None
    ])

    if len(p_samples) >= 3:
        pp_intervals = np.diff(p_samples) / fs * 1000

        pp_std_ms = float(np.std(pp_intervals))
        pp_mean_ms = float(np.mean(pp_intervals))
    else:
        pp_std_ms = np.nan
        pp_mean_ms = np.nan

    # =====================================================
    # 🔧 fix (4): flag segments where PR-derived features aren't
    # physiologically meaningful (e.g. true 3AVB: P and QRS are
    # dissociated, so "nearest preceding P" pairs unrelated events).
    # Downstream consumers should prefer n_dropped/conduction_ratio over
    # pr_mean_ms/long_pr_fraction/short_pr_fraction when this is False.
    # =====================================================
    pr_physiologically_valid = bool(HAVE_PR and conduction_ratio >= 0.3)
    rr_cv = beats[0].get("rr_cv_all", float("nan")) if beats else float("nan")

    # =====================================================
    # RETURN
    # =====================================================

    return {

        "n_beats": len(beats),
        "n_conducted": n_conducted,
        "conduction_ratio": conduction_ratio,

        "pr_mean_ms": float(np.mean(pr_values)) if HAVE_PR else float("nan"),
        "pr_std_ms": float(np.std(pr_values)) if HAVE_PR else float("nan"),

        "delta_pr_mean": (
            float(np.mean(delta_pr))
            if len(delta_pr) > 0 else 0.0
        ),
        "delta_pr_std": (
            float(np.std(delta_pr))
            if len(delta_pr) > 0 else 0.0
        ),

        "n_progressive_pairs": n_progressive_pairs,
        "max_progressive_run": max_progressive_run,

        "has_drop": has_drop,
        "stable_pr_before_drop": stable_pr_before_drop,

        "long_pr_fraction": long_pr_fraction,
        "short_pr_fraction": short_pr_fraction,

        # 🔴 NEW
        "causal": causal,
        "n_dropped": n_dropped,
        "pp_std_ms": pp_std_ms,
        "pp_mean_ms": pp_mean_ms,
        "pr_physiologically_valid": pr_physiologically_valid,
        "rr_cv": rr_cv
    }

# =========================================================
# TEMPORAL LABELING FUNCTIONS
# =========================================================
@labeling_function()
def lf_seq_normal_conduction(x):
    if (
        x.conduction_ratio > 0.85
        and x.long_pr_fraction < 0.3
        and x.short_pr_fraction < 0.3
        and x.n_dropped <= 1
        and x.pr_std_ms < 20
    ):
        return NORMAL
    return ABSTAIN


@labeling_function()
def lf_seq_first_degree_avb(x):

    if (
        x.long_pr_fraction > 0.5
        and not x.has_drop
    ):
        return FIRST_DEG_AVB

    return ABSTAIN


@labeling_function()
def lf_seq_progressive_pr(x):

    if (
        x.max_progressive_run >= 2
        and x.n_dropped >= 2
    ):
        return WENCKEBACH

    return ABSTAIN


@labeling_function()
def lf_seq_stable_pr_drop(x):

    if (
        x.stable_pr_before_drop
        and x.n_dropped >= 2
    ):
        return MOBITZ_II

    return ABSTAIN

@labeling_function()
def lf_seq_high_grade_block(x):
    # dropped-beat block: repeated unconducted P waves
    if x.n_dropped >= 2:
        return HIGH_GRADE_BLOCK
    return ABSTAIN

@labeling_function()
def lf_seq_short_pr(x):

    if (
        x.short_pr_fraction > 0.5
        and not x.has_drop and x.pr_std_ms < 30
    ):
        return SHORT_PR

    return ABSTAIN

# =========================================================
# LF REGISTRY
# =========================================================

PR_AV_LFS = {

    "sequence_head": [

        lf_seq_normal_conduction,

        lf_seq_first_degree_avb,

        lf_seq_progressive_pr,

        lf_seq_stable_pr_drop,

        lf_seq_high_grade_block,

        lf_seq_short_pr,
    ]
}