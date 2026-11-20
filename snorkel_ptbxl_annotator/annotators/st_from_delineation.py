import numpy as np
from snorkel.labeling import labeling_function
from scipy.signal import find_peaks

from scipy.signal import butter, filtfilt
from collections import Counter


# =========================================================
# LABEL SPACE
# =========================================================
ABSTAIN  = -1
NONE     = 0
ST_DOWN  = 1
ST_UP    = 2
EPS = 1e-6


# ['P-Onset', '(p', 'P-Peak', 'p)', 'P-Offset', 'pq', 'QRS-Onset', '(q', 'Q-Peak', 'qr', 'R-Peak', 'rs', 'S-Peak', 'q)', 'QRS-Offset', 'qj', 'J-point', 'jt', 'T-Onset', '(t', 'T-Peak', 't)', 'T-Offset', 'tp']
# =========================================================
# DELINEATION CHANNELS
# =========================================================
PR_ON = 0
P_OFFSET = 4
J_POINT = 16
QRS_OFF = 14
QRS_ON  = 6
T_ON    = 18
R_PEAK  = 10
T_PEAK = 20

# =========================================================
# PARAMS
# =========================================================
FS = 100
MIN_CONSECUTIVE_BEATS = 2
MAX_ALLOWED_GAP = 1

Z_RATIO_TH = 0.4          # slightly less brittle
Z_DOMINANCE = 1.8
Z_STRENGTH_MIN = 0.12

GUIDELINE_ST_ELEV = 0.12
GUIDELINE_ST_DEPR = -0.12

PROBE_OFFSET = int(0.06 * FS)   # 60 ms clinical probe

# =========================================================
# LEADS
# =========================================================
LEAD_GROUPS = {
    "inferior": [1, 2, 3],
    "anterior": [6, 7, 8],
    "lateral":  [0, 4, 5, 9, 10, 11],
}

ISCHEMIA_LEADS = {0,4,5,6,7,8,9,10}  
def lead_to_region(lead):
    for region, leads in LEAD_GROUPS.items():
        if lead in leads:
            return region
    return None

def extract_centers_dynamic(mask_column, percentile=95):
    """
    percentile: float 0–100
        Typical values:
        - R-peak channel:    92–97
        - QRS_on / QRS_off:  80–92
        - J-point:           85–94
        - T-onset:           80–90
    """
    if np.all(mask_column == 0):
        return np.array([])
    
    thresh = np.percentile(mask_column, percentile)
    binary_mask = mask_column > thresh
    
    # same extract_centers logic
    idx = np.where(binary_mask)[0]
    if len(idx) == 0:
        return np.array([])
    
    centers = []
    start = idx[0]
    for i in range(1, len(idx)):
        if idx[i] != idx[i-1] + 1:
            centers.append((start + idx[i-1]) // 2)
            start = idx[i]
    centers.append((start + idx[-1]) // 2)
    return np.array(centers)

def compute_consistency(beats, direction="up",
                        min_consecutive=2,
                        max_allowed_gap=1):
    """
    Original morphology-dependent persistence logic.
    Persistence is computed AFTER morphology gating.
    Allows small beat index gaps.
    """

    if len(beats) == 0:
        return 0

    # Morphology-based condition (original behavior)
    if direction == "up":
        cond = lambda b: (
            b["z_up_ratio"] >= Z_RATIO_TH and
            b["z_up_ratio"] >= Z_DOMINANCE * b["z_down_ratio"] and
            b["z_strength"] >= Z_STRENGTH_MIN
        )
    else:
        cond = lambda b: (
            b["z_down_ratio"] >= Z_RATIO_TH and
            b["z_down_ratio"] >= Z_DOMINANCE * b["z_up_ratio"] and
            b["z_strength"] >= Z_STRENGTH_MIN
        )

    max_run = 0
    current_run = 0
    last_index = None

    for b in beats:
        if not cond(b):
            continue

        idx = b["beat_index"]

        if last_index is None:
            current_run = 1
        else:
            gap = idx - last_index - 1

            if gap <= max_allowed_gap:
                current_run += 1
            else:
                max_run = max(max_run, current_run)
                current_run = 1

        last_index = idx

    max_run = max(max_run, current_run)
    return max_run
# =========================================================
# PER-BEAT ST EXTRACTION (ROBUST VERSION)
# =========================================================

def highpass(signal, fs, low=8, high=25):
    b, a = butter(2, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b, a, signal)

def extract_st_beats(ecg, delineation, lead, FS=100, PROBE_OFFSET=2):
    """
    Extracts ST deviation features per beat, using reliable delineations.
    Handles coherent shifts and PR baseline robustly.
    """
    T = len(ecg)
    beat_windows = []
    st_dev_full = np.full(T, np.nan)

    EPS = 1e-6

    # =====================================================
    # 1️⃣ Robust raw R detection
    # =====================================================
    d_ecg = np.diff(ecg, prepend=ecg[0])
    slope_energy = d_ecg**2
    # =====================================================
    # 1️⃣ Robust raw R detection (strict version)
    # =====================================================

    ecg_raw = ecg.copy()
    ecg_hp = highpass(ecg_raw, FS)

    candidates, _ = find_peaks(
        np.abs(ecg_hp),
        distance=int(0.25*FS),
        height=np.percentile(np.abs(ecg_hp), 90)
    )
    print(f"Lead {lead}: Found {len(candidates)} initial R peak candidates")


    # --- Enforce slope requirement ---
    rr = np.diff(candidates)
    median_rr = np.median(rr)

    valid = np.where(np.abs(rr - median_rr) < 0.3 * median_rr)[0]

    candidates = candidates[valid + 1]
    print(f"Lead {lead}: {len(candidates)} candidates after RR filtering")
    slope_window = int(0.03 * FS)
    scored = [(idx, np.sum(slope_energy[max(0, idx-slope_window):min(T, idx+slope_window)]))
              for idx in candidates]

    if len(scored) == 0:
        print(f"Lead {lead}: No R peak candidates found, skipping lead")
        return []

    energies = np.array([s for _, s in scored])

    if len(energies) == 0:
        print(f"Lead {lead}: Empty energy array, skipping lead")
        return []

    energy_thresh = np.percentile(energies, 0.0)
    filtered = np.array(sorted([idx for idx, s in scored if s >= energy_thresh]))

    refractory = int(0.18 * FS)
    raw_r_idx = []
    if len(filtered) == 0:
        print(f"Lead {lead}: No R peak candidates after energy filtering, skipping lead")
        return []

    cluster = [filtered[0]]
    for idx in filtered[1:]:
        if idx - cluster[-1] < refractory:
            cluster.append(idx)
        else:
            raw_r_idx.append(max(cluster, key=lambda i: abs(ecg[i])))
            cluster = [idx]
    raw_r_idx.append(max(cluster, key=lambda i: abs(ecg[i])))
    raw_r_idx = np.array(raw_r_idx)
    rr_intervals = np.diff(raw_r_idx)

    if len(rr_intervals) < 2:
        print(f"Lead {lead}: Not enough R peaks detected for RR interval analysis, skipping lead")
        return []

    median_rr = np.median(rr_intervals)
    max_beat_samples = int(0.8 * median_rr)

    if len(raw_r_idx) < 3:
        print(f"Lead {lead}: Only {len(raw_r_idx)} raw R peaks detected, skipping lead")
        return []

    R_PERCENTILE      = 95
    QRS_PERCENTILE    = 88
    J_PERCENTILE      = 90
    TON_PERCENTILE    = 85
    P_OFF_PERCENTILE  = 90  # P offset for baseline

    seg_r_idx  = extract_centers_dynamic(delineation[:, R_PEAK],  R_PERCENTILE)
    q_on_idx   = extract_centers_dynamic(delineation[:, QRS_ON],  QRS_PERCENTILE)
    q_off_idx  = extract_centers_dynamic(delineation[:, QRS_OFF], QRS_PERCENTILE)
    j_idx      = extract_centers_dynamic(delineation[:, J_POINT],  J_PERCENTILE)
    t_on_idx   = extract_centers_dynamic(delineation[:, T_ON],    TON_PERCENTILE)
    p_off_idx  = extract_centers_dynamic(delineation[:, P_OFFSET], P_OFF_PERCENTILE)
    t_peak_idx = extract_centers_dynamic(delineation[:, T_PEAK], TON_PERCENTILE)
    seg_r_idx = np.asarray(seg_r_idx)
    q_on_idx  = np.asarray(q_on_idx)
    q_off_idx = np.asarray(q_off_idx)
    j_idx     = np.asarray(j_idx)
    t_on_idx  = np.asarray(t_on_idx)
    p_off_idx = np.asarray(p_off_idx)
    t_peak_idx = np.asarray(t_peak_idx)
    print(f"Lead {lead}: Extracted {len(seg_r_idx)} R peaks, {len(q_on_idx)} QRS onsets, {len(q_off_idx)} QRS offsets, {len(j_idx)} J points, {len(t_on_idx)} T onsets, and {len(p_off_idx)} P offsets from delineation")

    if len(seg_r_idx) < 3:
        print(f"Lead {lead}: Not enough segmentation R peaks, skipping lead")
        return []

    # =====================================================
    # 3️⃣ Nearest candidate helper
    # =====================================================
    def nearest_after(arr, x, used=None):
        if arr.size == 0:
            return None

        i = np.searchsorted(arr, x, side="right")

        while i < len(arr):
            if used is None or arr[i] not in used:
                return arr[i]
            i += 1

        return None


    def nearest_before(arr, x, used=None):
        if arr.size == 0:
            return None

        i = np.searchsorted(arr, x, side="left") - 1

        while i >= 0:
            if used is None or arr[i] not in used:
                return arr[i]
            i -= 1

        return None
    
    def nearest_any(arr, x, used=None):
        if arr.size == 0:
            return None

        i = np.searchsorted(arr, x)

        candidates = []

        if i < len(arr):
            candidates.append(arr[i])
        if i > 0:
            candidates.append(arr[i-1])

        if used is not None:
            candidates = [c for c in candidates if c not in used]

        if not candidates:
            return None

        return min(candidates, key=lambda c: abs(c - x))

    # =====================================================
    # 4️⃣ Iterate raw R peaks → match delineation
    # =====================================================
    used_q_on = set()
    used_q_off = set()
    used_j = set()
    used_t_on = set()
    used_p_off = set()
    used_r_seg = set()
    used_t_peak = set()


    for beat_idx, r_raw in enumerate(raw_r_idx):
        # nearest segmentation R
        MAX_R_SHIFT = int(0.2 * FS)
        r_seg = nearest_any(seg_r_idx, r_raw, used_r_seg)
        #if r_seg is None or abs(r_seg - r_raw) > MAX_R_SHIFT:
         #   print("r_seg too far!")
            #continue
        if r_seg is None:
            print(f"Lead {lead}: No matching segmentation R for raw R at {r_raw}, skipping beat")
            continue
        used_r_seg.add(r_seg)
        shift = r_raw - r_seg

        # Nearest candidates, enforce one-to-one mapping
        q_on = nearest_before(q_on_idx, r_seg, used_q_on)
        if q_on is None:
            print("q_on missing!")
            continue

        q_off = nearest_after(q_off_idx, r_seg, used_q_off)
        if q_off is None:
            print("q_off missing!")
            continue

        j = nearest_after(j_idx, q_off, used_j)
        if j is None:
            print("j missing!")
            continue

        t_on = nearest_after(t_on_idx, j, used_t_on)
        if t_on is None:
            print("t_on missing!")
            continue

        p_off = nearest_before(p_off_idx, q_on, used_p_off)
        if p_off is None:
            print("p_off missing!")
            continue
        t_peak = nearest_after(t_peak_idx, j, used_t_peak)
        if t_peak is None:
            print("T_peack missing!")
            continue
        
                # Skip if any missing
        if None in [q_on, q_off, j, t_on, p_off]:
            print(f"Lead {lead}: Missing delineation points for R at {r_raw}, skipping beat")
            continue
        if t_on - q_on > max_beat_samples:
            print(f"Lead {lead}: Beat too wide (QRS→T={t_on - q_on} samples) at R={r_raw}, skipping")
            continue

        # Mark as used
        used_q_on.add(q_on)
        used_q_off.add(q_off)
        used_j.add(j)
        used_t_on.add(t_on)
        used_p_off.add(p_off)
        used_t_peak.add(t_peak)

        # Apply coherent shift
        q_on  = int(np.clip(q_on  + shift, 0, T-1))
        q_off = int(np.clip(q_off + shift, 0, T-1))
        j     = int(np.clip(j     + shift, 0, T-1))
        t_on  = int(np.clip(t_on  + shift, 0, T-1))
        p_off = int(np.clip(p_off + shift, 0, T-1))
        t_peak = int(np.clip(t_peak + shift, 0, T-1))

        # Physiological check
        if not (q_on < r_raw < q_off < j < t_on):
            print(f"Lead {lead}: Physiological check failed for R at {r_raw}, skipping beat")
            continue

        # =================================================
        # ST window
        # =================================================
        st_start = j
        st_end   = min(t_on, T-1)
        if st_end <= st_start:
            print(f"Lead {lead}: Invalid ST window for R at {r_raw}, skipping beat")
            continue

        # =================================================
        # PR baseline (P offset → QRS onset)
        # =================================================
        pr_start = p_off
        pr_end   = q_on
        baseline = np.median(ecg[pr_start:pr_end])
        if np.isnan(baseline):
            print(f"Lead {lead}: Invalid PR baseline for R at {r_raw}, skipping beat")
            continue

        probe = st_start + PROBE_OFFSET
        if probe >= T:
            print(f"Lead {lead}: Probe index out of bounds for R at {r_raw}, skipping beat")
            continue

        raw_probe = ecg[probe] - baseline
        st_raw = ecg[st_start:st_end] - baseline
        st_dev_full[st_start:st_end] = st_raw
        
        t_amp = ecg[t_peak] - baseline
        
        st_segment = ecg[st_start:st_end] - baseline
        if len(st_segment) > 2:
            st_slope = (st_segment[-1] - st_segment[0]) / len(st_segment)
        else:
            st_slope = 0.0
            
        qrs_amp = abs(ecg[r_raw] - baseline)
        st_norm = raw_probe / (qrs_amp + 1e-6)

        beat_windows.append({
            "beat_index": beat_idx,
            "lead": lead,
            "region": lead_to_region(lead),
            "st_start_sample": st_start,
            "st_end_sample": st_end,
            "raw_segment": st_raw,
            "raw_median_st": float(raw_probe),
            "detected_r_sample": r_raw,
            "pr_start_sample": pr_start,
            "pr_end_sample": pr_end,
            "t_amp": float(t_amp),
            "st_slope": float(st_slope),
            "qrs_amp": float(qrs_amp),
            "st_norm": float(st_norm)
        })

    # =====================================================
    # 5️⃣ Normalization & per-beat features
    # =====================================================
    med = np.nanmedian(st_dev_full)
    mad = np.nanmedian(np.abs(st_dev_full - med))
    scale = 1.4826 * mad + EPS

    beat_list = []
    for bw in beat_windows:
        raw = bw["raw_segment"]
        norm = (raw - med) / scale
        beat_list.append({
            "beat_index": bw["beat_index"],
            "lead": bw["lead"],
            "region": bw["region"],
            "st_start_sample": bw["st_start_sample"],
            "st_end_sample": bw["st_end_sample"],
            "st_center_sample": int(bw["st_start_sample"] + 0.4*(bw["st_end_sample"]-bw["st_start_sample"])),
            "z_up_ratio": float(np.mean(norm > 1.0)),
            "z_down_ratio": float(np.mean(norm < -1.0)),
            "z_strength": float(np.median(np.abs(norm))),
            "raw_median_st": bw["raw_median_st"],
            "detected_r_sample": bw["detected_r_sample"],
            "pr_start_sample": bw["pr_start_sample"],
            "pr_end_sample": bw["pr_end_sample"],
            # 👇 NEW FEATURES HERE
            "t_amp": bw["t_amp"],
            "st_slope": bw["st_slope"],
            "qrs_amp": bw["qrs_amp"],
            "st_norm": bw["st_norm"],
        })

    return beat_list
# =========================================================
# STABLE (z-morphology + temporal persistence)
# =========================================================

@labeling_function()
def lf_stable_up(x):
    if x.max_up_run < MIN_CONSECUTIVE_BEATS:
        return ABSTAIN

    if (
        x.z_up_ratio >= Z_RATIO_TH and
        x.z_up_ratio >= Z_DOMINANCE * x.z_down_ratio and
        x.z_strength >= Z_STRENGTH_MIN
    ):
        return ST_UP

    return ABSTAIN


@labeling_function()
def lf_stable_down(x):
    if x.max_down_run < MIN_CONSECUTIVE_BEATS:
        return ABSTAIN

    if (
        x.z_down_ratio >= Z_RATIO_TH and
        x.z_down_ratio >= Z_DOMINANCE * x.z_up_ratio and
        x.z_strength >= Z_STRENGTH_MIN
    ):
        return ST_DOWN

    return ABSTAIN

# =========================================================
# GUIDELINE (absolute mV + persistence)
# =========================================================
@labeling_function()
def lf_guideline_up(x):
    if (x.raw_median_st >= GUIDELINE_ST_ELEV 
    and x.max_up_run >= MIN_CONSECUTIVE_BEATS):
        return ST_UP
    return ABSTAIN


@labeling_function()
def lf_guideline_down(x):
    if x.raw_median_st <= GUIDELINE_ST_DEPR:
        return ST_DOWN
    return ABSTAIN

# =========================================================
# REGIONAL (lead agreement inside region)
# =========================================================
@labeling_function()
def lf_regional_up(x):
    if (
        x.raw_median_st >= GUIDELINE_ST_ELEV and
        x.neighbor_up_count >= 2
    ):
        return ST_UP
    return ABSTAIN


@labeling_function()
def lf_regional_down(x):
    if (
        x.raw_median_st <= GUIDELINE_ST_DEPR and
        x.neighbor_down_count >= 2
    ):
        return ST_DOWN
    return ABSTAIN

# =========================================================
# NONE (flat baseline, independent of persistence)
# =========================================================
@labeling_function()
def lf_none_flat(x):
    if (
        abs(x.raw_median_st) < 0.03 and
        x.z_strength < 0.08
    ):
        return NONE
    return ABSTAIN

@labeling_function()
def lf_twave_inversion(x):
    
    if x.lead not in ISCHEMIA_LEADS:
        return ABSTAIN

    if (
        x.t_amp <= -0.10 and
        x.max_down_run >= MIN_CONSECUTIVE_BEATS
    ):
        return ST_DOWN

    return ABSTAIN

@labeling_function()
def lf_st_down_slope(x):

    if (
        x.raw_median_st <= -0.08 and
        x.st_slope < -0.002
    ):
        return ST_DOWN

    return ABSTAIN

@labeling_function()
def lf_st_normalized(x):

    if abs(x.st_norm) >= 0.25:
        return ST_UP if x.st_norm > 0 else ST_DOWN

    return ABSTAIN

@labeling_function()
def lf_no_st_normal_shape(x):
    if (
        abs(x.st_norm) < 0.12 and
        x.t_amp > 0 and          # normal upright T-wave
        x.z_up_ratio < 0.2 and
        x.z_down_ratio < 0.2
    ):
        return NONE
    return ABSTAIN
ST_LFS = [
    #lf_stable_up,
    #lf_stable_down,
    lf_guideline_up,
    lf_guideline_down,
    lf_regional_up,
    lf_regional_down,
    lf_none_flat,
    lf_twave_inversion,
    lf_no_st_normal_shape,
    #lf_st_down_slope,
    #lf_st_normalized,
]