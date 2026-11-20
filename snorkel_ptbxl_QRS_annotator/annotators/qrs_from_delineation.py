# snorkel_ptbxl_QRS_annotator/annotators/qrs_from_delineation.py
import numpy as np
from snorkel.labeling import labeling_function
from scipy.signal import find_peaks
from scipy.signal import savgol_filter
from scipy.signal import butter, filtfilt
from collections import Counter

# =========================================================
# LABEL SPACE
# =========================================================
POS = 1
NEG = 0
ABSTAIN = -1

# =========================================================
# LEAD INDICES (PTB-XL)
# =========================================================

LEAD_I   = 0
LEAD_V1  = 6
LEAD_V5  = 10
LEAD_V6  = 11

# =========================================================
# DELINEATION CHANNEL INDICES (PTB-XL segmentation)
# =========================================================

QRS_ON  = 6
Q_PEAK  = 8
R_PEAK  = 10
S_PEAK  = 12
QRS_OFF = 14
J_POINT = 16


# =========================================================
# CONFIG
# =========================================================
FS = 100  # Hz
BEAT_LEN_SEC = 0.4
BEAT_LEN = int(BEAT_LEN_SEC * FS)
HALF = BEAT_LEN // 2


# duration thresholds
NARROW_STRICT_MS = 100
NARROW_SOFT_MS   = 120

WIDE_SOFT_MS     = 140
WIDE_STRICT_MS   = 150

# morphology thresholds
COMPLEX_PEAKS_MIN = 3
SIMPLE_PEAKS_MAX = 1


# =========================================================
# FILTER
# =========================================================
def highpass(signal, fs, low=8, high=25):
    b, a = butter(2, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b, a, signal)


# =========================================================
# BEAT EXTRACTION
# =========================================================
def extract_qrs_beats(ecg_signal, delineation, fs=FS, lead=None):
    T = len(ecg_signal)
    beats = []

    d_ecg = np.diff(ecg_signal, prepend=ecg_signal[0])
    slope_energy = d_ecg ** 2

    ecg_hp = highpass(ecg_signal.copy(), fs)

    candidates, _ = find_peaks(
        np.abs(ecg_hp),
        distance=int(0.35 * fs),
        height=np.percentile(np.abs(ecg_hp), 90)
    )

    if len(candidates) < 3:
        return []

    rr = np.diff(candidates)
    median_rr = np.median(rr)

    filtered_candidates = [candidates[0]]

    for i in range(1, len(candidates)):
        if abs(rr[i-1] - median_rr) < 0.3 * median_rr:
            filtered_candidates.append(candidates[i])

    candidates = np.array(filtered_candidates)

    if len(candidates) < 3:
        return []

    slope_window = int(0.03 * fs)

    scored = [
        (idx, np.sum(slope_energy[max(0, idx - slope_window):min(T, idx + slope_window)]))
        for idx in candidates
    ]

    energies = np.array([s for _, s in scored])
    energy_thresh = np.percentile(energies, 0)

    filtered = np.array(sorted([
        idx for idx, s in scored if s >= energy_thresh
    ]))

    if len(filtered) < 3:
        return []

    refractory = int(0.3 * fs)

    raw_r_idx = []
    cluster = [filtered[0]]

    for idx in filtered[1:]:

        if idx - cluster[-1] < refractory:
            cluster.append(idx)

        else:
            raw_r_idx.append(
                max(cluster, key=lambda i: abs(ecg_signal[i]))
            )
            cluster = [idx]

    raw_r_idx.append(
        max(cluster, key=lambda i: abs(ecg_signal[i]))
    )

    raw_r_idx = np.array(raw_r_idx)

    if len(raw_r_idx) < 3:
        return []

    # =====================================================
    # delineation extraction
    # =====================================================

    def extract_centers_dynamic(signal, percentile):

        mask = signal > np.percentile(signal, percentile)
        idx = np.where(mask)[0]

        if len(idx) == 0:
            return np.array([], dtype=int)

        centers = []
        start = idx[0]

        for i in range(1, len(idx)):

            if idx[i] != idx[i - 1] + 1:
                centers.append((start + idx[i - 1]) // 2)
                start = idx[i]

        centers.append((start + idx[-1]) // 2)

        return np.array(centers, dtype=int)

    seg_r_idx = extract_centers_dynamic(delineation[:, R_PEAK], 95)

    q_on_idx  = extract_centers_dynamic(delineation[:, QRS_ON], 88)
    q_off_idx = extract_centers_dynamic(delineation[:, QRS_OFF], 88)

    q_peak_idx = extract_centers_dynamic(delineation[:, Q_PEAK], 90)
    s_peak_idx = extract_centers_dynamic(delineation[:, S_PEAK], 90)
    j_point_idx = extract_centers_dynamic(delineation[:, J_POINT], 90)

    if len(seg_r_idx) < 3:
        return []

    def safe_nearest(candidates, anchor, used_set=None, direction=None):

        if anchor is None or len(candidates) == 0:
            return None

        if used_set is None:
            used_set = set()

        candidates = [x for x in candidates if x not in used_set]

        if direction == "after":
            candidates = [x for x in candidates if x > anchor]

        elif direction == "before":
            candidates = [x for x in candidates if x < anchor]

        if len(candidates) == 0:
            return None

        return candidates[np.argmin(np.abs(np.array(candidates) - anchor))]

    used_r_seg = set()
    used_q_on  = set()
    used_q_off = set()

    for i, r_raw in enumerate(raw_r_idx):

        r_seg = safe_nearest(seg_r_idx, r_raw, used_set=used_r_seg)

        if r_seg is None:
            continue

        used_r_seg.add(r_seg)

        shift = r_raw - r_seg

        q_on  = safe_nearest(q_on_idx,  r_seg, used_set=used_q_on,  direction="before")
        q_off = safe_nearest(q_off_idx, r_seg, used_set=used_q_off, direction="after")

        if None in [q_on, q_off]:
            continue

        used_q_on.add(q_on)
        used_q_off.add(q_off)

        q_on  = int(np.clip(q_on  + shift, 0, T - 1))
        q_off = int(np.clip(q_off + shift, 0, T - 1))

        if not (q_on < r_raw < q_off):
            continue

        dur_ms = (q_off - q_on) / fs * 1000.0

        if dur_ms < 40 or dur_ms > 250:
            continue

        # =====================================================
        # FIXED MORPHOLOGY WINDOW
        # =====================================================

        center = r_raw
        start_c = int(np.clip(center - HALF, 0, T))
        end_c   = int(np.clip(center + HALF, 0, T))

        seg = ecg_signal[start_c:end_c]

        if len(seg) < 10:
            continue

        # =====================================================
        # MORPHOLOGY (UPDATED WITH POLARITY)
        # =====================================================

        seg_centered = seg - np.median(seg)
        amp_range = float(np.ptp(seg_centered))

        prominence = max(0.2 * amp_range, 0.05)
        min_distance = max(1, int(0.02 * fs))
        min_height = max(0.1 * amp_range, 0.02)

        pos_peaks, _ = find_peaks(
            seg_centered,
            prominence=prominence,
            distance=min_distance,
            height=min_height
        )

        neg_peaks, _ = find_peaks(
            -seg_centered,
            prominence=prominence,
            distance=min_distance,
            height=min_height
        )

        peak_count = int(len(pos_peaks) + len(neg_peaks))
        biphasic = (len(pos_peaks) > 0) and (len(neg_peaks) > 0)

        # =====================================================
        # ✅ NEW: POLARITY FEATURES
        # =====================================================

        # 1. Global QRS polarity
        qrs_sum = float(np.sum(seg_centered))
        qrs_sign = 0
        if qrs_sum > 0:
            qrs_sign = 1
        elif qrs_sum < 0:
            qrs_sign = -1

        # 2. Dominant peak polarity
        max_pos = np.max(seg_centered[pos_peaks]) if len(pos_peaks) > 0 else 0.0
        max_neg = np.min(seg_centered[neg_peaks]) if len(neg_peaks) > 0 else 0.0

        dominant_positive = abs(max_pos) >= abs(max_neg)

        # 3. Peak sequence (VERY IMPORTANT)
        all_peaks = sorted(
            [(int(p), 1) for p in pos_peaks] +
            [(int(p), -1) for p in neg_peaks],
            key=lambda x: x[0]
        )

        peak_sequence = [int(sign) for _, sign in all_peaks]

        # 4. First deflection (helps for LBBB vs RBBB)
        first_deflection = 0
        if len(peak_sequence) > 0:
            first_deflection = peak_sequence[0]

        # 5. Last deflection (helps for RBBB R')
        last_deflection = 0
        if len(peak_sequence) > 0:
            last_deflection = peak_sequence[-1]

        # =====================================================
        # TIMING FEATURES (still using delineation)
        # =====================================================

        q_peak = safe_nearest(q_peak_idx, r_seg, direction="before")
        s_peak = safe_nearest(s_peak_idx, r_seg, direction="after")
        j_pt   = safe_nearest(j_point_idx, r_seg, direction="after")

        if q_peak is not None:
            q_peak += shift
        if s_peak is not None:
            s_peak += shift
        if j_pt is not None:
            j_pt += shift

        qr_interval_ms = (
            (r_raw - q_peak) / fs * 1000 if q_peak is not None else np.nan
        )

        rs_interval_ms = (
            (s_peak - r_raw) / fs * 1000 if s_peak is not None else np.nan
        )

        qrs_j_interval_ms = (
            (j_pt - q_on) / fs * 1000 if j_pt is not None else np.nan
        )

        if qr_interval_ms > 200:
            qr_interval_ms = np.nan

        if rs_interval_ms > 200:
            rs_interval_ms = np.nan

        if qrs_j_interval_ms > 300:
            qrs_j_interval_ms = np.nan

        left_half  = r_raw - q_on
        right_half = q_off - r_raw

        qrs_asymmetry = abs(left_half - right_half) / fs * 1000
        qrs_skew_ms = (right_half - left_half) / fs * 1000

        deflection_count = peak_count

        beats.append({
            "beat_idx": i,
            "q_on": int(q_on),
            "q_off": int(q_off),
            "start_c": start_c,
            "end_c": end_c,
            "dur_ms": float(dur_ms),
            "peak_count": peak_count,
            "amp_range": amp_range,
            "biphasic": biphasic,
            "detected_r_sample": int(r_raw),
            "segmentation_r_sample": int(r_seg),
            "alignment_shift": int(shift),

            "qr_interval_ms": qr_interval_ms,
            "rs_interval_ms": rs_interval_ms,
            "qrs_j_interval_ms": qrs_j_interval_ms,
            "qrs_asymmetry": qrs_asymmetry,
            "deflection_count": deflection_count,
            "pos_peaks": pos_peaks.tolist(),
            "neg_peaks": neg_peaks.tolist(),
            
            "qrs_sign": qrs_sign,
            "dominant_positive": int(dominant_positive),
            "first_deflection": int(first_deflection),
            "last_deflection": int(last_deflection),
            "peak_sequence": peak_sequence,
            "qrs_skew_ms": float(qrs_skew_ms),
        })

    return beats


# =========================================================
# WIDTH LFs (COMPENSATE +40 ms BIAS)
# =========================================================

@labeling_function()
def lf_wide_definite(x):
    if x.ecg_width_ms >= 135:
        return POS
    return ABSTAIN


@labeling_function()
def lf_wide_soft(x):
    if x.ecg_width_ms >= 130:
        return POS
    return ABSTAIN


@labeling_function()
def lf_narrow_definite(x):
    if x.ecg_width_ms < 125:
        return NEG
    return ABSTAIN


@labeling_function()
def lf_narrow_strict(x):
    if x.ecg_width_ms < 120:
        return NEG
    return ABSTAIN


@labeling_function()
def lf_very_narrow_clean(x):
    if x.ecg_width_ms < 125 and x.deflection_count <= 2:
        return NEG
    return ABSTAIN


# =========================================================
# RBBB LFs (ROBUST + WITH NEG SIGNAL)
# =========================================================

@labeling_function()
def lf_rbbb_v1_pattern(x):

    if x.lead != LEAD_V1:
        return ABSTAIN

    seq = x.peak_sequence

    if len(seq) < 3:
        return ABSTAIN

    # detect + - + pattern (rSR')
    for i in range(len(seq) - 2):
        if seq[i] == 1 and seq[i+1] == -1 and seq[i+2] == 1:
            return POS

    return ABSTAIN


@labeling_function()
def lf_rbbb_v1_terminal_r(x):

    if x.lead != LEAD_V1:
        return ABSTAIN

    if x.last_deflection == 1 and x.ecg_width_ms >= 125:
        return POS

    return ABSTAIN


@labeling_function()
def lf_rbbb_lateral_s(x):

    if x.lead not in [LEAD_I, LEAD_V5, LEAD_V6]:
        return ABSTAIN

    if x.qrs_sign == -1:
        return POS

    return ABSTAIN


# -------- NEGATIVE SIGNALS --------

@labeling_function()
def lf_not_rbbb_narrow_clean(x):

    if x.ecg_width_ms < 120 and x.deflection_count <= 2:
        return NEG

    return ABSTAIN


@labeling_function()
def lf_not_rbbb_lbbb_pattern(x):

    if x.lead == LEAD_V6 and x.qrs_sign == 1 and x.deflection_count <= 2:
        return NEG

    return ABSTAIN


# =========================================================
# LBBB LABELING FUNCTIONS (FIXED)
# =========================================================

@labeling_function()
def lf_lbbb_asymmetry_strict(x): 

    if x.lead not in [LEAD_V5, LEAD_V6]:
        return ABSTAIN

    if (
        x.qrs_skew_ms > 40 and   # 🔥 strong right-skew
        x.ecg_width_ms >= 125 and
        x.qrs_sign == 1          # positive lateral lead
    ):
        return POS

    return ABSTAIN
@labeling_function()
def lf_lbbb_asymmetry_soft(x): 

    if x.lead not in [LEAD_I, LEAD_V5, LEAD_V6]:
        return ABSTAIN

    if (
        x.qrs_skew_ms > 25 and
        x.ecg_width_ms >= 125
    ):
        return POS

    return ABSTAIN

@labeling_function()
def lf_not_lbbb_symmetric(x):

    if abs(x.qrs_skew_ms) < 10 and x.ecg_width_ms >= 125:
        return NEG

    return ABSTAIN

@labeling_function()
def lf_lbbb_v1_qs_strict(x):

    if x.lead != LEAD_V1:
        return ABSTAIN

    # strict QS morphology
    if (
        x.qrs_sign == -1 and
        x.deflection_count <= 2 and
        x.ecg_width_ms >= 130
    ):
        return POS

    return ABSTAIN


@labeling_function()
def lf_lbbb_v6_monophasic_r(x):

    if x.lead != LEAD_V6:
        return ABSTAIN

    # broad, smooth monophasic R
    if (
        x.qrs_sign == 1 and
        x.deflection_count <= 2 and
        x.last_deflection == 1 and
        x.ecg_width_ms >= 125
    ):
        return POS

    return ABSTAIN


@labeling_function()
def lf_lbbb_lateral_smooth(x):

    if x.lead not in [LEAD_I, LEAD_V5, LEAD_V6]:
        return ABSTAIN

    # smooth lateral R without fragmentation
    if (
        x.qrs_sign == 1 and
        x.deflection_count <= 2 and
        x.ecg_width_ms >= 125 and          # stricter
        x.rs_interval_ms > 80
    ):
        return POS

    return ABSTAIN

@labeling_function()
def lf_not_lbbb_v1_positive(x):

    if x.lead == LEAD_V1 and x.qrs_sign == 1:
        return NEG

    return ABSTAIN

@labeling_function()
def lf_lbbb_delayed_rs_strict(x):

    if x.lead not in [LEAD_V5, LEAD_V6]:
        return ABSTAIN

    # delayed intrinsicoid deflection (more strict)
    if (
        not np.isnan(x.rs_interval_ms) and
        x.rs_interval_ms > 110 and
        x.ecg_width_ms >= 125
    ):
        return POS

    return ABSTAIN


# -------- NEGATIVE SIGNALS (STRONG / BROAD) --------

@labeling_function()
def lf_not_lbbb_narrow(x):

    # narrow QRS → definitely not LBBB
    if x.ecg_width_ms < 120:
        return NEG

    return ABSTAIN


@labeling_function()
def lf_not_lbbb_rbbb_pattern(x):

    if x.lead == LEAD_V1:

        # terminal R' → RBBB, not LBBB
        if x.last_deflection == 1 and x.deflection_count >= 2:
            return NEG

    return ABSTAIN


@labeling_function()
def lf_not_lbbb_fragmented(x):

    # fragmented QRS → not classic LBBB
    if x.deflection_count >= 4:
        return NEG

    return ABSTAIN


@labeling_function()
def lf_not_lbbb_low_amplitude(x):

    # suppress noise-driven positives
    if x.amp_range < 0.1:
        return NEG

    return ABSTAIN


@labeling_function()
def lf_not_lbbb_short_rs(x):

    if not np.isnan(x.rs_interval_ms):

        # fast R→S transition → not LBBB
        if x.rs_interval_ms < 40 and x.ecg_width_ms < 120:
            return NEG

    return ABSTAIN


@labeling_function()
def lf_lbbb_v1_negative_wide(x):

    if x.lead == LEAD_V1:
        if x.qrs_sign == -1 and x.ecg_width_ms >= 125:
            return POS

    return ABSTAIN

@labeling_function()
def lf_lbbb_lateral_positive_wide(x):

    if x.lead in [LEAD_I, LEAD_V5, LEAD_V6]:
        if x.qrs_sign == 1 and x.ecg_width_ms >= 125:
            return POS

    return ABSTAIN

# =========================================================
# LF GROUPS
# =========================================================

WIDE_LFS = [
    lf_wide_definite,
    lf_wide_soft,
    lf_narrow_definite,
    lf_narrow_strict,
    lf_very_narrow_clean
]

RBBB_LFS = [
    lf_rbbb_v1_pattern,
    lf_rbbb_v1_terminal_r,
    lf_rbbb_lateral_s,
    lf_not_rbbb_narrow_clean,
    lf_not_rbbb_lbbb_pattern
]

LBBB_LFS = [
    lf_lbbb_v1_qs_strict,
    lf_lbbb_v6_monophasic_r,
    lf_lbbb_lateral_smooth,
    lf_lbbb_delayed_rs_strict,
    lf_not_lbbb_narrow,
    lf_not_lbbb_rbbb_pattern,
    lf_not_lbbb_fragmented,
    lf_not_lbbb_v1_positive,
    lf_lbbb_asymmetry_strict,
    lf_lbbb_asymmetry_soft,
    lf_not_lbbb_symmetric
    #lf_lbbb_v1_negative_wide,
    #lf_lbbb_lateral_positive_wide,
    #lf_not_lbbb_low_amplitude,
    #lf_not_lbbb_short_rs
]


QRS_LFS = {
    "wide": WIDE_LFS,
    "rbbb": RBBB_LFS,
    "lbbb": LBBB_LFS
}
