# snorkel_ptbxl_AXV_annotator/annotators/axv_from_delineation.py
#
# AXV family (Axis/Voltage): weak predicates of the mean QRS vector
#
#   direction in the frontal plane     -> lad  (left axis deviation, < -30 deg)
#                                         rad  (right axis deviation, > +90 deg)
#   direction in the horizontal plane  -> prwp (poor R-wave progression V1 -> V4)
#   size                               -> lvh_voltage (Sokolow-Lyon, Cornell, R aVL)
#                                         low_voltage (limb < 0.5 mV or precordial < 1.0 mV)
#
# Differences to the QRS family (qrs_from_delineation.py):
#   - one beat = the SAME time window in all 12 leads (the leads are recorded simultaneously),
#     because axis, voltage and R-wave progression are defined across leads
#   - amplitudes stay in mV: only the baseline (PQ segment) is subtracted, no per-beat scaling
#   - the QRS boundaries come from the class distribution of the segmentation: a sample belongs
#     to a QRS when at least half of the leads put most of their mass on QRS-Onset ... QRS-Offset
#   - purely signal-based: the LFs see only measurements from the ECG and its segmentation
#     (no age, sex or diagnostic labels)
import numpy as np
from snorkel.labeling import labeling_function

# =========================================================
# LABEL SPACE
# =========================================================
POS = 1
NEG = 0
ABSTAIN = -1

# =========================================================
# LEADS (PTB-XL order)
# =========================================================
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD = {name: i for i, name in enumerate(LEADS)}
LIMB = list(range(0, 6))
PRECORDIAL = list(range(6, 12))

# =========================================================
# SEGMENTATION CLASSES (zenodo 7610236, 24 classes per sample and lead)
#  0 P-Onset  1 (p  2 P-Peak  3 p)  4 P-Offset  5 pq
#  6 QRS-Onset 7 (q 8 Q-Peak 9 qr 10 R-Peak 11 rs 12 S-Peak 13 q) 14 QRS-Offset
# 15 qj 16 J-point 17 jt 18 T-Onset 19 (t 20 T-Peak 21 t) 22 T-Offset 23 tp
# =========================================================
PQ_CLASS = 5
QRS_FIRST, QRS_LAST = 6, 14

# =========================================================
# CONFIG
# =========================================================
FS = 100                     # Hz (records100 + segmentation)

MIN_LEAD_FRAC = 0.5          # fraction of leads that must agree a sample is inside the QRS
MERGE_GAP = 2                # samples: QRS runs closer than this are merged (segmentation flicker)
MIN_QRS_MS, MAX_QRS_MS = 40, 250
BASELINE_SEARCH_SEC = 0.20   # PQ samples searched in this window before QRS onset
BASELINE_FALLBACK_SEC = 0.04
TEMPLATE_PRE, TEMPLATE_POST = 2, 13   # samples around QRS onset for the morphology filter
MORPH_MIN_CORR = 0.70        # beats less similar to the record's median beat (PVCs, artefacts) are dropped
MIN_BEATS_FOR_FILTER = 3

# --- axis ---
AXIS_MIN_MV = 0.10           # net QRS in I and aVF both below this -> axis not determinable
AXIS_MIN_AREA = 3.0          # mV*ms, same for the area-based axis
LAD_DEG = -30.0
LAD_STRICT_DEG = -45.0       # LAFB range
LAD_AREA_DEG = -40.0         # the area-based axis spreads more in normal ECGs (1st percentile -55 vs -33 deg)
RAD_DEG = 90.0
RAD_STRICT_DEG = 100.0
NOT_LAD_AREA_DEG = -15.0     # NEG votes keep a margin to the -30 / +90 borders
NOT_RAD_AREA_DEG = 75.0

# --- voltage ---
WIDE_QRS_MS = 140            # voltage criteria are not applied to wide QRS (BBB). Segmentation scale:
                             # NORM median 120 / q95 130 ms, LVH q75 130 ms, CLBBB and CRBBB median 140 ms
DEAD_LEAD_MV = 0.05          # a lead whose whole-record range (1st-99th percentile) is below this is flat / missing
SOKOLOW_MV = 3.5             # S V1 + max(R V5, R V6)
SOKOLOW_NEG_MV = 3.0
LVH_NEG_FACTOR = 0.9         # negative vote only below 90% of the Cornell and R aVL thresholds
CORNELL_MV = 2.8             # R aVL + |S V3|; one threshold for everyone (signal only):
                             # the classic value for men, i.e. the stricter of the two clinical cut-offs
RAVL_MV = 1.1
NOT_LVH_PREC_PP_MV = 1.5

LOW_LIMB_MV = 0.5            # max QRS peak-to-peak over the 6 limb leads (standard criterion)
LOW_LIMB_SOFT_MV = 0.6       # PTB-XL LVOLT records: limb maximum median 0.58 mV, q25 0.51 mV
LOW_PREC_MV = 1.0            # max QRS peak-to-peak over V1-V6
NOT_LOW_LIMB_MV = 0.7
NOT_LOW_PREC_MV = 1.5
NOT_LOW_STRONG_LIMB_MV = 1.0
NOT_LOW_STRONG_PREC_MV = 2.0

# --- R-wave progression ---
PRWP_RV3_MV = 0.3
PRWP_FLAT_TOL_MV = 0.05      # "no increase" tolerance
PRWP_FLAT_MAX_RV3_MV = 0.6   # flat progression only counts while R V3 stays small (not RVH's tall R V1)
NOT_PRWP_RV3_MV = 0.3


# =========================================================
# HELPERS
# =========================================================
def _runs(mask):
    """(start, end_exclusive) of every run of True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _merge_close(runs, max_gap):
    if not runs:
        return []
    out = [list(runs[0])]
    for s, e in runs[1:]:
        if s - out[-1][1] <= max_gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [tuple(r) for r in out]


def class_membership(seg):
    """seg (T, 12, 24) in [0, 1] -> (in_qrs, pq) membership per sample and lead, each (T, 12)."""
    tot = seg.sum(axis=2) + 1e-6
    in_qrs = seg[:, :, QRS_FIRST:QRS_LAST + 1].sum(axis=2) / tot
    pq = seg[:, :, PQ_CLASS] / tot
    return in_qrs, pq


def detect_qrs(seg, fs=FS):
    """QRS complexes that at least MIN_LEAD_FRAC of the leads agree on: list of (q_on, q_off), q_off inclusive."""
    in_qrs, _ = class_membership(seg)
    votes = (in_qrs > 0.5).mean(axis=1) >= MIN_LEAD_FRAC
    out = []
    for s, e in _merge_close(_runs(votes), MERGE_GAP):
        dur = (e - s) * 1000.0 / fs
        if MIN_QRS_MS <= dur <= MAX_QRS_MS:
            out.append((int(s), int(e - 1)))
    return out


def _baseline(x_lead, pq_lead, q_on, fs):
    """Median of the PQ segment before the QRS; fallback: the 40 ms right before QRS onset."""
    lo = max(0, q_on - int(BASELINE_SEARCH_SEC * fs))
    idx = np.arange(lo, q_on)
    pq_idx = idx[pq_lead[idx] > 0.5] if len(idx) else idx
    if len(pq_idx) >= 2:
        return float(np.median(x_lead[pq_idx]))
    lo = max(0, q_on - int(BASELINE_FALLBACK_SEC * fs))
    if q_on - lo >= 1:
        return float(np.median(x_lead[lo:q_on]))
    return float(x_lead[q_on])


def _axis_deg(v_i, v_avf, min_abs):
    """Frontal QRS axis from lead I and aVF (aVF = sqrt(3)/2 * |A| * sin(axis) in the Einthoven model)."""
    if max(abs(v_i), abs(v_avf)) < min_abs:
        return np.nan
    return float(np.degrees(np.arctan2(2.0 / np.sqrt(3.0) * v_avf, v_i)))


# =========================================================
# BEAT EXTRACTION
# =========================================================
def extract_axv_beats(ecg, seg, fs=FS):
    """
    ecg : (12, T) in mV (wfdb p_signal.T of records100)
    seg : (T, 12, 24) soft segmentation in [0, 1] (the 8-bit file / 255)
    Returns (beats, info): one dict per kept beat with per-lead R / S / net / peak-to-peak (mV),
    the derived axis / voltage / progression measurements, and a small info dict.
    """
    T = ecg.shape[1]
    _, pq = class_membership(seg)
    # flat / missing leads, judged on the whole record (a lead perpendicular to the QRS axis can have a
    # tiny QRS but still shows P / T waves and noise)
    lead_range = np.percentile(ecg, 99, axis=1) - np.percentile(ecg, 1, axis=1)
    dead = lead_range < DEAD_LEAD_MV
    qrs = detect_qrs(seg, fs)
    pre = int(BASELINE_SEARCH_SEC * fs)

    raw = []
    for k, (q_on, q_off) in enumerate(qrs):
        if q_on < 2 or q_off > T - 2 or q_on + TEMPLATE_POST > T:
            continue
        base = np.array([_baseline(ecg[l], pq[:, l], q_on, fs) for l in range(12)])
        x = ecg[:, q_on:q_off + 1] - base[:, None]                       # (12, dur) baseline-free QRS
        r = np.maximum(x.max(axis=1), 0.0)
        s = np.minimum(x.min(axis=1), 0.0)
        area = x.sum(axis=1) * 1000.0 / fs                               # mV*ms
        ref = q_on + int(np.argmax(np.abs(x).sum(axis=0)))               # sample with the largest 12-lead deflection
        lo, hi = max(0, q_on - TEMPLATE_PRE), q_on + TEMPLATE_POST
        tmpl = ecg[:, lo:hi] - base[:, None]
        if tmpl.shape[1] < TEMPLATE_PRE + TEMPLATE_POST:
            tmpl = np.pad(tmpl, ((0, 0), (TEMPLATE_PRE + TEMPLATE_POST - tmpl.shape[1], 0)))
        raw.append(dict(k=k, q_on=q_on, q_off=q_off, ref=ref, r=r, s=s, area=area, tmpl=tmpl.ravel()))

    info = {"n_detected": len(qrs), "n_measured": len(raw), "n_dropped_morph": 0}
    if not raw:
        return [], info

    # morphology filter: drop beats unlike the record's median beat (PVCs, aberrant beats, artefacts)
    corr = np.ones(len(raw))
    if len(raw) >= MIN_BEATS_FOR_FILTER:
        templ = np.median(np.stack([b["tmpl"] for b in raw]), axis=0)
        for i, b in enumerate(raw):
            c = np.corrcoef(b["tmpl"], templ)[0, 1]
            corr[i] = c if np.isfinite(c) else 0.0

    beats = []
    prev_ref = None
    for i, b in enumerate(raw):
        rr = (b["ref"] - prev_ref) * 1000.0 / fs if prev_ref is not None else np.nan
        prev_ref = b["ref"]
        if corr[i] < MORPH_MIN_CORR:
            info["n_dropped_morph"] += 1
            continue
        r, s, area = b["r"], b["s"], b["area"]
        net = r + s
        pp = r - s
        row = {
            "beat_idx": int(b["k"]),
            "q_on": int(b["q_on"]),
            "q_off": int(b["q_off"]),
            "ref_sample": int(b["ref"]),
            "dur_ms": float((b["q_off"] - b["q_on"] + 1) * 1000.0 / fs),
            "rr_prev_ms": float(rr),
            "morph_corr": float(corr[i]),
        }
        for l, name in enumerate(LEADS):
            row[f"r_{name}"] = float(r[l])
            row[f"s_{name}"] = float(s[l])
            row[f"net_{name}"] = float(net[l])
            row[f"pp_{name}"] = float(pp[l])
        for name in ("I", "II", "aVF"):
            row[f"area_{name}"] = float(area[LEAD[name]])

        row["axis_net_deg"] = _axis_deg(net[LEAD["I"]], net[LEAD["aVF"]], AXIS_MIN_MV)
        row["axis_area_deg"] = _axis_deg(area[LEAD["I"]], area[LEAD["aVF"]], AXIS_MIN_AREA)
        row["sokolow_mv"] = float(abs(s[LEAD["V1"]]) + max(r[LEAD["V5"]], r[LEAD["V6"]]))
        row["cornell_mv"] = float(r[LEAD["aVL"]] + abs(s[LEAD["V3"]]))
        row["ravl_mv"] = float(r[LEAD["aVL"]])
        row["limb_pp_max"] = float(pp[LIMB].max())
        row["prec_pp_max"] = float(pp[PRECORDIAL].max())
        row["min_lead_pp"] = float(pp.min())
        row["n_dead_leads"] = int(dead.sum())
        row["n_dead_v1_v4"] = int(dead[LEAD["V1"]:LEAD["V4"] + 1].sum())
        beats.append(row)
    return beats, info


# =========================================================
# GUARDS
# =========================================================
def _axis_amp_ok(x):
    return max(abs(x.net_I), abs(x.net_aVF)) >= AXIS_MIN_MV


def _voltage_ok(x):
    return x.dur_ms < WIDE_QRS_MS and x.n_dead_leads == 0


def _leads_alive(x):
    return x.n_dead_leads == 0


def _v1_v4_alive(x):
    return x.n_dead_v1_v4 == 0


# =========================================================
# LAD LFs (frontal axis < -30 deg)
# =========================================================
@labeling_function()
def lf_lad_quadrant(x):
    # I positive, II negative  <=>  axis between -90 and -30 deg
    if _axis_amp_ok(x) and x.net_I > 0 and x.net_II < 0:
        return POS
    return ABSTAIN


@labeling_function()
def lf_lad_angle_strict(x):
    a = x.axis_net_deg
    if np.isfinite(a) and -90.0 <= a < LAD_STRICT_DEG:
        return POS
    return ABSTAIN


@labeling_function()
def lf_lad_area(x):
    a = x.axis_area_deg
    if np.isfinite(a) and -90.0 <= a < LAD_AREA_DEG:
        return POS
    return ABSTAIN


@labeling_function()
def lf_not_lad_quadrant(x):
    # I and aVF positive  <=>  axis between 0 and +90 deg
    if _axis_amp_ok(x) and x.net_I > 0 and x.net_aVF > 0:
        return NEG
    return ABSTAIN


@labeling_function()
def lf_not_lad_area(x):
    a = x.axis_area_deg
    if np.isfinite(a) and NOT_LAD_AREA_DEG < a <= 180.0:
        return NEG
    return ABSTAIN


# =========================================================
# RAD LFs (frontal axis > +90 deg)
# =========================================================
@labeling_function()
def lf_rad_quadrant(x):
    # I negative, aVF positive  <=>  axis between +90 and +180 deg
    if _axis_amp_ok(x) and x.net_I < 0 and x.net_aVF > 0:
        return POS
    return ABSTAIN


@labeling_function()
def lf_rad_angle_strict(x):
    a = x.axis_net_deg
    if np.isfinite(a) and RAD_STRICT_DEG < a <= 180.0:
        return POS
    return ABSTAIN


@labeling_function()
def lf_rad_area(x):
    a = x.axis_area_deg
    if np.isfinite(a) and RAD_DEG < a <= 180.0:
        return POS
    return ABSTAIN


@labeling_function()
def lf_not_rad_lead_i(x):
    # I clearly positive  <=>  axis between -90 and +90 deg
    if x.net_I >= AXIS_MIN_MV:
        return NEG
    return ABSTAIN


@labeling_function()
def lf_not_rad_area(x):
    a = x.axis_area_deg
    if np.isfinite(a) and -90.0 < a < NOT_RAD_AREA_DEG:
        return NEG
    return ABSTAIN


# =========================================================
# LVH VOLTAGE LFs
# =========================================================
@labeling_function()
def lf_lvh_sokolow(x):
    if _voltage_ok(x) and x.sokolow_mv >= SOKOLOW_MV:
        return POS
    return ABSTAIN


@labeling_function()
def lf_lvh_cornell(x):
    if _voltage_ok(x) and x.cornell_mv > CORNELL_MV:
        return POS
    return ABSTAIN


@labeling_function()
def lf_lvh_ravl(x):
    if _voltage_ok(x) and x.ravl_mv >= RAVL_MV:
        return POS
    return ABSTAIN


@labeling_function()
def lf_not_lvh_all_criteria_low(x):
    if (_voltage_ok(x) and x.sokolow_mv < SOKOLOW_NEG_MV
            and x.cornell_mv < LVH_NEG_FACTOR * CORNELL_MV and x.ravl_mv < LVH_NEG_FACTOR * RAVL_MV):
        return NEG
    return ABSTAIN


@labeling_function()
def lf_not_lvh_small_precordial(x):
    if _voltage_ok(x) and x.prec_pp_max < NOT_LVH_PREC_PP_MV:
        return NEG
    return ABSTAIN


# =========================================================
# LOW VOLTAGE LFs
# =========================================================
@labeling_function()
def lf_low_limb(x):
    if _leads_alive(x) and x.limb_pp_max < LOW_LIMB_MV:
        return POS
    return ABSTAIN


@labeling_function()
def lf_low_limb_soft(x):
    if _leads_alive(x) and x.limb_pp_max < LOW_LIMB_SOFT_MV:
        return POS
    return ABSTAIN


@labeling_function()
def lf_low_precordial(x):
    if _leads_alive(x) and x.prec_pp_max < LOW_PREC_MV:
        return POS
    return ABSTAIN


@labeling_function()
def lf_not_low(x):
    if x.limb_pp_max >= NOT_LOW_LIMB_MV and x.prec_pp_max >= NOT_LOW_PREC_MV:
        return NEG
    return ABSTAIN


@labeling_function()
def lf_not_low_strong(x):
    if x.limb_pp_max >= NOT_LOW_STRONG_LIMB_MV and x.prec_pp_max >= NOT_LOW_STRONG_PREC_MV:
        return NEG
    return ABSTAIN


# =========================================================
# POOR R-WAVE PROGRESSION LFs
# =========================================================
@labeling_function()
def lf_prwp_rv3(x):
    if _v1_v4_alive(x) and x.r_V3 <= PRWP_RV3_MV:
        return POS
    return ABSTAIN


@labeling_function()
def lf_prwp_no_increase(x):
    # R does not grow from V1 to V3 (while staying small, to exclude the tall R V1 of RVH)
    if (_v1_v4_alive(x) and x.r_V3 < PRWP_FLAT_MAX_RV3_MV
            and x.r_V2 <= x.r_V1 + PRWP_FLAT_TOL_MV and x.r_V3 <= x.r_V2 + PRWP_FLAT_TOL_MV):
        return POS
    return ABSTAIN


@labeling_function()
def lf_not_prwp_increasing(x):
    if _v1_v4_alive(x) and x.r_V3 > NOT_PRWP_RV3_MV and x.r_V1 < x.r_V2 < x.r_V4:
        return NEG
    return ABSTAIN


@labeling_function()
def lf_not_prwp_tall_v3(x):
    if _v1_v4_alive(x) and x.r_V3 >= 2 * NOT_PRWP_RV3_MV:
        return NEG
    return ABSTAIN


# =========================================================
# LF GROUPS
# =========================================================
# Positive and negative LFs are listed separately: the Level-2 aggregation in the runner
# compares the fraction of beats with a positive vote against the fraction with a negative vote,
# exactly like aggregate_wide() in the QRS runner.
AXV_TASKS = {
    "lad": {
        "pos": [lf_lad_quadrant, lf_lad_angle_strict, lf_lad_area],
        "neg": [lf_not_lad_quadrant, lf_not_lad_area],
    },
    "rad": {
        "pos": [lf_rad_quadrant, lf_rad_angle_strict, lf_rad_area],
        "neg": [lf_not_rad_lead_i, lf_not_rad_area],
    },
    "lvh_voltage": {
        "pos": [lf_lvh_sokolow, lf_lvh_cornell, lf_lvh_ravl],
        "neg": [lf_not_lvh_all_criteria_low, lf_not_lvh_small_precordial],
    },
    "low_voltage": {
        "pos": [lf_low_limb, lf_low_limb_soft, lf_low_precordial],
        "neg": [lf_not_low, lf_not_low_strong],
    },
    "prwp": {
        "pos": [lf_prwp_rv3, lf_prwp_no_increase],
        "neg": [lf_not_prwp_increasing, lf_not_prwp_tall_v3],
    },
}

AXV_LFS = {task: g["pos"] + g["neg"] for task, g in AXV_TASKS.items()}
AXV_POS = {task: [lf.name for lf in g["pos"]] for task, g in AXV_TASKS.items()}
AXV_NEG = {task: [lf.name for lf in g["neg"]] for task, g in AXV_TASKS.items()}
