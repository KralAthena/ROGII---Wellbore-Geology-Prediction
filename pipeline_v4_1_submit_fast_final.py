"""
ROGII Wellbore Geology Prediction — Pipeline V4.1 Submit Fast Final (Standalone & Submit Safe)
=============================================================================================
Optimized for speed on Kaggle CPU (runs within 5-15 mins).
Produces final submissions:
    - submission.csv (70/30 blend - primary submission)
    - submission_v4_1_blend_v3_v4_70_30.csv
"""

import os
import sys
import glob
import warnings
import time
import zlib
import gc

import numpy as np
import pandas as pd

from scipy.signal import medfilt
from sklearn.linear_model import HuberRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

# Global set to track selected train offset wells for spatial dip
SELECTED_TRAIN_IDS = set()

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

class Config:
    IS_KAGGLE = os.path.exists("/kaggle/input")

    if IS_KAGGLE:
        if os.path.exists("/kaggle/input/competitions/rogii-wellbore-geology-prediction"):
            base_dir = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
        else:
            base_dir = "/kaggle/input/rogii-wellbore-geology-prediction"
        TRAIN_DIR  = os.path.join(base_dir, "train")
        TEST_DIR   = os.path.join(base_dir, "test")
        SUB_PATH   = os.path.join(base_dir, "sample_submission.csv")
        OUTPUT_DIR = "/kaggle/working"
        REPORT_PATH = "/kaggle/working/v4_1_fast_report.txt"
    else:
        TRAIN_DIR   = r"c:\Users\canbe\OneDrive\Masaüstü\data\train"
        TEST_DIR    = r"c:\Users\canbe\OneDrive\Masaüstü\data\test"
        SUB_PATH    = r"c:\Users\canbe\OneDrive\Masaüstü\data\sample_submission.csv"
        OUTPUT_DIR  = r"c:\kaggle\working"
        REPORT_PATH = r"C:\Users\canbe\.gemini\antigravity-ide\brain\d45cc80f-e36c-4e23-9806-b4a2e2a5d8dc\v4_1_fast_report.txt"

    TEST_WELL_IDS     = ["000d7d20", "00bbac68", "00e12e8b"]
    SEED              = 42
    
    # Fast mode config options
    FAST_MODE         = True
    RUN_ABLATION      = False
    MAKE_PLOTS        = False
    RUN_FULL_CV       = False
    RUN_CV            = False
    SUBMISSION_ONLY   = True
    WRITE_ONLY_FINAL  = True
    N_SPLITS          = 3
    NCC_WINDOWS       = [50, 200, 800]
    MAX_OFFSET_WELLS  = 120
    MAX_NEIGHBORS     = 5
    
    DTW_RADIUS        = 25
    MAX_SLOPE_LIMIT   = 0.10
    MAX_CORR_SLOPE    = 0.06
    OFFSET_TAPER_LEN  = 150

    # Submission paths
    def out(name): return os.path.join(
        "/kaggle/working" if os.path.exists("/kaggle/input") else r"c:\kaggle\working", name
    )
    OUT_FINAL_SUBMISSION   = out("submission.csv")
    OUT_V41_BLEND_70_30    = out("submission_v4_1_blend_v3_v4_70_30.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def normalize_cols(df):
    return df.rename(columns={c: c.upper() for c in df.columns})

def match_files(directory):
    files = glob.glob(os.path.join(directory, "*"))
    h, tw = {}, {}
    for f in files:
        b = os.path.basename(f)
        if "__horizontal_well.csv" in b:
            h[b.replace("__horizontal_well.csv", "")] = f
        elif "__typewell.csv" in b:
            tw[b.replace("__typewell.csv", "")] = f
    return [{"well_id": wid, "horizontal_path": hp, "typewell_path": tw.get(wid)} for wid, hp in h.items()]

def detect_ps(df):
    nulls = df["TVT_INPUT"].isnull()
    return int(nulls.idxmax()) if nulls.any() else len(df)

def sim_ps(well_id, length):
    crc = zlib.crc32(well_id.encode())
    return int(length * (0.20 + (crc % 130) / 1000.0))

def rmse(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))

def log(msg="", file=None, end="\n"):
    print(msg, flush=True, end=end)
    if file and end == "\n":
        file.write(msg + "\n")
        file.flush()


# ─────────────────────────────────────────────────────────────────────────────
# GR Despike
# ─────────────────────────────────────────────────────────────────────────────

def despike_gr(gr):
    gr = np.array(gr, dtype=float)
    kernel = 5
    fill = float(np.nanmedian(gr)) if not np.all(np.isnan(gr)) else 100.0
    med = medfilt(np.where(np.isnan(gr), fill, gr), kernel_size=kernel)
    res = np.abs(gr - med)
    q75, q25 = np.nanpercentile(res, [75, 25])
    gr[res > 3.0 * (q75 - q25)] = np.nan
    s = pd.Series(gr).interpolate(limit_direction="both").bfill().ffill().fillna(fill)
    return s.values


# ─────────────────────────────────────────────────────────────────────────────
# Regime
# ─────────────────────────────────────────────────────────────────────────────

def classify_regime(df, ps):
    known_col = "KNOWN_TVT" if "KNOWN_TVT" in df.columns else "TVT_INPUT"
    pre = df.iloc[max(0, ps-101):ps].copy()
    t = pre[known_col].values + pre["Z"].values
    md = pre["MD"].values
    slope_est = (t[-1] - t[0]) / (md[-1] - md[0] + 1e-8) if len(pre) > 10 else 0.0
    direction = "increasing" if slope_est > 0.015 else ("decreasing" if slope_est < -0.015 else "flat")

    gr = df["GR"].values
    gr_c = gr[~np.isnan(gr)]
    is_noisy   = np.std(np.diff(gr_c)) > 12.0 if len(gr_c) > 10 else False
    miss_pct   = float(df["GR"].isnull().mean())
    is_missing = miss_pct > 0.05
    is_long    = (len(df) - ps) > 3000

    slopes = []
    for w in [25, 50, 100, 200]:
        sub = df.iloc[max(0, ps-w):ps]
        if len(sub) > 5:
            st = sub[known_col].values + sub["Z"].values
            sm = sub["MD"].values
            slopes.append((st[-1]-st[0])/(sm[-1]-sm[0]+1e-8))
    is_stable = np.var(slopes) < 1e-4 if len(slopes) > 1 else True

    return dict(direction=direction, noisy_gr=is_noisy, missing_gr=is_missing,
                missing_gr_pct=miss_pct, long_zone=is_long,
                stable_slope=is_stable, slope_est=slope_est)


# ─────────────────────────────────────────────────────────────────────────────
# Robust Slopes
# ─────────────────────────────────────────────────────────────────────────────

def robust_slopes(df, ps):
    known_col = "KNOWN_TVT" if "KNOWN_TVT" in df.columns else "TVT_INPUT"
    ref_md = df.loc[ps-1, "MD"] if ps > 0 else df.loc[0, "MD"]
    slopevals = {}
    for w in [25, 50, 100, 200, 500]:
        sub = df.iloc[max(0, ps-w):ps].copy()
        if len(sub) < 8:
            slopevals[w] = 0.0; continue
        sub["T"] = sub[known_col] + sub["Z"]
        X = (sub["MD"].values - ref_md).reshape(-1,1)
        y = sub["T"].values
        try:
            h = HuberRegressor(max_iter=400)
            h.fit(X, y)
            slopevals[w] = h.coef_[0]
        except:
            d = np.diff(sub["MD"].values); dt = np.diff(sub["T"].values)
            slopevals[w] = float(np.median(dt/(d+1e-8)))
    s = float(np.clip(np.median(list(slopevals.values())), -0.08, 0.08)) if slopevals else 0.0
    return s, slopevals


# ─────────────────────────────────────────────────────────────────────────────
# NCC Engine
# ─────────────────────────────────────────────────────────────────────────────

def _ncc(template, signal):
    n, m = len(template), len(signal)
    if n > m or n < 2: return np.zeros(max(m-n+1, 1))
    tm = (template - template.mean()) / (template.std() + 1e-8)
    out = np.zeros(m - n + 1)
    for i in range(len(out)):
        seg = signal[i:i+n]
        out[i] = np.dot(tm, (seg - seg.mean()) / (seg.std() + 1e-8)) / n
    return np.clip(out, -1, 1)

def compute_ncc(df, tw, ps):
    n = len(df)
    windows = Config.NCC_WINDOWS
    empty = {f"ncc_best_tvt_w{w}": np.full(n, np.nan) for w in windows}
    empty.update({f"ncc_best_score_w{w}": np.zeros(n) for w in windows})
    empty["ncc_tvt_weighted"] = np.full(n, np.nan)
    empty["ncc_confidence"]   = np.zeros(n)
    empty["ncc_dispersion"]   = np.zeros(n)
    empty["ncc_tvt_minus_v3"] = np.zeros(n)

    known_col = "KNOWN_TVT" if "KNOWN_TVT" in df.columns else "TVT_INPUT"
    miss_pct = float(df["GR"].isnull().mean())

    if tw is None or "GR" not in tw.columns or "TVT" not in tw.columns or miss_pct > 0.95:
        return empty

    gr_h   = despike_gr(df["GR"].values)
    tw_s   = tw.sort_values("TVT").reset_index(drop=True)
    gr_tw  = despike_gr(tw_s["GR"].values)
    tvt_tw = tw_s["TVT"].values

    gr_tw_mean = gr_tw.mean()
    gr_tw_std = gr_tw.std() + 1e-8
    gr_tw_norm = (gr_tw - gr_tw_mean) / gr_tw_std

    ref_tvt_arr = df[known_col].ffill().bfill().values.astype(float)
    res = {k: v.copy() for k, v in empty.items()}

    if ps >= n:
        for w in windows:
            res[f"ncc_best_tvt_w{w}"] = ref_tvt_arr.copy()
        res["ncc_tvt_weighted"] = ref_tvt_arr.copy()
        return res

    pred_len = n - ps
    anchors = [
        ps,
        ps + int(pred_len * 0.25),
        ps + int(pred_len * 0.50),
        ps + int(pred_len * 0.75),
        n - 1
    ]
    anchors = sorted(list(set(anchors)))

    anchor_results = {w: [] for w in windows}
    anchor_scores = {w: [] for w in windows}
    anchor_weighted = []
    anchor_conf = []
    anchor_disp = []

    for idx in anchors:
        approx = ref_tvt_arr[idx]
        tvts_r, scores_r = [], []
        for w in windows:
            i0, i1 = max(0, idx-w//2), min(n, idx+w//2)
            tmpl = gr_h[i0:i1]
            if len(tmpl) < 4:
                anchor_results[w].append(approx)
                anchor_scores[w].append(0.0)
                continue
            lo = int(np.searchsorted(tvt_tw, approx - 500))
            hi = int(np.searchsorted(tvt_tw, approx + 500))
            if hi - lo < len(tmpl):
                anchor_results[w].append(approx)
                anchor_scores[w].append(0.0)
                continue
            
            sig = gr_tw_norm[lo:hi]
            ncc_ = _ncc(tmpl, sig)
            if not len(ncc_):
                anchor_results[w].append(approx)
                anchor_scores[w].append(0.0)
                continue
            
            bp = int(np.argmax(ncc_))
            bs = float(ncc_[bp])
            coff = idx - i0
            tci = int(np.clip(lo + bp + coff, 0, len(tvt_tw)-1))
            bt = float(tvt_tw[tci])
            
            anchor_results[w].append(bt)
            anchor_scores[w].append(bs)
            tvts_r.append(bt)
            scores_r.append(max(bs, 0.0))
            
        if tvts_r and sum(scores_r) > 0:
            sa, ta = np.array(scores_r), np.array(tvts_r)
            tw_sum = sa.sum() + 1e-8
            anchor_weighted.append(float(np.dot(sa, ta) / tw_sum))
            ss = np.sort(sa)[::-1]
            anchor_conf.append(float(ss[0]-ss[1]) if len(ss)>1 else float(ss[0]))
            anchor_disp.append(float(np.std(ta)))
        else:
            anchor_weighted.append(approx)
            anchor_conf.append(0.0)
            anchor_disp.append(0.0)
 
    x_anchors = np.array(anchors)
    x_all = np.arange(ps, n)

    for w in windows:
        res[f"ncc_best_tvt_w{w}"][:ps] = ref_tvt_arr[:ps]
        y_w = np.array(anchor_results[w])
        res[f"ncc_best_tvt_w{w}"][ps:] = np.interp(x_all, x_anchors, y_w)
        y_s = np.array(anchor_scores[w])
        res[f"ncc_best_score_w{w}"][ps:] = np.interp(x_all, x_anchors, y_s)

    res["ncc_tvt_weighted"][:ps] = ref_tvt_arr[:ps]
    res["ncc_tvt_weighted"][ps:] = np.interp(x_all, x_anchors, np.array(anchor_weighted))

    res["ncc_confidence"][ps:] = np.interp(x_all, x_anchors, np.array(anchor_conf))
    res["ncc_dispersion"][ps:] = np.interp(x_all, x_anchors, np.array(anchor_disp))

    valid = ~np.isnan(res["ncc_tvt_weighted"])
    res["ncc_tvt_minus_v3"][valid] = res["ncc_tvt_weighted"][valid] - ref_tvt_arr[valid]

    for w in windows:
        k = f"ncc_best_tvt_w{w}"
        res[k][np.isnan(res[k])] = ref_tvt_arr[np.isnan(res[k])]
    wnan = np.isnan(res["ncc_tvt_weighted"])
    res["ncc_tvt_weighted"][wnan] = ref_tvt_arr[wnan]

    return res


# ─────────────────────────────────────────────────────────────────────────────
# DTW Engine
# ─────────────────────────────────────────────────────────────────────────────

def _dtw_sc(s, t, radius):
    n, m = len(s), len(t)
    D = np.full((n+1, m+1), 1e18)
    D[0, 0] = 0.0
    for i in range(1, n+1):
        for j in range(max(1,i-radius), min(m,i+radius)+1):
            cost = (s[i-1]-t[j-1])**2
            D[i,j] = cost + min(D[i-1,j], D[i,j-1], D[i-1,j-1])
    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        _, i, j = min((D[i-1,j-1],i-1,j-1),(D[i-1,j],i-1,j),(D[i,j-1],i,j-1))
    path.reverse()
    return D[n,m], path

def compute_dtw(df, tw, ps):
    n = len(df)
    dtw_path = np.full(n, np.nan)
    dtw_conf = np.zeros(n)
    known_col = "KNOWN_TVT" if "KNOWN_TVT" in df.columns else "TVT_INPUT"

    if tw is None or "GR" not in tw.columns or "TVT" not in tw.columns:
        return dtw_path, dtw_conf
    
    miss_pct = float(df["GR"].isnull().mean())
    if miss_pct >= 0.25:
        kv = df[known_col].dropna()
        dtw_path[:] = float(kv.iloc[-1]) if len(kv) else 0.0
        return dtw_path, dtw_conf

    gr_h   = despike_gr(df["GR"].values)
    tw_s   = tw.sort_values("TVT").reset_index(drop=True)
    gr_tw  = despike_gr(tw_s["GR"].values)
    tvt_tw = tw_s["TVT"].values

    kv = df[known_col].dropna()
    ps_tvt = float(kv.iloc[-1]) if len(kv) else 0.0

    lo = int(np.searchsorted(tvt_tw, ps_tvt - 1000))
    hi = min(int(np.searchsorted(tvt_tw, ps_tvt + 1000)), len(gr_tw))
    if hi - lo < 5:
        dtw_path[:] = ps_tvt; return dtw_path, dtw_conf

    sig_tw  = gr_tw[lo:hi]
    sig_tvt = tvt_tw[lo:hi]
    post_gr = gr_h[ps:]
    if len(post_gr) < 2 or len(sig_tw) < 2:
        dtw_path[:] = ps_tvt; return dtw_path, dtw_conf

    step = 3
    post_gr_ds = post_gr[::step]
    sig_tw_ds = sig_tw[::step]
    
    if len(post_gr_ds) < 2 or len(sig_tw_ds) < 2:
        dtw_path[:] = ps_tvt; return dtw_path, dtw_conf

    radius = min(Config.DTW_RADIUS, max(len(post_gr_ds), len(sig_tw_ds)) - 1)
    try:
        cost, warp = _dtw_sc(post_gr_ds, sig_tw_ds, radius)
    except:
        dtw_path[:] = ps_tvt; return dtw_path, dtw_conf

    i_to_j = {}
    for (pi, pj) in warp:
        i_to_j.setdefault(pi, []).append(pj)

    ds_path = np.full(len(post_gr_ds), np.nan)
    for i in range(len(post_gr_ds)):
        js = i_to_j.get(i)
        if js is None: continue
        jm = int(np.clip(int(np.mean(js)), 0, len(sig_tw_ds)-1))
        orig_tw_idx = min(jm * step, len(sig_tvt)-1)
        ds_path[i] = float(sig_tvt[orig_tw_idx])

    x_ds = np.arange(len(post_gr_ds)) * step
    x_all = np.arange(len(post_gr))
    
    nan_ds = np.isnan(ds_path)
    if nan_ds.any():
        vi = np.where(~nan_ds)[0]
        if len(vi):
            ds_path[nan_ds] = np.interp(np.where(nan_ds)[0], vi, ds_path[vi])
        else:
            ds_path[:] = ps_tvt

    post_dtw_path = np.interp(x_all, x_ds, ds_path)

    md = df["MD"].values
    for i in range(len(post_gr)):
        gi = ps + i
        ct = post_dtw_path[i]
        if i > 0:
            prev = dtw_path[gi - 1]
            if not np.isnan(prev):
                dm = abs(md[gi] - md[gi-1]) + 1e-8
                if abs(ct - prev) / dm > Config.MAX_SLOPE_LIMIT:
                    ct = prev + np.sign(ct - prev) * Config.MAX_SLOPE_LIMIT * dm
        dtw_path[gi] = ct

    dtw_path[:ps] = ps_tvt
    conf_val = float(1.0 / (1.0 + cost / (len(warp) + 1e-8)))
    dtw_conf[ps:] = conf_val

    nan_post = np.isnan(dtw_path[ps:])
    if nan_post.any():
        vi = np.where(~nan_post)[0]
        if len(vi):
            dtw_path[ps:][nan_post] = np.interp(np.where(nan_post)[0], vi, dtw_path[ps:][vi])
        else:
            dtw_path[ps:] = ps_tvt

    return dtw_path, dtw_conf


# ─────────────────────────────────────────────────────────────────────────────
# Self-Correlation Engine
# ─────────────────────────────────────────────────────────────────────────────

def compute_selfcorr(df, ps):
    n = len(df)
    spath = np.full(n, np.nan)
    sconf = np.zeros(n)
    known_col = "KNOWN_TVT" if "KNOWN_TVT" in df.columns else "TVT_INPUT"

    kv = df[known_col].dropna()
    ps_tvt = float(kv.iloc[-1]) if len(kv) else 0.0

    miss_pct = float(df["GR"].isnull().mean())
    if ps < 50 or miss_pct > 0.25 or (n - ps) < 10:
        spath[:] = ps_tvt
        return spath, sconf

    gr_h = despike_gr(df["GR"].values)
    z    = df["Z"].values
    kv_all   = df[known_col].values.astype(float)
    trend_k = kv_all + z

    ref_trend = trend_k[:ps].copy()
    nan_m = np.isnan(ref_trend)
    if nan_m.any():
        vi = np.where(~nan_m)[0]
        if len(vi): ref_trend[nan_m] = np.interp(np.where(nan_m)[0], vi, ref_trend[vi])

    ps_trend = float(ref_trend[-1])
    ref_gr   = gr_h[:ps]
    window   = 50

    spath[:ps] = ps_tvt
    
    step = 5
    for i in range(0, len(df) - ps, step):
        s0 = max(0, i - window//2)
        s1 = min(len(df)-ps, i + window//2)
        query = gr_h[ps+s0:ps+s1]
        if len(query) < 4: 
            spath[ps+i] = ps_tvt
            continue
        sl = len(ref_gr) - len(query)
        if sl < 1: 
            spath[ps+i] = ps_tvt
            continue
        nv = _ncc(query, ref_gr)
        if not len(nv): 
            spath[ps+i] = ps_tvt
            continue
        bp = int(np.argmax(nv))
        bs = float(nv[bp])
        cref = int(np.clip(bp + (i - s0), 0, ps-1))
        mt   = ref_trend[cref]
        shift = ps_trend - ref_trend[min(ps-1, len(ref_trend)-1)]
        spath[ps+i] = (mt + shift) - z[ps+i]
        sconf[ps+i] = max(bs, 0.0)

    x_sampled = np.arange(0, len(df) - ps, step)
    x_all = np.arange(len(df) - ps)
    
    valid_mask = ~np.isnan(spath[ps:][x_sampled])
    if valid_mask.any():
        x_val = x_sampled[valid_mask]
        spath[ps:] = np.interp(x_all, x_val, spath[ps:][x_val])
        sconf[ps:] = np.interp(x_all, x_val, sconf[ps:][x_val])
    else:
        spath[ps:] = ps_tvt
        sconf[ps:] = 0.0

    return spath, sconf


# ─────────────────────────────────────────────────────────────────────────────
# Spatial Dip Correction
# ─────────────────────────────────────────────────────────────────────────────

def spatial_dip(df, ps, well_id, all_precomp):
    known_col = "KNOWN_TVT" if "KNOWN_TVT" in df.columns else "TVT_INPUT"
    ref_idx = ps - 1 if ps > 0 else 0
    tx, ty   = df.loc[ref_idx, "X"], df.loc[ref_idx, "Y"]
    ref_md   = df.loc[ref_idx, "MD"]
    ref_tvt  = float(df.loc[ref_idx, known_col])
    ref_z    = float(df.loc[ref_idx, "Z"])
    ref_tr   = ref_tvt + ref_z
    tgt_md   = df["MD"].values

    others = []
    for oid, pc in all_precomp.items():
        if oid == well_id: continue
        # SECURITY: Do not use test wells as offset wells
        if oid in Config.TEST_WELL_IDS: continue
        # Fast mode: Only use selected offset wells
        if Config.FAST_MODE and SELECTED_TRAIN_IDS and (oid not in SELECTED_TRAIN_IDS): continue
        
        odf = pc[0]; ops = pc[2]
        o_idx = ops - 1 if ops > 0 else 0
        ox, oy = float(odf.loc[o_idx, "X"]), float(odf.loc[o_idx, "Y"])
        d = np.sqrt((tx-ox)**2 + (ty-oy)**2) + 1e-3
        others.append((odf, ops, d))

    if not others:
        return ref_tr - df["Z"].values

    others.sort(key=lambda x: x[2])
    T_sp = np.zeros(len(df)); wsum = 0.0

    for odf, ops, d in others[:5]:
        wt = 1.0/d
        o_ref_md = float(odf.loc[ops-1, "MD"]) if ops > 0 else float(odf.loc[0, "MD"])
        tc = "TVT" if "TVT" in odf.columns else "TVT_INPUT"
        o_ref_tr = float(odf.loc[ops-1, tc] if ops > 0 else odf.loc[0, tc]) + float(odf.loc[ops-1, "Z"] if ops > 0 else odf.loc[0, "Z"])
        o_tr = odf[tc].values + odf["Z"].values
        o_md = odf["MD"].values
        corr_md = o_ref_md + (tgt_md - ref_md)
        proj = np.interp(corr_md, o_md, o_tr, left=o_tr[0], right=o_tr[-1])
        T_sp  += (proj + (ref_tr - o_ref_tr)) * wt
        wsum  += wt

    res_tvt = T_sp / (wsum + 1e-8) - df["Z"].values
    
    # SECURITY: Nan guard fallback
    if wsum == 0.0 or np.isnan(res_tvt).any():
        return ref_tr - df["Z"].values
        
    return res_tvt


# ─────────────────────────────────────────────────────────────────────────────
# Baselines
# ─────────────────────────────────────────────────────────────────────────────

def make_baselines(df, ps, tw, sp_tvt, slope, ncc_res, dtw_p, self_p):
    known_col = "KNOWN_TVT" if "KNOWN_TVT" in df.columns else "TVT_INPUT"
    n = len(df); md = df["MD"].values; z = df["Z"].values
    ref_md  = float(df.loc[ps-1, "MD"]) if ps > 0 else float(df.loc[0, "MD"])
    ref_tvt = float(df.loc[ps-1, known_col]) if ps > 0 else float(df.loc[0, known_col])
    ref_tr  = ref_tvt + z[ps-1] if ps > 0 else ref_tvt + z[0]

    base_lk    = np.full(n, ref_tvt)
    base_zflat = ref_tr - z
    base_slope = (ref_tr + slope * (md - ref_md)) - z

    base_tw = base_zflat.copy()
    miss_pct = float(df["GR"].isnull().mean())
    if tw is not None and "GR" in tw.columns and "TVT" in tw.columns and miss_pct < 0.95:
        tw_gr = tw["GR"].values; tw_tvt = tw["TVT"].values
        gr_v  = df["GR"].values
        starts = np.searchsorted(tw_tvt, base_zflat - 150)
        ends   = np.searchsorted(tw_tvt, base_zflat + 150)
        mt = np.empty(n)
        for i in range(n):
            s, e, gv = starts[i], ends[i], gr_v[i]
            if s >= e or np.isnan(gv): mt[i] = base_zflat[i]
            else:
                sg = tw_gr[s:e]; sv = tw_tvt[s:e]
                mt[i] = sv[np.argmin(np.abs(sg - gv))]
        base_tw = mt

    # SECURITY: Nan guard fallback for spatial dip
    base_sp  = sp_tvt if sp_tvt is not None else base_zflat
    if np.isnan(base_sp).any():
        base_sp = base_slope if not np.isnan(base_slope).any() else base_zflat

    base_dtw = dtw_p  if dtw_p  is not None else base_zflat
    base_sc  = self_p if self_p is not None else base_zflat
    base_ncc = ncc_res.get("ncc_tvt_weighted", base_zflat) if ncc_res else base_zflat

    return dict(last_known=base_lk, z_flat=base_zflat, robust_slope=base_slope,
                tw_match=base_tw, spatial_dip=base_sp, dtw=base_dtw,
                self_corr=base_sc, ncc_weighted=base_ncc,
                missing_gr=0.5*base_sp+0.5*base_slope)


def dynamic_blend(df, ps, regime, baselines):
    md_fp = df["MD_FROM_PS"].values
    if regime["missing_gr"] or regime["noisy_gr"]:
        wt, ws, wz = 0.0, 0.8, 0.2
    else:
        wt, ws, wz = 0.4, 0.4, 0.2
    decay   = np.clip((md_fp - 1500.0) / 1500.0, 0.0, 1.0)
    w_slope = ws * (1.0 - decay)
    w_zflat = wz + ws * decay
    blended = (
        w_zflat * baselines["z_flat"]
        + w_slope * baselines["robust_slope"]
        + wt      * baselines["tw_match"]
    )
    return blended


# ─────────────────────────────────────────────────────────────────────────────
# Feature Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_features(well, ps, all_precomp, ncc_res, dtw_p, dtw_c, self_p, self_c):
    df = well["horizontal"].copy()
    tw = well["typewell"]

    if well["is_train"]:
        df["KNOWN_TVT"] = df["TVT"]
        df.loc[ps:, "KNOWN_TVT"] = np.nan
    else:
        df["KNOWN_TVT"] = df["TVT_INPUT"]

    known_col = "KNOWN_TVT"
    df["MD_DIFF"]          = df["MD"].diff().fillna(1.0)
    df["MD_FROM_START"]    = df["MD"] - df["MD"].iloc[0]
    df["MD_FROM_PS"]       = df["MD"] - df["MD"].iloc[ps] if ps < len(df) else 0.0
    df["DIST_TO_LAST_KN"]  = (df["MD"] - df["MD"].iloc[ps-1] if ps > 0 else 0.0).clip(lower=0)
    df["DX"] = df["X"].diff().fillna(0.0)
    df["DY"] = df["Y"].diff().fillna(0.0)
    df["DZ"] = df["Z"].diff().fillna(0.0)
    df["DZ_DMD"]          = df["DZ"] / df["MD_DIFF"]
    df["CUM_HDIST"]        = np.sqrt(df["DX"]**2+df["DY"]**2).cumsum()
    df["SIGNED_AZ"]        = np.arctan2(df["DY"], df["DX"])
    df["AZ_CHANGE"]        = df["SIGNED_AZ"].diff().fillna(0.0)
    df["INCL"]             = np.arccos(np.clip(df["DZ"]/df["MD_DIFF"].replace(0,1.0),-1.0,1.0))
    df["INCL_CHANGE"]      = df["INCL"].diff().fillna(0.0)
    df["DOGLEG"]           = np.sqrt(df["INCL_CHANGE"]**2+df["AZ_CHANGE"]**2)*(100.0/df["MD_DIFF"].replace(0,1.0))
    df["TORTUOSITY"]       = df["DOGLEG"].abs().cumsum()/(df["MD"]-df["MD"].iloc[0]+1e-8)
    df["LAND_ZONE"]        = (df["MD_FROM_PS"]>-200).astype(float)
    df["LAST_KN_TVT"]      = float(df.loc[ps-1, known_col]) if ps > 0 else float(df.loc[0, known_col])
    df["LAST_KN_Z"]        = float(df.loc[ps-1, "Z"]) if ps > 0 else float(df.loc[0, "Z"])
    df["LAST_KN_TREND"]    = df["LAST_KN_TVT"] + df["LAST_KN_Z"]

    df["GR_INTERP"] = df["GR"].interpolate(limit_direction="both").fillna(100.0)
    df["GR_DIFF"]   = df["GR_INTERP"].diff().fillna(0.0)
    gm = df["GR_INTERP"].mean(); gs = df["GR_INTERP"].std()+1e-8
    df["GR_Z"]      = (df["GR_INTERP"]-gm)/gs
    for w in [5,15,50,100]:
        df[f"GR_RMEAN{w}"] = df["GR_INTERP"].rolling(w,min_periods=1).mean()
        df[f"GR_RSTD{w}"]  = df["GR_INTERP"].rolling(w,min_periods=1).std().fillna(0.0)
        df[f"GR_RMIN{w}"]  = df["GR_INTERP"].rolling(w,min_periods=1).min()
        df[f"GR_RMAX{w}"]  = df["GR_INTERP"].rolling(w,min_periods=1).max()

    slope_val, _ = robust_slopes(df, ps)
    sp_tvt = spatial_dip(df, ps, well["well_id"], all_precomp)
    blines = make_baselines(df, ps, tw, sp_tvt, slope_val, ncc_res, dtw_p, self_p)

    for k, v in blines.items():
        df[f"BASE_{k}"] = v

    regime = classify_regime(df, ps)
    df["BASE_dblend"] = dynamic_blend(df, ps, regime, blines)

    if ncc_res:
        for w in Config.NCC_WINDOWS:
            df[f"NCC_TVT_W{w}"]   = ncc_res.get(f"ncc_best_tvt_w{w}", 0.0)
            df[f"NCC_SCORE_W{w}"] = ncc_res.get(f"ncc_best_score_w{w}", 0.0)
        df["NCC_TVT_WGT"]  = ncc_res.get("ncc_tvt_weighted", 0.0)
        df["NCC_CONF"]     = ncc_res.get("ncc_confidence", 0.0)
        df["NCC_DISP"]     = ncc_res.get("ncc_dispersion", 0.0)
        df["NCC_MINUS_V3"] = ncc_res.get("ncc_tvt_minus_v3", 0.0)

    if dtw_p is not None:
        df["BASE_DTW"]  = dtw_p
        df["DTW_CONF"]  = dtw_c if dtw_c is not None else 0.0
    if self_p is not None:
        df["BASE_SC"]   = self_p
        df["SC_CONF"]   = self_c if self_c is not None else 0.0

    base_cols = [
        "MD","Z","MD_DIFF","MD_FROM_START","MD_FROM_PS","DIST_TO_LAST_KN",
        "DX","DY","DZ","DZ_DMD","CUM_HDIST","SIGNED_AZ","AZ_CHANGE",
        "INCL","INCL_CHANGE","DOGLEG","TORTUOSITY","LAND_ZONE",
        "LAST_KN_TVT","LAST_KN_Z","LAST_KN_TREND",
        "GR_INTERP","GR_DIFF","GR_Z",
        "BASE_last_known","BASE_z_flat","BASE_robust_slope","BASE_tw_match",
        "BASE_spatial_dip","BASE_missing_gr","BASE_dblend","BASE_ncc_weighted",
    ] + [f"GR_R{m}{w}" for w in [5,15,50,100] for m in ["MEAN","STD","MIN","MAX"]]

    ncc_cols = (
        [f"NCC_TVT_W{w}" for w in Config.NCC_WINDOWS] +
        [f"NCC_SCORE_W{w}" for w in Config.NCC_WINDOWS] +
        ["NCC_TVT_WGT","NCC_CONF","NCC_DISP","NCC_MINUS_V3"]
        if ncc_res else []
    )
    dtw_cols = (["BASE_DTW","DTW_CONF"] if dtw_p is not None else []) + (["BASE_SC","SC_CONF"] if self_p is not None else [])

    feat_cols = [c for c in base_cols + ncc_cols + dtw_cols if c in df.columns]
    return df, feat_cols, blines, regime, slope_val, sp_tvt


# ─────────────────────────────────────────────────────────────────────────────
# Postprocess
# ─────────────────────────────────────────────────────────────────────────────

def postprocess(preds, ref_tvt, regime):
    offset = ref_tvt - preds[0]
    bw = np.clip(1.0 - np.arange(len(preds))/100.0, 0.0, 1.0)
    preds = preds + offset * bw
    sw = 15 if regime["direction"]=="flat" else (10 if regime["noisy_gr"] else 3)
    return pd.Series(preds).rolling(sw, min_periods=1).mean().values


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    log("--- Loading data ---")
    test_matches  = match_files(Config.TEST_DIR)
    train_matches = match_files(Config.TRAIN_DIR)
    test_wells, train_wells = [], []

    for m in test_matches:
        df_h = normalize_cols(pd.read_csv(m["horizontal_path"])).sort_values("MD").reset_index(drop=True)
        df_t = normalize_cols(pd.read_csv(m["typewell_path"])).sort_values("TVT").reset_index(drop=True) if m["typewell_path"] else None
        ps   = detect_ps(df_h)
        test_wells.append({"well_id": m["well_id"], "horizontal": df_h, "typewell": df_t, "ps_index": ps, "is_train": False})
        log(f"  Test: {m['well_id']} rows={len(df_h)} ps={ps}")

    for m in train_matches:
        if m["well_id"] in Config.TEST_WELL_IDS: continue
        df_h = normalize_cols(pd.read_csv(m["horizontal_path"])).sort_values("MD").reset_index(drop=True)
        df_t = normalize_cols(pd.read_csv(m["typewell_path"])).sort_values("TVT").reset_index(drop=True) if m["typewell_path"] else None
        ps   = detect_ps(df_h)
        train_wells.append({"well_id": m["well_id"], "horizontal": df_h, "typewell": df_t, "ps_index": ps, "is_train": True})

    log(f"  Total Train wells available: {len(train_wells)}\n")
    return train_wells, test_wells


# ─────────────────────────────────────────────────────────────────────────────
# Fast KNN Offset Well Selection
# ─────────────────────────────────────────────────────────────────────────────

def compute_fast_summaries(wells):
    summaries = {}
    for i, well in enumerate(wells):
        wid = well["well_id"]
        df  = well["horizontal"].copy()
        ps  = well["ps_index"] if not well["is_train"] else sim_ps(wid, len(df))
        
        if well["is_train"]:
            df["KNOWN_TVT"] = df["TVT"]
            df.loc[ps:, "KNOWN_TVT"] = np.nan
        else:
            df["KNOWN_TVT"] = df["TVT_INPUT"]

        tc = "KNOWN_TVT"
        cx = float(df["X"].mean())
        cy = float(df["Y"].mean())
        s_md = float(df["MD"].iloc[0])
        e_md = float(df["MD"].iloc[-1])
        
        last_tvt = float(df.loc[ps-1, tc]) if ps > 0 else float(df.loc[0, tc])
        if np.isnan(last_tvt):
            non_nulls = df[tc].dropna()
            last_tvt = float(non_nulls.iloc[-1]) if len(non_nulls) else 0.0

        slope_val, _ = robust_slopes(df, ps)
        gr_mean = float(df["GR"].mean())
        gr_std = float(df["GR"].std())

        dx = df["X"].diff().fillna(0.0)
        dy = df["Y"].diff().fillna(0.0)
        az_mean = float(np.arctan2(dy, dx).mean())

        summaries[wid] = {
            "centroid_x": cx,
            "centroid_y": cy,
            "start_md": s_md,
            "end_md": e_md,
            "last_known_tvt": last_tvt,
            "local_slope": slope_val,
            "gr_mean": gr_mean,
            "gr_std": gr_std,
            "az_mean": az_mean,
            "ps_index": ps
        }
        
        if well["is_train"] and (i + 1) % 100 == 0:
            print(f"Processed train well summaries: {i+1}/{len(wells)}", flush=True)
            
    return summaries

def select_offset_wells(test_summary, train_summaries, max_offset_wells=120):
    scores = []
    tx = test_summary["centroid_x"]
    ty = test_summary["centroid_y"]
    t_slope = test_summary["local_slope"]
    t_tvt = test_summary["last_known_tvt"]
    t_az = test_summary["az_mean"]
    t_grm = test_summary["gr_mean"]
    t_grs = test_summary["gr_std"] + 1e-8

    for twid, tsum in train_summaries.items():
        dist_xy = np.sqrt((tx - tsum["centroid_x"])**2 + (ty - tsum["centroid_y"])**2)
        dist_tvt = abs(t_tvt - tsum["last_known_tvt"])
        dist_slope = abs(t_slope - tsum["local_slope"])
        dist_gr = abs(t_grm - tsum["gr_mean"]) / t_grs
        dist_az = abs(np.sin(t_az - tsum["az_mean"]))
        
        score = (dist_xy / 5000.0) + (dist_tvt / 200.0) + (dist_slope * 20.0) + dist_gr + (dist_az * 2.0)
        scores.append((twid, score))

    scores.sort(key=lambda x: x[1])
    return [x[0] for x in scores[:max_offset_wells]]


# ─────────────────────────────────────────────────────────────────────────────
# Precompute
# ─────────────────────────────────────────────────────────────────────────────

def precompute(wells, is_test_only=False):
    pc = {}; reg = {}
    for well in wells:
        wid = well["well_id"]
        df  = well["horizontal"].copy()
        ps  = well["ps_index"] if not well["is_train"] else sim_ps(wid, len(df))

        if well["is_train"]:
            df["KNOWN_TVT"] = df["TVT"]
            df.loc[ps:, "KNOWN_TVT"] = np.nan
        else:
            df["KNOWN_TVT"] = df["TVT_INPUT"]

        df["MD_DIFF"] = df["MD"].diff().fillna(1.0)
        df["DX"] = df["X"].diff().fillna(0.0)
        df["DY"] = df["Y"].diff().fillna(0.0)
        df["DZ"] = df["Z"].diff().fillna(0.0)

        slope_val, _  = robust_slopes(df, ps)
        az_mean = float(np.arctan2(df["DY"], df["DX"]).mean())
        dx_mean = float((df["DX"]/df["MD_DIFF"]).mean())
        dy_mean = float((df["DY"]/df["MD_DIFF"]).mean())

        if is_test_only:
            print(f"  [{wid}] NCC...", flush=True, end="")
            ncc_res = compute_ncc(df, well["typewell"], ps)
            print(" DTW...", flush=True, end="")
            dtw_p, dtw_c = compute_dtw(df, well["typewell"], ps)
            print(" SC...", flush=True, end="")
            self_p, self_c = compute_selfcorr(df, ps)
            print(" done.", flush=True)
        else:
            ncc_res = None
            dtw_p, dtw_c = None, None
            self_p, self_c = None, None

        pc[wid]  = (df, None, ps, slope_val, az_mean, dx_mean, dy_mean, ncc_res, dtw_p, dtw_c, self_p, self_c)
        reg[wid] = classify_regime(df, ps)

    return pc, reg


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

def make_models(seed=None):
    s = seed if seed is not None else Config.SEED
    return {
        "lgb": LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63,
                             min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                             random_state=s, verbose=-1),
        "xgb": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6,
                             subsample=0.8, colsample_bytree=0.8, random_state=s, verbosity=0),
        "cat": CatBoostRegressor(iterations=200, learning_rate=0.05, depth=6,
                                  random_state=s, verbose=0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Single Final Model Training Function (No CV Loop)
# ─────────────────────────────────────────────────────────────────────────────

def train_final_models(train_wells, pc_train, reg_train, use_ncc=False, use_dtw=False, use_sc=False, seed=None):
    log("\n  [Final Model Training] Starting training on all train wells...")
    seed = seed if seed is not None else Config.SEED

    all_dfs = {}; all_fcols = {}
    for well in train_wells:
        wid = well["well_id"]; pc = pc_train[wid]; ps = pc[2]
        ncc_r = pc[7] if use_ncc else None
        dtw_p = pc[8] if use_dtw else None
        dtw_c = pc[9] if use_dtw else None
        sc_p  = pc[10] if use_sc else None
        sc_c  = pc[11] if use_sc else None
        df_f, fc, _, _, _, _ = build_features(well, ps, pc_train, ncc_r, dtw_p, dtw_c, sc_p, sc_c)
        all_dfs[wid] = df_f; all_fcols[wid] = fc

    all_cols = sorted(set(c for cols in all_fcols.values() for c in cols))

    def getX(df_s, fc, ac):
        out = df_s[fc].copy()
        for c in ac:
            if c not in out.columns: out[c] = 0.0
        return out[ac]

    Xtr_l, ytr_l = [], []
    for well in train_wells:
        wid = well["well_id"]; ps = pc_train[wid][2]
        pz  = all_dfs[wid].iloc[ps:]
        Xtr_l.append(getX(pz, all_fcols[wid], all_cols))
        ytr_l.append(pz["TVT"].values - pz["BASE_dblend"].values)
        
    Xtr = pd.concat(Xtr_l).reset_index(drop=True)
    ytr = np.concatenate(ytr_l)

    models = make_models(seed)
    for name, m in models.items():
        log(f"    Fitting {name.upper()} model on all train data...")
        m.fit(Xtr, ytr)

    log("  [Final Model Training] Completed training.")
    return models, all_cols


# ─────────────────────────────────────────────────────────────────────────────
# Predict test well (Simplified for single model dict)
# ─────────────────────────────────────────────────────────────────────────────

def predict_test(well, ps, trained_models, all_well_list, all_precomp, use_ncc, use_dtw, use_sc, all_cols):
    wid = well["well_id"]; pc = all_precomp[wid]
    ncc_r = pc[7] if use_ncc else None
    dtw_p = pc[8] if use_dtw else None
    dtw_c = pc[9] if use_dtw else None
    sc_p  = pc[10] if use_sc else None
    sc_c  = pc[11] if use_sc else None

    df_f, fc, bl, rv, _, _ = build_features(well, ps, all_precomp, ncc_r, dtw_p, dtw_c, sc_p, sc_c)
    pz = df_f.iloc[ps:]

    def getX(df_s, fc, ac):
        out = df_s[fc].copy()
        for c in ac:
            if c not in out.columns: out[c] = 0.0
        return out[ac]

    Xt = getX(pz, fc, all_cols)
    bv = pz["BASE_dblend"].values
    ref = float(df_f.loc[ps-1, "KNOWN_TVT"]) if ps > 0 else float(df_f.loc[0, "KNOWN_TVT"])

    lgb = trained_models["lgb"]
    xgb = trained_models["xgb"]
    cat = trained_models["cat"]

    raw = bv + 0.4*lgb.predict(Xt) + 0.4*xgb.predict(Xt) + 0.2*cat.predict(Xt)
    pp  = postprocess(raw, ref, rv)
    return pp, ps, len(df_f), df_f, bl, rv


# ─────────────────────────────────────────────────────────────────────────────
# Alignment confidence
# ─────────────────────────────────────────────────────────────────────────────

def alignment_confidence(wid, df_feat, ps, all_precomp):
    pc = all_precomp[wid]
    ncc_r = pc[7]; dtw_c = pc[9]; sc_c = pc[11]
    miss  = float(df_feat["GR"].isnull().mean())
    n_post = len(df_feat) - ps

    ncc_conf_arr = ncc_r.get("ncc_confidence", np.zeros(len(df_feat))) if ncc_r else np.zeros(len(df_feat))
    ncc_v = float(np.mean(ncc_conf_arr[ps:])) if n_post else 0.0
    dtw_v = float(np.mean(dtw_c[ps:])) if (dtw_c is not None and n_post) else 0.0
    sc_v  = float(np.mean(sc_c[ps:]))  if (sc_c  is not None and n_post) else 0.0

    ncc_tvt  = ncc_r.get("ncc_tvt_weighted", np.zeros(len(df_feat)))[ps:] if ncc_r else np.zeros(n_post)
    dtw_tvt  = pc[8][ps:] if pc[8] is not None else np.zeros(n_post)
    self_tvt = pc[10][ps:] if pc[10] is not None else np.zeros(n_post)
    disp     = float(np.mean(np.std(np.vstack([ncc_tvt, dtw_tvt, self_tvt]), axis=0)))

    tail_s = max(ps, len(df_feat) - max(n_post//10, 1))
    tail_v = float(np.mean(ncc_conf_arr[tail_s:]))

    return dict(ncc=ncc_v, dtw=dtw_v, sc=sc_v, miss=miss, disp=disp, tail=tail_v)


# ─────────────────────────────────────────────────────────────────────────────
# Per-well Offset + Slope Correction
# ─────────────────────────────────────────────────────────────────────────────

def apply_offset_slope(v3_post, ncc_post, dtw_post, sc_post, md_from_ps, ref_tvt, ac, wid):
    n = len(v3_post)
    if n == 0: return v3_post.copy(), 0.0, 0.0, 0.0

    cap = {"000d7d20": 0.20, "00bbac68": 0.50, "00e12e8b": 0.75}.get(wid, 0.40)
    miss_factor = 1.0 - ac["miss"]
    conf_avg    = (ac["ncc"]*2 + ac["dtw"] + ac["sc"]) / 4.0
    agg         = float(np.clip(conf_avg * miss_factor * (1.0 - min(ac["disp"]/200.0, 0.8)), 0.0, cap))

    wn = max(ac["ncc"], 0.0) * miss_factor
    wd = max(ac["dtw"], 0.0)
    ws = max(ac["sc"],  0.0) * miss_factor
    wt = wn + wd + ws + 1e-8
    align_ref = (wn*ncc_post + wd*dtw_post + ws*sc_post) / wt

    offset_const = ref_tvt - (v3_post[0] + agg * (align_ref[0] - v3_post[0]))
    taper = np.clip(1.0 - np.arange(n)/Config.OFFSET_TAPER_LEN, 0.0, 1.0)
    offset_arr = offset_const * taper

    diff_series = align_ref - v3_post
    if n > 20:
        try:
            h = HuberRegressor(max_iter=300)
            h.fit(md_from_ps.reshape(-1,1), diff_series)
            raw_sc = float(h.coef_[0])
        except:
            raw_sc = float(np.median(np.diff(diff_series)/(np.diff(md_from_ps)+1e-8)))
    else:
        raw_sc = 0.0

    raw_sc = float(np.clip(raw_sc * agg, -Config.MAX_CORR_SLOPE, Config.MAX_CORR_SLOPE))
    sc_arr = raw_sc * md_from_ps

    t0 = int(n * 0.90)
    total = offset_arr + sc_arr
    if t0 > 0:
        max_c = max(float(np.abs(total[:t0]).max()), 5.0)
        excess = np.abs(total[t0:]) > max_c * 1.5
        if excess.any():
            total[t0:] = np.clip(total[t0:], -max_c*1.5, max_c*1.5)
            offset_arr = total; sc_arr = np.zeros(n)

    corrected = v3_post + offset_arr + sc_arr

    if abs(corrected[0] - ref_tvt) > 1.0:
        fix  = ref_tvt - corrected[0]
        fade = np.clip(1.0 - np.arange(n)/50.0, 0.0, 1.0)
        corrected += fix * fade

    return corrected, float(raw_sc), float(offset_const), float(agg)


# ─────────────────────────────────────────────────────────────────────────────
# Submission builder
# ─────────────────────────────────────────────────────────────────────────────

def save_submission(pred_dict, ps_dict, n_dict, out_path, label, report_file=None):
    sub = pd.read_csv(Config.SUB_PATH)
    orig = pd.read_csv(Config.SUB_PATH)
    pmap = {}
    for wid, post in pred_dict.items():
        for i, ri in enumerate(range(ps_dict[wid], n_dict[wid])):
            pmap[f"{wid}_{ri}"] = float(post[i])

    sub["tvt"] = sub["id"].map(pmap)
    nan_n = int(sub["tvt"].isnull().sum())
    inf_n = int(np.isinf(sub["tvt"]).sum())

    assert len(sub) == len(orig), "Size mismatch!"
    assert (sub["id"] == orig["id"]).all(), "ID order mismatch!"

    if nan_n > 0 or inf_n > 0:
        fv = float(sub["tvt"].dropna().mean())
        sub["tvt"] = sub["tvt"].fillna(fv).replace([np.inf,-np.inf], fv)

    assert sub["tvt"].isnull().sum() == 0, "NaN after fill!"
    assert not np.isinf(sub["tvt"]).any(), "Inf after fill!"
    assert list(sub.columns) == ["id","tvt"], f"Col mismatch: {list(sub.columns)}"

    row_msg = f"✓ {len(sub)} rows" if len(sub)==14151 else f"⚠ {len(sub)} rows (expected 14151)"
    status  = f"[{label}] {row_msg} | NaN={nan_n} | Inf={inf_n} → {os.path.basename(out_path)}"
    log(status, report_file)

    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    sub.to_csv(out_path, index=False)
    return sub


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global SELECTED_TRAIN_IDS
    t0 = time.time()
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    rfile = open(Config.REPORT_PATH, "w", encoding="utf-8")

    def L(msg=""): log(msg, rfile)

    L("=" * 70)
    L("ROGII V4.1 SUBMIT FAST FINAL REPORT")
    L(f"Run time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    L("=" * 70)

    # ── [1/7] Loading data ───────────────────────────────────────────────────
    print("[1/7] Loading data...", flush=True)
    train_wells, test_wells = load_data()

    # ── [2/7] Building well summaries ────────────────────────────────────────
    print("[2/7] Building well summaries...", flush=True)
    train_summaries = compute_fast_summaries(train_wells)
    test_summaries = compute_fast_summaries(test_wells)

    # ── [3/7] Selecting offset wells for test wells ──────────────────────────
    print("[3/7] Selecting offset wells for test wells...", flush=True)
    selected_train_ids = set()
    test_offset_map = {}
    for twell in test_wells:
        wid = twell["well_id"]
        offsets = select_offset_wells(test_summaries[wid], train_summaries, max_offset_wells=Config.MAX_OFFSET_WELLS)
        test_offset_map[wid] = offsets
        selected_train_ids.update(offsets)

    # Set the global variable so that spatial_dip uses the selected train subset
    SELECTED_TRAIN_IDS.update(selected_train_ids)
    L(f"Selected {len(selected_train_ids)} unique train offset wells for spatial projection.")

    # ── [4/7] Precomputing ───────────────────────────────────────────────────
    print("[4/7] Precomputing...", flush=True)
    log("\n--- Precomputing all train wells (V3 lightweight features only) ---")
    pc_train, reg_train = precompute(train_wells, is_test_only=False)

    log("\n--- Precomputing test wells (full signals with NCC, DTW, SC) ---")
    pc_test, reg_test = precompute(test_wells, is_test_only=True)

    all_precomp  = {**pc_train, **pc_test}
    all_well_lst = train_wells + test_wells

    # ── [5/7] Training Models ────────────────────────────────────────────────
    print("[5/7] Training models...", flush=True)
    trained_v3, cols_v3 = train_final_models(train_wells, pc_train, reg_train, use_ncc=False, use_dtw=False, use_sc=False)

    # ── [6/7] Predicting Test and Correcting ─────────────────────────────────
    print("[6/7] Predicting and correcting...", flush=True)
    v3_d = {}; corr_d = {}
    ps_d = {}; nr_d = {}
    well_reports = {}

    for well in test_wells:
        wid = well["well_id"]
        ps_d[wid] = all_precomp[wid][2]
        nr_d[wid] = len(well["horizontal"])

        # Predict baseline using final models
        v3_pred, _, _, df_f, _, _ = predict_test(well, ps_d[wid], trained_v3, all_well_lst, all_precomp, False, False, False, cols_v3)
        v3_d[wid] = v3_pred

        ps = ps_d[wid]
        pc = all_precomp[wid]
        n_post = nr_d[wid] - ps
        ref_tvt = float(df_f.loc[ps-1, "KNOWN_TVT"] if "KNOWN_TVT" in df_f.columns else df_f["TVT_INPUT"].dropna().iloc[-1])

        ac = alignment_confidence(wid, df_f, ps, all_precomp)

        ncc_r = pc[7]
        ncc_post = ncc_r.get("ncc_tvt_weighted", np.full(len(df_f), ref_tvt))[ps:] if ncc_r else np.full(n_post, ref_tvt)
        dtw_post = pc[8][ps:] if pc[8] is not None else np.full(n_post, ref_tvt)
        sc_post  = pc[10][ps:] if pc[10] is not None else np.full(n_post, ref_tvt)
        md_fp    = df_f["MD_FROM_PS"].values[ps:]

        corrected, slope_c, offset_c, agg = apply_offset_slope(
            v3_pred, ncc_post, dtw_post, sc_post, md_fp, ref_tvt, ac, wid
        )
        corr_d[wid] = corrected

        ps_jump = abs(corrected[0] - ref_tvt)
        mean_diff = float(np.mean(np.abs(corrected - v3_pred)))
        max_diff  = float(np.max(np.abs(corrected - v3_pred)))

        well_reports[wid] = dict(
            ac=ac, slope_c=slope_c, offset_c=offset_c, agg=agg,
            ps_jump=ps_jump, mean_diff=mean_diff, max_diff=max_diff,
            ref_tvt=ref_tvt,
        )

    # Report details
    for well in test_wells:
        wid = well["well_id"]
        r   = well_reports[wid]
        ac  = r["ac"]
        L(f"\n  Well: {wid}")
        L(f"    Prediction rows:           {nr_d[wid] - ps_d[wid]}")
        L(f"    GR missing ratio:          {ac['miss']:.2%}")
        L(f"    NCC confidence:            {ac['ncc']:.4f}")
        L(f"    DTW confidence:            {ac['dtw']:.4f}")
        L(f"    Offset applied:            {r['offset_c']:+.2f} ft")
        L(f"    Slope correction:          {r['slope_c']:+.6f} ft/ft")
        L(f"    V3 vs Corrected mean diff: {r['mean_diff']:.2f} ft")

    # ── [7/7] Writing and Verifying Submissions ──────────────────────────────
    print("[7/7] Writing submissions...", flush=True)
    sample = pd.read_csv(Config.SUB_PATH)

    def verify_and_save(pred_map, out_path, label):
        sub = save_submission(pred_map, ps_d, nr_d, out_path, label, rfile)
        assert sub.shape == sample.shape, f"Shape mismatch: {sub.shape} vs {sample.shape}"
        assert sub.columns.tolist() == sample.columns.tolist(), f"Col mismatch: {sub.columns.tolist()}"
        assert sub["id"].equals(sample["id"]), "ID mismatch"
        assert sub["tvt"].isna().sum() == 0, "NaN found in submission"
        assert np.isfinite(sub["tvt"]).all(), "Non-finite values found in submission"
        L(f"  [Security Check] {label} submission verified successfully.")

    # Calculate final blend 70/30
    blend_70_30 = {wid: 0.70*v3_d[wid] + 0.30*corr_d[wid] for wid in ps_d}

    # Generate submission.csv and the backup blend csv
    verify_and_save(blend_70_30, Config.OUT_FINAL_SUBMISSION, "FINAL_submission_csv_70_30")
    verify_and_save(blend_70_30, Config.OUT_V41_BLEND_70_30, "V4.1_blend_70_30")

    elapsed = time.time() - t0
    
    # Final security assertions
    final_path = Config.OUT_FINAL_SUBMISSION
    assert os.path.exists(final_path), "submission.csv was not created!"
    final_sub = pd.read_csv(final_path)

    assert final_sub.shape == sample.shape
    assert final_sub.columns.tolist() == sample.columns.tolist()
    assert final_sub["id"].equals(sample["id"])
    assert final_sub["tvt"].isna().sum() == 0
    assert np.isfinite(final_sub["tvt"]).all()

    print("✅ KAGGLE_READY_SUBMISSION_CSV", flush=True)
    print(f"✅ FINAL SUBMISSION FILE: {final_path}", flush=True)
    
    L(f"\n{'=' * 70}")
    L("FINAL SUBMISSION FILE: /kaggle/working/submission.csv")
    L(f"Fast Pipeline complete in {elapsed:.1f}s")
    L("=" * 70)

    rfile.close()
    
    del train_wells, test_wells, train_summaries, test_summaries, pc_train, pc_test, all_precomp, trained_v3, v3_d, corr_d
    gc.collect()
    
    print("✅ DONE - SAFE TO SUBMIT", flush=True)


if __name__ == "__main__":
    main()
