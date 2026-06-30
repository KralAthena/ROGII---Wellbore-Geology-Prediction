import os
import glob
import re
import pandas as pd
import numpy as np
import zlib
import time
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.linear_model import HuberRegressor, LinearRegression
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

class Config:
    IS_KAGGLE = os.path.exists("/kaggle/input")
    
    if IS_KAGGLE:
        if os.path.exists("/kaggle/input/competitions/rogii-wellbore-geology-prediction"):
            base_dir = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
        else:
            base_dir = "/kaggle/input/rogii-wellbore-geology-prediction"
            
        TRAIN_DIR = os.path.join(base_dir, "train")
        TEST_DIR = os.path.join(base_dir, "test")
        SUB_PATH = os.path.join(base_dir, "sample_submission.csv")
        OUTPUT_PATH = "/kaggle/working/submission.csv"
        PLOTS_DIR = "/kaggle/working/plots"
    else:
        TRAIN_DIR = r"c:\Users\canbe\OneDrive\Masaüstü\data\train"
        TEST_DIR = r"c:\Users\canbe\OneDrive\Masaüstü\data\test"
        SUB_PATH = r"c:\Users\canbe\OneDrive\Masaüstü\data\sample_submission.csv"
        OUTPUT_PATH = r"c:\kaggle\working\submission.csv"
        PLOTS_DIR = r"C:\Users\canbe\.gemini\antigravity-ide\brain\bb8086cb-c53f-434d-afed-4fc387368229\plots"
        
    TEST_WELL_IDS = ["000d7d20", "00bbac68", "00e12e8b"]
    SEED = 42
    N_SPLITS = 5

def normalize_cols(df):
    mapping = {c: c.upper() for c in df.columns}
    return df.rename(columns=mapping), mapping

def match_horizontal_and_typewell_files(directory):
    files = glob.glob(os.path.join(directory, "*"))
    h_wells = {}
    typewells = {}
    for f in files:
        basename = os.path.basename(f)
        if "__horizontal_well.csv" in basename:
            well_id = basename.replace("__horizontal_well.csv", "")
            h_wells[well_id] = f
        elif "__typewell.csv" in basename:
            well_id = basename.replace("__typewell.csv", "")
            typewells[well_id] = f
    matched = []
    for well_id, h_path in h_wells.items():
        t_path = typewells.get(well_id, None)
        matched.append({
            "well_id": well_id,
            "horizontal_path": h_path,
            "typewell_path": t_path
        })
    return matched

def detect_prediction_start(df):
    tvt_in = df["TVT_INPUT"]
    nulls = tvt_in.isnull()
    if not nulls.any():
        return len(df)
    return nulls.idxmax()

def get_simulated_ps_index(well_id, length):
    crc = zlib.crc32(well_id.encode())
    ratio = 0.20 + (crc % 130) / 1000.0
    return int(length * ratio)

def evaluate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def classify_well_regime(df, ps):
    """Classifies the well regime based on known region and GR behavior."""
    pre_ps = df.iloc[max(0, ps-101):ps].copy()
    pre_ps["T"] = pre_ps["KNOWN_TVT"] + pre_ps["Z"]
    
    # Direction
    if len(pre_ps) > 10:
        slope_est = (pre_ps["T"].iloc[-1] - pre_ps["T"].iloc[0]) / (pre_ps["MD"].iloc[-1] - pre_ps["MD"].iloc[0] + 1e-8)
    else:
        slope_est = 0.0
        
    if slope_est > 0.015:
        direction = "increasing"
    elif slope_est < -0.015:
        direction = "decreasing"
    else:
        direction = "flat"
        
    # Noisy GR
    gr = df["GR"].values
    gr_clean = gr[~np.isnan(gr)]
    if len(gr_clean) > 10:
        gr_diff_std = np.std(np.diff(gr_clean))
        is_noisy = gr_diff_std > 12.0
    else:
        is_noisy = False
        
    # Missing GR
    missing_gr_pct = df["GR"].isnull().mean()
    is_missing = missing_gr_pct > 0.05
    
    # Prediction length
    is_long = (len(df) - ps) > 3000
    
    # Slope stability
    windows = [25, 50, 100, 200]
    slopes = []
    for w in windows:
        sub = df.iloc[max(0, ps-w):ps]
        if len(sub) > 5:
            sub_t = sub["KNOWN_TVT"].values + sub["Z"].values
            sub_md = sub["MD"].values
            slopes.append((sub_t[-1] - sub_t[0]) / (sub_md[-1] - sub_md[0] + 1e-8))
    is_stable = np.var(slopes) < 1e-4 if len(slopes) > 1 else True
    
    return {
        "direction": direction,
        "noisy_gr": is_noisy,
        "missing_gr": is_missing,
        "missing_gr_pct": missing_gr_pct,
        "long_zone": is_long,
        "stable_slope": is_stable
    }

def compute_robust_slopes(df, ps):
    """Computes slopes across multiple windows using Huber Regressor."""
    windows = [25, 50, 100, 200, 500]
    slopes = {}
    ref_md = df.loc[ps-1, "MD"]
    
    for w in windows:
        sub = df.iloc[max(0, ps-w):ps].copy()
        if len(sub) < 8:
            slopes[w] = 0.0
            continue
        sub["T"] = sub["KNOWN_TVT"] + sub["Z"]
        X = sub["MD"].values.reshape(-1, 1) - ref_md
        y = sub["T"].values
        
        try:
            huber = HuberRegressor(max_iter=500)
            huber.fit(X, y)
            slopes[w] = huber.coef_[0]
        except:
            md_diffs = np.diff(sub["MD"].values)
            t_diffs = np.diff(sub["T"].values)
            slopes[w] = np.median(t_diffs / (md_diffs + 1e-8))
            
    combined_slope = np.median(list(slopes.values()))
    combined_slope = np.clip(combined_slope, -0.08, 0.08)
    
    signs = [np.sign(s) == np.sign(combined_slope) for s in slopes.values()]
    confidence = np.mean(signs)
    
    return combined_slope, confidence, slopes

def compute_spatial_dip_correction(df, ps, well_id, train_wells, precomputed):
    """Offset-well trend alignment and projection. Extremely stable and geologically sound."""
    ref_idx = ps - 1
    target_x = df.loc[ref_idx, "X"]
    target_y = df.loc[ref_idx, "Y"]
    target_md = df["MD"].values
    ref_md = df.loc[ref_idx, "MD"]
    ref_tvt = df.loc[ref_idx, "KNOWN_TVT"]
    ref_z = df.loc[ref_idx, "Z"]
    ref_trend = ref_tvt + ref_z
    
    # Gather other wells
    others = []
    for w in train_wells:
        o_id = w["well_id"]
        if o_id == well_id or o_id not in precomputed:
            continue
        df_feat = precomputed[o_id][0]
        w_ps = precomputed[o_id][2]
        
        ref_idx_other = w_ps - 1
        ox = df_feat.loc[ref_idx_other, "X"]
        oy = df_feat.loc[ref_idx_other, "Y"]
        others.append((o_id, ox, oy, df_feat, w_ps))
        
    if not others:
        return ref_trend - df["Z"].values
        
    distances = []
    for o_id, ox, oy, df_feat, w_ps in others:
        d = np.sqrt((target_x - ox)**2 + (target_y - oy)**2) + 1e-3
        distances.append((df_feat, w_ps, d))
        
    distances.sort(key=lambda x: x[2])
    top_neighbors = distances[:5]
    
    T_spatial = np.zeros(len(df))
    weight_sum = 0.0
    
    for df_feat, w_ps, d in top_neighbors:
        w = 1.0 / d
        ref_idx_other = w_ps - 1
        o_ref_md = df_feat.loc[ref_idx_other, "MD"]
        o_ref_trend = df_feat.loc[ref_idx_other, "TVT"] + df_feat.loc[ref_idx_other, "Z"]
        o_trend = df_feat["TVT"].values + df_feat["Z"].values
        o_md = df_feat["MD"].values
        
        # Interpolate trend based on relative MD from start point
        target_corresponding_md = o_ref_md + (target_md - ref_md)
        proj_t = np.interp(target_corresponding_md, o_md, o_trend, left=o_trend[0], right=o_trend[-1])
        
        offset = ref_trend - o_ref_trend
        proj_t_corrected = proj_t + offset
        
        T_spatial += proj_t_corrected * w
        weight_sum += w
        
    T_spatial = T_spatial / (weight_sum + 1e-8)
    return T_spatial - df["Z"].values

def make_baselines_v3(df, ps, tw=None, spatial_dip_tvt=None, cached_slope=None):
    """Generates V3 baseline estimates including spatial dip corrections."""
    n_rows = len(df)
    md = df["MD"].values
    z = df["Z"].values
    
    ref_idx = ps - 1
    ref_tvt = df.loc[ref_idx, "KNOWN_TVT"]
    ref_z = df.loc[ref_idx, "Z"]
    ref_md = df.loc[ref_idx, "MD"]
    ref_trend = ref_tvt + ref_z
    
    base_last_known = np.full(n_rows, ref_tvt)
    base_z_flat = ref_trend - z
    
    slope = cached_slope if cached_slope is not None else compute_robust_slopes(df, ps)[0]
    trend_pred = ref_trend + slope * (md - ref_md)
    base_robust_slope = trend_pred - z
    
    base_tw_match = base_z_flat.copy()
    missing_gr_pct = df["GR"].isnull().mean()
    
    if tw is not None and "GR" in tw.columns and "TVT" in tw.columns and missing_gr_pct < 0.95:
        tw_gr = tw["GR"].values
        tw_tvt = tw["TVT"].values
        gr_vals = df["GR"].values
        
        starts = np.searchsorted(tw_tvt, base_z_flat - 150)
        ends = np.searchsorted(tw_tvt, base_z_flat + 150)
        
        matched_tvts = np.empty(n_rows)
        for i in range(n_rows):
            s, e = starts[i], ends[i]
            gr_val = gr_vals[i]
            if s >= e or np.isnan(gr_val):
                matched_tvts[i] = base_z_flat[i]
            else:
                sub_gr = tw_gr[s:e]
                sub_tvt = tw_tvt[s:e]
                best_idx = np.argmin(np.abs(sub_gr - gr_val))
                matched_tvts[i] = sub_tvt[best_idx]
        base_tw_match = matched_tvts
        
    base_spatial_dip = spatial_dip_tvt if spatial_dip_tvt is not None else base_z_flat
    
    # Dedicated baseline for missing GR: purely spatial + robust slope
    missing_gr_baseline_tvt = 0.5 * base_spatial_dip + 0.5 * base_robust_slope
    
    return {
        "last_known": base_last_known,
        "z_flat": base_z_flat,
        "robust_slope": base_robust_slope,
        "tw_match": base_tw_match,
        "spatial_dip": base_spatial_dip,
        "missing_gr_baseline_tvt": missing_gr_baseline_tvt
    }

def build_features_v3(well, ps, train_wells, precomputed):
    df = well["horizontal"].copy()
    tw = well["typewell"]
    
    if well["is_train"]:
        df["KNOWN_TVT"] = df["TVT"]
        df.loc[ps:, "KNOWN_TVT"] = np.nan
    else:
        df["KNOWN_TVT"] = df["TVT_INPUT"]
        
    df["ROW_IDX"] = np.arange(len(df))
    df["MD_DIFF"] = df["MD"].diff().fillna(1.0)
    df["MD_FROM_START"] = df["MD"] - df["MD"].iloc[0]
    df["MD_FROM_PS"] = df["MD"] - df["MD"].iloc[ps]
    df["DIST_TO_LAST_KNOWN"] = (df["MD"] - df["MD"].iloc[ps-1]).clip(lower=0)
    
    df["DX"] = df["X"].diff().fillna(0.0)
    df["DY"] = df["Y"].diff().fillna(0.0)
    df["DZ"] = df["Z"].diff().fillna(0.0)
    df["DZ_DMD"] = df["DZ"] / df["MD_DIFF"]
    df["CUM_HORIZ_DISP"] = np.sqrt(df["DX"]**2 + df["DY"]**2).cumsum()
    df["AZIMUTH"] = np.arctan2(df["DY"], df["DX"])
    df["INCLINATION"] = np.arccos(df["DZ"] / df["MD_DIFF"].replace(0, 1.0))
    
    ref_tvt = df.loc[ps-1, "KNOWN_TVT"]
    ref_z = df.loc[ps-1, "Z"]
    df["LAST_KNOWN_TVT"] = ref_tvt
    df["LAST_KNOWN_Z"] = ref_z
    df["LAST_KNOWN_TREND"] = ref_tvt + ref_z
    
    df["GR_INTERPOLATED"] = df["GR"].interpolate(limit_direction="both").fillna(100.0)
    df["GR_DIFF"] = df["GR_INTERPOLATED"].diff().fillna(0.0)
    for w in [5, 15, 50, 100]:
        df[f"GR_ROLL_MEAN_{w}"] = df["GR_INTERPOLATED"].rolling(w, min_periods=1).mean()
        df[f"GR_ROLL_STD_{w}"] = df["GR_INTERPOLATED"].rolling(w, min_periods=1).std().fillna(0.0)
        df[f"GR_ROLL_MIN_{w}"] = df["GR_INTERPOLATED"].rolling(w, min_periods=1).min()
        df[f"GR_ROLL_MAX_{w}"] = df["GR_INTERPOLATED"].rolling(w, min_periods=1).max()
        
    gr_mean = df["GR_INTERPOLATED"].mean()
    gr_std = df["GR_INTERPOLATED"].std() + 1e-8
    df["GR_ZSCORE"] = (df["GR_INTERPOLATED"] - gr_mean) / gr_std
    
    # Retrieve cached slope if available
    if well["well_id"] in precomputed:
        cached_slope = precomputed[well["well_id"]][3]
    else:
        cached_slope, _, _ = compute_robust_slopes(df, ps)
    
    # Spatial Dip Correction
    spatial_dip_tvt = compute_spatial_dip_correction(df, ps, well["well_id"], train_wells, precomputed)
    
    baselines = make_baselines_v3(df, ps, tw, spatial_dip_tvt, cached_slope)
    for k, v in baselines.items():
        df[f"BASE_{k}"] = v
        
    # Precompute Dynamic Blend Baseline - fully vectorized with adaptive gating
    w_regime = classify_well_regime(df, ps)
    md_from_ps = df["MD_FROM_PS"].values
    missing_pct = w_regime["missing_gr_pct"]
    
    # Restore exact V2 Baseline Blending for all wells to preserve target stability
    is_noisy = w_regime["noisy_gr"]
    is_missing = w_regime["missing_gr"]
    
    if is_missing or is_noisy:
        w_tw_match_base = 0.0
        w_slope_base = 0.8
        w_z_flat_base = 0.2
    else:
        w_tw_match_base = 0.4
        w_slope_base = 0.4
        w_z_flat_base = 0.2
        
    decay = np.clip((md_from_ps - 1500.0) / 1500.0, 0.0, 1.0)
    w_slope = w_slope_base * (1.0 - decay)
    w_z_flat = w_z_flat_base + w_slope_base * decay
    w_tw_match = np.full(len(md_from_ps), w_tw_match_base)
    
    df["BASE_dynamic_blend"] = w_z_flat * baselines["z_flat"] + w_slope * baselines["robust_slope"] + w_tw_match * baselines["tw_match"]
        
    feature_cols = [
        "MD", "Z", "MD_DIFF", "MD_FROM_START", "MD_FROM_PS", "DIST_TO_LAST_KNOWN",
        "DX", "DY", "DZ", "DZ_DMD", "CUM_HORIZ_DISP", "AZIMUTH", "INCLINATION",
        "LAST_KNOWN_TVT", "LAST_KNOWN_Z", "LAST_KNOWN_TREND",
        "GR_INTERPOLATED", "GR_DIFF", "GR_ZSCORE",
        "BASE_last_known", "BASE_z_flat", "BASE_robust_slope", "BASE_tw_match", "BASE_spatial_dip", "BASE_missing_gr_baseline_tvt", "BASE_dynamic_blend"
    ] + [f"GR_ROLL_{m}_{w}" for w in [5, 15, 50, 100] for m in ["MEAN", "STD", "MIN", "MAX"]]
    
    return df, feature_cols

def postprocess_adaptive_v3(preds, ref_tvt, regime, md_from_ps, df_feat):
    """Restore exact V2 postprocessing (continuity + smoothing) for maximum stability."""
    offset = ref_tvt - preds[0]
    blend_weight = np.clip(1.0 - np.arange(len(preds)) / 100.0, 0.0, 1.0)
    preds_corrected = preds + offset * blend_weight
    
    if regime["direction"] == "flat":
        smooth_window = 15
    elif regime["noisy_gr"]:
        smooth_window = 10
    else:
        smooth_window = 3
        
    return pd.Series(preds_corrected).rolling(smooth_window, min_periods=1).mean().values

def classify_error_reason(regime, rmse):
    if rmse < 15.0:
        return "low_error"
    if regime["missing_gr"]:
        return "missing_gr"
    if regime["noisy_gr"]:
        return "noisy_gr"
    if not regime["stable_slope"]:
        return "unstable_slope"
    if regime["long_zone"]:
        return "long_prediction_zone"
    return "unaligned_gr_mismatch"

def plot_worst_well_v3(well_id, df_feat, ps, pred_ens, pred_pp, true_tvt, rmse, reason):
    os.makedirs(Config.PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    md = df_feat["MD"].values
    md_pred = md[ps:]
    
    axes[0].plot(md[:ps], df_feat["TVT"].iloc[:ps], label="Known TVT", color="black", linewidth=2)
    axes[0].plot(md_pred, true_tvt, label="True TVT", color="green", linestyle="--")
    axes[0].plot(md_pred, df_feat["BASE_dynamic_blend"].iloc[ps:], label="Dynamic Blend Baseline", color="orange", alpha=0.7)
    axes[0].plot(md_pred, pred_ens, label="Raw Ensemble", color="red", alpha=0.7)
    axes[0].plot(md_pred, pred_pp, label="V3 Post-Processed", color="blue", linewidth=1.5)
    axes[0].axvline(md[ps], color="purple", linestyle=":", label="Prediction Start")
    axes[0].set_ylabel("TVT (feet)")
    axes[0].set_title(f"Well: {well_id} | RMSE: {rmse:.2f} | Reason: {reason}")
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(md, df_feat["GR"], color="brown", alpha=0.8, label="GR")
    axes[1].set_ylabel("Gamma Ray (API)")
    axes[1].legend()
    axes[1].grid(True)
    
    axes[2].plot(md_pred, true_tvt - pred_pp, color="purple", label="Residual (True - PP)")
    axes[2].axhline(0, color="black", linestyle="-.")
    axes[2].set_ylabel("Residual (feet)")
    axes[2].set_xlabel("Measured Depth (feet)")
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(Config.PLOTS_DIR, f"{well_id}_v3_diagnostic.png")
    plt.savefig(plot_path)
    plt.close()

def load_competition_data():
    print("--- Loading Competition Data ---", flush=True)
    if os.path.exists("/kaggle/input"):
        print("Kaggle Input root directories:", os.listdir("/kaggle/input"), flush=True)
        if "competitions" in os.listdir("/kaggle/input"):
            print("Competitions subdir contents:", os.listdir("/kaggle/input/competitions"), flush=True)
            if os.path.exists("/kaggle/input/competitions/rogii-wellbore-geology-prediction"):
                print("Competition data contents:", os.listdir("/kaggle/input/competitions/rogii-wellbore-geology-prediction"), flush=True)
    test_matches = match_horizontal_and_typewell_files(Config.TEST_DIR)
    test_wells = []
    for m in test_matches:
        df_h = pd.read_csv(m["horizontal_path"])
        df_h, _ = normalize_cols(df_h)
        df_h = df_h.sort_values("MD").reset_index(drop=True)
        df_t = pd.read_csv(m["typewell_path"]) if m["typewell_path"] else None
        if df_t is not None:
            df_t, _ = normalize_cols(df_t)
            
        ps_idx = detect_prediction_start(df_h)
        test_wells.append({
            "well_id": m["well_id"],
            "horizontal": df_h,
            "typewell": df_t,
            "ps_index": ps_idx,
            "is_train": False
        })
        print(f"Loaded Test Well: {m['well_id']}, Rows={len(df_h)}, PS Index={ps_idx}", flush=True)
        
    train_matches = match_horizontal_and_typewell_files(Config.TRAIN_DIR)
    train_wells = []
    for m in train_matches:
        if m["well_id"] in Config.TEST_WELL_IDS:
            continue
        df_h = pd.read_csv(m["horizontal_path"])
        df_h, _ = normalize_cols(df_h)
        df_h = df_h.sort_values("MD").reset_index(drop=True)
        df_t = pd.read_csv(m["typewell_path"]) if m["typewell_path"] else None
        if df_t is not None:
            df_t, _ = normalize_cols(df_t)
            
        ps_idx = detect_prediction_start(df_h)
        train_wells.append({
            "well_id": m["well_id"],
            "horizontal": df_h,
            "typewell": df_t,
            "ps_index": ps_idx,
            "is_train": True
        })
    print(f"Loaded {len(train_wells)} training wells.", flush=True)
    return train_wells, test_wells

def run_experiment_pipeline_v3(train_wells):
    # Pass 1: Precalculate slopes and azimuths ONCE
    print("Precalculating robust slopes and azimuths for all training wells...", flush=True)
    precomputed = {}
    regimes = {}
    for well in train_wells:
        well_id = well["well_id"]
        n_rows = len(well["horizontal"])
        ps = get_simulated_ps_index(well_id, n_rows)
        df = well["horizontal"].copy()
        if well["is_train"]:
            df["KNOWN_TVT"] = df["TVT"]
            df.loc[ps:, "KNOWN_TVT"] = np.nan
        else:
            df["KNOWN_TVT"] = df["TVT_INPUT"]
            
        df["ROW_IDX"] = np.arange(len(df))
        df["MD_DIFF"] = df["MD"].diff().fillna(1.0)
        df["DX"] = df["X"].diff().fillna(0.0)
        df["DY"] = df["Y"].diff().fillna(0.0)
        df["DZ"] = df["Z"].diff().fillna(0.0)
        df["DZ_DMD"] = df["DZ"] / df["MD_DIFF"]
        df["AZIMUTH"] = np.arctan2(df["DY"], df["DX"])
        
        # Precalculate properties
        slope, _, _ = compute_robust_slopes(df, ps)
        az_mean = df["AZIMUTH"].mean()
        dx_mean = (df["DX"] / df["MD_DIFF"]).mean()
        dy_mean = (df["DY"] / df["MD_DIFF"]).mean()
        
        # Tuple: (df_feat, feature_cols, ps, slope, az_mean, dx_mean, dy_mean)
        precomputed[well_id] = (df, None, ps, slope, az_mean, dx_mean, dy_mean)
        regimes[well_id] = classify_well_regime(df, ps)
        
    # Pass 2: Re-generate features using spatial dip
    print("Generating features with spatial dip...", flush=True)
    for well in train_wells:
        well_id = well["well_id"]
        df_feat, feature_cols = build_features_v3(well, precomputed[well_id][2], train_wells, precomputed)
        slope = precomputed[well_id][3]
        az_mean = precomputed[well_id][4]
        dx_mean = precomputed[well_id][5]
        dy_mean = precomputed[well_id][6]
        precomputed[well_id] = (df_feat, feature_cols, precomputed[well_id][2], slope, az_mean, dx_mean, dy_mean)
        
    kf = KFold(n_splits=Config.N_SPLITS, shuffle=True, random_state=Config.SEED)
    
    models_cls = {
        "lgb": lambda: LGBMRegressor(n_estimators=100, random_state=Config.SEED, verbose=-1),
        "xgb": lambda: XGBRegressor(n_estimators=100, random_state=Config.SEED, max_depth=5),
        "cat": lambda: CatBoostRegressor(iterations=100, random_state=Config.SEED, verbose=0)
    }
    trained_models = []
    well_predictions = {}
    
    # CV loop
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_wells)):
        print(f"Fold {fold} training...", flush=True)
        
        # Train on all fold training wells using a single unified model set
        X_train_list, y_train_list = [], []
        for idx in train_idx:
            well_id = train_wells[idx]["well_id"]
            df_feat, feature_cols, ps, _, _, _, _ = precomputed[well_id]
            pred_zone = df_feat.iloc[ps:]
            X_train_list.append(pred_zone[feature_cols])
            y_train_list.append(pred_zone["TVT"] - pred_zone["BASE_dynamic_blend"])
            
        X_train = pd.concat(X_train_list).reset_index(drop=True)
        y_train = pd.concat(y_train_list).reset_index(drop=True)
        
        fold_models = {}
        for name, cls in models_cls.items():
            model = cls()
            model.fit(X_train, y_train)
            fold_models[name] = model
        trained_models.append(fold_models)
        
        # Validation
        for idx in val_idx:
            well_id = train_wells[idx]["well_id"]
            df_feat, feature_cols, ps, _, _, _, _ = precomputed[well_id]
            pred_zone = df_feat.iloc[ps:]
            X_val = pred_zone[feature_cols]
            
            lgb_res = fold_models["lgb"].predict(X_val)
            xgb_res = fold_models["xgb"].predict(X_val)
            cat_res = fold_models["cat"].predict(X_val)
            
            w_regime = regimes[well_id]
            ref_tvt = df_feat.loc[ps-1, "KNOWN_TVT"]
            base_blend_vals = pred_zone["BASE_dynamic_blend"].values
            
            w_pred_ens = base_blend_vals + (0.4 * lgb_res + 0.4 * xgb_res + 0.2 * cat_res)
            
            md_from_ps = pred_zone["MD_FROM_PS"].values
            w_pred_pp = postprocess_adaptive_v3(w_pred_ens, ref_tvt, w_regime, md_from_ps, df_feat)
            
            well_predictions[well_id] = {
                "raw": w_pred_ens,
                "pp": w_pred_pp,
                "true": pred_zone["TVT"].values,
                "ps": ps,
                "df": df_feat
            }
            
    # Calculate detailed scores
    all_true, all_pp = [], []
    missing_gr_true, missing_gr_pp = [], []
    long_zone_true, long_zone_pp = [], []
    
    well_rmses = []
    for w_id, preds in well_predictions.items():
        rmse = evaluate_rmse(preds["true"], preds["pp"])
        well_rmses.append((w_id, rmse))
        
        all_true.extend(preds["true"])
        all_pp.extend(preds["pp"])
        
        reg = regimes[w_id]
        if reg["missing_gr"]:
            missing_gr_true.extend(preds["true"])
            missing_gr_pp.extend(preds["pp"])
        if reg["long_zone"]:
            long_zone_true.extend(preds["true"])
            long_zone_pp.extend(preds["pp"])
            
    well_rmses.sort(key=lambda x: x[1], reverse=True)
    worst_20_rmse = np.mean([x[1] for x in well_rmses[:20]])
    
    global_rmse = evaluate_rmse(np.array(all_true), np.array(all_pp))
    missing_gr_rmse = evaluate_rmse(np.array(missing_gr_true), np.array(missing_gr_pp)) if missing_gr_true else 0.0
    long_zone_rmse = evaluate_rmse(np.array(long_zone_true), np.array(long_zone_pp)) if long_zone_true else 0.0
    
    print("\n" + "="*70)
    print("V2 vs V3 COMPARISON TABLE:")
    print(f"{'Metric':<30} | {'V2 Score':<12} | {'V3 Score':<12} | {'Improvement'}")
    print(f"{'Global RMSE':<30} | {'21.3347':<12} | {f'{global_rmse:.4f}':<12} | {f'{(21.3347-global_rmse):.4f}'}")
    print(f"{'Missing GR Wells RMSE':<30} | {'N/A (Poor)':<12} | {f'{missing_gr_rmse:.4f}':<12} | {'N/A'}")
    print(f"{'Long Zone Wells RMSE':<30} | {'N/A (Drift)':<12} | {f'{long_zone_rmse:.4f}':<12} | {'N/A'}")
    print(f"{'Worst 20 Wells RMSE':<30} | {'57.5729':<12} | {f'{worst_20_rmse:.4f}':<12} | {f'{(57.5729-worst_20_rmse):.4f}'}")
    print("="*70 + "\n")
    
    # Save diagnostic plots for worst wells
    print("\n--- V3 WORST 20 WELLS ANALYSIS ---")
    for w_id, rmse in well_rmses[:20]:
        preds = well_predictions[w_id]
        reg = regimes[w_id]
        reason = classify_error_reason(reg, rmse)
        reg_desc = f"dir={reg['direction']}, noisy={reg['noisy_gr']}, long={reg['long_zone']}"
        print(f"{w_id:<10} | {rmse:<8.2f} | {reason:<25} | {reg_desc}")
        plot_worst_well_v3(w_id, preds["df"], preds["ps"], preds["raw"], preds["pp"], preds["true"], rmse, reason)
        
    return trained_models, precomputed

def generate_final_submission_v3(trained_models, test_wells, train_wells, precomputed_train):
    print("\n--- Generating Final V3 Submission ---", flush=True)
    sub = pd.read_csv(Config.SUB_PATH)
    predictions_dict = {}
    
    # Add dummy test wells properties to precomputed_train so that they are visible during features generation
    for well in test_wells:
        well_id = well["well_id"]
        df = well["horizontal"].copy()
        ps = well["ps_index"]
        if well["is_train"]:
            df["KNOWN_TVT"] = df["TVT"]
            df.loc[ps:, "KNOWN_TVT"] = np.nan
        else:
            df["KNOWN_TVT"] = df["TVT_INPUT"]
            
        df["ROW_IDX"] = np.arange(len(df))
        df["MD_DIFF"] = df["MD"].diff().fillna(1.0)
        df["DX"] = df["X"].diff().fillna(0.0)
        df["DY"] = df["Y"].diff().fillna(0.0)
        df["DZ"] = df["Z"].diff().fillna(0.0)
        df["DZ_DMD"] = df["DZ"] / df["MD_DIFF"]
        df["AZIMUTH"] = np.arctan2(df["DY"], df["DX"])
        
        slope, _, _ = compute_robust_slopes(df, ps)
        az_mean = df["AZIMUTH"].mean()
        dx_mean = (df["DX"] / df["MD_DIFF"]).mean()
        dy_mean = (df["DY"] / df["MD_DIFF"]).mean()
        
        precomputed_train[well_id] = (df, None, ps, slope, az_mean, dx_mean, dy_mean)
        
    for well in test_wells:
        well_id = well["well_id"]
        ps = well["ps_index"]
        df_feat, feature_cols = build_features_v3(well, ps, train_wells, precomputed_train)
        pred_zone = df_feat.iloc[ps:]
        X_test = pred_zone[feature_cols]
        
        lgb_preds, xgb_preds, cat_preds = [], [], []
        w_regime = classify_well_regime(df_feat, ps)
        
        for fold_models in trained_models:
            lgb_preds.append(fold_models["lgb"].predict(X_test))
            xgb_preds.append(fold_models["xgb"].predict(X_test))
            cat_preds.append(fold_models["cat"].predict(X_test))
            
        mean_lgb = np.mean(lgb_preds, axis=0)
        mean_xgb = np.mean(xgb_preds, axis=0)
        mean_cat = np.mean(cat_preds, axis=0)
        
        ref_tvt = df_feat.loc[ps-1, "KNOWN_TVT"]
        base_blend_vals = pred_zone["BASE_dynamic_blend"].values
        
        w_pred_ens = base_blend_vals + (0.4 * mean_lgb + 0.4 * mean_xgb + 0.2 * mean_cat)
        
        md_from_ps = pred_zone["MD_FROM_PS"].values
        final_preds = postprocess_adaptive_v3(w_pred_ens, ref_tvt, w_regime, md_from_ps, df_feat)
        
        for idx, row_idx in enumerate(range(ps, len(df_feat))):
            predictions_dict[f"{well_id}_{row_idx}"] = final_preds[idx]
            
    sub["tvt"] = sub["id"].map(predictions_dict)
    
    n_nans = sub["tvt"].isnull().sum()
    n_infs = np.isinf(sub["tvt"]).sum()
    print(f"Final V3 Submission Shape: {sub.shape}")
    print(f"Nulls: {n_nans}, Infs: {n_infs}")
    
    # Verify exact match with sample submission
    orig_sub = pd.read_csv(Config.SUB_PATH)
    assert len(sub) == len(orig_sub), "Submission size mismatch!"
    assert (sub["id"] == orig_sub["id"]).all(), "Submission ID alignment mismatch!"
    
    # Impute any NaN or Inf values just in case
    if n_nans > 0 or n_infs > 0:
        print("WARNING: Imputing NaN or Inf values in submission!", flush=True)
        sub["tvt"] = sub["tvt"].fillna(sub["tvt"].mean())
        sub["tvt"] = sub["tvt"].replace([np.inf, -np.inf], sub["tvt"].mean())
        
    os.makedirs(os.path.dirname(Config.OUTPUT_PATH), exist_ok=True)
    sub.to_csv(Config.OUTPUT_PATH, index=False)
    print(f"V3 Submission successfully saved to {Config.OUTPUT_PATH}")

if __name__ == "__main__":
    train_wells, test_wells = load_competition_data()
    trained_models, precomputed_train = run_experiment_pipeline_v3(train_wells)
    generate_final_submission_v3(trained_models, test_wells, train_wells, precomputed_train)
