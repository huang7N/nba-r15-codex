
import json, math, warnings
from collections import deque
from datetime import datetime
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")

R9_CACHE = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round9/cache")
R12_CACHE = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round12/cache")
R11_DIR = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round11")
R12_DIR = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round12")

# Load all 10 seasons raw games for exact tipoff timestamps (date_utc), B2B, season game count, and Ridge ORtg/DRtg
games = []
for s in range(2018, 2028):
    p = (R12_CACHE if s <= 2020 else R9_CACHE) / f"games_{s}.jsonl"
    for line in p.read_text().splitlines():
        if line.strip(): games.append(json.loads(line))
games.sort(key=lambda g: (g["date_utc"], g["game_id"]))

def team_poss(plist):
    fga = sum(p["fga"] for p in plist); fta = sum(p["fta"] for p in plist)
    to = sum(p["to"] for p in plist); reb = sum(p["reb"] for p in plist)
    return max(75.0, 0.96 * (fga + 0.44 * fta + to - 0.27 * reb))

# Compute causal Ridge ORtg/DRtg + metadata (date_utc, g_min_season, b2b_h, b2b_a, rest_diff)
hist = deque(maxlen=1800)
ortg, drtg = {}, {}
meta = {}
last_d = {}
g_cnt = {}
cur_s = None

for i, g in enumerate(games):
    s = g["season"]; h = g["home_abbr"]; a = g["away_abbr"]; gid = str(g["game_id"])
    dt_ts = datetime.fromisoformat(g["date_utc"].replace("Z", "+00:00")).timestamp()
    d_ord = pd.Timestamp(g["slate_date_et"]).toordinal()
    if s != cur_s:
        g_cnt.clear(); last_d.clear(); cur_s = s
    if i >= 120 and i % 25 == 0:
        teams = sorted({r["h"] for r in hist} | {r["a"] for r in hist})
        t2i = {t: idx for idx, t in enumerate(teams)}
        n = len(teams)
        mu = float(np.mean([0.5*(r["oh"] + r["oa"]) for r in list(hist)[-200:]]))
        XtX = np.eye(2*n + 1, dtype=np.float64) * 10.0
        XtX[2*n, 2*n] = 1.0
        Xty = np.zeros(2*n + 1, dtype=np.float64)
        for r in hist:
            age = max(0.0, (dt_ts - r["ts"]) / 86400.0)
            w = math.exp(-age / 65.0) * (1.0 if r["s"] == s else 0.35)
            hi, ai = t2i[r["h"]], t2i[r["a"]]
            for (oi, di, sgn, yv) in [(hi, n + ai, 0.5, r["oh"] - mu), (ai, n + hi, -0.5, r["oa"] - mu)]:
                XtX[oi, oi] += w; XtX[di, di] += w; XtX[2*n, 2*n] += w * 0.25
                XtX[oi, di] += w; XtX[di, oi] += w
                XtX[oi, 2*n] += w * sgn; XtX[2*n, oi] += w * sgn
                XtX[di, 2*n] += w * sgn; XtX[2*n, di] += w * sgn
                Xty[oi] += w * yv; Xty[di] += w * yv; Xty[2*n] += w * sgn * yv
        beta = np.linalg.solve(XtX, Xty)
        ortg = {t: float(beta[t2i[t]]) for t in teams}
        drtg = {t: float(beta[n + t2i[t]]) for t in teams}

    h_b2b = 1 if (h in last_d and d_ord - last_d[h] == 1) else 0
    a_b2b = 1 if (a in last_d and d_ord - last_d[a] == 1) else 0
    h_gap = min(4, d_ord - last_d[h]) if h in last_d else 4
    a_gap = min(4, d_ord - last_d[a]) if a in last_d else 4
    meta[gid] = {
        "date_utc": g["date_utc"],
        "r_off": ortg.get(h, 0.0) - ortg.get(a, 0.0),
        "r_def": drtg.get(a, 0.0) - drtg.get(h, 0.0),
        "g_min": min(g_cnt.get(h, 0), g_cnt.get(a, 0)),
        "h_b2b": h_b2b, "a_b2b": a_b2b,
        "b2b_diff": h_b2b - a_b2b,
        "rest_diff": max(-2, min(2, h_gap - a_gap)),
    }
    poss = 0.5 * (team_poss(g["players"]["home"]) + team_poss(g["players"]["away"]))
    hist.append({"h": h, "a": a, "oh": 100.0*g["home_score"]/poss, "oa": 100.0*g["away_score"]/poss, "ts": dt_ts, "s": s})
    last_d[h] = d_ord; last_d[a] = d_ord
    g_cnt[h] = g_cnt.get(h, 0) + 1; g_cnt[a] = g_cnt.get(a, 0) + 1

df_r11 = pd.read_pickle(R11_DIR / "features_r11.pkl")
df_r11["game_id"] = df_r11["game_id"].astype(str)
df_r12 = pd.read_pickle(R12_DIR / "features_r12.pkl")
df_r12["game_id"] = df_r12["game_id"].astype(str)
for k in ["date_utc", "r_off", "r_def", "g_min", "h_b2b", "a_b2b", "b2b_diff", "rest_diff"]:
    df_r12[k] = df_r12["game_id"].map(lambda g: meta[g][k])
    df_r11[k] = df_r11["game_id"].map(lambda g: meta[g][k])

def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))
def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum() > 0: e += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(e)
def wilson(k, n, z=1.959964):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (max(0.0, c - h), min(1.0, c + h))
def boot_delta_ll(y, p_new, p_base, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    p1 = np.clip(p_new, 1e-6, 1 - 1e-6); p0 = np.clip(p_base, 1e-6, 1 - 1e-6)
    d = -(y * np.log(p1) + (1 - y) * np.log(1 - p1)) + (y * np.log(p0) + (1 - y) * np.log(1 - p0))
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def sim_mode_a_chron(df_sub, p_arr, thr=0.75, cap=2):
    """Realistic chronological first-qualifying Mode A daily-cap simulation (sorted by slate_date_et, date_utc, game_id)."""
    tmp = df_sub[["game_id", "slate_date_et", "date_utc", "home_win"]].copy()
    tmp["p"] = p_arr
    tmp = tmp.sort_values(["slate_date_et", "date_utc", "game_id"])
    used = {}
    day_hits = {}
    day_n = {}
    k_tot, n_tot = 0, 0
    for r in tmp.itertuples(index=False):
        if max(r.p, 1 - r.p) >= thr:
            d = r.slate_date_et
            if used.get(d, 0) < cap:
                used[d] = used.get(d, 0) + 1
                ok = int((r.p >= 0.5) == int(r.home_win))
                k_tot += ok; n_tot += 1
                day_hits[d] = day_hits.get(d, 0) + ok
                day_n[d] = day_n.get(d, 0) + 1
    return k_tot, n_tot, day_hits, day_n

def boot_day_acc_diff(h1, n1, h0, n0, n_boot=3000, seed=42):
    """Paired day-clustered bootstrap CI for Mode A cap-sim accuracy difference (model1 - model0)."""
    days = sorted(set(n1.keys()) | set(n0.keys()))
    a_h1 = np.array([h1.get(d, 0) for d in days], dtype=float)
    a_n1 = np.array([n1.get(d, 0) for d in days], dtype=float)
    a_h0 = np.array([h0.get(d, 0) for d in days], dtype=float)
    a_n0 = np.array([n0.get(d, 0) for d in days], dtype=float)
    obs = (a_h1.sum() / a_n1.sum()) - (a_h0.sum() / a_n0.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(n_boot, len(days)))
    diffs = (a_h1[idx].sum(axis=1) / np.maximum(1, a_n1[idx].sum(axis=1))) - (a_h0[idx].sum(axis=1) / np.maximum(1, a_n0[idx].sum(axis=1)))
    return float(obs), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

def tail_reliability(y, p):
    """Report favorite-side reliability in [0.70, 0.75), [0.75, 0.80), [0.80, 0.85), [0.85, 0.90), [0.90, 1.00]."""
    conf = np.maximum(p, 1 - p)
    ok = ((p >= 0.5) == y).astype(float)
    bins = [(0.70, 0.75), (0.75, 0.80), (0.80, 0.85), (0.85, 0.90), (0.90, 1.01)]
    out = []
    tail_ece = 0.0
    m75 = conf >= 0.75
    n75 = int(m75.sum())
    for lo, hi in bins:
        m = (conf >= lo) & (conf < hi)
        n = int(m.sum())
        if n > 0:
            mp, mo = float(conf[m].mean()), float(ok[m].mean())
            out.append((f"[{lo:.2f},{min(hi,1.0):.2f})", n, mp, mo, mo - mp))
            if lo >= 0.75 and n75 > 0:
                tail_ece += (n / n75) * abs(mo - mp)
        else:
            out.append((f"[{lo:.2f},{min(hi,1.0):.2f})", 0, 0.0, 0.0, 0.0))
    return out, float(tail_ece)

VAL_SEASONS = [2024, 2025, 2026]
F1_R11 = ["mov_elo_diff", "lat_miss_pi", "lat_avail_pi"]
F2_R11 = ["mov_elo_diff", "lat_miss_r9", "lat_avail_r9"]
F1_R12 = ["elo_k60_r8", "lat_miss_pi_d80", "lat_avail_pi_d80"]
F2_R12 = ["elo_k60_r8", "lat_miss_r9_d80", "lat_avail_r9_d80"]
F1_R14 = F1_R12 + ["r_off", "r_def"]
F2_R14 = F2_R12 + ["r_off", "r_def"]
F1_ROD_ONLY = ["r_off", "r_def", "b2b_diff", "rest_diff", "lat_miss_pi_d80", "lat_avail_pi_d80"]
F2_ROD_ONLY = ["r_off", "r_def", "b2b_diff", "rest_diff", "lat_miss_r9_d80", "lat_avail_r9_d80"]

# Generate strictly OOF validation predictions for R11, R12, R14, and R15 candidates
va_rows = []
preds = {k: [] for k in [
    "R11_Lat_Ens_Raw", "R12_Stern_EloD80", "R14_RidgeOD",
    "R15_4Ens_Elo_ROD", "R15_50_R12_50_R14",
    "R15_R14_OOF_Platt", "R15_R14_OOF_Beta", "R15_R14_OOF_TailPlatt",
    "R15_R14_OOF_TempPhase", "R15_R14_OOF_IsoSmooth", "R15_OOF_Stack_4Sub"
]}

for vs in VAL_SEASONS:
    tr11 = df_r11[(df_r11["node"] == "pregame") & (df_r11["season"] < vs)]
    va11 = df_r11[(df_r11["node"] == "pregame") & (df_r11["season"] == vs)]
    tr12 = df_r12[(df_r12["node"] == "pregame") & (df_r12["season"] >= 2022) & (df_r12["season"] < vs)]
    va12 = df_r12[(df_r12["node"] == "pregame") & (df_r12["season"] == vs)].set_index("game_id").loc[va11["game_id"].values].reset_index()
    va_rows.append(va12)

    # R11
    m1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr11[F1_R11], tr11["home_win"])
    m2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr11[F2_R11], tr11["home_win"])
    p_r11 = 0.5*m1.predict_proba(va11[F1_R11])[:, 1] + 0.5*m2.predict_proba(va11[F2_R11])[:, 1]
    preds["R11_Lat_Ens_Raw"].append(p_r11)

    # R12
    m12a = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12[F1_R12], tr12["home_win"])
    m12b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12[F2_R12], tr12["home_win"])
    p_r12 = 0.5*m12a.predict_proba(va12[F1_R12])[:, 1] + 0.5*m12b.predict_proba(va12[F2_R12])[:, 1]
    preds["R12_Stern_EloD80"].append(p_r12)

    # R14
    m14a = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12[F1_R14], tr12["home_win"])
    m14b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12[F2_R14], tr12["home_win"])
    p_r14 = 0.5*m14a.predict_proba(va12[F1_R14])[:, 1] + 0.5*m14b.predict_proba(va12[F2_R14])[:, 1]
    preds["R14_RidgeOD"].append(p_r14)

    # Separate RidgeOD-only sub-models (orthogonal to MOV-Elo!)
    mra = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12[F1_ROD_ONLY], tr12["home_win"])
    mrb = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12[F2_ROD_ONLY], tr12["home_win"])
    p_rod = 0.5*mra.predict_proba(va12[F1_ROD_ONLY])[:, 1] + 0.5*mrb.predict_proba(va12[F2_ROD_ONLY])[:, 1]
    preds["R15_4Ens_Elo_ROD"].append(0.5*p_r12 + 0.5*p_rod)
    preds["R15_50_R12_50_R14"].append(0.5*p_r12 + 0.5*p_r14)

    # Inner OOF predictions on tr12 (leave-one-season-out inside tr12) for strictly OOF calibration & stacking!
    tr_seasons = sorted(tr12["season"].unique())
    oof_r14 = np.zeros(len(tr12))
    oof_4 = np.zeros((len(tr12), 4))
    y_tr = tr12["home_win"].values
    gmin_tr = tr12["g_min"].values
    for ts in tr_seasons:
        itr = tr12[tr12["season"] != ts]
        iva_mask = (tr12["season"] == ts).values
        iva = tr12[iva_mask]
        a1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(itr[F1_R14], itr["home_win"])
        a2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(itr[F2_R14], itr["home_win"])
        oof_r14[iva_mask] = 0.5*a1.predict_proba(iva[F1_R14])[:, 1] + 0.5*a2.predict_proba(iva[F2_R14])[:, 1]

        s1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(itr[F1_R12], itr["home_win"])
        s2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(itr[F2_R12], itr["home_win"])
        s3 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(itr[F1_ROD_ONLY], itr["home_win"])
        s4 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(itr[F2_ROD_ONLY], itr["home_win"])
        oof_4[iva_mask, 0] = s1.predict_proba(iva[F1_R12])[:, 1]
        oof_4[iva_mask, 1] = s2.predict_proba(iva[F2_R12])[:, 1]
        oof_4[iva_mask, 2] = s3.predict_proba(iva[F1_ROD_ONLY])[:, 1]
        oof_4[iva_mask, 3] = s4.predict_proba(iva[F2_ROD_ONLY])[:, 1]

    # 1. OOF Platt
    z_tr = logit(oof_r14); z_va = logit(p_r14)
    pl = LogisticRegression(C=1e4).fit(z_tr.reshape(-1, 1), y_tr)
    preds["R15_R14_OOF_Platt"].append(pl.predict_proba(z_va.reshape(-1, 1))[:, 1])

    # 2. OOF Beta Calibration: a*log(p) - b*log(1-p) + c
    X_b_tr = np.column_stack([np.log(np.clip(oof_r14, 1e-6, 1-1e-6)), -np.log(np.clip(1-oof_r14, 1e-6, 1-1e-6))])
    X_b_va = np.column_stack([np.log(np.clip(p_r14, 1e-6, 1-1e-6)), -np.log(np.clip(1-p_r14, 1e-6, 1-1e-6))])
    bc = LogisticRegression(C=1e4).fit(X_b_tr, y_tr)
    preds["R15_R14_OOF_Beta"].append(bc.predict_proba(X_b_va)[:, 1])

    # 3. OOF Tail-Slope Platt: z + sign(z)*max(0, |z| - z70)
    z70 = logit(0.70)
    tail_tr = np.sign(z_tr) * np.maximum(0.0, np.abs(z_tr) - z70)
    tail_va = np.sign(z_va) * np.maximum(0.0, np.abs(z_va) - z70)
    tp = LogisticRegression(C=1.0).fit(np.column_stack([z_tr, tail_tr]), y_tr)
    preds["R15_R14_OOF_TailPlatt"].append(tp.predict_proba(np.column_stack([z_va, tail_va]))[:, 1])

    # 4. OOF Season-Phase Temperature (g_min < 15 vs >= 15)
    early_tr = (gmin_tr < 15).astype(float)
    early_va = (va12["g_min"].values < 15).astype(float)
    ph = LogisticRegression(C=1.0).fit(np.column_stack([z_tr, z_tr * early_tr]), y_tr)
    preds["R15_R14_OOF_TempPhase"].append(ph.predict_proba(np.column_stack([z_va, z_va * early_va]))[:, 1])

    # 5. OOF Smoothed Isotonic (0.5 iso + 0.5 raw)
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof_r14, y_tr)
    preds["R15_R14_OOF_IsoSmooth"].append(0.5 * iso.predict(p_r14) + 0.5 * p_r14)

    # 6. OOF Non-negative Convex Stack of 4 Sub-models (Elo-PI, Elo-R9, ROD-PI, ROD-R9)
    va_4 = np.column_stack([
        m12a.predict_proba(va12[F1_R12])[:, 1],
        m12b.predict_proba(va12[F2_R12])[:, 1],
        mra.predict_proba(va12[F1_ROD_ONLY])[:, 1],
        mrb.predict_proba(va12[F2_ROD_ONLY])[:, 1],
    ])
    def stack_nll(w):
        w = np.exp(w); w /= w.sum()
        p = np.clip(oof_4 @ w, 1e-6, 1-1e-6)
        return -np.mean(y_tr * np.log(p) + (1 - y_tr) * np.log(1 - p))
    w_opt = np.exp(minimize(stack_nll, np.zeros(4), method="BFGS").x); w_opt /= w_opt.sum()
    preds["R15_OOF_Stack_4Sub"].append(va_4 @ w_opt)

df_va = pd.concat(va_rows, ignore_index=True)
y_va = df_va["home_win"].values
for k in preds: preds[k] = np.concatenate(preds[k])

print("=== 1. 3-SEASON VALIDATION PREGAME + REALISTIC CHRONOLOGICAL MODE A CAP-SIM (n=3693) ===")
p_base = preds["R14_RidgeOD"]
k_b, n_b, dh_b, dn_b = sim_mode_a_chron(df_va, p_base)

for name in [
    "R11_Lat_Ens_Raw", "R12_Stern_EloD80", "R14_RidgeOD",
    "R15_4Ens_Elo_ROD", "R15_50_R12_50_R14", "R15_OOF_Stack_4Sub",
    "R15_R14_OOF_Platt", "R15_R14_OOF_Beta", "R15_R14_OOF_TailPlatt",
    "R15_R14_OOF_TempPhase", "R15_R14_OOF_IsoSmooth",
]:
    p = preds[name]
    ll = logloss(y_va, p); ec = ece(y_va, p)
    dl, dlo, dhi = boot_delta_ll(y_va, p, p_base)
    _, tece = tail_reliability(y_va, p)
    k, n, dh, dn = sim_mode_a_chron(df_va, p)
    wlo, whi = wilson(k, n)
    da, alo, ahi = boot_day_acc_diff(dh, dn, dh_b, dn_b)
    print(f"  {name:23s} | LL={ll:.4f} ({dl:+.4f} [{dlo:+.4f},{dhi:+.4f}]) ECE={ec:.4f} TailECE75={tece:.4f} | ModeA Cap: {k:3d}/{n:3d}={k/n*100:.2f}% [{wlo*100:.1f}-{whi*100:.1f}] (dAcc={da*100:+.2f}pp [{alo*100:+.1f},{ahi*100:+.1f}])")

print("\n=== 2. TAIL RELIABILITY IN [0.70, 1.00] BINS (Favorite Confidence, Val n=3693) ===")
for name in ["R11_Lat_Ens_Raw", "R12_Stern_EloD80", "R14_RidgeOD", "R15_4Ens_Elo_ROD", "R15_OOF_Stack_4Sub", "R15_R14_OOF_Platt"]:
    bins, tece = tail_reliability(y_va, preds[name])
    b_str = " | ".join(f"{b}: n={n:3d} pred={mp*100:4.1f}% obs={mo*100:4.1f}% ({df_*100:+4.1f})" for b, n, mp, mo, df_ in bins)
    print(f"  {name:20s} (TailECE75={tece:.4f}) -> {b_str}")

print("\n=== 3. FAILURE ANALYSIS OF R14_RidgeOD >=75% PREGAME PICKS ON VAL (n=3693) ===")
p14 = preds["R14_RidgeOD"]
conf14 = np.maximum(p14, 1 - p14)
m75 = conf14 >= 0.75
sub = df_va[m75].copy()
sub["p"] = p14[m75]
sub["conf"] = conf14[m75]
sub["fav_home"] = (sub["p"] >= 0.5).astype(int)
sub["ok"] = ((sub["p"] >= 0.5) == sub["home_win"]).astype(int)
sub["fav_b2b"] = np.where(sub["fav_home"] == 1, sub["h_b2b"], sub["a_b2b"])

slices = [
    ("ALL >=75% picks", np.ones(len(sub), dtype=bool)),
    ("Home favorite (p>=0.75)", sub["fav_home"] == 1),
    ("Road favorite (p<=0.25)", sub["fav_home"] == 0),
    ("Early season (g_min < 15)", sub["g_min"] < 15),
    ("Mid/Late season (g_min >= 15)", sub["g_min"] >= 15),
    ("Favorite on B2B", sub["fav_b2b"] == 1),
    ("Favorite rested (not B2B)", sub["fav_b2b"] == 0),
    ("Conf [0.75, 0.80)", (sub["conf"] >= 0.75) & (sub["conf"] < 0.80)),
    ("Conf [0.80, 0.85)", (sub["conf"] >= 0.80) & (sub["conf"] < 0.85)),
    ("Conf [0.85, 1.00]", sub["conf"] >= 0.85),
]
for lbl, mask in slices:
    ss = sub[mask]
    n = len(ss); k = int(ss["ok"].sum()); mp = float(ss["conf"].mean())
    wlo, whi = wilson(k, n)
    print(f"  {lbl:32s} | {k:4d}/{n:4d} = {k/n*100:5.2f}% [{wlo*100:4.1f}-{whi*100:4.1f}] | avg_pred={mp*100:5.2f}% | gap={(k/n - mp)*100:+5.2f}pp")
