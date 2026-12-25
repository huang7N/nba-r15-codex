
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
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score

warnings.filterwarnings("ignore")

R9_CACHE = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round9/cache")
R12_CACHE = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round12/cache")
R11_DIR = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round11")
R12_DIR = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round12")
R14_DIR = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round14")
R15_DIR = (Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[2]) / "research/round15")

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

hist = deque(maxlen=1800)
ortg, drtg = {}, {}
meta = {}
last_d = {}
cur_s = None
for i, g in enumerate(games):
    s = g["season"]; h = g["home_abbr"]; a = g["away_abbr"]; gid = str(g["game_id"])
    dt_ts = datetime.fromisoformat(g["date_utc"].replace("Z", "+00:00")).timestamp()
    d_ord = pd.Timestamp(g["slate_date_et"]).toordinal()
    if s != cur_s: last_d.clear(); cur_s = s
    if i >= 120 and i % 25 == 0:
        teams = sorted({r["h"] for r in hist} | {r["a"] for r in hist})
        t2i = {t: idx for idx, t in enumerate(teams)}; n = len(teams)
        mu = float(np.mean([0.5*(r["oh"] + r["oa"]) for r in list(hist)[-200:]]))
        XtX = np.eye(2*n + 1, dtype=np.float64) * 10.0; XtX[2*n, 2*n] = 1.0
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
        ortg = {t: float(beta[t2i[t]]) for t in teams}; drtg = {t: float(beta[n + t2i[t]]) for t in teams}
    h_b2b = 1 if (h in last_d and d_ord - last_d[h] == 1) else 0
    a_b2b = 1 if (a in last_d and d_ord - last_d[a] == 1) else 0
    h_gap = min(4, d_ord - last_d[h]) if h in last_d else 4
    a_gap = min(4, d_ord - last_d[a]) if a in last_d else 4
    meta[gid] = {
        "date_utc": g["date_utc"],
        "r_off": ortg.get(h, 0.0) - ortg.get(a, 0.0),
        "r_def": drtg.get(a, 0.0) - drtg.get(h, 0.0),
        "b2b_diff": h_b2b - a_b2b,
        "rest_diff": max(-2, min(2, h_gap - a_gap)),
    }
    poss = 0.5 * (team_poss(g["players"]["home"]) + team_poss(g["players"]["away"]))
    hist.append({"h": h, "a": a, "oh": 100.0*g["home_score"]/poss, "oa": 100.0*g["away_score"]/poss, "ts": dt_ts, "s": s})
    last_d[h] = d_ord; last_d[a] = d_ord

df_r11 = pd.read_pickle(R11_DIR / "features_r11.pkl"); df_r11["game_id"] = df_r11["game_id"].astype(str)
df_r12 = pd.read_pickle(R12_DIR / "features_r12.pkl"); df_r12["game_id"] = df_r12["game_id"].astype(str)
for k in ["date_utc", "r_off", "r_def", "b2b_diff", "rest_diff"]:
    df_r12[k] = df_r12["game_id"].map(lambda g: meta[g][k])
    df_r11[k] = df_r11["game_id"].map(lambda g: meta[g][k])

def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum() > 0: e += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(e)
def tail_ece75(y, p):
    conf = np.maximum(p, 1 - p); ok = ((p >= 0.5) == y).astype(float)
    bins = [(0.75, 0.80), (0.80, 0.85), (0.85, 0.90), (0.90, 1.01)]
    n75 = int((conf >= 0.75).sum()); te = 0.0
    for lo, hi in bins:
        m = (conf >= lo) & (conf < hi)
        if m.sum() > 0 and n75 > 0: te += (m.sum() / n75) * abs(ok[m].mean() - conf[m].mean())
    return float(te)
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

def sim_all_modes_chron(df_all_nodes, p_col):
    """Formal chronological daily-cap sim (A<=2, B<=2, C<=3) sorted by (slate_date_et, node_ord, date_utc, game_id)."""
    out = {}
    for mode, nodes, thr, cap in [("Mode_A", ["pregame"], 0.75, 2), ("Mode_B", ["halftime"], 0.92, 2), ("Mode_C", ["Q3_end", "Q4_6min"], 0.98, 3)]:
        sub = df_all_nodes[df_all_nodes["node"].isin(nodes)].copy()
        sub["n_ord"] = sub["node"].map({n: i for i, n in enumerate(nodes)})
        sub = sub.sort_values(["slate_date_et", "n_ord", "date_utc", "game_id"])
        seen, used, k, n = set(), {}, 0, 0
        for r in sub.itertuples(index=False):
            if r.game_id in seen: continue
            p = getattr(r, p_col)
            if max(p, 1 - p) >= thr:
                d = r.slate_date_et
                if used.get(d, 0) < cap:
                    used[d] = used.get(d, 0) + 1; seen.add(r.game_id)
                    k += int((p >= 0.5) == int(r.home_win)); n += 1
        lo, hi = wilson(k, n)
        out[mode] = {"k": k, "n": n, "acc": k/n if n else 0.0, "lo": lo, "hi": hi}
    return out

def fit_stern_pooled_smooth(diff, poss, p0, y, t_arr):
    z0 = norm.ppf(np.clip(p0, 1e-4, 1 - 1e-4)); sq = np.sqrt(t_arr)
    def nll(params):
        g0, g1, s0, s1, b0, b1 = params
        gamma = g0 + g1 * t_arr; sig = np.exp(s0 + s1 * t_arr); bp = b0 + b1 * t_arr
        z = (diff + gamma * sig * z0 * t_arr + bp * poss) / (sig * sq)
        p = np.clip(norm.cdf(z), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return minimize(nll, [1.3, -0.4, math.log(19.5), 0.05, 0.0, 1.0], method="BFGS").x

def pred_stern_pooled_smooth(params, diff, poss, p0, t_arr):
    g0, g1, s0, s1, b0, b1 = params
    gamma = g0 + g1 * t_arr; sig = np.exp(s0 + s1 * t_arr); bp = b0 + b1 * t_arr
    z0 = norm.ppf(np.clip(p0, 1e-4, 1 - 1e-4))
    z = (diff + gamma * sig * z0 * t_arr + bp * poss) / (sig * np.sqrt(t_arr))
    return np.clip(norm.cdf(z), 1e-6, 1 - 1e-6)

VAL_SEASONS = [2024, 2025, 2026]
F1_R11 = ["mov_elo_diff", "lat_miss_pi", "lat_avail_pi"]
F2_R11 = ["mov_elo_diff", "lat_miss_r9", "lat_avail_r9"]
F1_R12 = ["elo_k60_r8", "lat_miss_pi_d80", "lat_avail_pi_d80"]
F2_R12 = ["elo_k60_r8", "lat_miss_r9_d80", "lat_avail_r9_d80"]
F1_R14 = F1_R12 + ["r_off", "r_def"]
F2_R14 = F2_R12 + ["r_off", "r_def"]
F1_ROD = ["r_off", "r_def", "b2b_diff", "rest_diff", "lat_miss_pi_d80", "lat_avail_pi_d80"]
F2_ROD = ["r_off", "r_def", "b2b_diff", "rest_diff", "lat_miss_r9_d80", "lat_avail_r9_d80"]
T_MAP = {"halftime": 0.50, "Q3_end": 0.25, "Q4_6min": 0.125}

# Test R15 pregame candidates on Val (including 4-submodel orthogonal ensemble + 50/50 blend with R14 + C tuning)
va_pre_rows = []
p_map = {k: [] for k in ["R14", "R15_4Ens_C05", "R15_4Ens_C02", "R15_6Ens_4Ens_R14"]}
for vs in VAL_SEASONS:
    tr = df_r12[(df_r12["node"] == "pregame") & (df_r12["season"] >= 2022) & (df_r12["season"] < vs)]
    va = df_r12[(df_r12["node"] == "pregame") & (df_r12["season"] == vs)]
    va_pre_rows.append(va)
    m14a = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr[F1_R14], tr["home_win"])
    m14b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr[F2_R14], tr["home_win"])
    p14 = 0.5*m14a.predict_proba(va[F1_R14])[:, 1] + 0.5*m14b.predict_proba(va[F2_R14])[:, 1]
    p_map["R14"].append(p14)
    for tag, C in [("R15_4Ens_C05", 0.5), ("R15_4Ens_C02", 0.2)]:
        s1 = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(tr[F1_R12], tr["home_win"])
        s2 = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(tr[F2_R12], tr["home_win"])
        s3 = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(tr[F1_ROD], tr["home_win"])
        s4 = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(tr[F2_ROD], tr["home_win"])
        p4 = 0.25*(s1.predict_proba(va[F1_R12])[:, 1] + s2.predict_proba(va[F2_R12])[:, 1] + s3.predict_proba(va[F1_ROD])[:, 1] + s4.predict_proba(va[F2_ROD])[:, 1])
        p_map[tag].append(p4)
    p_map["R15_6Ens_4Ens_R14"].append(0.5*p_map["R15_4Ens_C05"][-1] + 0.5*p14)

df_vp = pd.concat(va_pre_rows, ignore_index=True)
y_vp = df_vp["home_win"].values
for k in p_map: p_map[k] = np.concatenate(p_map[k])
print("=== PREGAME R15 CANDIDATE COMPARISON (Val n=3693) ===")
for k in ["R14", "R15_4Ens_C05", "R15_4Ens_C02", "R15_6Ens_4Ens_R14"]:
    p = p_map[k]
    dl, lo, hi = boot_delta_ll(y_vp, p, p_map["R14"])
    df_vp["p_tmp"] = p
    sim = sim_all_modes_chron(df_vp, "p_tmp")["Mode_A"]
    print(f"  {k:20s} | LL={logloss(y_vp,p):.4f} ({dl:+.4f} [{lo:+.4f},{hi:+.4f}]) ECE={ece(y_vp,p):.4f} TailECE75={tail_ece75(y_vp,p):.4f} | ModeA: {sim['k']}/{sim['n']}={sim['acc']*100:.2f}% [{sim['lo']*100:.1f}-{sim['hi']*100:.1f}]")

# Now run FULL 3-MODE (A, B, C) VALIDATION CAP-SIM for R11, R12, R14, and R15_4Ens_SmoothStern!
all_va_rows = []
for vs in VAL_SEASONS:
    # Align R11 and R12 on all 4 nodes
    tr11_pre = df_r11[(df_r11["node"] == "pregame") & (df_r11["season"] < vs)]
    tr12_pre22 = df_r12[(df_r12["node"] == "pregame") & (df_r12["season"] >= 2022) & (df_r12["season"] < vs)]
    tr12_pre18 = df_r12[(df_r12["node"] == "pregame") & (df_r12["season"] < vs)]
    va12_pre = df_r12[(df_r12["node"] == "pregame") & (df_r12["season"] == vs)]

    # Pregame models
    m11a = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr11_pre[F1_R11], tr11_pre["home_win"])
    m11b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr11_pre[F2_R11], tr11_pre["home_win"])
    m12a = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_pre22[F1_R12], tr12_pre22["home_win"])
    m12b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_pre22[F2_R12], tr12_pre22["home_win"])
    m14a = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_pre22[F1_R14], tr12_pre22["home_win"])
    m14b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_pre22[F2_R14], tr12_pre22["home_win"])
    mra  = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_pre22[F1_ROD], tr12_pre22["home_win"])
    mrb  = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_pre22[F2_ROD], tr12_pre22["home_win"])

    # Elo-only / Elo+ROD pregame for 2018-2021 Stern training
    me12 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_pre18[["elo_k60_r8"]], tr12_pre18["home_win"])
    me14 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_pre18[["elo_k60_r8","r_off","r_def"]], tr12_pre18["home_win"])

    p0_12_tr = {**dict(zip(tr12_pre18["game_id"], me12.predict_proba(tr12_pre18[["elo_k60_r8"]])[:, 1])),
                **dict(zip(tr12_pre22["game_id"], 0.5*m12a.predict_proba(tr12_pre22[F1_R12])[:, 1] + 0.5*m12b.predict_proba(tr12_pre22[F2_R12])[:, 1]))}
    p0_14_tr = {**dict(zip(tr12_pre18["game_id"], me14.predict_proba(tr12_pre18[["elo_k60_r8","r_off","r_def"]])[:, 1])),
                **dict(zip(tr12_pre22["game_id"], 0.5*m14a.predict_proba(tr12_pre22[F1_R14])[:, 1] + 0.5*m14b.predict_proba(tr12_pre22[F2_R14])[:, 1]))}
    p0_15_tr = {**dict(zip(tr12_pre18["game_id"], me14.predict_proba(tr12_pre18[["elo_k60_r8","r_off","r_def"]])[:, 1])),
                **dict(zip(tr12_pre22["game_id"], 0.25*(m12a.predict_proba(tr12_pre22[F1_R12])[:, 1] + m12b.predict_proba(tr12_pre22[F2_R12])[:, 1] + mra.predict_proba(tr12_pre22[F1_ROD])[:, 1] + mrb.predict_proba(tr12_pre22[F2_ROD])[:, 1])))}

    p0_12_va = dict(zip(va12_pre["game_id"], 0.5*m12a.predict_proba(va12_pre[F1_R12])[:, 1] + 0.5*m12b.predict_proba(va12_pre[F2_R12])[:, 1]))
    p0_14_va = dict(zip(va12_pre["game_id"], 0.5*m14a.predict_proba(va12_pre[F1_R14])[:, 1] + 0.5*m14b.predict_proba(va12_pre[F2_R14])[:, 1]))
    p0_15_va = dict(zip(va12_pre["game_id"], 0.25*(m12a.predict_proba(va12_pre[F1_R12])[:, 1] + m12b.predict_proba(va12_pre[F2_R12])[:, 1] + mra.predict_proba(va12_pre[F1_ROD])[:, 1] + mrb.predict_proba(va12_pre[F2_ROD])[:, 1])))

    tr_pool = df_r12[(df_r12["node"].isin(["halftime","Q3_end","Q4_6min"])) & (df_r12["season"] < vs)]
    sp14 = fit_stern_pooled_smooth(tr_pool["diff"].values, tr_pool["poss_home"].values, tr_pool["game_id"].map(p0_14_tr).values, tr_pool["home_win"].values, tr_pool["node"].map(T_MAP).values)
    sp15 = fit_stern_pooled_smooth(tr_pool["diff"].values, tr_pool["poss_home"].values, tr_pool["game_id"].map(p0_15_tr).values, tr_pool["home_win"].values, tr_pool["node"].map(T_MAP).values)

    for node in ["pregame", "halftime", "Q3_end", "Q4_6min"]:
        va11_n = df_r11[(df_r11["node"] == node) & (df_r11["season"] == vs)]
        va12_n = df_r12[(df_r12["node"] == node) & (df_r12["season"] == vs)].set_index("game_id").loc[va11_n["game_id"].values].reset_index()
        if node == "pregame":
            p11 = 0.5*m11a.predict_proba(va11_n[F1_R11])[:, 1] + 0.5*m11b.predict_proba(va11_n[F2_R11])[:, 1]
            p12 = va12_n["game_id"].map(p0_12_va).values
            p14 = va12_n["game_id"].map(p0_14_va).values
            p15 = va12_n["game_id"].map(p0_15_va).values
        else:
            ex = ["diff", "poss_home"]
            tr11_n = df_r11[(df_r11["node"] == node) & (df_r11["season"] < vs)]
            tr12_n = df_r12[(df_r12["node"] == node) & (df_r12["season"] < vs)]
            r11a = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr11_n[F1_R11+ex], tr11_n["home_win"])
            r11b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr11_n[F2_R11+ex], tr11_n["home_win"])
            p11 = 0.5*r11a.predict_proba(va11_n[F1_R11+ex])[:, 1] + 0.5*r11b.predict_proba(va11_n[F2_R11+ex])[:, 1]

            d12a = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_n[F1_R12+ex], tr12_n["home_win"])
            d12b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_n[F2_R12+ex], tr12_n["home_win"])
            pd12 = 0.5*d12a.predict_proba(va12_n[F1_R12+ex])[:, 1] + 0.5*d12b.predict_proba(va12_n[F2_R12+ex])[:, 1]
            # R12 per-node Stern3
            t_rem = T_MAP[node]
            z0t = norm.ppf(np.clip(tr12_n["game_id"].map(p0_12_tr).values, 1e-4, 1-1e-4))
            def nll12(par):
                g, ls, bp = par; sg = math.exp(ls)
                z = (tr12_n["diff"].values + g*sg*z0t*t_rem + bp*tr12_n["poss_home"].values)/(sg*math.sqrt(t_rem))
                p = np.clip(norm.cdf(z), 1e-7, 1-1e-7)
                return -np.mean(tr12_n["home_win"].values*np.log(p) + (1-tr12_n["home_win"].values)*np.log(1-p))
            sp12 = minimize(nll12, [1.1, math.log(19.5), 0.3], method="BFGS").x
            z0v = norm.ppf(np.clip(va12_n["game_id"].map(p0_12_va).values, 1e-4, 1-1e-4))
            ps12 = np.clip(norm.cdf((va12_n["diff"].values + sp12[0]*math.exp(sp12[1])*z0v*t_rem + sp12[2]*va12_n["poss_home"].values)/(math.exp(sp12[1])*math.sqrt(t_rem))), 1e-6, 1-1e-6)
            p12 = 0.5*ps12 + 0.5*pd12

            d14a = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_n[F1_R14+ex], tr12_n["home_win"])
            d14b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr12_n[F2_R14+ex], tr12_n["home_win"])
            pd14 = 0.5*d14a.predict_proba(va12_n[F1_R14+ex])[:, 1] + 0.5*d14b.predict_proba(va12_n[F2_R14+ex])[:, 1]
            ps14 = pred_stern_pooled_smooth(sp14, va12_n["diff"].values, va12_n["poss_home"].values, va12_n["game_id"].map(p0_14_va).values, np.full(len(va12_n), t_rem))
            p14 = 0.5*ps14 + 0.5*pd14

            ps15 = pred_stern_pooled_smooth(sp15, va12_n["diff"].values, va12_n["poss_home"].values, va12_n["game_id"].map(p0_15_va).values, np.full(len(va12_n), t_rem))
            p15 = 0.5*ps15 + 0.5*pd14  # R15: 4-submodel orthogonal pregame + SmoothStern(p0_15) + Direct_R14

        for i in range(len(va12_n)):
            all_va_rows.append({
                "game_id": va12_n["game_id"].iloc[i], "slate_date_et": va12_n["slate_date_et"].iloc[i],
                "date_utc": va12_n["date_utc"].iloc[i], "node": node, "home_win": int(va12_n["home_win"].iloc[i]),
                "p11": float(p11[i]), "p12": float(p12[i]), "p14": float(p14[i]), "p15": float(p15[i]),
            })

df_all_va = pd.DataFrame(all_va_rows)
print("\n=== FULL 3-SEASON VALIDATION CHRONOLOGICAL DAILY-CAP SIM (2023-24..2025-26, A<=2 / B<=2 / C<=3) ===")
for lbl, col in [("R11_Lat_Ens_Raw", "p11"), ("R12_Stern_EloD80", "p12"), ("R14_RidgeOD_SmoothStern", "p14"), ("R15_4Ens_SmoothStern", "p15")]:
    sm = sim_all_modes_chron(df_all_va, col)
    parts = [f"{m[-1]}: {sm[m]['k']}/{sm[m]['n']}={sm[m]['acc']*100:.2f}% [{sm[m]['lo']*100:.1f}-{sm[m]['hi']*100:.1f}]" for m in ["Mode_A","Mode_B","Mode_C"]]
    print(f"  {lbl:25s} | " + " | ".join(parts))

print("\n=== FULL 4-NODE VALIDATION LOGLOSS (R15_4Ens_SmoothStern vs R14_RidgeOD_SmoothStern) ===")
for node in ["pregame", "halftime", "Q3_end", "Q4_6min"]:
    sub = df_all_va[df_all_va["node"] == node]
    y = sub["home_win"].values
    dl, lo, hi = boot_delta_ll(y, sub["p15"].values, sub["p14"].values)
    print(f"  {node:8s} | R14 LL={logloss(y,sub['p14'].values):.4f} ECE={ece(y,sub['p14'].values):.4f} | R15 LL={logloss(y,sub['p15'].values):.4f} ECE={ece(y,sub['p15'].values):.4f} | dLL={dl:+.4f} [{lo:+.4f},{hi:+.4f}]")
