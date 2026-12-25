
#!/usr/bin/env python3
"""
Round 15 Final Export & Reused-Holdout Reference Evaluation (2026-27, n=438 games).
Candidate: R15_4Ens_SmoothStern (4-submodel orthogonal pregame ensemble: 25% Elo-PI + 25% Elo-R9 + 25% RidgeOD-PI + 25% RidgeOD-R9;
in-game: 50% Pooled SmoothStern anchored on p0_R15 + 50% Direct_R14).
Exports:
  - /workspace/nba_v3/research/round15/round15_candidate_params.json (NOT DEPLOYED)
  - /workspace/nba_v3/research/round15/eval_results_r15.json
"""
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

df = pd.read_pickle(R12_DIR / "features_r12.pkl")
df["game_id"] = df["game_id"].astype(str)
for k in ["date_utc", "r_off", "r_def", "b2b_diff", "rest_diff"]:
    df[k] = df["game_id"].map(lambda g: meta[g][k])

def ece_score(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p <= bins[i+1] if i == n_bins-1 else p < bins[i+1])
        if m.sum() > 0: e += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(e)
def wilson(k, n, z=1.959964):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (max(0.0, c - h), min(1.0, c + h))
def eval_metrics(y, p, thr):
    acc = float(accuracy_score(y, p >= 0.5))
    ll = float(log_loss(y, np.clip(p, 1e-12, 1-1e-12)))
    br = float(brier_score_loss(y, p)); ec = ece_score(y, p)
    conf = np.maximum(p, 1 - p); pred = (p >= 0.5).astype(int)
    m = conf >= thr; n_p = int(m.sum()); k_ok = int((pred[m] == y[m]).sum()) if n_p > 0 else 0
    pa = k_ok / n_p if n_p > 0 else None; lo, hi = wilson(k_ok, n_p)
    return {"n": int(len(y)), "acc": acc, "ll": ll, "brier": br, "ece": ec,
            "picks": n_p, "k_ok": k_ok, "cov": n_p/len(y), "pick_acc": pa, "ci_lo": lo, "ci_hi": hi}
def simulate_formal_chron(sub_df, p_col):
    out = {}
    for mode, nodes, thr, cap in [("Mode_A", ["pregame"], 0.75, 2), ("Mode_B", ["halftime"], 0.92, 2), ("Mode_C", ["Q3_end", "Q4_6min"], 0.98, 3)]:
        sub = sub_df[sub_df["node"].isin(nodes)].copy()
        sub["n_ord"] = sub["node"].map({n: i for i, n in enumerate(nodes)})
        sub = sub.sort_values(["slate_date_et", "n_ord", "date_utc", "game_id"])
        seen, used, picks = set(), {}, []
        for _, r in sub.iterrows():
            gid = r["game_id"]
            if gid in seen: continue
            p = r[p_col]
            if max(p, 1 - p) >= thr:
                d = r["slate_date_et"]
                if used.get(d, 0) < cap:
                    used[d] = used.get(d, 0) + 1; seen.add(gid)
                    picks.append(int((p >= 0.5) == int(r["home_win"])))
        n = len(picks); k = sum(picks); lo, hi = wilson(k, n)
        out[mode] = {"n": n, "k_ok": k, "acc": (k/n if n else None), "ci_lo": lo, "ci_hi": hi}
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
def export_logreg(pipe, feats):
    sc = pipe.named_steps["standardscaler"]; lr = pipe.named_steps["logisticregression"]
    return {"features": feats, "scaler_mean": [float(x) for x in sc.mean_], "scaler_scale": [float(x) for x in sc.scale_],
            "coef": [float(x) for x in lr.coef_[0]], "intercept": float(lr.intercept_[0])}

F1_R12 = ["elo_k60_r8", "lat_miss_pi_d80", "lat_avail_pi_d80"]
F2_R12 = ["elo_k60_r8", "lat_miss_r9_d80", "lat_avail_r9_d80"]
F1_ROD = ["r_off", "r_def", "b2b_diff", "rest_diff", "lat_miss_pi_d80", "lat_avail_pi_d80"]
F2_ROD = ["r_off", "r_def", "b2b_diff", "rest_diff", "lat_miss_r9_d80", "lat_avail_r9_d80"]
F1_R14 = F1_R12 + ["r_off", "r_def"]
F2_R14 = F2_R12 + ["r_off", "r_def"]
T_MAP = {"halftime": 0.50, "Q3_end": 0.25, "Q4_6min": 0.125}

tr_pre22 = df[(df["node"] == "pregame") & (df["season"] >= 2022) & (df["season"] <= 2026)]
tr_pre18 = df[(df["node"] == "pregame") & (df["season"] <= 2026)]
te = df[df["season"] == 2027].copy()
te_pre = te[te["node"] == "pregame"].copy()

s1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr_pre22[F1_R12], tr_pre22["home_win"])
s2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr_pre22[F2_R12], tr_pre22["home_win"])
s3 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr_pre22[F1_ROD], tr_pre22["home_win"])
s4 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr_pre22[F2_ROD], tr_pre22["home_win"])
me = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr_pre18[["elo_k60_r8","r_off","r_def"]], tr_pre18["home_win"])

p0_tr_all = {
    **dict(zip(tr_pre18["game_id"], me.predict_proba(tr_pre18[["elo_k60_r8","r_off","r_def"]])[:, 1])),
    **dict(zip(tr_pre22["game_id"], 0.25*(s1.predict_proba(tr_pre22[F1_R12])[:, 1] + s2.predict_proba(tr_pre22[F2_R12])[:, 1] + s3.predict_proba(tr_pre22[F1_ROD])[:, 1] + s4.predict_proba(tr_pre22[F2_ROD])[:, 1]))),
}
p0_te = 0.25*(s1.predict_proba(te_pre[F1_R12])[:, 1] + s2.predict_proba(te_pre[F2_R12])[:, 1] + s3.predict_proba(te_pre[F1_ROD])[:, 1] + s4.predict_proba(te_pre[F2_ROD])[:, 1])
p0_te_map = dict(zip(te_pre["game_id"], p0_te))

tr_pool = df[(df["node"].isin(["halftime","Q3_end","Q4_6min"])) & (df["season"] <= 2026)]
sp_pool = fit_stern_pooled_smooth(tr_pool["diff"].values, tr_pool["poss_home"].values, tr_pool["game_id"].map(p0_tr_all).values, tr_pool["home_win"].values, tr_pool["node"].map(T_MAP).values)

cand = {
    "model_name": "R15_4Ens_SmoothStern",
    "version": "V3.0-R15-candidate",
    "deployed": False,
    "train_seasons_pregame": [2022, 2023, 2024, 2025, 2026],
    "train_seasons_ingame": [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026],
    "elo_config": {"K": 20.0, "HFA": 75.0, "season_keep": 0.60, "b2b_penalty": 35.0, "rest_diff_bonus": 8.0, "rest_diff_clip": [-2, 2], "warmup_start_season": 2018},
    "ridge_od_config": {"lambda": 10.0, "half_life_days": 65.0, "prev_season_weight": 0.35, "refit_every_games": 25, "history_window_games": 1800},
    "minutes_decay": 0.80,
    "p_miss_map": {"Out": 0.998, "Doubtful": 0.977, "Questionable": 0.508, "Probable": 0.085, "Available": 0.0},
    "thresholds": {"Mode_A_pregame": 0.75, "Mode_B_halftime": 0.92, "Mode_C_Q3_Q4": 0.98},
    "daily_caps": {"Mode_A": 2, "Mode_B": 2, "Mode_C": 3},
    "pooled_smooth_stern": {
        "g0": float(sp_pool[0]), "g1": float(sp_pool[1]),
        "s0": float(sp_pool[2]), "s1": float(sp_pool[3]),
        "b0": float(sp_pool[4]), "b1": float(sp_pool[5]),
    },
    "nodes": {
        "pregame": {
            "type": "orthogonal_4submodel_prob_avg_25_each",
            "elo_pi_logreg": export_logreg(s1, F1_R12),
            "elo_r9_logreg": export_logreg(s2, F2_R12),
            "ridgeod_pi_logreg": export_logreg(s3, F1_ROD),
            "ridgeod_r9_logreg": export_logreg(s4, F2_ROD),
        }
    },
}

r14_eval = json.loads((R14_DIR / "eval_results_r14.json").read_text())
holdout_preds = []
summary = {"R15_4Ens_SmoothStern": {}, "reused_holdout_note": "2026-27 holdout (n=438) has been viewed in rounds 9-14 and is reported strictly as reused reference."}

print("=== REUSED 2026-27 REFERENCE HOLDOUT (n=438 games, 2026-10-20..2026-12-22 ET) ===")
for node, thr in [("pregame", 0.75), ("halftime", 0.92), ("Q3_end", 0.98), ("Q4_6min", 0.98)]:
    te_n = te[te["node"] == node].copy()
    y_te = te_n["home_win"].values
    if node == "pregame":
        p15 = te_n["game_id"].map(p0_te_map).values
    else:
        tr_n = df[(df["node"] == node) & (df["season"] <= 2026)]
        ex = ["diff", "poss_home"]
        d1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr_n[F1_R14+ex], tr_n["home_win"])
        d2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(tr_n[F2_R14+ex], tr_n["home_win"])
        p_dir = 0.5*d1.predict_proba(te_n[F1_R14+ex])[:, 1] + 0.5*d2.predict_proba(te_n[F2_R14+ex])[:, 1]
        p_sm = pred_stern_pooled_smooth(sp_pool, te_n["diff"].values, te_n["poss_home"].values, te_n["game_id"].map(p0_te_map).values, np.full(len(te_n), T_MAP[node]))
        p15 = 0.5*p_sm + 0.5*p_dir
        cand["nodes"][node] = {
            "type": "prob_blend_50_smooth_stern_50_direct_avg",
            "t_remain_default": T_MAP[node],
            "pi_rapm_logreg": export_logreg(d1, F1_R14+ex),
            "r9val_logreg": export_logreg(d2, F2_R14+ex),
        }
    m15 = eval_metrics(y_te, p15, thr)
    m14 = r14_eval["R14_RidgeOD_SmoothStern"][node]
    summary["R15_4Ens_SmoothStern"][node] = m15
    for i in range(len(te_n)):
        holdout_preds.append({"game_id": te_n["game_id"].iloc[i], "slate_date_et": te_n["slate_date_et"].iloc[i], "date_utc": te_n["date_utc"].iloc[i], "node": node, "home_win": int(y_te[i]), "p15": float(p15[i])})
    pa = f"{m15['pick_acc']*100:.2f}% [{m15['ci_lo']*100:.1f}-{m15['ci_hi']*100:.1f}] ({m15['k_ok']}/{m15['picks']})"
    print(f"  [{node:8s}] R15: Acc={m15['acc']*100:.2f}% LL={m15['ll']:.4f} (vs R14 {m14['ll']:.4f}) Brier={m15['brier']:.4f} ECE={m15['ece']:.4f} | Picks={m15['picks']:3d} ({m15['cov']*100:4.1f}%) {pa}")

df_hp = pd.DataFrame(holdout_preds)
sim15 = simulate_formal_chron(df_hp, "p15")
summary["formal_sim_chron"] = sim15
parts = [f"{m[-1]}: {sim15[m]['k_ok']}/{sim15[m]['n']}={sim15[m]['acc']*100:.2f}% [{sim15[m]['ci_lo']*100:.1f}-{sim15[m]['ci_hi']*100:.1f}]" for m in ["Mode_A","Mode_B","Mode_C"]]
print("  Formal Daily-Cap R15 (Chron) | " + " | ".join(parts))

(R15_DIR / "round15_candidate_params.json").write_text(json.dumps(cand, indent=2))
(R15_DIR / "eval_results_r15.json").write_text(json.dumps(summary, indent=2))
print("Saved round15_candidate_params.json and eval_results_r15.json")
