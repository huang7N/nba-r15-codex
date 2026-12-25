#!/usr/bin/env python3
"""
reproduce_validation_r15.py — 离线复现 R15_4Ens_SmoothStern 的验证数字（不联网、不改参数）。

(1) 3 赛季滚动起点验证（2023-24..2025-26，season 2024/2025/2026），按正式规则做按时间顺序的每日限额模拟：
    调用 research/round15/test_r15_final_cand.py（每个验证赛季只用更早赛季重新拟合），
    期望 R15: A 614/729=84.22%，B 543/562=96.62%，C 1118/1123=99.55%。
(2) 复用参考留出集（2026-27，season 2027，n=438 场）：直接用部署参数 runtime/results/r15_params.json
    （纯 numpy 推理，不重新训练），期望赛前全场准确率 65.07%（285/438），
    留出集正式规则模拟 A 63/80、B 64/65、C 122/122。
路径：环境变量 NBA_V3_BASE，默认本脚本所在目录。
"""
import json, math, os, re, subprocess, sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parent)
R9_CACHE = BASE / "research" / "round9" / "cache"
R12_CACHE = BASE / "research" / "round12" / "cache"
R12_DIR = BASE / "research" / "round12"
PARAMS = json.loads((BASE / "runtime" / "results" / "r15_params.json").read_text(encoding="utf-8"))

EXPECT_VAL = {"Mode_A": (614, 729), "Mode_B": (543, 562), "Mode_C": (1118, 1123)}
EXPECT_HOLD_PRE_ACC = 0.6506849315068494
EXPECT_HOLD_SIM = {"Mode_A": (63, 80), "Mode_B": (64, 65), "Mode_C": (122, 122)}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def logreg(model, df):
    z = np.full(len(df), float(model["intercept"]))
    for f, m, s, c in zip(model["features"], model["scaler_mean"], model["scaler_scale"], model["coef"]):
        z = z + ((df[f].values.astype(float) - float(m)) / float(s)) * float(c)
    return sigmoid(z)


def smooth_stern(sp, diff, poss, p0, t_rem):
    from scipy.stats import norm
    t_rem = np.clip(np.asarray(t_rem, float), 0.03, 0.55)
    gamma = sp["g0"] + sp["g1"] * t_rem
    sig = np.exp(sp["s0"] + sp["s1"] * t_rem)
    bp = sp["b0"] + sp["b1"] * t_rem
    z0 = norm.ppf(np.clip(p0, 1e-4, 1 - 1e-4))
    z = (diff + gamma * sig * z0 * t_rem + bp * poss) / (sig * np.sqrt(t_rem))
    return np.clip(norm.cdf(z), 1e-6, 1 - 1e-6)


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def simulate_formal_chron(sub_df, p_col):
    """与 research/round15/run_final_r15.py 的 simulate_formal_chron 相同口径。"""
    out = {}
    for mode, nodes, thr, cap in [("Mode_A", ["pregame"], 0.75, 2), ("Mode_B", ["halftime"], 0.92, 2), ("Mode_C", ["Q3_end", "Q4_6min"], 0.98, 3)]:
        sub = sub_df[sub_df["node"].isin(nodes)].copy()
        sub["n_ord"] = sub["node"].map({n: i for i, n in enumerate(nodes)})
        sub = sub.sort_values(["slate_date_et", "n_ord", "date_utc", "game_id"])
        seen, used, picks = set(), {}, []
        for _, r in sub.iterrows():
            gid = r["game_id"]
            if gid in seen:
                continue
            p = r[p_col]
            if max(p, 1 - p) >= thr:
                d = r["slate_date_et"]
                if used.get(d, 0) < cap:
                    used[d] = used.get(d, 0) + 1; seen.add(gid)
                    picks.append(int((p >= 0.5) == int(r["home_win"])))
        n = len(picks); k = sum(picks)
        out[mode] = (k, n)
    return out


def team_poss(plist):
    fga = sum(p["fga"] for p in plist); fta = sum(p["fta"] for p in plist)
    to = sum(p["to"] for p in plist); reb = sum(p["reb"] for p in plist)
    return max(75.0, 0.96 * (fga + 0.44 * fta + to - 0.27 * reb))


def ridge_meta():
    """与 run_final_r15.py 完全相同的因果 Ridge ORtg/DRtg 与赛程特征重算。"""
    games = []
    for s in range(2018, 2028):
        p = (R12_CACHE if s <= 2020 else R9_CACHE) / f"games_{s}.jsonl"
        for line in p.read_text().splitlines():
            if line.strip():
                games.append(json.loads(line))
    games.sort(key=lambda g: (g["date_utc"], g["game_id"]))
    hist = deque(maxlen=1800); ortg, drtg = {}, {}; meta = {}; last_d = {}; cur_s = None
    for i, g in enumerate(games):
        s = g["season"]; h = g["home_abbr"]; a = g["away_abbr"]; gid = str(g["game_id"])
        dt_ts = datetime.fromisoformat(g["date_utc"].replace("Z", "+00:00")).timestamp()
        d_ord = pd.Timestamp(g["slate_date_et"]).toordinal()
        if s != cur_s:
            last_d.clear(); cur_s = s
        if i >= 120 and i % 25 == 0:
            teams = sorted({r["h"] for r in hist} | {r["a"] for r in hist})
            t2i = {t: idx for idx, t in enumerate(teams)}; n = len(teams)
            mu = float(np.mean([0.5 * (r["oh"] + r["oa"]) for r in list(hist)[-200:]]))
            XtX = np.eye(2 * n + 1, dtype=np.float64) * 10.0; XtX[2 * n, 2 * n] = 1.0
            Xty = np.zeros(2 * n + 1, dtype=np.float64)
            for r in hist:
                age = max(0.0, (dt_ts - r["ts"]) / 86400.0)
                w = math.exp(-age / 65.0) * (1.0 if r["s"] == s else 0.35)
                hi, ai = t2i[r["h"]], t2i[r["a"]]
                for (oi, di, sgn, yv) in [(hi, n + ai, 0.5, r["oh"] - mu), (ai, n + hi, -0.5, r["oa"] - mu)]:
                    XtX[oi, oi] += w; XtX[di, di] += w; XtX[2 * n, 2 * n] += w * 0.25
                    XtX[oi, di] += w; XtX[di, oi] += w
                    XtX[oi, 2 * n] += w * sgn; XtX[2 * n, oi] += w * sgn
                    XtX[di, 2 * n] += w * sgn; XtX[2 * n, di] += w * sgn
                    Xty[oi] += w * yv; Xty[di] += w * yv; Xty[2 * n] += w * sgn * yv
            beta = np.linalg.solve(XtX, Xty)
            ortg = {t: float(beta[t2i[t]]) for t in teams}; drtg = {t: float(beta[n + t2i[t]]) for t in teams}
        h_b2b = 1 if (h in last_d and d_ord - last_d[h] == 1) else 0
        a_b2b = 1 if (a in last_d and d_ord - last_d[a] == 1) else 0
        h_gap = min(4, d_ord - last_d[h]) if h in last_d else 4
        a_gap = min(4, d_ord - last_d[a]) if a in last_d else 4
        meta[gid] = {"date_utc": g["date_utc"], "r_off": ortg.get(h, 0.0) - ortg.get(a, 0.0),
                     "r_def": drtg.get(a, 0.0) - drtg.get(h, 0.0), "b2b_diff": h_b2b - a_b2b,
                     "rest_diff": max(-2, min(2, h_gap - a_gap))}
        poss = 0.5 * (team_poss(g["players"]["home"]) + team_poss(g["players"]["away"]))
        hist.append({"h": h, "a": a, "oh": 100.0 * g["home_score"] / poss, "oa": 100.0 * g["away_score"] / poss, "ts": dt_ts, "s": s})
        last_d[h] = d_ord; last_d[a] = d_ord
    return meta


def part1():
    print("=== (1) 3 赛季滚动起点验证 2023-24..2025-26（research/round15/test_r15_final_cand.py）===")
    env = dict(os.environ); env["NBA_V3_BASE"] = str(BASE)
    cp = subprocess.run([sys.executable, str(BASE / "research" / "round15" / "test_r15_final_cand.py")],
                        capture_output=True, text=True, env=env, cwd=str(BASE))
    if cp.returncode != 0:
        print(cp.stdout[-3000:]); print(cp.stderr[-3000:])
        raise SystemExit("test_r15_final_cand.py 运行失败")
    line = next((l for l in cp.stdout.splitlines() if l.strip().startswith("R15_4Ens_SmoothStern")), None)
    print("  原始输出行:", line.strip() if line else None)
    got = {}
    for m in re.finditer(r"([ABC]): (\d+)/(\d+)=([\d.]+)%", line or ""):
        got["Mode_" + m.group(1)] = (int(m.group(2)), int(m.group(3)))
    ok = True
    for mode, exp in EXPECT_VAL.items():
        g = got.get(mode)
        good = g == exp
        ok &= good
        print(f"  {mode}: 复现 {g[0]}/{g[1]}={g[0]/g[1]*100:.2f}% | 期望 {exp[0]}/{exp[1]}={exp[0]/exp[1]*100:.2f}% | {'MATCH' if good else 'MISMATCH'}")
    return ok


def part2():
    print("\n=== (2) 复用参考留出集 2026-27（season 2027），部署参数 runtime/results/r15_params.json ===")
    meta = ridge_meta()
    df = pd.read_pickle(R12_DIR / "features_r12.pkl")
    df["game_id"] = df["game_id"].astype(str)
    for k in ["date_utc", "r_off", "r_def", "b2b_diff", "rest_diff"]:
        df[k] = df["game_id"].map(lambda g: meta[g][k])
    te = df[df["season"] == 2027].copy()
    pre = PARAMS["nodes"]["pregame"]
    te_pre = te[te["node"] == "pregame"]
    p0 = 0.25 * sum(logreg(pre[k], te_pre) for k in ("elo_pi_logreg", "elo_r9_logreg", "ridgeod_pi_logreg", "ridgeod_r9_logreg"))
    p0_map = dict(zip(te_pre["game_id"], p0))
    rows = []
    T_MAP = {"halftime": 0.50, "Q3_end": 0.25, "Q4_6min": 0.125}
    for node in ["pregame", "halftime", "Q3_end", "Q4_6min"]:
        tn = te[te["node"] == node]
        if node == "pregame":
            p = tn["game_id"].map(p0_map).values
        else:
            nc = PARAMS["nodes"][node]
            p_dir = 0.5 * (logreg(nc["pi_rapm_logreg"], tn) + logreg(nc["r9val_logreg"], tn))
            # 研究口径：t_rem 固定为节点默认值（与 run_final_r15.py 一致）
            p_sm = smooth_stern(PARAMS["pooled_smooth_stern"], tn["diff"].values.astype(float), tn["poss_home"].values.astype(float),
                                tn["game_id"].map(p0_map).values, np.full(len(tn), T_MAP[node]))
            p = 0.5 * p_sm + 0.5 * p_dir
        y = tn["home_win"].values.astype(int)
        acc = float(((p >= 0.5).astype(int) == y).mean())
        print(f"  [{node:8s}] n={len(tn)} 全场准确率={acc*100:.2f}%")
        for i in range(len(tn)):
            rows.append({"game_id": tn["game_id"].iloc[i], "slate_date_et": tn["slate_date_et"].iloc[i], "date_utc": tn["date_utc"].iloc[i],
                         "node": node, "home_win": int(y[i]), "p15": float(p[i])})
    pre_rows = [r for r in rows if r["node"] == "pregame"]
    k_pre = sum(int((r["p15"] >= 0.5) == (r["home_win"] == 1)) for r in pre_rows)
    acc_pre = k_pre / len(pre_rows)
    ok = abs(acc_pre - EXPECT_HOLD_PRE_ACC) < 1e-9
    print(f"  赛前全场: {k_pre}/{len(pre_rows)}={acc_pre*100:.2f}% | 期望 65.07% | {'MATCH' if ok else 'MISMATCH'}")
    sim = simulate_formal_chron(pd.DataFrame(rows), "p15")
    for mode, exp in EXPECT_HOLD_SIM.items():
        g = sim[mode]; good = g == exp; ok &= good
        print(f"  留出集正式模拟 {mode}: {g[0]}/{g[1]}={g[0]/g[1]*100:.2f}% | 期望 {exp[0]}/{exp[1]} | {'MATCH' if good else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    print(f"BASE = {BASE}")
    ok1 = part1()
    ok2 = part2()
    print("\nVALIDATION REPRODUCTION:", "ALL MATCH" if (ok1 and ok2) else "DISCREPANCY FOUND")
    sys.exit(0 if (ok1 and ok2) else 1)
