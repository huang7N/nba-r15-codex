#!/usr/bin/env python3
"""
R15_4Ens_SmoothStern Production Engine (Pure Python + NumPy + Requests + pdftotext).
Zero scipy/sklearn runtime dependencies. Strictly honors hard bans:
  - NEVER reads odds, pickcenter, againstTheSpread, winprobability, predictor, bpi, or any betting/market source.
  - Whitelists ONLY ESPN header, boxscore.players, gameInfo.venue, and Official NBA Injury PDFs.
"""
import json
import math
import os
import pickle
import re
import subprocess
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests

ET = ZoneInfo("America/New_York")
UTC = timezone.utc

BASE = Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parents[1])  # 副本：可用环境变量 NBA_V3_BASE 覆盖
RUNTIME = BASE / "runtime"
R15_PARAMS_PATH = RUNTIME / "results" / "r15_params.json"
R15_STATE_PATH = RUNTIME / "forward" / "r15_state.pkl"
R15_META_PATH = RUNTIME / "forward" / "r15_state_meta.json"
PDF_CACHE_DIR = BASE / "data" / "injury_pdfs"

R9_CACHE = BASE / "research" / "round9" / "cache"
R12_CACHE = BASE / "research" / "round12" / "cache"

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
INJ_BASE_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{date}_{suf}.pdf"

BANNED_KEYS = frozenset({
    "odds", "pickcenter", "againstTheSpread", "winprobability", "predictor", "bpi",
    "spread", "overUnder", "moneyline", "impliedProbability",
})

TEAM_NAME_TO_ABBR = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GS", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NO", "New York Knicks": "NY",
    "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SA", "Toronto Raptors": "TOR", "Utah Jazz": "UTAH",
    "Washington Wizards": "WSH",
}
ABBR_NORM = {"GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA", "UTA": "UTAH", "WAS": "WSH", "PHO": "PHX", "BRK": "BKN"}
STATUS_RE = re.compile(r"\s+(Out|Doubtful|Questionable|Probable|Available)(?:\s+(.*))?$")
DATE_RE = re.compile(r"(\d{2}/\d{2}/\d{4})")
P_MISS = {"Out": 0.998, "Doubtful": 0.977, "Questionable": 0.508, "Probable": 0.085, "Available": 0.0}


def norm_abbr(a):
    a = str(a or "").upper().strip()
    return ABBR_NORM.get(a, a)


def assert_no_banned_keys(obj, context="input"):
    """Runtime safety guard: ensure no banned betting/odds/winProbability keys are ever passed into model features."""
    if isinstance(obj, dict):
        bad = set(obj.keys()) & BANNED_KEYS
        if bad:
            raise RuntimeError(f"HARD BAN VIOLATION in {context}: banned keys {sorted(bad)}")


def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip()
    if "," in s:
        a, b = s.split(",", 1)
        s = f"{b.strip()} {a.strip()}"
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return " ".join(t for t in s.split() if t not in ("jr", "sr", "ii", "iii", "iv", "v"))


def game_score(p):
    return (
        p["pts"] + 0.4 * p["fgm"] - 0.7 * p["fga"] - 0.4 * max(0, p["fta"] - p["ftm"])
        + 0.45 * p["reb"] + p["stl"] + 0.7 * p["ast"] + 0.7 * p["blk"]
        - 0.4 * p["pf"] - p["to"]
    )


def team_poss(plist):
    fga = sum(p["fga"] for p in plist)
    fta = sum(p["fta"] for p in plist)
    to = sum(p["to"] for p in plist)
    reb = sum(p["reb"] for p in plist)
    return max(75.0, 0.96 * (fga + 0.44 * fta + to - 0.27 * reb))


def sigmoid(z):
    z = max(-40.0, min(40.0, float(z)))
    return 1.0 / (1.0 + math.exp(-z))


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


def norm_ppf(p):
    """Acklam's rational approximation for standard normal inverse CDF (max error < 1.15e-9)."""
    p = max(1e-12, min(1.0 - 1e-12, float(p)))
    a = [-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00]
    b = [-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
          3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def load_r15_params(path=R15_PARAMS_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predict_logreg_dict(model, feat_dict):
    assert_no_banned_keys(feat_dict, "predict_logreg_dict")
    z = float(model["intercept"])
    for fname, mean, scale, coef in zip(model["features"], model["scaler_mean"], model["scaler_scale"], model["coef"]):
        x = float(feat_dict[fname])
        z += ((x - float(mean)) / float(scale)) * float(coef)
    return sigmoid(z)


def predict_smooth_stern(sp, diff, poss_home, p0, t_rem):
    t_rem = max(0.03, min(0.55, float(t_rem)))
    gamma = float(sp["g0"]) + float(sp["g1"]) * t_rem
    sig = math.exp(float(sp["s0"]) + float(sp["s1"]) * t_rem)
    bp = float(sp["b0"]) + float(sp["b1"]) * t_rem
    z0 = norm_ppf(max(1e-4, min(1.0 - 1e-4, float(p0))))
    z = (float(diff) + gamma * sig * z0 * t_rem + bp * float(poss_home)) / (sig * math.sqrt(t_rem))
    return max(1e-6, min(1.0 - 1e-6, norm_cdf(z)))


# ---------------------------------------------------------------- Official NBA Injury PDFs
def hour_min_to_sufs(date_str, h24, minute):
    ampm = "AM" if h24 < 12 else "PM"
    h12 = h24 % 12
    if h12 == 0:
        h12 = 12
    s_new = f"{h12:02d}_{minute:02d}{ampm}"
    s_old = f"{h12:02d}{ampm}"
    if date_str >= "2025-12-22":
        return [s_new] if minute != 0 else [s_new, s_old]
    return [s_old] if minute == 0 else []


def candidate_slots_before(date_str, tip_dt_et, max_steps=12):
    cutoff = tip_dt_et - timedelta(minutes=15)
    step = 30 if date_str >= "2025-12-22" else 60
    cur_min = cutoff.hour * 60 + cutoff.minute
    slot_min = (cur_min // step) * step
    cands = []
    for _ in range(max_steps):
        if slot_min < 11 * 60:
            break
        h, m = divmod(slot_min, 60)
        sufs = hour_min_to_sufs(date_str, h, m)
        if sufs:
            cands.append((f"{h:02d}:{m:02d}", sufs))
        slot_min -= step
    return cands


def parse_injury_pdf_text(txt, target_date_str, slot_key):
    y, m, d = target_date_str.split("-")
    target_mmddyyyy = f"{m}/{d}/{y}"
    cur_date, cur_team = None, None
    out = []
    for raw_line in txt.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or "Injury Report:" in line or "Game Date" in line:
            continue
        dm = DATE_RE.search(line)
        if dm:
            cur_date = dm.group(1)
        for tname, abbr in TEAM_NAME_TO_ABBR.items():
            if tname in line:
                cur_team = abbr
                break
        sm = STATUS_RE.search(line)
        if sm and cur_date == target_mmddyyyy and cur_team:
            status = sm.group(1)
            prefix = line[:sm.start()].rstrip()
            for tname in TEAM_NAME_TO_ABBR:
                if tname in prefix:
                    prefix = prefix.split(tname, 1)[1]
                    break
            chunks = [c.strip() for c in re.split(r"\s{2,}", prefix.strip()) if c.strip()]
            if not chunks:
                continue
            pr = chunks[-1]
            if "," not in pr or len(pr) > 45:
                continue
            out.append({"slate_date_et": target_date_str, "slot": slot_key, "team": cur_team, "player_raw": pr, "status": status})
    return out


def fetch_latest_injury_pdf(slate_date_et, tip_dt_et, allow_fallback=True, cache_dir=PDF_CACHE_DIR):
    """Fetch latest official NBA injury PDF published >= 15 min before tipoff.
    Returns dict: {rows, slot_used, target_slot, url, last_modified, fallback_note, status}."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cands = candidate_slots_before(slate_date_et, tip_dt_et, max_steps=14)
    if not cands:
        return {"rows": [], "slot_used": None, "target_slot": None, "url": None,
                "last_modified": None, "fallback_note": "无可用赛前伤病PDF时段", "status": "missing"}
    target_slot = cands[0][0]
    sess = requests.Session()
    sess.headers.update(UA)
    for idx, (slot_key, sufs) in enumerate(cands):
        if idx > 0 and not allow_fallback:
            break
        for suf in sufs:
            cache_pdf = cache_dir / f"Injury-Report_{slate_date_et}_{suf}.pdf"
            url = INJ_BASE_URL.format(date=slate_date_et, suf=suf)
            last_mod = None
            raw_pdf = None
            if cache_pdf.exists() and cache_pdf.stat().st_size > 500:
                raw_pdf = cache_pdf.read_bytes()
            else:
                try:
                    r = sess.get(url, timeout=12)
                    if r.status_code == 200 and r.content[:4] == b"%PDF":
                        raw_pdf = r.content
                        last_mod = r.headers.get("Last-Modified")
                        cache_pdf.write_bytes(raw_pdf)
                except Exception:
                    continue
            if raw_pdf:
                with tempfile.NamedTemporaryFile(suffix=".pdf") as tf:
                    tf.write(raw_pdf)
                    tf.flush()
                    txt = subprocess.check_output(["pdftotext", "-layout", tf.name, "-"], text=True, stderr=subprocess.DEVNULL)
                rows = parse_injury_pdf_text(txt, slate_date_et, slot_key)
                fb_note = None if idx == 0 else f"目标时段{target_slot}未发布，回退使用{slot_key}官方伤病PDF"
                return {
                    "rows": rows, "slot_used": slot_key, "target_slot": target_slot,
                    "url": url, "last_modified": last_mod, "fallback_note": fb_note,
                    "status": "ok" if idx == 0 else "fallback",
                }
    return {"rows": [], "slot_used": None, "target_slot": target_slot, "url": None,
            "last_modified": None, "fallback_note": f"未找到{slate_date_et}官方伤病PDF（目标{target_slot}）", "status": "missing"}


# ---------------------------------------------------------------- R15 Live State
def _def_elo(): return 1500.0
def _def_rot(): return deque(maxlen=15)
def _def_pstate(): return {"gs_sum": 0.0, "min_sum": 0.0, "pm_sum": 0.0, "pm_min": 0.0, "last_idx": -1}


class R15State:
    def __init__(self):
        self.elo = defaultdict(_def_elo)
        self.last_dates = defaultdict(list)       # team -> list of date ordinals
        self.team_recent_rot = defaultdict(_def_rot)
        self.pstate = defaultdict(_def_pstate)
        self.player_team_missed = defaultdict(int)
        self.player_returning = defaultdict(int)
        self.rapm_ratings = {}
        self.rapm_history = deque(maxlen=2500)
        self.ridge_hist = deque(maxlen=1800)
        self.ortg = {}
        self.drtg = {}
        self.name_to_ids = defaultdict(Counter)
        self.team_name_to_id = defaultdict(Counter)
        self.applied_game_ids = set()
        self.g_idx = 0
        self.prev_season = None
        self.as_of_slate_date = None
        self.last_updated_utc = None

    def p_val_r9(self, pid):
        st = self.pstate.get(pid)
        if not st or st["min_sum"] <= 0:
            return 0.0
        gspm = (st["gs_sum"] + 0.22 * 250.0) / (st["min_sum"] + 250.0)
        pm_per_min = st["pm_sum"] / (st["pm_min"] + 600.0)
        return (gspm - 0.22) * 24.0 + (pm_per_min * 36.0) * 0.45

    def p_box_prior(self, pid):
        st = self.pstate.get(pid)
        if not st or st["min_sum"] <= 0:
            return 0.0
        gspm = (st["gs_sum"] + 0.22 * 250.0) / (st["min_sum"] + 250.0)
        return (gspm - 0.22) * 24.0

    def p_val_rapm(self, pid):
        return self.rapm_ratings.get(pid, self.p_val_r9(pid))

    def match_pid(self, team, raw_name):
        team = norm_abbr(team)
        nn = norm_name(raw_name)
        if (team, nn) in self.team_name_to_id:
            return self.team_name_to_id[(team, nn)].most_common(1)[0][0]
        if nn in self.name_to_ids:
            return self.name_to_ids[nn].most_common(1)[0][0]
        toks = nn.split()
        if len(toks) >= 2:
            fi, ln = toks[0][0], toks[-1]
            cands = [pid for (t, k), cnt in self.team_name_to_id.items()
                     if t == team and k.split()[-1] == ln and k.split()[0].startswith(fi) for pid in cnt]
            if len(set(cands)) == 1:
                return cands[0]
        return None

    def refit_pi_rapm(self, cur_dt_ts, lam=60.0):
        if len(self.rapm_history) < 150:
            return
        pid_to_col = {}
        for hg in self.rapm_history:
            for pid in hg["min_shares"]:
                if pid not in pid_to_col:
                    pid_to_col[pid] = len(pid_to_col)
        n_p = len(pid_to_col)
        prior = np.array([self.p_box_prior(pid) for pid in pid_to_col.keys()], dtype=np.float64)
        XtX = np.eye(n_p, dtype=np.float64) * lam
        Xty = np.zeros(n_p, dtype=np.float64)
        for hg in self.rapm_history:
            age_days = max(0.0, (cur_dt_ts - hg["ts"]) / 86400.0)
            w = math.exp(-age_days / 400.0) * hg["gt_w"]
            ms = hg["min_shares"]
            cols = [pid_to_col[pid] for pid in ms]
            vals = np.array([ms[pid] for pid in ms], dtype=np.float64)
            y_prior = float(np.dot(vals, prior[cols])) * (48.0 / 36.0)
            resid = hg["y_adj"] - y_prior
            w_vals = w * vals
            Xty[cols] += w_vals * resid
            XtX[np.ix_(cols, cols)] += np.outer(w_vals, vals)
        delta = np.linalg.solve(XtX, Xty)
        delta_36 = np.clip(delta * (36.0 / 48.0), -6.0, 6.0)
        self.rapm_ratings = {pid: float(prior[c] + delta_36[c]) for pid, c in pid_to_col.items()}

    def refit_ridge_od(self, cur_dt_ts, cur_season, lam=10.0, hl_days=65.0, prev_w=0.35):
        if len(self.ridge_hist) < 80:
            return
        teams = sorted({r["h"] for r in self.ridge_hist} | {r["a"] for r in self.ridge_hist})
        t2i = {t: idx for idx, t in enumerate(teams)}
        n = len(teams)
        mu = float(np.mean([0.5 * (r["oh"] + r["oa"]) for r in list(self.ridge_hist)[-200:]]))
        XtX = np.eye(2 * n + 1, dtype=np.float64) * lam
        XtX[2 * n, 2 * n] = 1.0
        Xty = np.zeros(2 * n + 1, dtype=np.float64)
        for r in self.ridge_hist:
            age = max(0.0, (cur_dt_ts - r["ts"]) / 86400.0)
            w = math.exp(-age / hl_days) * (1.0 if r["s"] == cur_season else prev_w)
            hi, ai = t2i[r["h"]], t2i[r["a"]]
            for (oi, di, sgn, yv) in [(hi, n + ai, 0.5, r["oh"] - mu), (ai, n + hi, -0.5, r["oa"] - mu)]:
                XtX[oi, oi] += w; XtX[di, di] += w; XtX[2 * n, 2 * n] += w * 0.25
                XtX[oi, di] += w; XtX[di, oi] += w
                XtX[oi, 2 * n] += w * sgn; XtX[2 * n, oi] += w * sgn
                XtX[di, 2 * n] += w * sgn; XtX[2 * n, di] += w * sgn
                Xty[oi] += w * yv; Xty[di] += w * yv; Xty[2 * n] += w * sgn * yv
        beta = np.linalg.solve(XtX, Xty)
        self.ortg = {t: float(beta[t2i[t]]) for t in teams}
        self.drtg = {t: float(beta[n + t2i[t]]) for t in teams}

    def maybe_roll_season(self, season):
        if self.prev_season is not None and season != self.prev_season:
            for t in list(self.elo.keys()):
                self.elo[t] = 0.60 * self.elo[t] + 0.40 * 1500.0
            for t in list(self.team_recent_rot.keys()):
                self.team_recent_rot[t] = deque(list(self.team_recent_rot[t])[-4:], maxlen=15)
            self.player_team_missed.clear()
            self.player_returning.clear()
            for pid, st in self.pstate.items():
                st["gs_sum"] *= 0.70; st["min_sum"] *= 0.70
                st["pm_sum"] *= 0.70; st["pm_min"] *= 0.70
        self.prev_season = season

    def apply_final_game(self, g, refit_live=False):
        gid = str(g["game_id"])
        if gid in self.applied_game_ids:
            return False
        season = int(g["season"])
        dt = datetime.fromisoformat(g["date_utc"].replace("Z", "+00:00"))
        dt_ts = dt.timestamp()
        self.maybe_roll_season(season)

        if self.g_idx >= 500 and self.g_idx % 100 == 0:
            self.refit_pi_rapm(dt_ts)
        if self.g_idx >= 120 and self.g_idx % 25 == 0:
            self.refit_ridge_od(dt_ts, season)

        h, a = norm_abbr(g["home_abbr"]), norm_abbr(g["away_abbr"])
        d_ord = datetime.strptime(g["slate_date_et"], "%Y-%m-%d").date().toordinal()

        # Update MOV-Elo (K=20, HFA=75, keep=0.60)
        y = 1.0 if int(g["home_score"]) > int(g["away_score"]) else 0.0
        mov = abs(int(g["home_score"]) - int(g["away_score"]))
        eh = 1.0 / (1.0 + 10.0 ** (-(self.elo[h] - self.elo[a] + 75.0) / 400.0))
        ewd = (self.elo[h] - self.elo[a] + 75.0) if y == 1.0 else (self.elo[a] - self.elo[h] - 75.0)
        mult = ((mov + 3.0) ** 0.8) / (7.5 + 0.006 * ewd)
        delta = 20.0 * mult * (y - eh)
        self.elo[h] += delta
        self.elo[a] -= delta
        self.last_dates[h].append(d_ord)
        self.last_dates[a].append(d_ord)

        # Update player stats, name matcher, rotation deques, RAPM history, Ridge history
        min_shares = {}
        for side, team, sgn in (("home", h, 1.0), ("away", a, -1.0)):
            gmap = {}
            played_set = set()
            for p in g["players"][side]:
                pid = str(p["id"])
                nn = norm_name(p.get("name", ""))
                if nn:
                    self.name_to_ids[nn][pid] += 1
                    self.team_name_to_id[(team, nn)][pid] += 1
                m = float(p.get("min") or 0.0)
                if m > 0:
                    played_set.add(pid)
                    gmap[pid] = m
                    min_shares[pid] = min_shares.get(pid, 0.0) + sgn * (m / 48.0)
                    st = self.pstate[pid]
                    st["gs_sum"] += game_score(p)
                    st["min_sum"] += m
                    st["pm_sum"] += float(p.get("pm") or 0.0)
                    st["pm_min"] += m
                    st["last_idx"] = self.g_idx
                    if self.player_team_missed[(team, pid)] >= 4:
                        self.player_returning[(team, pid)] = 2
                    elif self.player_returning[(team, pid)] > 0:
                        self.player_returning[(team, pid)] -= 1
                    self.player_team_missed[(team, pid)] = 0
            recent_pids = {pid for gm in self.team_recent_rot[team] for pid in gm}
            for pid in recent_pids:
                if pid not in played_set:
                    self.player_team_missed[(team, pid)] += 1
            self.team_recent_rot[team].append(gmap)

        margin = float(int(g["home_score"]) - int(g["away_score"]))
        gt_w = 0.6 if abs(margin) >= 25 else 1.0
        self.rapm_history.append({"ts": dt_ts, "min_shares": min_shares, "y_adj": margin - 2.5, "gt_w": gt_w})

        poss = 0.5 * (team_poss(g["players"]["home"]) + team_poss(g["players"]["away"]))
        self.ridge_hist.append({"h": h, "a": a, "oh": 100.0 * int(g["home_score"]) / poss, "oa": 100.0 * int(g["away_score"]) / poss, "ts": dt_ts, "s": season})

        self.applied_game_ids.add(gid)
        self.g_idx += 1
        if self.as_of_slate_date is None or g["slate_date_et"] > self.as_of_slate_date:
            self.as_of_slate_date = g["slate_date_et"]
        self.last_updated_utc = datetime.now(UTC).isoformat()

        if refit_live:
            self.refit_ridge_od(dt_ts, season)
            self.refit_pi_rapm(dt_ts)
        return True

    def compute_pregame_features(self, home, away, slate_date_et, inj_pmiss_h, inj_pmiss_a):
        h, a = norm_abbr(home), norm_abbr(away)
        d_ord = datetime.strptime(slate_date_et, "%Y-%m-%d").date().toordinal()

        def rest_info(tid):
            ds = self.last_dates[tid]
            if not ds:
                return 4, 0
            # Strictly only dates BEFORE slate_date_et
            prev = [x for x in ds if x < d_ord]
            if not prev:
                return 4, 0
            gap = d_ord - prev[-1]
            return min(gap, 4), (1 if gap == 1 else 0)

        h_gap, h_b2b = rest_info(h)
        a_gap, a_b2b = rest_info(a)
        b2b_diff = h_b2b - a_b2b
        rest_diff = max(-2, min(2, h_gap - a_gap))
        elo_k60_r8 = (self.elo[h] - self.elo[a] + 75.0) - 35.0 * b2b_diff + 8.0 * rest_diff

        def team_lat(team, inj_map, val_fn):
            hist = self.team_recent_rot[team]
            if not hist:
                return 0.0, 0.0
            min_by_p = defaultdict(list)
            gsp = {}
            nh = len(hist)
            for off, gm in enumerate(hist):
                age = nh - 1 - off
                for pid, m in gm.items():
                    if m > 0:
                        min_by_p[pid].append((m, age))
                        gsp[pid] = age
            rep_miss = 0.0
            avail_list = []
            for pid, ml in min_by_p.items():
                ws = [0.80 ** age for _, age in ml]
                avg_m = sum(m * w for (m, _), w in zip(ml, ws)) / sum(ws)
                pmiss = inj_map.get(pid, 0.0)
                pplay = 1.0 - pmiss
                val = val_fn(pid)
                ret_disc = 0.78 if (self.player_team_missed[(team, pid)] >= 4 and pplay > 0.5) or self.player_returning[(team, pid)] > 0 else 1.0
                eff_em = avg_m * pplay * ret_disc
                if len(ml) >= 3 and avg_m >= 10.0 and pmiss > 0.0:
                    rep_miss += pmiss * (avg_m / 36.0) * max(0.0, val) * math.exp(-gsp[pid] / 8.0)
                if eff_em > 1.0:
                    avail_list.append((eff_em, val))
            avail_list.sort(key=lambda x: x[0], reverse=True)
            top8 = avail_list[:8]
            tw = sum(x[0] for x in top8) or 1.0
            rep_avail = sum(x[0] * x[1] for x in top8) / tw * 5.0
            return rep_miss, rep_avail

        mp_h, ap_h = team_lat(h, inj_pmiss_h, self.p_val_rapm)
        mp_a, ap_a = team_lat(a, inj_pmiss_a, self.p_val_rapm)
        mr_h, ar_h = team_lat(h, inj_pmiss_h, self.p_val_r9)
        mr_a, ar_a = team_lat(a, inj_pmiss_a, self.p_val_r9)

        return {
            "elo_k60_r8": float(elo_k60_r8),
            "r_off": float(self.ortg.get(h, 0.0) - self.ortg.get(a, 0.0)),
            "r_def": float(self.drtg.get(a, 0.0) - self.drtg.get(h, 0.0)),
            "b2b_diff": float(b2b_diff),
            "rest_diff": float(rest_diff),
            "lat_miss_pi_d80": float(mp_h - mp_a),
            "lat_avail_pi_d80": float(ap_h - ap_a),
            "lat_miss_r9_d80": float(mr_h - mr_a),
            "lat_avail_r9_d80": float(ar_h - ar_a),
            "elo_home_r15": float(self.elo[h]),
            "elo_away_r15": float(self.elo[a]),
        }

    def injury_rows_to_pmiss(self, rows, home, away):
        h, a = norm_abbr(home), norm_abbr(away)
        inj_h, inj_a = {}, {}
        matched, unmatched = 0, 0
        for r in rows:
            t = norm_abbr(r["team"])
            if t not in (h, a):
                continue
            pid = self.match_pid(t, r["player_raw"])
            if pid:
                matched += 1
                pm = P_MISS.get(r["status"], 0.0)
                tgt = inj_h if t == h else inj_a
                if pm > tgt.get(pid, -1.0):
                    tgt[pid] = pm
            else:
                unmatched += 1
        return inj_h, inj_a, matched, unmatched

    def save(self, state_path=R15_STATE_PATH, meta_path=R15_META_PATH):
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_path.with_suffix(".pkl.tmp")
        # Convert defaultdicts to plain dicts so pickle never binds to __main__ factory functions
        plain = {k: (dict(v) if isinstance(v, defaultdict) else v) for k, v in self.__dict__.items()}
        with open(tmp, "wb") as f:
            pickle.dump(plain, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, state_path)
        meta = {
            "model_version": "R15_4Ens_SmoothStern",
            "games_applied": len(self.applied_game_ids),
            "as_of_slate_date": self.as_of_slate_date,
            "last_updated_utc": self.last_updated_utc,
            "teams_in_elo": len(self.elo),
            "teams_in_ridge_od": len(self.ortg),
            "players_in_rapm": len(self.rapm_ratings),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, state_path=R15_STATE_PATH):
        with open(state_path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, cls):
            return data
        st = cls()
        for k, v in data.items():
            cur = getattr(st, k, None)
            if isinstance(cur, defaultdict) and isinstance(v, dict):
                cur.update(v)
            else:
                setattr(st, k, v)
        return st

    @classmethod
    def warm_from_caches(cls, max_slate_date=None):
        st = cls()
        games = []
        for s in range(2018, 2028):
            p = (R12_CACHE if s <= 2020 else R9_CACHE) / f"games_{s}.jsonl"
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                g = json.loads(line)
                if max_slate_date and g["slate_date_et"] > max_slate_date:
                    continue
                games.append(g)
        games.sort(key=lambda g: (g["date_utc"], g["game_id"]))
        for g in games:
            st.apply_final_game(g, refit_live=False)
        if games:
            last_dt = datetime.fromisoformat(games[-1]["date_utc"].replace("Z", "+00:00")).timestamp()
            st.refit_ridge_od(last_dt, int(games[-1]["season"]))
            st.refit_pi_rapm(last_dt)
        return st


def predict_r15(state, params, home, away, slate_date_et, node, diff=0.0, poss_home=0,
                sec_remain_actual=None, inj_pmiss_h=None, inj_pmiss_a=None):
    """Run R15_4Ens_SmoothStern inference for one game+node. Returns dict with p_home and diagnostics."""
    inj_pmiss_h = inj_pmiss_h or {}
    inj_pmiss_a = inj_pmiss_a or {}
    feats = state.compute_pregame_features(home, away, slate_date_et, inj_pmiss_h, inj_pmiss_a)
    pre_cfg = params["nodes"]["pregame"]
    p_e_pi = predict_logreg_dict(pre_cfg["elo_pi_logreg"], feats)
    p_e_r9 = predict_logreg_dict(pre_cfg["elo_r9_logreg"], feats)
    p_r_pi = predict_logreg_dict(pre_cfg["ridgeod_pi_logreg"], feats)
    p_r_r9 = predict_logreg_dict(pre_cfg["ridgeod_r9_logreg"], feats)
    p0 = 0.25 * (p_e_pi + p_e_r9 + p_r_pi + p_r_r9)

    if node == "pregame":
        return {
            "p_home": float(p0),
            "p0_pregame": float(p0),
            "submodels": {"elo_pi": p_e_pi, "elo_r9": p_e_r9, "ridgeod_pi": p_r_pi, "ridgeod_r9": p_r_r9},
            "features": feats,
            "version": params.get("model_name", "R15_4Ens_SmoothStern"),
        }

    ncfg = params["nodes"][node]
    t_rem = (float(sec_remain_actual) / 2880.0) if (sec_remain_actual is not None and sec_remain_actual > 0) else float(ncfg["t_remain_default"])
    in_feats = dict(feats)
    in_feats["diff"] = float(diff)
    in_feats["poss_home"] = float(poss_home)
    p_d_pi = predict_logreg_dict(ncfg["pi_rapm_logreg"], in_feats)
    p_d_r9 = predict_logreg_dict(ncfg["r9val_logreg"], in_feats)
    p_dir = 0.5 * (p_d_pi + p_d_r9)
    p_sm = predict_smooth_stern(params["pooled_smooth_stern"], diff, poss_home, p0, t_rem)
    p_final = 0.5 * p_sm + 0.5 * p_dir
    return {
        "p_home": float(p_final),
        "p0_pregame": float(p0),
        "p_smooth_stern": float(p_sm),
        "p_direct": float(p_dir),
        "t_rem_used": float(t_rem),
        "features": feats,
        "version": params.get("model_name", "R15_4Ens_SmoothStern"),
    }


def fetch_espn_final_boxscore(game_id):
    """Fetch strictly whitelisted ESPN summary fields (header + boxscore.players) for a finalized regular-season game."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={game_id}"
    r = requests.get(url, headers=UA, timeout=15)
    r.raise_for_status()
    raw = r.json()
    # Explicitly project ONLY whitelisted fields; never touch odds/pickcenter/winprobability/predictor
    header = raw.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    st_name = ((comp.get("status") or {}).get("type") or {}).get("name", "")
    if st_name != "STATUS_FINAL":
        return None
    season = int((header.get("season") or {}).get("year") or 2027)
    date_utc = comp.get("date") or ""
    dt_et = datetime.fromisoformat(date_utc.replace("Z", "+00:00")).astimezone(ET)
    slate_date_et = dt_et.strftime("%Y-%m-%d")

    home_c = next(c for c in comp["competitors"] if c.get("homeAway") == "home")
    away_c = next(c for c in comp["competitors"] if c.get("homeAway") == "away")
    h_abbr = norm_abbr(home_c["team"]["abbreviation"])
    a_abbr = norm_abbr(away_c["team"]["abbreviation"])
    h_score = int(home_c.get("score") or 0)
    a_score = int(away_c.get("score") or 0)

    players = {"home": [], "away": []}
    for tb in (raw.get("boxscore") or {}).get("players") or []:
        tabbr = norm_abbr((tb.get("team") or {}).get("abbreviation", ""))
        side = "home" if tabbr == h_abbr else ("away" if tabbr == a_abbr else None)
        if not side:
            continue
        for grp in tb.get("statistics") or []:
            keys = grp.get("names") or []
            kmap = {k: idx for idx, k in enumerate(keys)}
            for ath in grp.get("athletes") or []:
                info = ath.get("athlete") or {}
                stats = ath.get("stats") or []
                if not stats or ath.get("didNotPlay"):
                    continue
                def _f(k):
                    i = kmap.get(k)
                    if i is None or i >= len(stats): return 0.0
                    v = str(stats[i]).strip()
                    if v in ("", "--"): return 0.0
                    if ":" in v:
                        mm, ss = v.split(":", 1)
                        return float(mm) + float(ss) / 60.0
                    return float(v)
                def _pair(k):
                    i = kmap.get(k)
                    if i is None or i >= len(stats) or "-" not in str(stats[i]): return 0, 0
                    a1, a2 = str(stats[i]).split("-", 1)
                    return int(a1), int(a2)
                fgm, fga = _pair("FG")
                tpm, tpa = _pair("3PT")
                ftm, fta = _pair("FT")
                players[side].append({
                    "id": str(info.get("id", "")),
                    "name": info.get("displayName", ""),
                    "starter": bool(ath.get("starter")),
                    "min": _f("MIN"),
                    "pts": int(_f("PTS")), "reb": int(_f("REB")), "ast": int(_f("AST")),
                    "stl": int(_f("STL")), "blk": int(_f("BLK")), "to": int(_f("TO")),
                    "pf": int(_f("PF")), "pm": int(_f("+/-")),
                    "fgm": fgm, "fga": fga, "tpm": tpm, "tpa": tpa, "ftm": ftm, "fta": fta,
                })
    return {
        "game_id": str(game_id), "season": season, "date_utc": date_utc, "slate_date_et": slate_date_et,
        "home_abbr": h_abbr, "away_abbr": a_abbr, "home_score": h_score, "away_score": a_score,
        "home_win": 1 if h_score > a_score else 0, "players": players,
    }


def update_state_from_espn_finals(state, final_game_ids):
    """Idempotently fetch and apply any newly finalized ESPN games to R15State and persist."""
    applied = []
    for gid in final_game_ids:
        gid = str(gid)
        if gid in state.applied_game_ids:
            continue
        try:
            g = fetch_espn_final_boxscore(gid)
            if g and g["players"]["home"] and g["players"]["away"]:
                if state.apply_final_game(g, refit_live=False):
                    applied.append(gid)
        except Exception:
            continue
    if applied:
        last_ts = datetime.now(UTC).timestamp()
        state.refit_ridge_od(last_ts, state.prev_season or 2027)
        state.refit_pi_rapm(last_ts)
        state.save()
    return applied


if __name__ == "__main__":
    t0 = time.time()
    st = R15State.warm_from_caches()
    st.save()
    print(f"Warmed & saved R15State: games={len(st.applied_game_ids)}, as_of={st.as_of_slate_date}, elapsed={time.time()-t0:.1f}s")
