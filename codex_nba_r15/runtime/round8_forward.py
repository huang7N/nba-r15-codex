#!/usr/bin/env python3
"""
NBA 第八轮：V3.0 高置信度预测前向验证程序（单文件）。

规则（冻结，来自第七轮模式审计）：
  A 赛前   : pregame 节点，conf>=0.75，每 slate 日（开球美东日期）<=2 场
  B 半场   : halftime 节点，conf>=0.92，每日 <=2 场
  C 末节前 : Q3_end / Q4_6min 两离散节点首次触发，conf>=0.98，每日 <=3 场
  C97 对照 : 同 C 节点 conf>=0.97 并行记录（独立限额 3），不算正式成绩
  允许零推荐；同场同模式只记一次首次正式预测，之后节点只 append update；
  首次正式预测不可变（append-only JSONL + prev_hash 哈希链）。

主模型 M1 滚动口径：特征 diff/min_remain/poss_home/elo_diff/diff_time，
StandardScaler+LogisticRegression(C=1)+Platt。forward 部署参数由 `train`
子命令按历史同构协议训练：train season<2026、Platt 校准 season=2026
（2025-26 季曾在前几轮探索性使用，此处仅作校准集，与历史回测
train<S-1 / 校准 S-1 同构；真正未见样本是部署后的未来比赛）。

边界：
  - 只用比分/节次/时钟/球权/Elo/阵容类输入。ESPN 返回中的市场类字段
    本程序从不访问（白名单取字段，见 parse_espn_event / fetch_summary_state）。
  - 推理纯标准库；仅 train / replay 子命令惰性导入 pandas/sklearn。
  - 不建定时任务、不付费；poll 是一次性轮询，调度由外部（cron/launchd）负责。
  - 阵容挑战模型（第六轮 challenger / 第七轮 V2）实时球员评分未部署：
    实时一律标不可用+原因，不用历史阵容冒充；replay 时可用存档特征计算，
    并明确标注 source=replay。

节点对齐（与历史离散节点的关系）：
  历史快照 = 节点时刻之前最后一个逐回合事件（event_gap<=90 游戏秒，
  实测均值约 6.7s），min_remain 特征固定为节点值。
  实时触发 = 比赛时钟首次到达/越过节点后 90 游戏秒内被 poll 观察到
  （sec_remain_actual 在 [target-90, target]），min_remain 特征同样固定为
  节点值。方向差异：历史是节点前状态、实时是节点后状态，两者距节点均
  <=90 游戏秒；实时侧剩余时间实际更少却按节点值计算，方向上略保守。
  超过 90 游戏秒才首次观察到 => 记 missed_window，不补触发、不改规则。
  半场/Q3 结束有长暂停，实际可精确命中；Q4_6min 窗口 90 游戏秒约合
  3-5 分钟真实时间，建议比赛时段 poll 间隔 <=60s。
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
DATA = ROOT / "data"
FORWARD = ROOT / "forward"
PARAMS_PATH = RES / "round8_forward_params.json"
ELO_STATE_PATH = FORWARD / "elo_state.json"
FORMAL_LOG = FORWARD / "predictions.jsonl"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
NBA_CDN = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
BALLDONTLIE = "https://api.balldontlie.io/v1/games?per_page=1"
UA = {"User-Agent": "Mozilla/5.0 (nba-winprob-forward/1.0)"}

BJ = ZoneInfo("Asia/Shanghai")
ET = ZoneInfo("America/New_York")
UTC = timezone.utc

NODE_SEC = {"pregame": 2880, "halftime": 1440, "Q3_end": 720, "Q4_6min": 360}
NODE_ZH = {"pregame": "赛前", "halftime": "半场结束",
           "Q3_end": "第三节结束", "Q4_6min": "第四节剩6分钟"}
NODE_TOLERANCE_SEC = 90          # 与历史 event_gap<=90 游戏秒对齐
PREGAME_EVAL_WINDOW_MIN = 15    # 开赛前 3 小时内首次 poll 时评估 A（Elo 不再变）
RULES = {
    "A":   {"nodes": ["pregame"], "threshold": 0.75, "cap": 2, "stream": "formal",
            "label": "A赛前"},
    "B":   {"nodes": ["halftime"], "threshold": 0.92, "cap": 2, "stream": "formal",
            "label": "B半场"},
    "C":   {"nodes": ["Q3_end", "Q4_6min"], "threshold": 0.98, "cap": 3,
            "stream": "formal", "label": "C末节前"},
    "C97": {"nodes": ["Q3_end", "Q4_6min"], "threshold": 0.97, "cap": 3,
            "stream": "parallel", "label": "C97对照(非正式)"},
    # 不限场次并行观察版（2026-12-22 用户要求）：门槛/节点/模型同正式版，
    # 唯一区别取消每日上限；stream=observe 只记录不推送、不计正式成绩，
    # overlap_formal 标注与正式版同场重叠，多出场次单独统计。
    "A_U": {"nodes": ["pregame"], "threshold": 0.75, "cap": 9999,
            "stream": "observe", "label": "A赛前不限场次(观察)"},
    "B_U": {"nodes": ["halftime"], "threshold": 0.92, "cap": 9999,
            "stream": "observe", "label": "B半场不限场次(观察)"},
    "C_U": {"nodes": ["Q3_end", "Q4_6min"], "threshold": 0.98, "cap": 9999,
            "stream": "observe", "label": "C末节前不限场次(观察)"},
}
# 第七轮模式历史数字（results/round7_C_modes_ABC.csv，滚动样本外 2015-16..2024-25）
HISTORY = {
    "A":   {"n": 1106, "acc": 0.8472, "picks_per_day": 0.690, "zero_day_share": 0.513,
            "desc": "fixed0.75/每日<=2"},
    "B":   {"n": 1542, "acc": 0.9643, "picks_per_day": 0.962, "zero_day_share": 0.342,
            "desc": "fixed0.92/每日<=2"},
    "C":   {"n": 3372, "acc": 0.9953, "picks_per_day": 2.104, "zero_day_share": 0.085,
            "desc": "fixed0.98/每日<=3"},
    "C97": {"n": 3688, "acc": 0.9911, "picks_per_day": 2.301, "zero_day_share": 0.056,
            "desc": "fixed0.97/每日<=3(对照)"},
}
ELO_K, ELO_HFA, ELO_REGRESS_KEEP = 20.0, 100.0, 0.75  # 与 round7_A_rebuild.py 一致


# ---------------------------------------------------------------- utils
def now_utc():
    return datetime.now(UTC)


def iso(dt):
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z") if dt else None


def bj_str(dt):
    return dt.astimezone(BJ).strftime("%Y-%m-%d %H:%M:%S") + " 北京时间" if dt else "未知"


def parse_iso(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


def grade_of(conf):
    """展示等级（不影响触发）：按置信度分档。"""
    for thr, g in [(0.99, "S+"), (0.98, "S"), (0.95, "A+"), (0.92, "A"),
                   (0.85, "B+"), (0.80, "B"), (0.75, "C+")]:
        if conf >= thr:
            return g
    return "—"


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def season_label(dt_et):
    """美东日期 -> 赛季标签，如 2026-12 -> '2026-27'。"""
    y = dt_et.year
    return f"{y}-{str(y + 1)[2:]}" if dt_et.month >= 10 else f"{y - 1}-{str(y)[2:]}"


# ---------------------------------------------------------------- HTTP
def fetch_json(url, timeout=20):
    """返回 (data, meta)。meta 含请求/接收时刻与 HTTP 头；失败抛异常带 meta。"""
    t_req = now_utc()
    t0 = time.monotonic()
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            t_headers = now_utc()
            body = r.read()
            t_body = now_utc()
            meta = {"url": url, "http_status": r.status,
                    "request_time": iso(t_req), "headers_time": iso(t_headers),
                    "body_complete_time": iso(t_body),
                    "elapsed_s": round(time.monotonic() - t0, 3),
                    "bytes": len(body),
                    "date_header": r.headers.get("Date"),
                    "cache_control": r.headers.get("Cache-Control"),
                    "last_modified": r.headers.get("Last-Modified")}
    except urllib.error.HTTPError as e:
        meta = {"url": url, "http_status": e.code,
                "request_time": iso(t_req),
                "elapsed_s": round(time.monotonic() - t0, 3),
                "error": f"HTTP {e.code}"}
        raise FetchError(meta) from e
    except Exception as e:  # 网络层错误
        meta = {"url": url, "http_status": None, "request_time": iso(t_req),
                "elapsed_s": round(time.monotonic() - t0, 3),
                "error": f"{type(e).__name__}: {e}"}
        raise FetchError(meta) from e
    data = json.loads(body)
    meta["parse_complete_time"] = iso(now_utc())
    return data, meta


class FetchError(Exception):
    def __init__(self, meta):
        super().__init__(meta.get("error", "fetch failed"))
        self.meta = meta


# ---------------------------------------------------------------- 模型
def load_params():
    if not PARAMS_PATH.exists():
        sys.exit(f"缺少 {PARAMS_PATH}，先运行: round8_forward.py train")
    return json.loads(PARAMS_PATH.read_text())


def predict_linear(model, feats):
    """model: features/scaler_mean/scaler_scale/coef/intercept/platt{a,b}（list 口径）。"""
    z = model["intercept"]
    for i, f in enumerate(model["features"]):
        z += model["coef"][i] * (feats[f] - model["scaler_mean"][i]) / model["scaler_scale"][i]
    p_raw = sigmoid(z)
    a, b = model["platt"]["a"], model["platt"]["b"]
    return sigmoid(a * logit(p_raw) + b)


def _norm_challenger():
    p = RES / "round6_B_challenger_params.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return {"features": d["features"], "scaler_mean": d["scaler_mean"],
            "scaler_scale": d["scaler_scale"], "coef": d["coef"],
            "intercept": d["intercept"],
            "platt": {"a": d["platt_from_oof_2022_25"]["a"],
                      "b": d["platt_from_oof_2022_25"]["b"]},
            "version": "round6_challenger(B4阵容)"}


def _norm_v2():
    p = RES / "round7_B_v2_params.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    comps = {}
    for name, c in d["components"].items():
        comps[name] = {"nodes": c["nodes"], "features": c["features"],
                       "scaler_mean": c["scaler_mean"], "scaler_scale": c["scaler_scale"],
                       "coef": c["coef"], "intercept": c["intercept"],
                       "platt": {"a": c["platt_a"], "b": c["platt_b"]}}
    return {"components": comps, "version": "round7_V2.0(stint阵容)"}


_CHALLENGER = _norm_challenger()
_V2 = _norm_v2()


def _norm_baseline():
    p = ROOT / "baseline_v1/model_params.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    feats = d["features_in_order"]
    return {"features": feats,
            "scaler_mean": [d["scaler_mean"][f] for f in feats],
            "scaler_scale": [d["scaler_scale"][f] for f in feats],
            "coef": [d["logreg_coef_standardized"][f] for f in feats],
            "intercept": d["logreg_intercept"],
            "platt": {"a": d["platt"]["a"], "b": d["platt"]["b"]},
            "version": "baseline_v1冻结M1+Platt"}


_BASELINE = _norm_baseline()


def four_models(params, node, base_feats, lineup_feats=None):
    """四模型并行概率。lineup_feats 仅 replay 时由存档特征提供；
    实时为 None -> 阵容模型标不可用（不冒充）。"""
    out = {}
    out["m1_forward"] = {"p_home": predict_linear(params["m1"], base_feats),
                         "version": params["m1"]["version"], "unavailable_reason": None}
    out["simple_diff_time"] = {
        "p_home": predict_linear(params["simple"], base_feats),
        "version": params["simple"]["version"], "unavailable_reason": None}
    if _BASELINE is None:
        out["baseline_v1"] = {"p_home": None, "version": None,
                              "unavailable_reason": "参数文件缺失"}
    else:
        out["baseline_v1"] = {"p_home": predict_linear(_BASELINE, base_feats),
                              "version": _BASELINE["version"],
                              "unavailable_reason": None}
    # challenger6
    if _CHALLENGER is None:
        out["challenger6"] = {"p_home": None, "version": None,
                              "unavailable_reason": "参数文件缺失"}
    elif node == "pregame":
        out["challenger6"] = {"p_home": None, "version": _CHALLENGER["version"],
                              "unavailable_reason": "该模型无赛前节点（训练节点不含 pregame）"}
    elif not lineup_feats or any(f not in lineup_feats for f in _CHALLENGER["features"]):
        out["challenger6"] = {"p_home": None, "version": _CHALLENGER["version"],
                              "unavailable_reason": "实时阵容评分特征未部署（需球员评分管线）"}
    else:
        merged = {**base_feats, **lineup_feats}
        out["challenger6"] = {"p_home": predict_linear(_CHALLENGER, merged),
                              "version": _CHALLENGER["version"],
                              "unavailable_reason": None}
    # V2
    if _V2 is None:
        out["v2"] = {"p_home": None, "version": None, "unavailable_reason": "参数文件缺失"}
    else:
        comp = next((c for c in _V2["components"].values() if node in c["nodes"]), None)
        if comp is None:
            out["v2"] = {"p_home": None, "version": _V2["version"],
                         "unavailable_reason": f"V2 无 {node} 节点组件"}
        elif not lineup_feats or any(f not in lineup_feats for f in comp["features"]):
            out["v2"] = {"p_home": None, "version": _V2["version"],
                         "unavailable_reason": "实时阵容评分特征未部署（需球员评分管线）"}
        else:
            merged = {**base_feats, **lineup_feats}
            out["v2"] = {"p_home": predict_linear(comp, merged),
                         "version": _V2["version"], "unavailable_reason": None}
    return out


# ---------------------------------------------------------------- 日志
GENESIS = "0" * 64


def record_hash(rec):
    payload = {k: v for k, v in rec.items() if k not in ("record_hash",)}
    canon = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"))
    return hashlib.sha256((rec["prev_hash"] + canon).encode("utf-8")).hexdigest()


class Log:
    """append-only JSONL + prev_hash 哈希链。每日限额/首次触发状态全由日志重建。"""

    def __init__(self, path):
        self.path = Path(path)
        self.records = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.records.append(json.loads(line))
        self._rebuild()

    def _rebuild(self):
        self.formal = {}        # (game_id, mode) -> record
        self.parallel = {}      # (game_id, mode) -> record
        self.observe = {}       # (game_id, mode) -> record（不限场次观察版）
        self.evaluated = set()  # (game_id, mode, node) 已评估（含 eval/update/formal/parallel）
        self.cap_used = {}      # (slate_date, mode) -> n formal/parallel
        self.settled = set()    # (game_id, mode, stream)
        for r in self.records:
            t = r.get("type")
            if t in ("formal", "parallel", "observe", "update", "eval"):
                self.evaluated.add((str(r["game_id"]), r["mode"], r["node"]))
            if t == "formal":
                self.formal[(str(r["game_id"]), r["mode"])] = r
                k = (r["slate_date_et"], r["mode"])
                self.cap_used[k] = self.cap_used.get(k, 0) + 1
            elif t == "parallel":
                self.parallel[(str(r["game_id"]), r["mode"])] = r
                k = (r["slate_date_et"], r["mode"])
                self.cap_used[k] = self.cap_used.get(k, 0) + 1
            elif t == "observe":
                self.observe[(str(r["game_id"]), r["mode"])] = r
            elif t == "settle":
                self.settled.add((str(r["game_id"]), r["mode"], r["stream"]))

    def verify_chain(self):
        prev = GENESIS
        for i, r in enumerate(self.records):
            if r.get("prev_hash") != prev:
                return False, f"第{i+1}条 prev_hash 断裂"
            if record_hash(r) != r.get("record_hash"):
                return False, f"第{i+1}条 record_hash 不匹配（内容被改动）"
            prev = r["record_hash"]
        return True, f"共 {len(self.records)} 条，哈希链完整"

    def append(self, rec):
        rec = dict(rec)
        rec["prev_hash"] = self.records[-1]["record_hash"] if self.records else GENESIS
        rec["seq"] = len(self.records) + 1
        rec["record_hash"] = record_hash(rec)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records.append(rec)
        self._rebuild()
        return rec


# ---------------------------------------------------------------- 评估引擎
def evaluate(state, mode, log, params, source, lineup_feats=None, dry_run=False):
    """对一场比赛的一个节点做一次模式评估，append 记录，返回 (record, zh_block|None)。
    state 字段见 poll/replay 构造处。同一 (game,mode,node) 只评估一次（调用方保证，
    这里再兜底）。"""
    rule = RULES[mode]
    node = state["node"]
    gid = str(state["game_id"])
    if (gid, mode, node) in log.evaluated:
        return None, None
    t_compute_start = now_utc()
    base_feats = {
        "diff": float(state["home_score"] - state["away_score"]),
        "min_remain": NODE_SEC[node] / 60.0,   # 节点固定值，与历史快照口径一致
        "poss_home": int(state["poss_home"]),
        "elo_diff": float(state["elo_home"] - state["elo_away"]),
    }
    base_feats["diff_time"] = base_feats["diff"] / math.sqrt(base_feats["min_remain"] + 0.5)
    models = four_models(params, node, base_feats, lineup_feats)
    r15_pred = state.get("r15_pred")
    if r15_pred is not None:
        models["r15_primary"] = r15_pred
        p_home = float(r15_pred["p_home"])
        model_ver = str(r15_pred.get("version") or "R15_4Ens_SmoothStern")
    else:
        p_home = models["m1_forward"]["p_home"]
        model_ver = models["m1_forward"]["version"]
    conf = max(p_home, 1 - p_home)
    winner = state["home"] if p_home >= 0.5 else state["away"]

    _stream_map = {"formal": log.formal, "parallel": log.parallel,
                   "observe": log.observe}
    already = (gid, mode) in _stream_map[rule["stream"]]
    cap_key = (state["slate_date_et"], mode)
    cap_left = rule["cap"] - log.cap_used.get(cap_key, 0)
    if state.get("missed_window"):
        rtype, decision = "eval", "missed_window"
    elif state.get("data_anomaly"):
        # 数据异常/不完整：跳过正式预测并记录原因（V3.0 执行规则）
        rtype, decision = "eval", "data_anomaly"
    elif already:
        rtype, decision = "update", "already_triggered_update_only"
    elif conf >= rule["threshold"] and cap_left > 0:
        rtype = rule["stream"]           # formal 或 parallel
        decision = "triggered"
    elif conf >= rule["threshold"]:
        rtype, decision = "eval", "cap_exhausted"
    else:
        rtype, decision = "eval", "below_threshold"

    degraded_reasons = list(state.get("degraded_reasons", []))
    # 历史快照 halftime/Q3_end 球权未知占约六成（节间事件无进攻方），属常态不算降级；
    # Q4_6min 历史从不为 0，未知才算降级。
    if state["poss_home"] == 0 and node == "Q4_6min":
        degraded_reasons.append("球权未知(poss_home=0)")
    if state.get("node_late_sec") and state["node_late_sec"] > 30:
        degraded_reasons.append(f"节点迟到{state['node_late_sec']:.0f}游戏秒")
    lineup_complete = bool(lineup_feats) and models["v2"]["p_home"] is not None
    t_compute_done = now_utc()
    rec = {
        "type": rtype, "decision": decision, "source": source,
        "model_version": model_ver,
        "injury_pdf": state.get("injury_pdf"),
        "mode": mode, "mode_label": rule["label"], "stream": rule["stream"],
        "node": node, "node_zh": NODE_ZH[node],
        "game_id": gid, "slate_date_et": state["slate_date_et"],
        "home": state["home"], "away": state["away"],
        "tip_time_utc": state.get("tip_time_utc"),
        "beijing_time": bj_str(t_compute_done),
        "event_time_utc": state.get("event_time_utc"),
        "source_published_time": state.get("source_published_time"),
        "received_time_utc": state.get("received_time_utc"),
        "compute_complete_time_utc": iso(t_compute_done),
        "display_time_utc": None,  # 展示前回填（见下）
        "event_delay_sec": state.get("event_delay_sec"),
        "event_delay_note": state.get("event_delay_note"),
        "period": state.get("period"), "clock": state.get("clock"),
        "sec_remain_actual": state.get("sec_remain_actual"),
        "node_target_sec_remain": NODE_SEC[node],
        "node_late_sec": state.get("node_late_sec"),
        "home_score": state["home_score"], "away_score": state["away_score"],
        "diff": base_feats["diff"], "poss_home": base_feats["poss_home"],
        "elo_home": state["elo_home"], "elo_away": state["elo_away"],
        "elo_diff": base_feats["elo_diff"],
        "elo_as_of": state.get("elo_as_of"),
        "lineup": state.get("lineup"),
        "lineup_missing_reason": state.get("lineup_missing_reason"),
        "starters": state.get("starters"),
        "models": models,
        "p_home": p_home, "p_away": 1 - p_home, "confidence": conf,
        "predicted_winner": winner, "grade": grade_of(conf),
        "trigger_rule": (f"{rule['label']}: {','.join(rule['nodes'])} 节点 "
                         f"conf>={rule['threshold']:.2f} 每日<={rule['cap']}"),
        "first_formal": rtype == "formal",
        "overlap_formal": bool(rule["stream"] == "observe"
                               and (gid, mode.replace("_U", "")) in log.formal),
        "data_integrity": state.get("data_integrity", {}),
        "degraded": bool(degraded_reasons), "degraded_reasons": degraded_reasons,
        "data_anomaly": state.get("data_anomaly"),
        "lineup_complete": lineup_complete,
        "http": state.get("http"),
    }
    zh = None
    if rtype in ("formal", "parallel"):
        rec["display_time_utc"] = iso(now_utc())
        zh = zh_block(rec)
    if dry_run:
        return rec, zh
    return log.append(rec), zh


# 球队中文全称（2026-12-22 用户要求：写中文、不要英文简写）。
# 仅用于展示层；日志记录与哈希链仍存原始简写，口径不变。
# 简写覆盖 ESPN 与历史数据两种口径（如 GS/GSW、NO/NOP、UTAH/UTA）。
TEAM_ZH = {
    "ATL": "亚特兰大老鹰", "BOS": "波士顿凯尔特人",
    "BKN": "布鲁克林篮网", "BRK": "布鲁克林篮网",
    "CHA": "夏洛特黄蜂", "CHO": "夏洛特黄蜂",
    "CHI": "芝加哥公牛", "CLE": "克利夫兰骑士",
    "DAL": "达拉斯独行侠", "DEN": "丹佛掘金", "DET": "底特律活塞",
    "GS": "金州勇士", "GSW": "金州勇士", "HOU": "休斯顿火箭",
    "IND": "印第安纳步行者", "LAC": "洛杉矶快船", "LAL": "洛杉矶湖人",
    "MEM": "孟菲斯灰熊", "MIA": "迈阿密热火", "MIL": "密尔沃基雄鹿",
    "MIN": "明尼苏达森林狼", "NO": "新奥尔良鹈鹕", "NOP": "新奥尔良鹈鹕",
    "NY": "纽约尼克斯", "NYK": "纽约尼克斯", "OKC": "俄克拉荷马城雷霆",
    "ORL": "奥兰多魔术", "PHI": "费城76人",
    "PHX": "菲尼克斯太阳", "PHO": "菲尼克斯太阳",
    "POR": "波特兰开拓者", "SAC": "萨克拉门托国王",
    "SA": "圣安东尼奥马刺", "SAS": "圣安东尼奥马刺",
    "TOR": "多伦多猛龙", "UTA": "犹他爵士", "UTAH": "犹他爵士",
    "WAS": "华盛顿奇才", "WSH": "华盛顿奇才",
}


def team_zh(abbr):
    return TEAM_ZH.get(str(abbr).strip().upper(), abbr)


def zh_block(rec):
    """中文输出（规格字段）。"""
    hist = HISTORY[rec["mode"]]
    lead = rec["diff"] if rec["predicted_winner"] == rec["home"] else -rec["diff"]
    delay = ("测不到（无事件时间戳或非进行中）" if rec["event_delay_sec"] is None
             else f"{rec['event_delay_sec']:.0f}秒（接收-事件，含停表）")
    basis = (f"分差{rec['diff']:+.0f}（主队视角）、剩余{NODE_SEC[rec['node']]/60:.0f}分钟、"
             f"Elo差{rec['elo_diff']:+.0f}、球权"
             f"{'主队' if rec['poss_home']==1 else '客队' if rec['poss_home']==-1 else '未知'}")
    lineup_note = ("回放存档特征" if rec["source"] == "replay"
                   else "阵容模型实时未部署")
    if rec["node"] == "pregame":
        basis = f"赛前Elo差{rec['elo_diff']:+.0f}（含主场因素由模型吸收）"
        risk = f"核心缺阵/首发临场变动（{lineup_note}）"
    elif rec["mode"] == "B":
        risk = f"下半场三分手感回归/核心犯规麻烦/轮换阵容实力差（{lineup_note}）"
    else:
        risk = "末节连续三分+罚球战术/核心犯规离场；历史同类爆冷率约"
        risk += f"{(1-hist['acc'])*100:.1f}%"
    if rec["degraded"]:
        risk += f"；本次降级：{'、'.join(rec['degraded_reasons'])}"
    title = "NBA高置信度预测" if rec["type"] == "formal" else "NBA对照记录（非正式）"
    return (
        f"【{title} {rec['grade']}】{rec['mode_label']}\n"
        f"比赛：{team_zh(rec['home'])}（主） vs {team_zh(rec['away'])}（客）\n"
        f"预测胜方：{team_zh(rec['predicted_winner'])}\n"
        f"独立胜率：{rec['confidence']*100:.1f}%"
        f"（主队{rec['p_home']*100:.1f}% / 客队{rec['p_away']*100:.1f}%，M1前向模型）\n"
        f"比分：{team_zh(rec['home'])} {rec['home_score']} - {rec['away_score']} {team_zh(rec['away'])}\n"
        f"节次：{rec['node_zh']}\n"
        f"剩余时间：{NODE_SEC[rec['node']]/60:.0f}分钟（节点口径）\n"
        f"领先分差：预测胜方领先{lead:+.0f}分\n"
        f"数据更新时间：{rec['beijing_time']}\n"
        f"数据延迟：{delay}\n"
        f"主要依据：{basis}\n"
        f"最大爆冷风险：{risk}\n"
        f"同类历史样本：第七轮{hist['desc']} n={hist['n']}，命中率{hist['acc']*100:.1f}%"
        f"（滚动样本外，非未来保证）\n"
        f"完整阵容模型："
        f"{'是（回放存档特征，非实时）' if rec['lineup_complete'] and rec['source']=='replay' else '是' if rec['lineup_complete'] else '否（阵容模型实时未部署，主模型为M1）'}\n"
        f"首次正式预测：{'是' if rec['first_formal'] else '否（对照流）'}\n"
    )


# ---------------------------------------------------------------- Elo 状态
def init_elo_state(force=False):
    """以 results/round4_elo_current.csv（截至 2026-12-21，434 场）为起点建状态文件。"""
    if ELO_STATE_PATH.exists() and not force:
        return json.loads(ELO_STATE_PATH.read_text())
    elo, as_of = {}, None
    with open(RES / "round4_elo_current.csv", newline="") as f:
        for row in csv.DictReader(f):
            elo[row["team_abbr"]] = float(row["elo_current"])
            as_of = row["data_as_of_game_date"]
    state = {"season": "2026-27", "as_of_slate_date": as_of,
             "source": "results/round4_elo_current.csv (434 games through 2026-12-21)",
             "formula": "exp_home=1/(1+10^(-((elo_home+100)-elo_away)/400)); "
                        "delta=20*(home_win-exp_home); 季初 elo=0.75*elo+0.25*1500",
             "elo": elo, "processed_game_ids": [], "history": []}
    FORWARD.mkdir(exist_ok=True)
    ELO_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2))
    return state


def save_elo_state(state):
    FORWARD.mkdir(exist_ok=True)
    tmp = ELO_STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
    tmp.replace(ELO_STATE_PATH)


def elo_update_games(state, games):
    """games: [{game_id, slate_date_et, tip_time_utc, home, away, home_win}]，
    只处理 slate_date > as_of 且未处理过的，按开球时间顺序增量滚动。
    公式与 round7_A_rebuild.py 第 292-305 行逐字一致（K=20/HFA=100/回归0.75）。"""
    done = set(state["processed_game_ids"])
    todo = [g for g in games
            if str(g["game_id"]) not in done
            and g["slate_date_et"] > state["as_of_slate_date"]]
    todo.sort(key=lambda g: (g["tip_time_utc"] or "", str(g["game_id"])))
    applied = []
    for g in todo:
        season = season_label(parse_iso(g["tip_time_utc"]).astimezone(ET))
        if season != state["season"]:
            state["elo"] = {t: ELO_REGRESS_KEEP * v + 0.25 * 1500
                            for t, v in state["elo"].items()}
            state["history"].append({"event": "season_regression",
                                     "from": state["season"], "to": season,
                                     "at": iso(now_utc())})
            state["season"] = season
        eh = state["elo"].get(g["home"], 1500.0)
        ea = state["elo"].get(g["away"], 1500.0)
        exp_h = 1 / (1 + 10 ** (-((eh + ELO_HFA) - ea) / 400))
        delta = ELO_K * (g["home_win"] - exp_h)
        state["elo"][g["home"]] = eh + delta
        state["elo"][g["away"]] = ea - delta
        state["processed_game_ids"].append(str(g["game_id"]))
        if g["slate_date_et"] > state["as_of_slate_date"]:
            state["as_of_slate_date"] = g["slate_date_et"]
        applied.append({**g, "elo_home_before": eh, "elo_away_before": ea,
                        "delta": delta})
    if applied:
        state["history"].append({"event": "elo_update", "n": len(applied),
                                 "as_of_slate_date": state["as_of_slate_date"],
                                 "at": iso(now_utc())})
        save_elo_state(state)
    return applied


# ---------------------------------------------------------------- ESPN 解析（白名单）
def parse_espn_event(ev):
    """只取白名单字段：id/date/season/competitions.status/competitors/situation。"""
    comp = ev["competitions"][0]
    st = comp["status"]
    teams = {}
    for c in comp["competitors"]:
        teams[c["homeAway"]] = {"abbr": c["team"]["abbreviation"],
                                "id": str(c["team"]["id"]),
                                "score": int(c.get("score") or 0)}
    sit = comp.get("situation") or {}
    last_play = sit.get("lastPlay") or {}
    tip = parse_iso(ev["date"])
    return {
        "game_id": str(ev["id"]), "tip_time_utc": iso(tip),
        "slate_date_et": tip.astimezone(ET).strftime("%Y-%m-%d"),
        "season_type": (ev.get("season") or {}).get("type"),
        "state": st["type"]["state"],           # pre / in / post
        "completed": bool(st["type"].get("completed")),
        "detail": st["type"].get("detail"),
        "period": st.get("period"), "clock": st.get("displayClock"),
        "home": teams["home"]["abbr"], "away": teams["away"]["abbr"],
        "home_id": teams["home"]["id"], "away_id": teams["away"]["id"],
        "home_score": teams["home"]["score"], "away_score": teams["away"]["score"],
        "possession_team_id": (str(sit["possession"]) if sit.get("possession") else None),
        "last_play_text": last_play.get("text"),
        "last_play_wallclock": last_play.get("wallclock"),
    }


def fetch_scoreboard(date_et):
    """date_et: 'YYYYMMDD'（美东）。返回 (events, meta)。"""
    data, meta = fetch_json(f"{ESPN}/scoreboard?dates={date_et}")
    return [parse_espn_event(ev) for ev in data.get("events", [])], meta


def clock_to_sec(clock):
    if clock is None:
        return None
    s = str(clock).strip()
    try:
        if ":" in s:
            m, sec = s.split(":")
            return int(m) * 60 + float(sec)
        return float(s)
    except ValueError:
        return None


def sec_remain_actual(period, clock):
    cs = clock_to_sec(clock)
    if period is None or cs is None or period == 0:
        return None
    if period <= 4:
        return (4 - period) * 720 + cs
    return -cs  # 加时：负值表示已过常规时间


def fetch_summary_state(game_id):
    """summary 白名单：plays（比分/节次/时钟/wallclock/换人）+ boxscore 首发。
    场上五人 = 首发 + 换人事件流重建；任一队 !=5 人则返回 lineup=None+原因。"""
    data, meta = fetch_json(f"{ESPN}/summary?event={game_id}")
    plays = data.get("plays") or []
    last = plays[-1] if plays else {}
    id2name, id2team, starters, starter_ids = {}, {}, {}, {}
    for tb in (data.get("boxscore") or {}).get("players", []):
        abbr = tb["team"]["abbreviation"]
        tid = str(tb["team"]["id"])
        starters[abbr], starter_ids[abbr] = [], []
        for grp in tb.get("statistics", []):
            for ath in grp.get("athletes", []):
                aid = str(ath["athlete"]["id"])
                id2name[aid] = ath["athlete"]["displayName"]
                id2team[aid] = abbr
                if ath.get("starter"):
                    starters[abbr].append(ath["athlete"]["displayName"])
                    starter_ids[abbr].append(aid)
    lineup, lineup_reason = None, None
    if len(starters) == 2 and all(len(v) == 5 for v in starter_ids.values()):
        court = {t: set(ids) for t, ids in starter_ids.items()}
        ok = True
        for p in plays:
            if "substitution" not in (p.get("type", {}).get("text", "").lower()):
                continue
            parts = p.get("participants") or []
            if len(parts) < 2:
                ok = False
                break
            pin = str(parts[0]["athlete"]["id"])
            pout = str(parts[1]["athlete"]["id"])
            team = id2team.get(pin)
            if team not in court or pout not in court[team]:
                ok = False
                break
            court[team].discard(pout)
            court[team].add(pin)
        if ok and all(len(v) == 5 for v in court.values()):
            lineup = {t: sorted(id2name[i] for i in ids) for t, ids in court.items()}
        else:
            lineup_reason = "换人事件流重建失败（participants 缺失或与首发不一致）"
    else:
        lineup_reason = "boxscore 首发不可得或不齐（比赛未开始/源未发布）"
    subs = sum(1 for p in plays
               if "substitution" in (p.get("type", {}).get("text", "").lower()))
    return {
        "meta": meta, "n_plays": len(plays), "n_substitutions": subs,
        "last_period": (last.get("period") or {}).get("number"),
        "last_clock": (last.get("clock") or {}).get("displayValue"),
        "last_home_score": last.get("homeScore"), "last_away_score": last.get("awayScore"),
        "last_wallclock": last.get("wallclock"),
        "starters": starters or None, "lineup": lineup,
        "lineup_missing_reason": lineup_reason,
    }


# ---------------------------------------------------------------- probe
def cmd_probe(args):
    """实测各数据源：HTTP 状态/延迟/字段可用性。严格区分五种时间：
    事件时间（源内 wallclock）/ 源发布时间（HTTP Date 头仅为响应生成时刻，
    非数据发布时刻；无 Last-Modified 则标测不到）/ 本地接收 / 计算完成 / 展示。
    HTTP 往返延迟 != 事件延迟，不冒充。"""
    t_start = now_utc()
    report = {"probe_time_beijing": bj_str(t_start), "sources": []}
    today_et = t_start.astimezone(ET)
    sb_events = []
    for label, d in [("today_et", today_et), ("yesterday_et", today_et - timedelta(days=1))]:
        entry = {"source": f"ESPN scoreboard ({label} {d:%Y-%m-%d} ET)"}
        try:
            events, meta = fetch_scoreboard(f"{d:%Y%m%d}")
            entry.update(meta)
            entry["n_events"] = len(events)
            entry["states"] = {s: sum(1 for e in events if e["state"] == s)
                               for s in ("pre", "in", "post")}
            entry["fields"] = {
                "比分": all(e["home_score"] is not None for e in events),
                "节次": any(e["period"] for e in events),
                "时钟": any(e["clock"] for e in events),
                "球权(situation.possession)": any(e["possession_team_id"] for e in events),
                "lastPlay文本": any(e["last_play_text"] for e in events),
                "lastPlay wallclock": any(e["last_play_wallclock"] for e in events),
                "首发/换人": "scoreboard 无，需 summary",
            }
            entry["source_published_time"] = (
                "测不到（无 Last-Modified；Date 头只是响应生成时刻）"
                if not meta.get("last_modified") else meta["last_modified"])
            sb_events += events
        except FetchError as e:
            entry.update(e.meta)
        report["sources"].append(entry)
    # summary：优先进行中，其次最近完赛一场（验证字段结构）
    cand = next((e for e in sb_events if e["state"] == "in"), None) or \
        next((e for e in sb_events if e["state"] == "post"), None)
    if cand:
        entry = {"source": f"ESPN summary (event={cand['game_id']} {cand['away']}@{cand['home']} "
                           f"state={cand['state']})"}
        try:
            s = fetch_summary_state(cand["game_id"])
            entry.update(s["meta"])
            recv = parse_iso(s["meta"]["body_complete_time"])
            wc = parse_iso(s["last_wallclock"])
            entry["fields"] = {
                "plays数": s["n_plays"], "换人事件数": s["n_substitutions"],
                "最后事件比分": [s["last_home_score"], s["last_away_score"]],
                "最后事件节次/时钟": [s["last_period"], s["last_clock"]],
                "事件wallclock": s["last_wallclock"],
                "首发": s["starters"],
                "场上五人重建": s["lineup"] or f"失败：{s['lineup_missing_reason']}",
            }
            if wc and cand["state"] == "in":
                entry["event_delay_sec"] = round((recv - wc).total_seconds(), 1)
                entry["event_delay_note"] = "接收-最后事件wallclock，含停表/暂停，非纯传输延迟"
            else:
                entry["event_delay_sec"] = None
                entry["event_delay_note"] = ("测不到：无进行中比赛，完赛场次的 "
                                             "接收-wallclock 是距终场时长，不是数据延迟")
        except FetchError as e:
            entry.update(e.meta)
        report["sources"].append(entry)
    # NBA CDN
    entry = {"source": "NBA CDN todaysScoreboard_00"}
    try:
        data, meta = fetch_json(NBA_CDN)
        entry.update(meta)
        sb = data.get("scoreboard", {})
        entry["meta_time"] = (data.get("meta") or {}).get("time")
        entry["game_date"] = sb.get("gameDate")
        entry["n_games"] = len(sb.get("games", []))
        entry["fields"] = "比分/节次/时钟/球权(possession)在 games[] 内（本次结构核对）"
    except FetchError as e:
        entry.update(e.meta)
        entry["fields"] = "不可用（见 http_status）"
    report["sources"].append(entry)
    # ESPN standings（备用源：仅验证连通性，不作模型输入）
    entry = {"source": "ESPN standings (备用连通性)"}
    try:
        data, meta = fetch_json(
            "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings")
        entry.update(meta)
        entry["children"] = len(data.get("children", []))
    except FetchError as e:
        entry.update(e.meta)
    report["sources"].append(entry)
    # balldontlie 公开接口
    entry = {"source": "balldontlie /v1/games (公开接口)"}
    try:
        data, meta = fetch_json(BALLDONTLIE)
        entry.update(meta)
        entry["n"] = len(data.get("data", []))
    except FetchError as e:
        entry.update(e.meta)
        entry["fields"] = "不可用（见 http_status；现需 API key，本项目不付费不注册）"
    report["sources"].append(entry)

    report["compute_complete_time"] = iso(now_utc())
    report["display_time_beijing"] = bj_str(now_utc())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


# ---------------------------------------------------------------- poll
def node_for_event(ev, log):
    """判定一场比赛当前应评估的节点列表 [(mode,node,missed)]。
    规则：节点窗口 = sec_remain_actual ∈ [target-90, target] 首次观察；
    已越过窗口且未评估 => missed（只记一次）。pregame 在开赛前窗口内评估。"""
    out = []
    gid = ev["game_id"]
    if ev["season_type"] != 2:
        return out  # 只做常规赛（与历史样本口径一致），季前/季后赛不评估
    sec = sec_remain_actual(ev["period"], ev["clock"])
    tip = parse_iso(ev["tip_time_utc"])
    mins_to_tip = (tip - now_utc()).total_seconds() / 60 if tip else None
    # A pregame（正式版先于观察版 A_U，保证 overlap 标注正确）
    for _am in ("A", "A_U"):
        if (gid, _am, "pregame") not in log.evaluated:
            if ev["state"] == "pre" and mins_to_tip is not None \
                    and mins_to_tip <= PREGAME_EVAL_WINDOW_MIN:
                out.append((_am, "pregame", False))
            elif ev["state"] in ("in", "post"):
                out.append((_am, "pregame", True))  # 首次看到已开赛：错过赛前节点
    # B / C / C97 / 观察版 B_U C_U（正式先于观察；进行中或刚完赛时补记 missed）
    for mode in ("B", "C", "C97", "B_U", "C_U"):
        for node in RULES[mode]["nodes"]:
            if (gid, mode, node) in log.evaluated:
                continue
            target = NODE_SEC[node]
            if ev["state"] == "in" and sec is not None:
                if target - NODE_TOLERANCE_SEC <= sec <= target:
                    out.append((mode, node, False))
                elif sec < target - NODE_TOLERANCE_SEC:
                    # C 的 Q3_end 错过但 Q4_6min 未到：仍记 missed 后继续等下一节点
                    out.append((mode, node, True))
            elif ev["state"] == "post":
                out.append((mode, node, True))
    return out


def build_live_state(ev, node, missed, elo_state, meta, summary_cache):
    sec = sec_remain_actual(ev["period"], ev["clock"])
    poss = 0
    if ev["possession_team_id"]:
        poss = 1 if ev["possession_team_id"] == ev["home_id"] else -1
    # 节点触发时拉 summary 补首发/场上五人/事件时间（missed 不拉，省请求）
    lineup = starters = None
    lineup_reason = "未拉取 summary"
    event_time = ev["last_play_wallclock"]
    http = {"scoreboard": {k: meta.get(k) for k in
                           ("http_status", "elapsed_s", "bytes", "date_header",
                            "cache_control")}}
    if not missed and node != "pregame" and ev["state"] == "in":
        if ev["game_id"] not in summary_cache:
            try:
                summary_cache[ev["game_id"]] = fetch_summary_state(ev["game_id"])
            except FetchError as e:
                summary_cache[ev["game_id"]] = {"error": e.meta}
        s = summary_cache[ev["game_id"]]
        if "error" not in s:
            lineup, starters = s["lineup"], s["starters"]
            lineup_reason = s["lineup_missing_reason"]
            event_time = s["last_wallclock"] or event_time
            http["summary"] = {k: s["meta"].get(k) for k in
                               ("http_status", "elapsed_s", "bytes")}
        else:
            lineup_reason = f"summary 拉取失败：{s['error'].get('error')}"
    elif node == "pregame":
        lineup_reason = "赛前首发未发布/未拉取（阵容模型实时未部署）"
    recv = parse_iso(meta["body_complete_time"])
    wc = parse_iso(event_time)
    if wc and ev["state"] == "in" and not missed:
        delay = round((recv - wc).total_seconds(), 1)
        delay_note = "接收-最后事件wallclock，含停表/暂停，非纯传输延迟"
    else:
        delay, delay_note = None, "测不到（无事件 wallclock 或非进行中节点）"
    elo_home = elo_state["elo"].get(ev["home"])
    elo_away = elo_state["elo"].get(ev["away"])
    degraded = []
    data_anomaly = None
    if elo_home is None or elo_away is None:
        degraded.append("Elo缺失回退1500")
        data_anomaly = "Elo缺失（队名未在状态文件中）"
        elo_home = elo_home if elo_home is not None else 1500.0
        elo_away = elo_away if elo_away is not None else 1500.0
    return {
        "game_id": ev["game_id"], "slate_date_et": ev["slate_date_et"],
        "home": ev["home"], "away": ev["away"], "tip_time_utc": ev["tip_time_utc"],
        "node": node, "period": ev["period"], "clock": ev["clock"],
        "sec_remain_actual": sec,
        "node_late_sec": (NODE_SEC[node] - sec) if (sec is not None and not missed
                                                    and node != "pregame") else None,
        "home_score": ev["home_score"] if node != "pregame" else 0,
        "away_score": ev["away_score"] if node != "pregame" else 0,
        "poss_home": poss if node != "pregame" else 0,
        "elo_home": elo_home, "elo_away": elo_away,
        "elo_as_of": elo_state["as_of_slate_date"],
        "lineup": lineup, "lineup_missing_reason": lineup_reason,
        "starters": starters,
        "event_time_utc": event_time,
        "source_published_time": None,
        "received_time_utc": meta["body_complete_time"],
        "event_delay_sec": delay, "event_delay_note": delay_note,
        "missed_window": missed, "degraded_reasons": degraded,
        "data_anomaly": data_anomaly,
        "data_integrity": {"score": True, "clock": sec is not None or node == "pregame",
                           "possession": poss != 0, "elo": not degraded,
                           "lineup": lineup is not None,
                           "starters": starters is not None},
        "http": http,
    }


def cmd_poll(args):
    """一次性轮询：拉美东今日+昨日 scoreboard，逐场判定节点并评估。
    调度（每分钟等）由外部负责；本命令本身不循环、不建定时任务。"""
    params = load_params()
    elo_state = init_elo_state()
    log = Log(args.log)
    ok, msg = log.verify_chain()
    if not ok:
        sys.exit(f"日志哈希链校验失败，拒绝追加：{msg}")
    today_et = now_utc().astimezone(ET)
    events, metas = [], {}
    for d in (today_et, today_et - timedelta(days=1)):
        evs, meta = fetch_scoreboard(f"{d:%Y%m%d}")
        metas[f"{d:%Y-%m-%d}"] = meta
        events += evs
    # 去重 + 按开球排序（同批评估顺序=开球顺序，限额先到先得口径一致）
    seen, uniq = set(), []
    for ev in sorted(events, key=lambda e: e["tip_time_utc"]):
        if ev["game_id"] not in seen:
            seen.add(ev["game_id"])
            uniq.append(ev)
    summary_cache, outputs, n_eval = {}, [], 0
    seen_games = {g for (g, _, _) in log.evaluated}
    for ev in uniq:
        # 已完赛且从未被观察过的比赛（部署前场次）不记 missed，避免污染前向记录；
        # 被观察过的比赛完赛后补记未评估节点的 missed。
        if ev["state"] == "post" and ev["game_id"] not in seen_games:
            continue
        meta = metas[ev["slate_date_et"]] if ev["slate_date_et"] in metas \
            else list(metas.values())[0]
        for mode, node, missed in node_for_event(ev, log):
            state = build_live_state(ev, node, missed, elo_state, meta, summary_cache)
            rec, zh = evaluate(state, mode, log, params, source="espn_live",
                               dry_run=args.dry_run)
            if rec is None:
                continue
            n_eval += 1
            outputs.append(f"[{rec['type']}/{rec['decision']}] {ev['away']}@{ev['home']} "
                           f"{mode}/{node} conf={rec['confidence']*100:.1f}% "
                           f"p_home={rec['p_home']*100:.1f}%")
            if zh:
                outputs.append(zh)
    print(f"poll {bj_str(now_utc())}：{len(uniq)} 场比赛，本次评估 {n_eval} 个"
          f"（模式×节点），日志 {args.log}{'（dry-run 未写入）' if args.dry_run else ''}")
    for ev in uniq:
        print(f"  {ev['slate_date_et']} {team_zh(ev['away'])}@{team_zh(ev['home'])} state={ev['state']} "
              f"period={ev['period']} clock={ev['clock']} "
              f"{ev['away_score']}-{ev['home_score']} detail={ev['detail']}")
    print("\n".join(outputs) if outputs else "（无新评估：未到节点窗口或已评估过）")


# ---------------------------------------------------------------- train
def cmd_train(args):
    """训练 forward 部署参数（pandas/sklearn 惰性导入，仅本子命令需要）。
    协议与历史滚动回测同构：train season<2026、Platt 校准 season=2026。
    简单对照模型特征 diff+min_remain，同协议。"""
    if PARAMS_PATH.exists() and not args.force:
        sys.exit(f"{PARAMS_PATH} 已存在，不覆盖（确需重训加 --force）")
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    snap = pd.read_parquet(DATA / "snapshots_round7.parquet")
    train = snap[snap.season < 2026]
    calib = snap[snap.season == 2026]

    def fit(feats, version):
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=1.0, max_iter=1000))
        model.fit(train[feats], train.home_win)
        p_cal = model.predict_proba(calib[feats])[:, 1]
        platt = LogisticRegression(C=1.0, max_iter=1000)
        platt.fit(np.log(np.clip(p_cal, 1e-12, 1 - 1e-12) /
                         (1 - np.clip(p_cal, 1e-12, 1 - 1e-12))).reshape(-1, 1),
                  calib.home_win)
        scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
        return {"version": version, "features": feats,
                "scaler_mean": [float(x) for x in scaler.mean_],
                "scaler_scale": [float(x) for x in scaler.scale_],
                "coef": [float(x) for x in lr.coef_[0]],
                "intercept": float(lr.intercept_[0]),
                "platt": {"a": float(platt.coef_[0][0]),
                          "b": float(platt.intercept_[0]),
                          "formula": "p_cal=sigmoid(a*logit(p_raw)+b)"}}

    m1 = fit(["diff", "min_remain", "poss_home", "elo_diff", "diff_time"],
             "M1_forward(train<2026,Platt2026)")
    simple = fit(["diff", "min_remain"], "simple_diff_time(train<2026,Platt2026)")
    elo_state = init_elo_state()
    params = {
        "version": "round8_forward_params v1",
        "trained_at_beijing": bj_str(now_utc()),
        "protocol": "与历史滚动回测同构：train season<2026（2012-13..2024-25，"
                    "season 为结束年），Platt 校准 season=2026（2025-26）。"
                    "2025-26 季曾在前几轮探索性使用，此处仅作校准集；"
                    "真正未见样本是部署后的未来比赛。全部 17 节点参与训练，"
                    "与 round7_A_rebuild.py 滚动口径一致。",
        "train_obs": int(len(train)), "calib_obs": int(len(calib)),
        "train_games": int(train.game_id.nunique()),
        "calib_games": int(calib.game_id.nunique()),
        "nodes_in_train": sorted(snap.node.unique().tolist()),
        "feature_definitions": {
            "diff": "home_score-away_score", "min_remain": "节点剩余分钟（固定节点值）",
            "poss_home": "+1主/-1客/0未知",
            "elo_diff": "赛前 Elo 差（K=20/HFA=100/季初回归0.75）",
            "diff_time": "diff/sqrt(min_remain+0.5)"},
        "rules_v3": {m: {"nodes": r["nodes"], "threshold": r["threshold"],
                         "cap_per_slate_day": r["cap"], "stream": r["stream"]}
                     for m, r in RULES.items()},
        "history_round7": HISTORY,
        "m1": m1, "simple": simple,
        "elo_initial": {"as_of_slate_date": elo_state["as_of_slate_date"],
                        "season": elo_state["season"], "elo": elo_state["elo"],
                        "state_file": "forward/elo_state.json"},
        "lineup_models": {
            "challenger6": "results/round6_B_challenger_params.json（实时评分未部署）",
            "v2": "results/round7_B_v2_params.json（实时评分未部署）"},
    }
    PARAMS_PATH.write_text(json.dumps(params, ensure_ascii=False, indent=2))
    print(f"已写 {PARAMS_PATH}")
    print(f"train {len(train)} 行/{train.game_id.nunique()} 场，"
          f"calib {len(calib)} 行/{calib.game_id.nunique()} 场")
    for name, m in [("M1", m1), ("simple", simple)]:
        print(name, "coef", dict(zip(m["features"], [round(c, 4) for c in m["coef"]])),
              "intercept", round(m["intercept"], 4),
              "platt", round(m["platt"]["a"], 4), round(m["platt"]["b"], 4))
    # 自检：典型状态概率
    for label, feats in [
            ("赛前 elo_diff=+200", {"diff": 0, "min_remain": 48, "poss_home": 0,
                                    "elo_diff": 200, "diff_time": 0}),
            ("赛前 elo_diff=0", {"diff": 0, "min_remain": 48, "poss_home": 0,
                                 "elo_diff": 0, "diff_time": 0}),
            ("半场领先10", {"diff": 10, "min_remain": 24, "poss_home": 0,
                             "elo_diff": 0, "diff_time": 10 / math.sqrt(24.5)}),
            ("Q4剩6分领先10", {"diff": 10, "min_remain": 6, "poss_home": 0,
                                "elo_diff": 0, "diff_time": 10 / math.sqrt(6.5)})]:
        print(f"  自检 {label}: M1 p_home={predict_linear(m1, feats)*100:.1f}% "
              f"simple={predict_linear(simple, feats)*100:.1f}%")


# ---------------------------------------------------------------- replay
def cmd_replay(args):
    """历史 slate 日回放：用存档快照按 wallclock 时间顺序逐节点评估，
    全流程（触发/限额/哈希链/中文输出）与实时一致。阵容模型用存档特征
    计算并标注 source=replay；不用历史阵容冒充实时。
    拒绝写入正式日志，避免污染前向记录。"""
    if Path(args.log).resolve() == FORMAL_LOG.resolve():
        sys.exit("replay 拒绝写入正式日志 forward/predictions.jsonl，请用临时 --log")
    import pandas as pd
    params = load_params()
    log = Log(args.log)
    snap = pd.read_parquet(DATA / "snapshots_round7.parquet")
    day = snap[snap.game_date.dt.strftime("%Y-%m-%d") == args.date]
    if day.empty:
        sys.exit(f"{args.date} 无比赛（snapshots_round7 覆盖至 2026-04-12）")
    nodes = ["pregame", "halftime", "Q3_end", "Q4_6min"]
    day = day[day.node.isin(nodes)].copy()
    # 阵容存档特征（仅回放）
    def feat_map(path, node_col=True):
        if not Path(path).exists():
            return {}
        d = pd.read_parquet(path)
        d = d[d.game_id.isin(day.game_id.unique())]
        if node_col:
            d = d[d.node.isin(nodes)]
            return {(int(r.game_id), r.node): r._asdict()
                    for r in d.itertuples()}
        return {(int(r.game_id), "pregame"): r._asdict() for r in d.itertuples()}
    chal = feat_map(DATA / "round6_B_features.parquet")
    v2f = feat_map(DATA / "round7_B_features.parquet")
    v2pre = feat_map(DATA / "round7_B_pregame.parquet", node_col=False)
    v2f.update(v2pre)
    # 按事件 wallclock 时间顺序（赛前 wallclock=首个逐回合事件≈开球）
    day = day.sort_values(["wallclock", "game_id"])
    outputs = []
    for r in day.itertuples():
        modes = [m for m, rule in RULES.items() if r.node in rule["nodes"]]
        # C 先于 C97（同节点先判正式，再判对照）
        modes.sort(key=lambda m: list(RULES).index(m))
        for mode in modes:
            lf = {}
            for src in (chal.get((int(r.game_id), r.node)),
                        v2f.get((int(r.game_id), r.node))):
                if src:
                    lf.update({k: float(v) for k, v in src.items()
                               if isinstance(v, (int, float)) and v == v})
            state = {
                "game_id": str(int(r.game_id)), "slate_date_et": args.date,
                "home": r.home_abbrev, "away": r.away_abbrev,
                "tip_time_utc": None, "node": r.node,
                "period": int(r.event_period), "clock": None,
                "sec_remain_actual": float(r.event_sec_remain),
                "node_late_sec": 0.0,
                "home_score": int(r.home_score), "away_score": int(r.away_score),
                "poss_home": int(r.poss_home),
                "elo_home": 1500 + float(r.elo_diff) / 2,
                "elo_away": 1500 - float(r.elo_diff) / 2,
                "elo_as_of": "replay_snapshot_elo_diff",
                "lineup": None,
                "lineup_missing_reason": "回放：场上五人名单未重建，阵容特征来自存档特征表",
                "starters": None,
                "event_time_utc": iso(r.wallclock.to_pydatetime())
                if hasattr(r.wallclock, "to_pydatetime") and str(r.wallclock) != "NaT"
                else None,
                "source_published_time": None, "received_time_utc": iso(now_utc()),
                "event_delay_sec": None,
                "event_delay_note": "回放无数据延迟概念",
                "missed_window": False, "degraded_reasons": [],
                "data_integrity": {"score": True, "clock": True,
                                   "possession": int(r.poss_home) != 0, "elo": True,
                                   "lineup": bool(lf), "starters": False},
                "http": None,
            }
            rec, zh = evaluate(state, mode, log, params, source="replay",
                               lineup_feats=lf or None)
            if rec is None:
                continue
            outputs.append(f"[{rec['type']}/{rec['decision']}] {r.away_abbrev}@"
                           f"{r.home_abbrev} {mode}/{r.node} "
                           f"conf={rec['confidence']*100:.1f}% "
                           f"五模型 p_home=" + ", ".join(
                               f"{k}={'—' if v['p_home'] is None else format(v['p_home']*100,'.1f')+'%'}"
                               for k, v in rec["models"].items()))
            if zh:
                outputs.append(zh)
    print(f"replay slate {args.date}：{day.game_id.nunique()} 场比赛，日志 {args.log}")
    print("\n".join(outputs))
    ok, msg = log.verify_chain()
    print(f"哈希链校验：{'通过' if ok else '失败'}（{msg}）")
    print(f"限额占用：{log.cap_used}")


# ---------------------------------------------------------------- settle
def settle_records(log, finals, source):
    """finals: {game_id: {home,away,home_score,away_score}}。为每个未结算的
    formal/parallel 记录 append settle（首次正式预测本身不可变）。"""
    appended = []
    for (gid, mode), rec in (list(log.formal.items()) + list(log.parallel.items())
                             + list(log.observe.items())):
        stream = rec["stream"]
        if (gid, mode, stream) in log.settled or gid not in finals:
            continue
        f = finals[gid]
        winner = f["home"] if f["home_score"] > f["away_score"] else f["away"]
        srec = {"type": "settle", "source": source, "game_id": gid, "mode": mode,
                "stream": stream, "slate_date_et": rec["slate_date_et"],
                "home": f["home"], "away": f["away"],
                "final_home_score": f["home_score"],
                "final_away_score": f["away_score"],
                "actual_winner": winner,
                "predicted_winner": rec["predicted_winner"],
                "correct": winner == rec["predicted_winner"],
                "confidence": rec["confidence"], "p_home": rec["p_home"],
                "degraded": rec["degraded"], "lineup_complete": rec["lineup_complete"],
                "settled_at_beijing": bj_str(now_utc()),
                "settled_at_utc": iso(now_utc())}
        appended.append(log.append(srec))
    return appended


def cmd_settle(args):
    """赛后结算 + Elo 增量更新。
    --source espn：拉日志涉及 slate 日及 Elo as_of 之后各日 scoreboard 完赛结果。
    --source replay：用存档快照终场比分结算回放日志（不更新 Elo）。"""
    log = Log(args.log)
    ok, msg = log.verify_chain()
    if not ok:
        sys.exit(f"日志哈希链校验失败，拒绝追加：{msg}")
    if args.source == "replay":
        import pandas as pd
        snap = pd.read_parquet(DATA / "snapshots_round7.parquet",
                               columns=["game_id", "home_abbrev", "away_abbrev",
                                        "final_home", "final_away"])
        snap = snap.drop_duplicates("game_id")
        finals = {str(int(r.game_id)): {"home": r.home_abbrev, "away": r.away_abbrev,
                                         "home_score": int(r.final_home),
                                         "away_score": int(r.final_away)}
                  for r in snap.itertuples()}
        appended = settle_records(log, finals, "replay_snapshot")
        print(f"replay 结算 {len(appended)} 条")
        for s in appended:
            print(f"  {team_zh(s['away'])}@{team_zh(s['home'])} {s['mode']} 预测{team_zh(s['predicted_winner'])} "
                  f"实际{team_zh(s['actual_winner'])} {s['final_away_score']}-{s['final_home_score']} "
                  f"{'✓' if s['correct'] else '✗'}")
        return
    # ESPN：需要覆盖的日期 = 未结算 slate 日 ∪ (elo as_of, 今天]
    elo_state = init_elo_state()
    dates = {r["slate_date_et"] for r in log.records
             if r.get("type") in ("formal", "parallel", "observe")
             and (str(r["game_id"]), r["mode"], r["stream"]) not in log.settled}
    d = datetime.strptime(elo_state["as_of_slate_date"], "%Y-%m-%d").date()
    today = now_utc().astimezone(ET).date()
    while d < today:
        d += timedelta(days=1)
        dates.add(d.strftime("%Y-%m-%d"))
    if len(dates) > 60:
        sys.exit(f"待拉取日期 {len(dates)} 天过多，请先人工核对 Elo as_of")
    finals, elo_games = {}, []
    for ds in sorted(dates):
        events, meta = fetch_scoreboard(ds.replace("-", ""))
        for ev in events:
            if ev["season_type"] == 2 and ev["completed"]:
                finals[ev["game_id"]] = {"home": ev["home"], "away": ev["away"],
                                          "home_score": ev["home_score"],
                                          "away_score": ev["away_score"]}
                elo_games.append({"game_id": ev["game_id"],
                                  "slate_date_et": ev["slate_date_et"],
                                  "tip_time_utc": ev["tip_time_utc"],
                                  "home": ev["home"], "away": ev["away"],
                                  "home_win": 1 if ev["home_score"] > ev["away_score"] else 0})
        print(f"  {ds}: {len(events)} 场，完赛常规赛 "
              f"{sum(1 for e in events if e['season_type']==2 and e['completed'])} 场")
    appended = settle_records(log, finals, "espn_scoreboard")
    applied = elo_update_games(elo_state, elo_games)
    print(f"结算 {len(appended)} 条；Elo 增量更新 {len(applied)} 场，"
          f"as_of -> {elo_state['as_of_slate_date']}")
    for s in appended:
        print(f"  {team_zh(s['away'])}@{team_zh(s['home'])} {s['mode']} 预测{team_zh(s['predicted_winner'])} "
              f"实际{team_zh(s['actual_winner'])} {'✓' if s['correct'] else '✗'}")


# ---------------------------------------------------------------- report
def _stats(records, settles):
    """records: formal/parallel 记录；settles: {(gid,mode,stream): settle}"""
    rows = []
    for r in records:
        s = settles.get((str(r["game_id"]), r["mode"], r["stream"]))
        rows.append((r, s))
    settled = [(r, s) for r, s in rows if s]
    n, k = len(settled), sum(1 for _, s in settled if s["correct"])
    lo, hi = wilson(k, n)
    brier = (sum((r["p_home"] - (1 if s["actual_winner"] == r["home"] else 0)) ** 2
                 for r, s in settled) / n) if n else None
    return {"n_triggered": len(rows), "n_settled": n, "correct": k,
            "accuracy": (k / n if n else None), "wilson95": [lo, hi],
            "mean_conf": (sum(r["confidence"] for r, _ in settled) / n if n else None),
            "brier": brier}


def cmd_report(args):
    log = Log(args.log)
    ok, msg = log.verify_chain()
    settles = {(str(r["game_id"]), r["mode"], r["stream"]): r
               for r in log.records if r.get("type") == "settle"}
    formal = [r for r in log.records if r.get("type") == "formal"]
    parallel = [r for r in log.records if r.get("type") == "parallel"]
    out = {"log": args.log, "hash_chain": {"ok": ok, "detail": msg},
           "counts": {t: sum(1 for r in log.records if r.get("type") == t)
                      for t in ("formal", "parallel", "update", "eval", "settle")},
           "missed_windows": sum(1 for r in log.records
                                 if r.get("decision") == "missed_window"),
           "cap_exhausted": sum(1 for r in log.records
                                if r.get("decision") == "cap_exhausted"),
           "by_mode": {}, "by_node": {}, "by_grade": {}}
    for mode in ("A", "B", "C"):
        out["by_mode"][mode] = _stats([r for r in formal if r["mode"] == mode], settles)
    out["by_mode"]["C97_parallel"] = _stats(parallel, settles)
    observe = [r for r in log.records if r.get("type") == "observe"]
    out["observe_unlimited"] = {
        m: _stats([r for r in observe if r["mode"] == m], settles)
        for m in ("A_U", "B_U", "C_U")}
    out["observe_unlimited"]["all"] = _stats(observe, settles)
    out["observe_unlimited"]["extra_beyond_formal"] = _stats(
        [r for r in observe if not r.get("overlap_formal")], settles)
    out["counts"]["observe"] = len(observe)
    for node in NODE_SEC:
        out["by_node"][node] = _stats([r for r in formal if r["node"] == node], settles)
    for g in sorted({r["grade"] for r in formal}):
        out["by_grade"][g] = _stats([r for r in formal if r["grade"] == g], settles)
    # 去重整体：每场只取首次正式预测（跨模式）
    first_by_game = {}
    for r in formal:  # 日志顺序即时间顺序
        first_by_game.setdefault(str(r["game_id"]), r)
    out["dedup_overall_first_per_game"] = _stats(list(first_by_game.values()), settles)
    out["degraded"] = _stats([r for r in formal if r["degraded"]], settles)
    out["non_degraded"] = _stats([r for r in formal if not r["degraded"]], settles)
    out["lineup_complete"] = _stats([r for r in formal if r["lineup_complete"]], settles)
    out["lineup_incomplete"] = _stats(
        [r for r in formal if not r["lineup_complete"]], settles)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description="NBA V3.0 前向验证程序")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train", help="训练 forward 参数 + 初始化 Elo 状态")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("probe", help="数据源探针（真实网络请求）")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_probe)
    p = sub.add_parser("poll", help="一次性轮询当日比赛并评估节点")
    p.add_argument("--log", default=str(FORMAL_LOG))
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_poll)
    p = sub.add_parser("replay", help="历史 slate 日回放（临时日志）")
    p.add_argument("--date", required=True, help="YYYY-MM-DD（快照 game_date）")
    p.add_argument("--log", required=True)
    p.set_defaults(fn=cmd_replay)
    p = sub.add_parser("settle", help="赛后结算 + Elo 增量更新")
    p.add_argument("--log", default=str(FORMAL_LOG))
    p.add_argument("--source", choices=["espn", "replay"], default="espn")
    p.set_defaults(fn=cmd_settle)
    p = sub.add_parser("report", help="按模式/阶段统计 + 哈希链校验")
    p.add_argument("--log", default=str(FORMAL_LOG))
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
