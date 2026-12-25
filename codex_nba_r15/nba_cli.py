#!/usr/bin/env python3
"""
NBA 独立胜率预测系统 V3.0 — 运维与监测统一 CLI
严格复用 /workspace/nba_v3/runtime/round8_forward.py（不改模型、不改参数、不改冻结规则、不改哈希链日志）。
所有时间戳底层存 UTC，对外展示统一北京时间（Asia/Shanghai）。
"""
import argparse
import fcntl
import json
import os
import shutil
import sqlite3
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parent)  # 副本：可用环境变量 NBA_V3_BASE 覆盖
RUNTIME = BASE / "runtime"
DATA_DIR = BASE / "data"
DB_PATH = DATA_DIR / "nba_v3.db"
OUTBOX_PENDING = BASE / "outbox" / "pending"
OUTBOX_SENT = BASE / "outbox" / "sent"
LOGS_DIR = BASE / "logs"
LOCK_PATH = RUNTIME / "forward" / "poll.lock"
PUSHED_SEQS_PATH = RUNTIME / "forward" / "pushed_seqs.json"
DAEMON_PID_PATH = BASE / "logs" / "daemon.pid"
WATCHDOG_PID_PATH = BASE / "logs" / "watchdog.pid"
TRIAL_START_BJ = "2026-12-24"
TRIAL_END_BJ = "2026-12-30"

sys.path.insert(0, str(RUNTIME))
import round8_forward as F
import r15_engine as R15
import ops_hardening as OPS  # 运维增强（统计口径/独立第二数据源/节点轮询间隔），不触碰冻结模型与日志


# 2026-12-24 pollfix：带超时的 poll.lock 获取 + 全局 socket 超时 + 单次 poll 进程内墙上时钟看门狗。
import socket as _socket
import threading as _threading

_socket.setdefaulttimeout(15)  # 任何未显式设置超时的 socket 操作最多 15s
LOCK_WAIT_S = 20.0
POLL_SELF_BUDGET_S = 55.0  # 仅 poll_once：墙上时钟超过即退出（daemon 60s 预算之前的进程内兜底）


def acquire_poll_lock(lf, wait_s=LOCK_WAIT_S):
    deadline = time.time() + wait_s
    while True:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.time() >= deadline:
                raise TimeoutError(f"poll.lock 等待超过 {wait_s:.0f}s，放弃本次（下次轮询重试）")
            time.sleep(0.25)


def _start_self_watchdog(budget_s=POLL_SELF_BUDGET_S):
    t0 = time.time()

    def _run():
        while True:
            if time.time() - t0 > budget_s:
                try:
                    with open(LOGS_DIR / "daemon.log", "a", encoding="utf-8") as f:
                        ts = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S CST")
                        f.write(f"[{ts}] poll_once SELF_BUDGET_EXCEEDED {time.time() - t0:.1f}s wall, exiting pid={os.getpid()}\n")
                except Exception:
                    pass
                os._exit(75)
            time.sleep(0.5)

    _threading.Thread(target=_run, daemon=True).start()


BJ = ZoneInfo("Asia/Shanghai")
ET = ZoneInfo("America/New_York")
UTC = timezone.utc

HIST_ACC = {
    "A": "84.22%（3赛季滚动验证日限额模拟 n=729，仅供研究参考，非未来保证）",
    "B": "96.62%（3赛季滚动验证日限额模拟 n=562，仅供研究参考，非未来保证）",
    "C": "99.55%（3赛季滚动验证日限额模拟 n=1123，仅供研究参考，非未来保证）",
}

HEADER_MAP = {
    "A": "🏀【NBA A级赛前精选预测】",
    "B": "🏀【NBA S级半场精选预测】",
    "C": "🏀【NBA S+级高置信预测】",
}


def ensure_dirs():
    for d in (DATA_DIR, OUTBOX_PENDING, OUTBOX_SENT, LOGS_DIR, RUNTIME / "forward"):
        d.mkdir(parents=True, exist_ok=True)


def get_db():
    ensure_dirs()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS poll_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_utc TEXT NOT NULL,
            games_total INTEGER,
            games_live INTEGER,
            new_formal INTEGER,
            conflicts INTEGER,
            elapsed_s REAL,
            note TEXT
        );
        CREATE TABLE IF NOT EXISTS cross_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            checked_utc TEXT NOT NULL,
            game_id TEXT NOT NULL,
            primary_source TEXT,
            secondary_source TEXT,
            primary_score TEXT,
            secondary_score TEXT,
            primary_period INTEGER,
            secondary_period INTEGER,
            status TEXT NOT NULL,
            reason TEXT
        );
        CREATE TABLE IF NOT EXISTS predictions_mirror (
            seq INTEGER PRIMARY KEY,
            type TEXT,
            decision TEXT,
            stream TEXT,
            mode TEXT,
            node TEXT,
            game_id TEXT,
            slate_date_et TEXT,
            home TEXT,
            away TEXT,
            home_score INTEGER,
            away_score INTEGER,
            predicted_winner TEXT,
            confidence REAL,
            p_home REAL,
            event_time_utc TEXT,
            source_published_time TEXT,
            received_time_utc TEXT,
            compute_complete_time_utc TEXT,
            message_sent_time_utc TEXT,
            push_delay_s REAL,
            data_anomaly TEXT,
            raw_json TEXT
        );
        CREATE TABLE IF NOT EXISTS schedule_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            captured_utc TEXT NOT NULL,
            slate_date_et TEXT NOT NULL,
            games_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS kv_state (
            k TEXT PRIMARY KEY,
            v TEXT NOT NULL,
            updated_utc TEXT NOT NULL
        );
    """)
    conn.commit()
    return conn


def kv_get(conn, k, default=None):
    row = conn.execute("SELECT v FROM kv_state WHERE k=?", (k,)).fetchone()
    return row["v"] if row else default


def kv_set(conn, k, v):
    conn.execute(
        "INSERT INTO kv_state(k,v,updated_utc) VALUES(?,?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v, updated_utc=excluded.updated_utc",
        (k, str(v), F.iso(F.now_utc())),
    )
    conn.commit()


def fetch_secondary_espn_cdn(date_yyyymmdd):
    """次级校验源：ESPN cdn.espn.com/core/nba/scoreboard?xhr=1（独立CDN镜像；纯比分/节次白名单，绝不读取赔率字段）。"""
    url = f"https://cdn.espn.com/core/nba/scoreboard?xhr=1&dates={date_yyyymmdd}"
    req = urllib.request.Request(url, headers=F.UA)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = json.loads(r.read().decode("utf-8"))
        events = ((raw.get("content") or {}).get("sbData") or {}).get("events") or []
        out = {}
        for e in events:
            ev = F.parse_espn_event(e)
            out[str(ev["game_id"])] = {
                "state": ev["state"],
                "period": ev["period"],
                "clock": ev["clock"],
                "home_score": ev["home_score"],
                "away_score": ev["away_score"],
            }
        return out, None
    except Exception as ex:
        return {}, str(ex)


def check_conflict(ev, sec_map):
    """双源比对：仅核对比分/节次/比赛状态，绝不拼接不同时间节点数据。"""
    gid = str(ev["game_id"])
    if not sec_map or gid not in sec_map:
        return "secondary_unavailable", None, None
    s = sec_map[gid]
    # 只在比赛进行中且时钟完全一致时才判定硬冲突；时钟不同说明两源采样时刻不同，不拼接
    if ev["state"] == "in" and s["state"] == "in":
        if ev["period"] == s["period"] and ev["clock"] == s["clock"]:
            if ev["home_score"] != s["home_score"] or ev["away_score"] != s["away_score"]:
                return "conflict", f"同节同时钟比分冲突: primary={ev['away_score']}-{ev['home_score']} vs cdn={s['away_score']}-{s['home_score']}", s
            return "matched", None, s
        else:
            # 检查是否跨节且比分倒退（异常）
            if abs((ev["period"] or 0) - (s["period"] or 0)) >= 2:
                return "conflict", f"节次跨度异常: primary P{ev['period']} vs cdn P{s['period']}", s
            return "clock_offset_ok", f"采样时刻差: primary P{ev['period']} {ev['clock']} vs cdn P{s['period']} {s['clock']}", s
    return "matched", None, s


def load_pushed_seqs():
    if PUSHED_SEQS_PATH.exists():
        try:
            return set(json.loads(PUSHED_SEQS_PATH.read_text()))
        except Exception:
            return set()
    return set()


def save_pushed_seqs(seqs):
    PUSHED_SEQS_PATH.write_text(json.dumps(sorted(seqs), indent=2), encoding="utf-8")


def format_formal_push(rec, prev_b_rec=None, push_delay_text="待发送时计算"):
    """按用户第七节要求格式化中文正式推送。全部使用球队中文全称。"""
    mode = rec["mode"]
    header = HEADER_MAP.get(mode, f"🏀【NBA {rec['mode_label']}预测】")
    home_zh = F.team_zh(rec["home"])
    away_zh = F.team_zh(rec["away"])
    win_zh = F.team_zh(rec["predicted_winner"])
    conf_pct = rec["confidence"] * 100.0
    hs, aws = rec["home_score"], rec["away_score"]
    lead = (hs - aws) if rec["predicted_winner"] == rec["home"] else (aws - hs)
    rem_min = int(round(rec["node_target_sec_remain"] / 60.0))
    elo_d = rec["elo_diff"]

    r15_m = (rec.get("models") or {}).get("r15_primary")
    r15_f = (r15_m or {}).get("features") or {}
    inj_meta = rec.get("injury_pdf") or {}
    model_label = rec.get("model_version") or (rec["models"]["m1_forward"]["version"])
    if rec["node"] == "pregame":
        if r15_f:
            slot_s = inj_meta.get("slot_used") or "无PDF"
            # 展示修正：特征为主队视角（正值利于主队），改为预测获胜方视角显示
            _sgn = 1.0 if rec["predicted_winner"] == rec["home"] else -1.0
            f1 = f"R15 赛前独立实力差（{win_zh}视角，正值利于{win_zh}）：MOV-Elo(含背靠背/休整) {_sgn * r15_f.get('elo_k60_r8', elo_d):+.1f}，攻防效率差(Ridge O/D) 攻{_sgn * r15_f.get('r_off',0.0):+.1f}/防{_sgn * r15_f.get('r_def',0.0):+.1f}"
            f2 = f"NBA官方伤病PDF（{slot_s} ET）+ 4子模型正交集成独立胜率 {conf_pct:.1f}%，满足 A 级 >=75% 门槛"
            risk = "赛前最后15分钟内 Questionable 球员临场出战状态变动或意外伤退"
        else:
            f1 = f"赛前独立 Elo 实力差：{home_zh} 相对 {away_zh} 为 {elo_d:+.1f}（含主场效应由模型吸收）"
            f2 = f"赛前独立胜率 {conf_pct:.1f}%，满足 A 级 >=75% 门槛"
            risk = "临场核心伤停、轮休或首发名单临时变动"
    else:
        poss_txt = "主队球权" if rec["poss_home"] == 1 else ("客队球权" if rec["poss_home"] == -1 else "球权未知（节间常态）")
        sec_act = rec.get("sec_remain_actual")
        rem_txt = f"{sec_act/60.0:.1f}分钟（精确时钟）" if sec_act else f"{rem_min}分钟（节点口径）"
        f1 = f"{rec['node_zh']}比分 {away_zh} {aws} - {hs} {home_zh}，{win_zh} 领先 {lead:+d} 分，剩余 {rem_txt}"
        if r15_m:
            # 展示修正：子模型概率为主队胜率，改为预测获胜方的概率
            _home_pick = rec["predicted_winner"] == rec["home"]
            _p_stern = float(r15_m.get('p_smooth_stern', 0.5))
            _p_direct = float(r15_m.get('p_direct', 0.5))
            if not _home_pick:
                _p_stern, _p_direct = 1.0 - _p_stern, 1.0 - _p_direct
            f2 = f"SmoothStern 布朗运动({_p_stern*100:.1f}%) + Direct({_p_direct*100:.1f}%) 50/50集成（均为{win_zh}获胜概率），{poss_txt}"
        else:
            _sgn2 = 1.0 if rec["predicted_winner"] == rec["home"] else -1.0
            f2 = f"赛前独立 Elo 差 {_sgn2 * elo_d:+.1f}（{win_zh}视角），{poss_txt}，比分×时间交互特征支持高置信度收敛"
        risk = "对手三分手感爆发回归、核心犯规麻烦或末节轮换深度波动"

    if prev_b_rec is not None and mode == "C":
        prev_p = prev_b_rec["confidence"] * 100.0
        delta_p = conf_pct - prev_p
        first_line = f"本场由 S级半场预测（{prev_p:.1f}%）升级至 S+级高置信预测（{conf_pct:.1f}%，变化 {delta_p:+.1f}%）。"
    else:
        first_line = "本场为首次正式预测。"

    data_time = rec.get("beijing_time") or F.bj_str(F.now_utc())
    lines = [
        header,
        "",
        f"比赛：{away_zh}（客） VS {home_zh}（主）",
        "",
        f"预测获胜方：{win_zh}",
        f"独立获胜概率：{conf_pct:.1f}%",
        "",
        f"当前比分：{away_zh} {aws} - {hs} {home_zh}",
        f"比赛阶段：{rec['node_zh']}",
        f"剩余时间：{rem_min}分钟",
        f"领先分差：{lead:+d}分",
        "",
        "主要支持因素：",
        f"1. {f1}",
        f"2. {f2}",
        "",
        f"最大爆冷风险：{risk}",
        "",
        f"历史同类预测准确率：{HIST_ACC.get(mode, '—')}",
        f"预测模型：{model_label}",
        f"数据更新时间：{data_time}",
        f"实际推送延迟：{push_delay_text}",
        "",
        first_line,
    ]
    return "\n".join(lines)


def sync_log_to_sqlite(conn, log):
    for r in log.records:
        if r.get("type") not in ("formal", "parallel", "observe", "eval", "update"):
            continue
        conn.execute("""
            INSERT OR IGNORE INTO predictions_mirror(
                seq, type, decision, stream, mode, node, game_id, slate_date_et,
                home, away, home_score, away_score, predicted_winner, confidence, p_home,
                event_time_utc, source_published_time, received_time_utc, compute_complete_time_utc,
                data_anomaly, raw_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            r.get("seq"), r.get("type"), r.get("decision"), r.get("stream"), r.get("mode"),
            r.get("node"), r.get("game_id"), r.get("slate_date_et"), r.get("home"), r.get("away"),
            r.get("home_score"), r.get("away_score"), r.get("predicted_winner"),
            r.get("confidence"), r.get("p_home"),
            r.get("event_time_utc"), r.get("source_published_time") or "测不到（源接口未提供 Last-Modified）",
            r.get("received_time_utc"), r.get("compute_complete_time_utc"),
            r.get("data_anomaly"), json.dumps(r, ensure_ascii=False),
        ))
    conn.commit()


def do_settle_unlocked():
    """调用原程序结算逻辑（必须在已持有 poll.lock 时执行）。"""
    log = F.Log(F.FORMAL_LOG)
    elo_state = F.init_elo_state()
    now_et = F.now_utc().astimezone(ET)
    # 覆盖 Elo as_of 次日至今日 ET
    as_of = datetime.strptime(elo_state["as_of_slate_date"], "%Y-%m-%d").date()
    today_et = now_et.date()
    dates_to_check = set()
    d = as_of + timedelta(days=1)
    while d <= today_et:
        dates_to_check.add(d.strftime("%Y%m%d"))
        d += timedelta(days=1)
    for r in log.records:
        sd = r.get("slate_date_et")
        if sd:
            dates_to_check.add(sd.replace("-", ""))

    finals = {}
    elo_games = []
    for ymd in sorted(dates_to_check):
        try:
            evs, _ = F.fetch_scoreboard(ymd)
        except Exception:
            continue
        for ev in evs:
            if ev["state"] == "post" and ev["season_type"] == 2:
                finals[str(ev["game_id"])] = {
                    "home": ev["home"], "away": ev["away"],
                    "home_score": ev["home_score"], "away_score": ev["away_score"],
                }
                elo_games.append({
                    "game_id": ev["game_id"], "slate_date_et": ev["slate_date_et"],
                    "tip_time_utc": ev["tip_time_utc"], "home": ev["home"], "away": ev["away"],
                    "home_win": 1 if ev["home_score"] > ev["away_score"] else 0,
                })
    settled = F.settle_records(log, finals, source="espn")
    elo_applied = F.elo_update_games(elo_state, elo_games)
    try:
        if R15.R15_STATE_PATH.exists():
            r15_st = R15.R15State.load()
            final_gids = list(finals.keys())
            R15.update_state_from_espn_finals(r15_st, final_gids)
    except Exception as ex:
        try:
            with open(LOGS_DIR / "daemon.log", "a", encoding="utf-8") as f:
                ts = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S CST")
                f.write(f"[{ts}] settle R15 state update failed: {type(ex).__name__}: {ex}\n")
        except Exception:
            print(f"settle R15 state update failed: {type(ex).__name__}: {ex}", file=sys.stderr)
    return settled, elo_applied


def cmd_poll_once(args):
    _start_self_watchdog()
    ensure_dirs()
    conn = get_db()
    if kv_get(conn, "trial_paused") == "1":
        print(json.dumps({"status": "paused", "reason": "7天试运行已结束，暂停新增预测"}, ensure_ascii=False))
        return

    t0 = time.time()
    with open(LOCK_PATH, "w") as lf:
        acquire_poll_lock(lf)
        params = F.load_params()
        log = F.Log(F.FORMAL_LOG)
        elo_state = F.init_elo_state()
        r15_params = R15.load_r15_params()
        r15_state = R15.R15State.load() if R15.R15_STATE_PATH.exists() else R15.R15State.warm_from_caches()
        inj_cache = {}
        now_et = F.now_utc().astimezone(ET)
        # 轮询今日与昨日美东赛程（覆盖跨日完赛与凌晨比赛）
        dates = [(now_et.date() - timedelta(days=1)).strftime("%Y%m%d"), now_et.date().strftime("%Y%m%d")]
        all_evs = []
        sec_maps = {}
        summary_cache = {}
        new_formal = []
        conflicts = 0
        games_live = 0

        for ymd in dates:
            try:
                evs, meta = F.fetch_scoreboard(ymd)
            except Exception as ex:
                conn.execute("INSERT INTO poll_runs(run_utc,games_total,games_live,new_formal,conflicts,elapsed_s,note) VALUES(?,?,?,?,?,?,?)",
                             (F.iso(F.now_utc()), 0, 0, 0, 0, round(time.time() - t0, 3), f"scoreboard_err:{ex}"))
                conn.commit()
                continue
            has_live = any(e["state"] == "in" for e in evs)
            if has_live:
                sec_map, _ = fetch_secondary_espn_cdn(ymd)
                sec_maps[ymd] = sec_map
            else:
                sec_maps[ymd] = {}

            try:
                OPS.record_snapshots(evs, F.sec_remain_actual)
            except Exception:
                pass
            indep_map = {}
            if has_live:
                try:
                    indep_map, _im = OPS.independent_cross_check(conn, ymd, evs, meta, F.clock_to_sec, only_live=True)
                except Exception as ex:
                    indep_map = {}
            for ev in evs:
                all_evs.append(ev)
                if ev["state"] == "in":
                    games_live += 1
                targets = F.node_for_event(ev, log)
                if not targets:
                    continue
                c_status, c_reason, s_obj = check_conflict(ev, sec_maps[ymd])
                if ev["state"] == "in":
                    conn.execute(
                        "INSERT INTO cross_checks(checked_utc,game_id,primary_source,secondary_source,primary_score,secondary_score,primary_period,secondary_period,status,reason) VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (F.iso(F.now_utc()), str(ev["game_id"]), "espn_site_api", "espn_cdn_api",
                         f"{ev['away_score']}-{ev['home_score']}",
                         f"{s_obj['away_score']}-{s_obj['home_score']}" if s_obj else None,
                         ev["period"], s_obj["period"] if s_obj else None, c_status, c_reason),
                    )
                i_status, i_reason = indep_map.get(str(ev["game_id"]), (None, None))
                if i_status == "conflict" and c_status != "conflict":
                    # 独立源（NBA 官方网站）硬冲突：沿用既有规则，暂停该场正式预测并记录原因
                    c_status = "conflict"
                    c_reason = f"独立源NBA官方冲突: {i_reason}"
                if c_status == "conflict":
                    conflicts += 1

                for mode, node, missed in targets:
                    st = F.build_live_state(ev, node, missed, elo_state, meta, summary_cache)
                    if not missed:
                        gid_s = str(ev["game_id"])
                        if gid_s not in inj_cache:
                            tip_et = F.parse_iso(ev["tip_time_utc"]).astimezone(ET) if ev.get("tip_time_utc") else F.now_utc().astimezone(ET)
                            inj_cache[gid_s] = R15.fetch_latest_injury_pdf(ev["slate_date_et"], tip_et, allow_fallback=True)
                        inj_res = inj_cache[gid_s]
                        inj_h, inj_a, n_m, n_u = r15_state.injury_rows_to_pmiss(inj_res["rows"], ev["home"], ev["away"])
                        st["injury_pdf"] = {
                            "slot_used": inj_res["slot_used"], "target_slot": inj_res["target_slot"],
                            "status": inj_res["status"], "fallback_note": inj_res["fallback_note"],
                            "matched": n_m, "unmatched": n_u, "url": inj_res["url"],
                        }
                        if inj_res.get("last_modified"):
                            st["source_published_time"] = inj_res["last_modified"]
                        if inj_res["status"] == "fallback" and inj_res["fallback_note"]:
                            st["degraded_reasons"].append(inj_res["fallback_note"])
                        elif inj_res["status"] == "missing" and node == "pregame":
                            tip_dt = F.parse_iso(ev["tip_time_utc"]) if ev.get("tip_time_utc") else None
                            m_left = (tip_dt - F.now_utc()).total_seconds() / 60.0 if tip_dt else 0.0
                            if m_left > 5.0:
                                continue  # Wait for T-15 official NBA injury PDF before T-5m
                            st["data_anomaly"] = f"赛前官方伤病PDF缺失，暂停正式预测: {inj_res['fallback_note']}"
                        st["r15_pred"] = R15.predict_r15(
                            r15_state, r15_params, ev["home"], ev["away"], ev["slate_date_et"], node,
                            diff=float(st["home_score"] - st["away_score"]),
                            poss_home=int(st["poss_home"]),
                            sec_remain_actual=st.get("sec_remain_actual"),
                            inj_pmiss_h=inj_h, inj_pmiss_a=inj_a,
                        )
                    if c_status == "conflict" and not missed:
                        st["data_anomaly"] = f"双源数据冲突暂停正式预测: {c_reason}"
                    rec, _zh = F.evaluate(st, mode, log, params, source="live")
                    if rec and rec.get("type") == "formal":
                        new_formal.append(rec)

        # 同步日志到 SQLite 并生成 outbox 推送文件
        sync_log_to_sqlite(conn, log)
        pushed = load_pushed_seqs()
        queued = 0
        for rec in log.records:
            if rec.get("type") == "formal" and rec.get("seq") not in pushed:
                prev_b = log.formal.get((rec["game_id"], "B")) if rec["mode"] == "C" else None
                text = format_formal_push(rec, prev_b_rec=prev_b)
                fname = f"{rec['seq']:06d}_{rec['game_id']}_{rec['mode']}.json"
                out_file = OUTBOX_PENDING / fname
                if not out_file.exists() and not (OUTBOX_SENT / fname).exists():
                    payload = {
                        "seq": rec["seq"],
                        "game_id": rec["game_id"],
                        "mode": rec["mode"],
                        "node": rec["node"],
                        "created_utc": F.iso(F.now_utc()),
                        "compute_complete_time_utc": rec.get("compute_complete_time_utc"),
                        "text": text,
                    }
                    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    queued += 1

        # 顺手结算已完赛场次 & 更新 Elo
        settled, elo_applied = do_settle_unlocked()
        elapsed = round(time.time() - t0, 3)
        conn.execute(
            "INSERT INTO poll_runs(run_utc,games_total,games_live,new_formal,conflicts,elapsed_s,note) VALUES(?,?,?,?,?,?,?)",
            (F.iso(F.now_utc()), len(all_evs), games_live, len(new_formal), conflicts, elapsed,
             f"queued={queued},settled={len(settled)},elo_upd={len(elo_applied)}"),
        )
        conn.commit()
        print(json.dumps({
            "status": "ok", "time_bj": F.bj_str(F.now_utc()),
            "games_total": len(all_evs), "games_live": games_live,
            "new_formal": len(new_formal), "queued_outbox": queued,
            "settled": len(settled), "elo_updated": len(elo_applied),
            "conflicts": conflicts, "elapsed_s": elapsed,
        }, ensure_ascii=False))


def build_pregame_list(title, dates_et):
    r15_params = R15.load_r15_params()
    r15_state = R15.R15State.load() if R15.R15_STATE_PATH.exists() else R15.R15State.warm_from_caches()
    lines = [f"【{title}】", f"生成时间：{F.bj_str(F.now_utc())}（模型：R15_4Ens_SmoothStern，状态截至美东 {r15_state.as_of_slate_date}）", ""]
    total_games = 0
    early_morning = []
    for ymd in dates_et:
        evs, _ = F.fetch_scoreboard(ymd)
        reg = [e for e in evs if e["season_type"] == 2]
        reg.sort(key=lambda e: e["tip_time_utc"] or "")
        total_games += len(reg)
        lines.append(f"美东赛程日 {ymd[:4]}-{ymd[4:6]}-{ymd[6:]}（共 {len(reg)} 场常规赛）：")
        if not reg:
            lines.append("  无常规赛。")
            continue
        for ev in reg:
            tip_dt = F.parse_iso(ev["tip_time_utc"]).astimezone(BJ) if ev.get("tip_time_utc") else None
            tip_s = tip_dt.strftime("%m-%d %H:%M") if tip_dt else "时间待定"
            if tip_dt and tip_dt.hour < 6:
                early_morning.append(f"{tip_s} {F.team_zh(ev['away'])}@{F.team_zh(ev['home'])}")
            tip_et = F.parse_iso(ev["tip_time_utc"]).astimezone(ET) if ev.get("tip_time_utc") else F.now_utc().astimezone(ET)
            inj_res = R15.fetch_latest_injury_pdf(ev["slate_date_et"], tip_et, allow_fallback=True)
            inj_h, inj_a, _, _ = r15_state.injury_rows_to_pmiss(inj_res["rows"], ev["home"], ev["away"])
            pred = R15.predict_r15(r15_state, r15_params, ev["home"], ev["away"], ev["slate_date_et"], "pregame", inj_pmiss_h=inj_h, inj_pmiss_a=inj_a)
            p_home = pred["p_home"]
            conf = max(p_home, 1 - p_home)
            win_zh = F.team_zh(ev["home"] if p_home >= 0.5 else ev["away"])
            pdf_s = f"PDF:{inj_res['slot_used']}" if inj_res["slot_used"] else "无伤病PDF预览"
            tag = f"预计达A级>=75%（{pdf_s}，待赛前T-15m正式快照定稿）" if conf >= 0.75 else f"未达门槛（{pdf_s}，仅预览）"
            lines.append(f"  - {tip_s} 北京时间 | {F.team_zh(ev['away'])}（客） VS {F.team_zh(ev['home'])}（主） | 状态:{ev['state']} | 倾向:{win_zh} {conf*100:.1f}% | {tag}")
        lines.append("")
    if early_morning:
        lines.append("凌晨比赛提醒（北京时间 00:00-06:00）：" + "；".join(early_morning))
    else:
        lines.append("凌晨比赛提醒：无北京时间 00:00-06:00 开赛场次。")
    return "\n".join(lines), total_games


def cmd_precheck(args):
    conn = get_db()
    with open(LOCK_PATH, "w") as lf:
        acquire_poll_lock(lf)
        settled, elo_upd = do_settle_unlocked()
    now_et = F.now_utc().astimezone(ET)
    dates = [now_et.date().strftime("%Y%m%d"), (now_et.date() + timedelta(days=1)).strftime("%Y%m%d")]
    for ymd in dates:
        evs, _ = F.fetch_scoreboard(ymd)
        conn.execute("INSERT INTO schedule_snapshots(captured_utc,slate_date_et,games_json) VALUES(?,?,?)",
                     (F.iso(F.now_utc()), f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}", json.dumps(evs, ensure_ascii=False)))
    conn.commit()
    txt, _ = build_pregame_list("次日赛程预检查（未来24小时）", dates)
    if settled:
        txt = f"【补充结算】新结算 {len(settled)} 条，Elo 更新 {len(elo_upd)} 场。\n\n" + txt
    print(txt)


def cmd_daily_plan(args):
    conn = get_db()
    with open(LOCK_PATH, "w") as lf:
        acquire_poll_lock(lf)
        settled, elo_upd = do_settle_unlocked()
    now_et = F.now_utc().astimezone(ET)
    ymd = now_et.date().strftime("%Y%m%d")
    slate_s = now_et.date().strftime("%Y-%m-%d")
    evs, _ = F.fetch_scoreboard(ymd)
    # 与上一次快照对比检查延期/取消/时间变化
    prev = conn.execute("SELECT games_json FROM schedule_snapshots WHERE slate_date_et=? ORDER BY id DESC LIMIT 1", (slate_s,)).fetchone()
    changes = []
    if prev:
        old_map = {str(e["game_id"]): e for e in json.loads(prev["games_json"])}
        new_map = {str(e["game_id"]): e for e in evs}
        for gid, oe in old_map.items():
            if gid not in new_map:
                changes.append(f"取消/移除：{F.team_zh(oe['away'])}@{F.team_zh(oe['home'])}")
            else:
                ne = new_map[gid]
                if oe.get("tip_time_utc") != ne.get("tip_time_utc"):
                    changes.append(f"时间变动：{F.team_zh(ne['away'])}@{F.team_zh(ne['home'])} {oe.get('tip_time_utc')} -> {ne.get('tip_time_utc')}")
                if oe.get("home") != ne.get("home"):
                    changes.append(f"主客变动：{gid} {oe.get('home')} -> {ne.get('home')}")
    conn.execute("INSERT INTO schedule_snapshots(captured_utc,slate_date_et,games_json) VALUES(?,?,?)",
                 (F.iso(F.now_utc()), slate_s, json.dumps(evs, ensure_ascii=False)))
    conn.commit()
    txt, _ = build_pregame_list("每日赛程复核", [ymd])
    chg_s = "；".join(changes) if changes else "无延期、取消、主客场或开球时间变动。"
    prefix = f"赛程复核变动：{chg_s}\n"
    if settled:
        prefix = f"【补充结算】新结算 {len(settled)} 条，Elo 更新 {len(elo_upd)} 场。\n" + prefix
    print(prefix + "\n" + txt)


def cmd_outbox(args):
    ensure_dirs()
    conn = get_db()
    files = sorted(OUTBOX_PENDING.glob("*.json"))
    if not files:
        print("NO_PENDING")
        return
    pushed = load_pushed_seqs()
    now_t = F.now_utc()
    outputs = []
    for fp in files:
        payload = json.loads(fp.read_text(encoding="utf-8"))
        if payload.get("test"):
            # 推送通道测试消息：仅列出文本；--mark-sent 时跳过，不移动、不写 predictions_mirror/pushed_seqs，不计入任何统计
            outputs.append(payload["text"])
            continue
        comp_t = F.parse_iso(payload.get("compute_complete_time_utc"))
        delay_s = round((now_t - comp_t).total_seconds(), 1) if comp_t else None
        delay_txt = f"{delay_s:.1f}秒（预测完成至实际发送）" if delay_s is not None else "测不到"
        text = payload["text"].replace("实际推送延迟：待发送时计算", f"实际推送延迟：{delay_txt}")
        outputs.append(text)
        if args.mark_sent:
            payload["message_sent_time_utc"] = F.iso(now_t)
            payload["push_delay_s"] = delay_s
            payload["text"] = text
            _pt = BASE / "data" / "webhook_posts" / (fp.name + ".post.json")
            if "webhook_post_time_utc" not in payload and _pt.exists():
                try:
                    payload["webhook_post_time_utc"] = json.loads(_pt.read_text(encoding="utf-8")).get("webhook_post_time_utc")
                except Exception:
                    pass
            (OUTBOX_SENT / fp.name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            fp.unlink()
            pushed.add(payload["seq"])
            conn.execute("UPDATE predictions_mirror SET message_sent_time_utc=?, push_delay_s=? WHERE seq=?",
                         (F.iso(now_t), delay_s, payload["seq"]))
    if args.mark_sent:
        save_pushed_seqs(pushed)
        conn.commit()
    print("\n\n---\n\n".join(outputs))


def cmd_daily_report(args):
    # 先执行一次 poll_once（补记 missed，不补发）并 settle
    conn = get_db()
    with open(LOCK_PATH, "w") as lf:
        acquire_poll_lock(lf)
        do_settle_unlocked()
        log = F.Log(F.FORMAL_LOG)
        sync_log_to_sqlite(conn, log)

    target_bj = args.date or F.now_utc().astimezone(BJ).strftime("%Y-%m-%d")
    # 对应美东赛程日：北京时间 D 日的比赛通常属于美东 D-1 日
    target_et = (datetime.strptime(target_bj, "%Y-%m-%d").date() - timedelta(days=1)).strftime("%Y-%m-%d")
    evs, _ = F.fetch_scoreboard(target_et.replace("-", ""))
    reg_evs = [e for e in evs if e["season_type"] == 2]
    total_games = len(reg_evs)
    ev_map = {str(e["game_id"]): e for e in reg_evs}

    day_recs = [r for r in log.records if r.get("slate_date_et") == target_et]
    monitored_gids = {r["game_id"] for r in day_recs if r.get("type") in ("formal", "parallel", "observe", "eval", "update")}
    monitored_n = len(monitored_gids & set(ev_map.keys()))
    cov = (monitored_n / total_games * 100.0) if total_games else 100.0

    formal_day = [r for r in day_recs if r.get("type") == "formal"]
    settle_map = {(r["game_id"], r["mode"], r["stream"]): r for r in log.records if r.get("type") == "settle"}

    day_correct = 0
    day_wrong = 0
    day_pending = 0
    mode_cnt = {"A": [0, 0, 0], "B": [0, 0, 0], "C": [0, 0, 0]}
    details = []
    wrong_reviews = []
    for r in formal_day:
        s = settle_map.get((r["game_id"], r["mode"], "formal"))
        m = r["mode"]
        mode_cnt[m][0] += 1
        if s:
            if s["correct"]:
                day_correct += 1
                mode_cnt[m][1] += 1
                hit_s = "命中"
            else:
                day_wrong += 1
                mode_cnt[m][2] += 1
                hit_s = "未命中"
                wrong_reviews.append(f"- {F.team_zh(r['away'])}@{F.team_zh(r['home'])} ({r['mode_label']}/{r['node_zh']}): 预测 {F.team_zh(r['predicted_winner'])} {r['confidence']*100:.1f}%，终场 {s['final_away_score']}-{s['final_home_score']}")
            final_s = f"{s['final_away_score']}-{s['final_home_score']}"
        else:
            day_pending += 1
            final_s = "待结算"
            hit_s = "待结算"
        details.append(f"- {F.team_zh(r['away'])} VS {F.team_zh(r['home'])} | {r['node_zh']} | 预测时 {r['away_score']}-{r['home_score']} | 预测 {F.team_zh(r['predicted_winner'])} ({r['confidence']*100:.1f}%) | 终场 {final_s} | {hit_s}")

    day_settled = day_correct + day_wrong
    day_acc_s = f"{day_correct/day_settled*100:.2f}%" if day_settled else "—"

    # 累计去重独立比赛成绩
    all_formal = [r for r in log.records if r.get("type") == "formal"]
    first_by_game = {}
    for r in all_formal:
        if r["game_id"] not in first_by_game:
            first_by_game[r["game_id"]] = r
    cum_settled = [settle_map[(r["game_id"], r["mode"], "formal")] for r in first_by_game.values() if (r["game_id"], r["mode"], "formal") in settle_map]
    cum_correct = sum(1 for s in cum_settled if s["correct"])
    cum_acc_s = f"{cum_correct/len(cum_settled)*100:.2f}%" if cum_settled else "—"

    missed_cls = OPS.classify_missed(log.records, {target_et})
    missed_n = missed_cls["formal"]
    anom_n = sum(1 for r in day_recs if r.get("decision") == "data_anomaly")
    lead_mins = [r["node_target_sec_remain"] / 60.0 for r in formal_day if r.get("node_target_sec_remain") is not None]
    data_delays = [r["event_delay_sec"] for r in formal_day if r.get("event_delay_sec") is not None]
    push_rows = conn.execute("SELECT push_delay_s FROM predictions_mirror WHERE slate_date_et=? AND type='formal' AND push_delay_s IS NOT NULL", (target_et,)).fetchall()
    push_delays = [row["push_delay_s"] for row in push_rows]

    avg_lead = f"{sum(lead_mins)/len(lead_mins):.1f}分钟" if lead_mins else "—"
    avg_dd = f"{sum(data_delays)/len(data_delays):.1f}秒（含停表/暂停）" if data_delays else "测不到"
    avg_pd = f"{sum(push_delays)/len(push_delays):.1f}秒" if push_delays else "—"

    out = [
        "【NBA独立预测每日战报】",
        "",
        f"日期：{target_bj}（对应美东赛程日 {target_et}）",
        "",
        f"今日比赛总数：{total_games}",
        f"成功监测比赛：{monitored_n}",
        f"监测覆盖率：{cov:.1f}%",
        "",
        f"正式预测数量：{len(formal_day)}（待结算 {day_pending}）",
        f"正确数量：{day_correct}",
        f"错误数量：{day_wrong}",
        f"预测准确率：{day_acc_s}",
        "",
        f"A级：{mode_cnt['A'][0]}场（命中 {mode_cnt['A'][1]} / 错 {mode_cnt['A'][2]}）",
        f"S级：{mode_cnt['B'][0]}场（命中 {mode_cnt['B'][1]} / 错 {mode_cnt['B'][2]}）",
        f"S+级：{mode_cnt['C'][0]}场（命中 {mode_cnt['C'][1]} / 错 {mode_cnt['C'][2]}）",
        "",
        "逐场明细：",
    ]
    if details:
        out.extend(details)
    else:
        out.append("（今日无符合正式门槛的预测，严格遵守不降低门槛纪律）")
    out.extend([
        "",
        f"累计独立比赛数量：{len(first_by_game)}（已结算 {len(cum_settled)}）",
        f"累计正确数量：{cum_correct}",
        f"累计准确率：{cum_acc_s}",
        "",
        f"平均提前预测时间：{avg_lead}",
        f"平均数据延迟：{avg_dd}",
        f"平均推送延迟：{avg_pd}",
        OPS.missed_line(missed_cls),
        *OPS.node_gap_report_lines(target_et, reg_evs, F.team_zh),
        f"数据异常数量：{anom_n}",
        "",
        "错误预测复盘：",
    ])
    out.extend(wrong_reviews if wrong_reviews else ["无错误预测。"])
    print("\n".join(out))


def cmd_trial_summary(args):
    conn = get_db()
    log = F.Log(F.FORMAL_LOG)
    ok_chain, chain_msg = log.verify_chain()
    formal = [r for r in log.records if r.get("type") == "formal"]
    settle_map = {(r["game_id"], r["mode"], r["stream"]): r for r in log.records if r.get("type") == "settle"}
    first_by_game = {}
    for r in formal:
        if r["game_id"] not in first_by_game:
            first_by_game[r["game_id"]] = r
    dedup_settled = [settle_map[(r["game_id"], r["mode"], "formal")] for r in first_by_game.values() if (r["game_id"], r["mode"], "formal") in settle_map]
    dedup_ok = sum(1 for s in dedup_settled if s["correct"])

    if args.pause_after:
        kv_set(conn, "trial_paused", "1")

    lines = [
        "【NBA独立胜率预测系统 V3.0 — 七天试运行总结】",
        f"试运行窗口（北京时间）：{TRIAL_START_BJ} 至 {TRIAL_END_BJ}（共7个自然日）",
        f"生成时间：{F.bj_str(F.now_utc())}",
        f"哈希链校验：{'通过' if ok_chain else '失败'}（{chain_msg}）",
        "",
    ]
    for m, lbl in (("A", "模式A（赛前 >=75%）"), ("B", "模式B（S级半场 >=92%）"), ("C", "模式C（S+级高置信 >=98%）")):
        recs = [r for r in formal if r["mode"] == m]
        st = [settle_map[(r["game_id"], m, "formal")] for r in recs if (r["game_id"], m, "formal") in settle_map]
        ok = sum(1 for s in st if s["correct"])
        acc = f"{ok/len(st)*100:.2f}%" if st else "—"
        lines.append(f"- {lbl}：正式预测 {len(recs)} 条，已结算 {len(st)}，命中 {ok}，准确率 {acc}")
    d_acc = f"{dedup_ok/len(dedup_settled)*100:.2f}%" if dedup_settled else "—"
    lines.append(f"- 按比赛去重首次正式预测：独立比赛 {len(first_by_game)} 场，已结算 {len(dedup_settled)}，命中 {dedup_ok}，准确率 {d_acc}")
    c97 = [r for r in log.records if r.get("type") == "parallel" and r.get("mode") == "C97"]
    lines.append(f"- 97% 后台对照组（不推送）：触发 {len(c97)} 条")
    _trial_slates = set()
    _d0 = datetime.strptime(TRIAL_START_BJ, "%Y-%m-%d").date() - timedelta(days=1)
    _d1 = datetime.strptime(TRIAL_END_BJ, "%Y-%m-%d").date() - timedelta(days=1)
    while _d0 <= _d1:
        _trial_slates.add(_d0.strftime("%Y-%m-%d"))
        _d0 += timedelta(days=1)
    lines.append("- " + OPS.missed_line(OPS.classify_missed(log.records, _trial_slates)) + "（试运行期间美东赛程日）")
    _all_cls = OPS.classify_missed(log.records, None)
    lines.append(f"- 全日志部署前补记（正式流，不计入）：{_all_cls['predeploy']}；部署时刻 {F.bj_str(OPS.parse_iso(_all_cls['deploy_utc']))}")
    lines.append(f"- 新增预测状态：{'已暂停，保留全部历史数据等待指示' if kv_get(conn, 'trial_paused') == '1' else '运行中'}")
    print("\n".join(lines))


def pid_alive(pid_path):
    if not pid_path.exists():
        return None, False
    try:
        pid = int(pid_path.read_text().strip())
        os.kill(pid, 0)
        return pid, True
    except Exception:
        return None, False


def cmd_status(args):
    conn = get_db()
    log = F.Log(F.FORMAL_LOG)
    ok_chain, chain_msg = log.verify_chain()
    elo = F.init_elo_state()
    dpid, dalive = pid_alive(DAEMON_PID_PATH)
    wpid, walive = pid_alive(WATCHDOG_PID_PATH)
    last_poll = conn.execute("SELECT * FROM poll_runs ORDER BY id DESC LIMIT 1").fetchone()
    pending = len(list(OUTBOX_PENDING.glob("*.json")))
    sent = len(list(OUTBOX_SENT.glob("*.json")))
    info = {
        "time_bj": F.bj_str(F.now_utc()),
        "daemon": {"pid": dpid, "alive": dalive},
        "watchdog": {"pid": wpid, "alive": walive},
        "model_version": "R15_4Ens_SmoothStern",
        "r15_as_of_et": json.loads(R15.R15_META_PATH.read_text()).get("as_of_slate_date") if R15.R15_META_PATH.exists() else None,
        "elo_as_of_et": elo.get("as_of_slate_date"),
        "hash_chain_ok": ok_chain,
        "hash_chain_msg": chain_msg,
        "outbox_pending": pending,
        "outbox_sent": sent,
        "trial_window_bj": f"{TRIAL_START_BJ} ~ {TRIAL_END_BJ}",
        "trial_paused": kv_get(conn, "trial_paused") == "1",
        "last_poll": dict(last_poll) if last_poll else None,
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))


def _pid_is_ours(pid, needle):
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "ignore")
        return needle in cmd
    except Exception:
        return False


def cmd_health(args):
    """快速健康检查：daemon + watchdog 存活、最近成功轮询、哈希链完整。正常输出 HEALTHY 并退出 0。"""
    problems = []
    dpid, dalive = pid_alive(DAEMON_PID_PATH)
    wpid, walive = pid_alive(WATCHDOG_PID_PATH)
    if not (dalive and _pid_is_ours(dpid, "daemon.py")):
        problems.append(f"daemon 未运行 (pid={dpid})")
    if not (walive and _pid_is_ours(wpid, "watchdog.sh")):
        problems.append(f"watchdog 未运行 (pid={wpid})")
    paused = False
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT v FROM kv_state WHERE k='trial_paused'").fetchone()
        paused = bool(row and row["v"] == "1")
        last = conn.execute("SELECT run_utc, games_live, note FROM poll_runs WHERE note IS NULL OR note NOT LIKE 'scoreboard_err:%' ORDER BY id DESC LIMIT 1").fetchone()
        conn.close()
    except Exception as ex:
        last = None
        problems.append(f"数据库读取失败: {type(ex).__name__}")
    now = datetime.now(UTC)
    limit_s = 600
    # 无比赛时段空闲轮询间隔 180s；北京 17:00-24:00 且无临近比赛时同样为 180s，10 分钟阈值均足够
    if last is None:
        if not paused:
            problems.append("没有成功轮询记录")
    else:
        age = (now - F.parse_iso(last["run_utc"])).total_seconds()
        if paused:
            pass
        elif age > limit_s:
            problems.append(f"最近成功轮询距今 {age/60:.1f} 分钟（阈值 10 分钟）")
    try:
        ok_chain, chain_msg = F.Log(F.FORMAL_LOG).verify_chain()
        if not ok_chain:
            problems.append(f"哈希链异常: {chain_msg}")
    except Exception as ex:
        problems.append(f"哈希链校验失败: {type(ex).__name__}")
    if problems:
        print("UNHEALTHY: " + "；".join(problems))
        sys.exit(1)
    print("HEALTHY" + ("（试运行已暂停，轮询时效不检查）" if paused else ""))
    sys.exit(0)


def cmd_node_gaps(args):
    target_bj = args.date or F.now_utc().astimezone(BJ).strftime("%Y-%m-%d")
    target_et = (datetime.strptime(target_bj, "%Y-%m-%d").date() - timedelta(days=1)).strftime("%Y-%m-%d")
    evs, _ = F.fetch_scoreboard(target_et.replace("-", ""))
    reg_evs = [e for e in evs if e["season_type"] == 2]
    print(f"节点轮询间隔明细：北京 {target_bj}（美东赛程日 {target_et}）")
    for line in OPS.node_gap_report_lines(target_et, reg_evs, F.team_zh, verbose=True):
        print(line)


def cmd_crosscheck(args):
    """手动执行一次 NBA 官方独立源交叉核对（含已完赛），只写 indep_cross_checks，不影响预测。"""
    conn = get_db()
    OPS.ops_db().close()
    ymd = args.date.replace("-", "") if args.date else F.now_utc().astimezone(ET).strftime("%Y%m%d")
    evs, meta = F.fetch_scoreboard(ymd)
    res, m = OPS.independent_cross_check(conn, ymd, evs, meta, F.clock_to_sec, only_live=False)
    print(json.dumps({"nba_meta": m, "results": {k: v for k, v in res.items()}}, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description="NBA V3.0 运维 CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("poll_once")
    sub.add_parser("precheck")
    sub.add_parser("daily_plan")
    po = sub.add_parser("outbox")
    po.add_argument("--mark-sent", action="store_true")
    pr = sub.add_parser("daily_report")
    pr.add_argument("--date", default=None, help="北京时间 YYYY-MM-DD")
    pt = sub.add_parser("trial_summary")
    pt.add_argument("--pause-after", action="store_true")
    sub.add_parser("status")
    sub.add_parser("health")
    pn = sub.add_parser("node_gaps")
    pn.add_argument("--date", default=None, help="北京时间 YYYY-MM-DD")
    pc = sub.add_parser("crosscheck")
    pc.add_argument("--date", default=None, help="美东赛程日 YYYY-MM-DD")
    args = p.parse_args()
    {
        "poll_once": cmd_poll_once,
        "precheck": cmd_precheck,
        "daily_plan": cmd_daily_plan,
        "outbox": cmd_outbox,
        "daily_report": cmd_daily_report,
        "trial_summary": cmd_trial_summary,
        "status": cmd_status,
        "health": cmd_health,
        "node_gaps": cmd_node_gaps,
        "crosscheck": cmd_crosscheck,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
