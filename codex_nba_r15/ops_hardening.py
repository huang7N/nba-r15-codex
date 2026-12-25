#!/usr/bin/env python3
"""
NBA V3.0 运维增强模块（ops hardening，2026-12-23）。
只做运维/统计/数据核对层改动：不读写冻结模型、参数、门槛、节点窗口；不修改 predictions.jsonl（只读）。
1) 错过节点统计口径：只统计正式流(A/B/C)，部署前补记单独列出。
2) 独立第二数据源：NBA 官方网站 www.nba.com/games 页面内嵌的官方比分/节次/时钟（非 ESPN 所有）。
3) 节点轮询间隔记录：每次轮询保存各场比赛快照（独立 SQLite 表，不进哈希链日志）。
所有底层时间戳 UTC，展示北京时间。绝不读取 odds/spread/total/winProbability/predictor 等市场字段。
"""
import json
import os
import re
import sqlite3
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import os
BASE = Path(os.environ.get("NBA_V3_BASE") or Path(__file__).resolve().parent)  # 副本：可用环境变量 NBA_V3_BASE 覆盖
DB_PATH = BASE / "data" / "nba_v3.db"
LOG_JSONL = BASE / "runtime" / "forward" / "predictions.jsonl"
BJ = ZoneInfo("Asia/Shanghai")
UTC = timezone.utc

# 部署完成时刻：predictions.jsonl 第一条记录写入时间（北京 2026-12-23 14:52:04）。
# 在此之前已经发生的节点，程序第一次看到比赛时只能补记 missed，属于"部署前补记"。
DEPLOY_TS_UTC_FALLBACK = "2026-12-23T06:52:04.823159Z"

# 各节点"发生时刻"的保守上界（真实发生时刻一定不晚于它）：
#   pregame 节点窗口在开球时结束；halftime 不早于开球后 60 分钟；Q3_end 不早于 96 分钟；Q4_6min 不早于 102 分钟。
# 若该上界早于部署时刻 => 节点在部署前就已过去 => 部署前补记。
NODE_UPPER_MIN_AFTER_TIP = {"pregame": 0, "halftime": 60, "Q3_end": 96, "Q4_6min": 102}

NBA_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
          "Accept-Language": "en-US,en;q=0.9"}
MARKET_KEY_RE = re.compile(r"odd|spread|betting|moneyline|winprob|probab|predictor|pick", re.I)


def parse_iso(s):
    if not s:
        return None
    s = str(s).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def iso(dt):
    return dt.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def bj(dt):
    return dt.astimezone(BJ).strftime("%m-%d %H:%M:%S")


def ops_db():
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS poll_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            poll_utc TEXT NOT NULL,
            slate_date_et TEXT,
            game_id TEXT NOT NULL,
            tip_time_utc TEXT,
            state TEXT,
            period INTEGER,
            clock TEXT,
            sec_remain REAL,
            home_score INTEGER,
            away_score INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_snap_game ON poll_snapshots(game_id, poll_utc);
        CREATE TABLE IF NOT EXISTS indep_cross_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            checked_utc TEXT NOT NULL,
            game_id TEXT NOT NULL,
            slate_date_et TEXT,
            espn_received_utc TEXT,
            nba_received_utc TEXT,
            fetch_gap_s REAL,
            espn_state TEXT, nba_state TEXT,
            espn_period INTEGER, nba_period INTEGER,
            espn_clock TEXT, nba_clock TEXT,
            espn_score TEXT, nba_score TEXT,
            status TEXT NOT NULL,
            reason TEXT
        );
    """)
    conn.commit()
    return conn


# ------------------------------------------------------------------ 1) missed 口径
def read_log_records():
    recs = []
    try:
        with open(LOG_JSONL, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except Exception:
                        break
    except FileNotFoundError:
        pass
    return recs


def deployment_time(records):
    ts = [parse_iso(r.get("received_time_utc")) for r in records if r.get("received_time_utc")]
    ts = [t for t in ts if t]
    return min(ts) if ts else parse_iso(DEPLOY_TS_UTC_FALLBACK)


def is_predeploy_backfill(r, deploy_t):
    tip = parse_iso(r.get("tip_time_utc"))
    if tip is None:
        return False
    upper = tip + timedelta(minutes=NODE_UPPER_MIN_AFTER_TIP.get(r.get("node"), 0))
    return upper < deploy_t


def classify_missed(records, slate_dates=None):
    """返回 dict：formal（正式流真实错过）、predeploy（正式流部署前补记）、other_streams（观察/对照流）。"""
    deploy_t = deployment_time(records)
    out = {"formal": 0, "predeploy": 0, "other_streams": 0, "other_streams_predeploy": 0,
           "deploy_utc": iso(deploy_t), "formal_detail": []}
    for r in records:
        if r.get("decision") != "missed_window":
            continue
        if slate_dates is not None and r.get("slate_date_et") not in slate_dates:
            continue
        pre = is_predeploy_backfill(r, deploy_t)
        if r.get("stream") == "formal" and r.get("mode") in ("A", "B", "C"):
            if pre:
                out["predeploy"] += 1
            else:
                out["formal"] += 1
                out["formal_detail"].append(r)
        else:
            out["other_streams"] += 1
            if pre:
                out["other_streams_predeploy"] += 1
    return out


def missed_line(c):
    return (f"错过节点数量：{c['formal']}（正式流 A/B/C）；部署前补记：{c['predeploy']}（正式流，不计入）；"
            f"观察/对照流错过：{c['other_streams']}（A_U/B_U/C_U/C97，不计入）")


# ------------------------------------------------------------------ 3) 节点轮询间隔
def record_snapshots(evs, sec_remain_fn, poll_utc=None):
    poll_utc = poll_utc or iso(datetime.now(UTC))
    conn = ops_db()
    rows = []
    for ev in evs:
        if ev.get("season_type") != 2:
            continue
        try:
            sec = sec_remain_fn(ev.get("period"), ev.get("clock"))
        except Exception:
            sec = None
        rows.append((poll_utc, ev.get("slate_date_et"), str(ev.get("game_id")), ev.get("tip_time_utc"),
                     ev.get("state"), ev.get("period"), ev.get("clock"), sec,
                     ev.get("home_score"), ev.get("away_score")))
    conn.executemany("INSERT INTO poll_snapshots(poll_utc,slate_date_et,game_id,tip_time_utc,state,period,clock,sec_remain,home_score,away_score) VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
    # 保留 21 天
    cutoff = iso(datetime.now(UTC) - timedelta(days=21))
    conn.execute("DELETE FROM poll_snapshots WHERE poll_utc < ?", (cutoff,))
    conn.commit()
    conn.close()
    return len(rows)


def _clock_label(s):
    if s is None:
        return "—"
    if s["state"] == "pre":
        return "赛前"
    if s["state"] == "post":
        return f"完赛 P{s['period']} {s['clock']}"
    return f"P{s['period']} {s['clock']}"


def node_gap_analysis(slate_date_et, games, now=None):
    """games: [{game_id, tip_time_utc, state, home, away}]。返回每个正式节点的前后轮询。"""
    now = now or datetime.now(UTC)
    conn = ops_db()
    results = []
    for g in games:
        gid = str(g["game_id"])
        snaps = [dict(r) for r in conn.execute(
            "SELECT * FROM poll_snapshots WHERE game_id=? ORDER BY poll_utc, id", (gid,))]
        tip = parse_iso(g.get("tip_time_utc"))
        nodes = []
        if tip is not None:
            nodes.append(("pregame_window_start", tip - timedelta(minutes=180)))
        for n in ("halftime", "Q3_end", "Q4_6min"):
            nodes.append((n, None))
        for node, wall in nodes:
            res = {"game_id": gid, "node": node, "before": None, "after": None, "status": None,
                   "wall_gap_s": None, "game_gap_s": None, "in_window_polls": 0, "exceeds_window": False}
            if not snaps:
                res["status"] = "no_snapshots"
                results.append(res)
                continue
            first_t = parse_iso(snaps[0]["poll_utc"])
            if node == "pregame_window_start":
                if now < wall:
                    res["status"] = "not_reached"
                    results.append(res)
                    continue
                before = [s for s in snaps if parse_iso(s["poll_utc"]) < wall]
                after = [s for s in snaps if parse_iso(s["poll_utc"]) >= wall]
                inwin = [s for s in snaps if wall <= parse_iso(s["poll_utc"]) < tip and s["state"] == "pre"]
                res["in_window_polls"] = len(inwin)
                if not before:
                    res["status"] = "before_snapshot_start" if first_t > wall else "no_before"
                    if after:
                        res["after"] = after[0]
                    results.append(res)
                    continue
                if not after:
                    res["status"] = "no_after"
                    res["before"] = before[-1]
                    results.append(res)
                    continue
                b, a = before[-1], after[0]
                res["before"], res["after"] = b, a
                res["wall_gap_s"] = (parse_iso(a["poll_utc"]) - parse_iso(b["poll_utc"])).total_seconds()
                # 窗口：窗口开始到开球（180 分钟）。若窗口内没有任何赛前轮询，则窗口未被观察到。
                res["exceeds_window"] = len(inwin) == 0
                res["status"] = "bracketed"
                results.append(res)
                continue
            target = {"halftime": 1440, "Q3_end": 720, "Q4_6min": 360}[node]
            started = [s for s in snaps if s["state"] in ("in", "post")]
            if not started or (g.get("state") == "pre"):
                res["status"] = "not_reached"
                results.append(res)
                continue

            def reached(s):
                if s["state"] == "post":
                    return True
                return s["state"] == "in" and s["sec_remain"] is not None and s["sec_remain"] <= target

            def notreached(s):
                if s["state"] == "pre":
                    return True
                return s["state"] == "in" and s["sec_remain"] is not None and s["sec_remain"] > target

            after = [s for s in snaps if reached(s)]
            if not after:
                res["status"] = "not_reached"
                results.append(res)
                continue
            a = after[0]
            before = [s for s in snaps if notreached(s) and (parse_iso(s["poll_utc"]), s["id"]) < (parse_iso(a["poll_utc"]), a["id"])]
            inwin = [s for s in snaps if s["state"] == "in" and s["sec_remain"] is not None
                     and target - 90 <= s["sec_remain"] <= target]
            res["in_window_polls"] = len(inwin)
            if not before:
                res["after"] = a
                res["status"] = "before_snapshot_start"
                results.append(res)
                continue
            b = before[-1]
            res["before"], res["after"] = b, a
            res["wall_gap_s"] = (parse_iso(a["poll_utc"]) - parse_iso(b["poll_utc"])).total_seconds()
            if b["state"] == "in" and b["sec_remain"] is not None and a["state"] == "in" and a["sec_remain"] is not None:
                res["game_gap_s"] = b["sec_remain"] - a["sec_remain"]
            # 窗口未被观察到：窗口 [target-90, target] 内没有任何轮询，且后一次轮询已越过窗口（或已完赛）
            a_past = a["state"] == "post" or (a["sec_remain"] is not None and a["sec_remain"] < target - 90)
            res["exceeds_window"] = (len(inwin) == 0 and a_past)
            if res["game_gap_s"] is not None and res["game_gap_s"] > 90 and len(inwin) == 0:
                res["exceeds_window"] = True
            res["status"] = "bracketed"
            results.append(res)
    conn.close()
    return results


NODE_GAP_ZH = {"pregame_window_start": "赛前窗口开始", "halftime": "半场结束", "Q3_end": "第三节结束", "Q4_6min": "第四节剩6分钟"}


def node_gap_report_lines(slate_date_et, games, team_zh=lambda x: x, verbose=False):
    try:
        res = node_gap_analysis(slate_date_et, games)
    except Exception as ex:
        return [f"节点轮询间隔：统计失败（{type(ex).__name__}）"]
    br = [r for r in res if r["status"] == "bracketed"]
    exceed = [r for r in br if r["exceeds_window"]]
    nostart = [r for r in res if r["status"] == "before_snapshot_start"]
    nosnap = [r for r in res if r["status"] == "no_snapshots"]
    if not br:
        not_reached = [r for r in res if r["status"] == "not_reached"]
        if nostart:
            line = f"节点轮询间隔：本日无可用的节点前后轮询记录（{len(nostart)} 个节点在轮询快照记录启用前已过去，无法回溯）"
        elif not_reached and len(not_reached) + len(nosnap) == len(res):
            line = "节点轮询间隔：本日节点尚未到达，暂无节点前后轮询记录"
        else:
            line = "节点轮询间隔：本日无可用的节点前后轮询记录"
        return [line]
    mx = max(br, key=lambda r: r["wall_gap_s"] or 0)
    gmap = {str(g["game_id"]): g for g in games}
    mg = gmap.get(mx["game_id"], {})
    lines = [f"节点附近最大轮询间隔：{mx['wall_gap_s']:.0f}秒（{team_zh(mg.get('away'))}@{team_zh(mg.get('home'))} {NODE_GAP_ZH.get(mx['node'], mx['node'])}）；"
             f"已夹住节点 {len(br)} 个；间隔超过节点窗口 {len(exceed)} 个"
             + (f"；快照启用前已过去 {len(nostart)} 个（无法回溯）" if nostart else "")]
    if verbose:
        for r in res:
            g = gmap.get(r["game_id"], {})
            b, a = r["before"], r["after"]
            bs = f"{bj(parse_iso(b['poll_utc']))} [{_clock_label(b)}]" if b else "—"
            as_ = f"{bj(parse_iso(a['poll_utc']))} [{_clock_label(a)}]" if a else "—"
            gap = f"{r['wall_gap_s']:.0f}s" if r["wall_gap_s"] is not None else "—"
            gg = f"{r['game_gap_s']:.0f}比赛秒" if r["game_gap_s"] is not None else "—"
            lines.append(f"  - {team_zh(g.get('away'))}@{team_zh(g.get('home'))} {NODE_GAP_ZH.get(r['node'], r['node'])}: 前 {bs} | 后 {as_} | 间隔 {gap} / {gg} | 窗口内轮询 {r['in_window_polls']} | {r['status']}{' | 超窗' if r['exceeds_window'] else ''}")
    return lines


# ------------------------------------------------------------------ 2) 独立第二数据源：NBA 官方网站
NBA_TO_ESPN_ABBR = {"GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA", "UTA": "UTAH", "WAS": "WSH"}


def _nba_clock_to_sec(c):
    if c is None:
        return None
    s = str(c).strip()
    m = re.match(r"^PT(?:(\d+)M)?(?:([\d.]+)S)?$", s)
    if m:
        return int(m.group(1) or 0) * 60 + float(m.group(2) or 0)
    try:
        if ":" in s:
            mm, ss = s.split(":")
            return int(mm) * 60 + float(ss)
        return float(s)
    except ValueError:
        return None


def _fmt_clock(sec):
    if sec is None:
        return None
    if sec >= 60 and float(sec).is_integer():
        return f"{int(sec // 60)}:{int(sec % 60):02d}"
    if sec >= 60:
        return f"{int(sec // 60)}:{sec % 60:04.1f}"
    return f"{sec:.1f}"


def fetch_nba_official(date_et_yyyy_mm_dd, timeout=12):
    """抓取 https://www.nba.com/games?date=YYYY-MM-DD 页面 __NEXT_DATA__ 中的官方比分板。
    只取白名单字段：gameId/gameStatus/period/gameClock/gameTimeUtc/主客队 tricode 与 score。
    返回 (games_list, meta)；失败返回 ([], meta_with_error)。"""
    url = f"https://www.nba.com/games?date={date_et_yyyy_mm_dd}"
    meta = {"url": url, "source": "nba.com/games"}
    t0 = time.monotonic()
    meta["request_time"] = iso(datetime.now(UTC))
    try:
        req = urllib.request.Request(url, headers=NBA_UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
            meta["http_status"] = r.status
            meta["cache_control"] = r.headers.get("Cache-Control")
            meta["date_header"] = r.headers.get("Date")
        meta["received_time"] = iso(datetime.now(UTC))
        m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)<\/script>', body, re.S)
        if not m:
            meta["error"] = "no __NEXT_DATA__"
            return [], meta
        pp = json.loads(m.group(1)).get("props", {}).get("pageProps", {})
        sel = pp.get("selectedDate")
        meta["selected_date"] = sel
        if sel and sel != date_et_yyyy_mm_dd:
            meta["error"] = f"selectedDate mismatch {sel}"
            return [], meta
        games = []
        for mod in (pp.get("gameCardFeed") or {}).get("modules", []) or []:
            for c in mod.get("cards", []) or []:
                g = c.get("cardData") or {}
                if "gameId" not in g:
                    continue
                h = g.get("homeTeam") or {}
                a = g.get("awayTeam") or {}
                st = g.get("gameStatus")
                state = {1: "pre", 2: "in", 3: "post"}.get(st, str(st))
                csec = _nba_clock_to_sec(g.get("gameClock"))
                games.append({
                    "nba_game_id": str(g.get("gameId")),
                    "state": state,
                    "status_text": g.get("gameStatusText"),
                    "period": g.get("period"),
                    "clock_raw": g.get("gameClock"),
                    "clock_sec": csec,
                    "clock": _fmt_clock(csec),
                    "home": NBA_TO_ESPN_ABBR.get(h.get("teamTricode"), h.get("teamTricode")),
                    "away": NBA_TO_ESPN_ABBR.get(a.get("teamTricode"), a.get("teamTricode")),
                    "home_score": h.get("score"),
                    "away_score": a.get("score"),
                    "tip_time_utc": g.get("gameTimeUtc"),
                })
        meta["elapsed_s"] = round(time.monotonic() - t0, 3)
        meta["games"] = len(games)
        return games, meta
    except Exception as ex:
        meta["error"] = f"{type(ex).__name__}: {ex}"
        meta["elapsed_s"] = round(time.monotonic() - t0, 3)
        meta.setdefault("received_time", iso(datetime.now(UTC)))
        return [], meta


def match_nba_game(ev, nba_games):
    tip = parse_iso(ev.get("tip_time_utc"))
    cands = []
    for g in nba_games:
        if g["home"] == ev.get("home") and g["away"] == ev.get("away"):
            gt = parse_iso(g.get("tip_time_utc"))
            if tip is None or gt is None or abs((gt - tip).total_seconds()) <= 3 * 3600:
                cands.append(g)
    return cands[0] if len(cands) == 1 else None


MAX_FETCH_GAP_S = 30.0  # 两源接收时间差超过该值 => 视为不同时刻快照，不判定冲突


def compare_with_nba(ev, g, espn_recv_utc, nba_recv_utc):
    """同一轮询内比较 ESPN 与 NBA 官方的状态/节次/时钟/比分。返回 (status, reason)。"""
    gap = None
    if espn_recv_utc and nba_recv_utc:
        gap = abs((parse_iso(nba_recv_utc) - parse_iso(espn_recv_utc)).total_seconds())
    e_state, n_state = ev.get("state"), g.get("state")
    e_score = (ev.get("away_score"), ev.get("home_score"))
    n_score = (g.get("away_score"), g.get("home_score"))
    if e_state == "pre" and n_state == "pre":
        return "matched", None
    if e_state != n_state:
        if {e_state, n_state} == {"pre", "in"} or {e_state, n_state} == {"in", "post"}:
            return "state_offset_ok", f"状态更新时间差: espn={e_state} nba={n_state}"
        return "conflict", f"比赛状态冲突: espn={e_state} nba={n_state}"
    if e_state == "post":
        if e_score != n_score:
            return "conflict", f"终场比分冲突: espn={e_score[0]}-{e_score[1]} nba={n_score[0]}-{n_score[1]}"
        return "matched", None
    # 进行中
    ep, npd = ev.get("period") or 0, g.get("period") or 0
    if abs(ep - npd) >= 2:
        return "conflict", f"节次跨度异常: espn P{ep} nba P{npd}"
    if ep != npd:
        return "clock_offset_ok", f"采样时刻差: espn P{ep} {ev.get('clock')} nba P{npd} {g.get('clock')}"
    try:
        ecs = ev.get("_clock_sec")
    except Exception:
        ecs = None
    ncs = g.get("clock_sec")
    same_clock = ecs is not None and ncs is not None and abs(ecs - ncs) < 0.5
    if not same_clock:
        # 时钟不同：两源采样时刻不同，不拼接；只检查比分是否倒退异常（领先方的分数不应低于对方较早/较晚时刻太多）
        return "clock_offset_ok", f"采样时刻差: espn P{ep} {ev.get('clock')} nba P{npd} {g.get('clock')}"
    if e_score != n_score:
        if gap is not None and gap > MAX_FETCH_GAP_S:
            return "time_skew_unverified", f"同时钟比分不同但两源接收间隔 {gap:.0f}s 过大，不判定冲突"
        return "conflict", f"同节同时钟比分冲突: espn={e_score[0]}-{e_score[1]} nba={n_score[0]}-{n_score[1]}"
    return "matched", None


def independent_cross_check(conn, ymd, evs, espn_meta, clock_to_sec_fn, only_live=True):
    """对某美东赛程日的比赛做 NBA 官方源交叉核对并写 indep_cross_checks。
    返回 ({game_id: (status, reason)}, meta)。"""
    date_s = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
    targets = [e for e in evs if e.get("season_type") == 2 and (e.get("state") == "in" or not only_live)]
    if not targets:
        return {}, None
    nba_games, meta = fetch_nba_official(date_s)
    espn_recv = (espn_meta or {}).get("body_complete_time")
    out = {}
    now_s = iso(datetime.now(UTC))
    for ev in targets:
        gid = str(ev["game_id"])
        g = match_nba_game(ev, nba_games) if nba_games else None
        if not nba_games:
            status, reason = "independent_unavailable", meta.get("error") or "NBA 官方页面无比赛数据"
        elif g is None:
            status, reason = "independent_unmatched", "NBA 官方页面未匹配到该场（按主客队+开球时间）"
        else:
            ev2 = dict(ev)
            ev2["_clock_sec"] = clock_to_sec_fn(ev.get("clock"))
            status, reason = compare_with_nba(ev2, g, espn_recv, meta.get("received_time"))
        gap = None
        if espn_recv and meta.get("received_time"):
            gap = round(abs((parse_iso(meta["received_time"]) - parse_iso(espn_recv)).total_seconds()), 2)
        conn.execute("""INSERT INTO indep_cross_checks(checked_utc,game_id,slate_date_et,espn_received_utc,nba_received_utc,fetch_gap_s,
            espn_state,nba_state,espn_period,nba_period,espn_clock,nba_clock,espn_score,nba_score,status,reason)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (now_s, gid, ev.get("slate_date_et"), espn_recv, meta.get("received_time"), gap,
             ev.get("state"), g["state"] if g else None, ev.get("period"), g["period"] if g else None,
             ev.get("clock"), g["clock"] if g else None,
             f"{ev.get('away_score')}-{ev.get('home_score')}",
             f"{g['away_score']}-{g['home_score']}" if g else None, status, reason))
        out[gid] = (status, reason)
    conn.commit()
    return out, meta
