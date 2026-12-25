# NBA 独立胜率预测系统 V3.0 迁移部署包

八轮研究后冻结的独立胜率预测系统：主模型 M1+Platt 滚动模型，完全不使用博彩赔率、预测市场价格或任何市场数据。模式 A 赛前 ≥75% 每日 ≤2；模式 B 半场 ≥92% 每日 ≤2；模式 C 第三节结束或第四节剩 6 分钟 ≥98% 每日 ≤3；97% 对照与不限场次观察版（A_U/B_U/C_U）只记录不推送、不计正式成绩。允许零推荐，禁止为凑数量降低门槛。

## 环境

- Python 3.10+（推理、采集、结算、报告全部纯标准库，无第三方依赖）
- Linux / macOS / 具备 Python 与终端的 AI Agent 云电脑（如 Grok Bot）
- 网络：能访问 ESPN 免费公开接口 `site.api.espn.com`（只读，无需密钥）
- 时区数据：Python `zoneinfo`（Linux/macOS 自带；Windows 需 `pip install tzdata`）

## 快速开始

```bash
unzip NBA_Prediction_V3.0_Deployment.zip
cd NBA_Prediction_V3.0
python3 test_install.py          # 安装验收（完整性+概率一致性+日志哈希链）
python3 round8_forward.py probe  # 数据源连通性探针
python3 round8_forward.py poll   # 一次性轮询：评估当前节点，正式预测输出中文块
python3 start.py                 # 启动常驻循环（每45秒 poll，北京时间00:00-17:00）
python3 stop.py                  # 安全停止常驻循环
python3 round8_forward.py settle # 赛后结算 + Elo 增量更新
python3 round8_forward.py report # 统计各模式成绩 + 哈希链校验
```

## 目录结构

```
NBA_Prediction_V3.0/
├── round8_forward.py        # 主程序（单文件：ESPN采集/特征/四模型/阵容重建/结算/中文推送文本/报告/回放）
├── start.py / stop.py       # 常驻循环启停（pid 文件 forward/poll_loop.pid）
├── poll_loop.sh             # 常驻循环脚本（flock 防并发，start.py 调用）
├── test_install.py          # 安装验收
├── verify_integrity.py      # 按 MANIFEST.json 校验全部文件 SHA256
├── MANIFEST.json            # 文件清单/版本/打包日期/每文件 SHA256 与大小
├── config.example.json      # 配置参考（程序以相对路径为准，见下）
├── requirements.txt         # 推理无依赖；train/replay 可选依赖说明
├── AGENTS.md                # AI Agent 运行规则（部署到 Agent 时先读）
├── results/
│   ├── round8_forward_params.json      # 主模型 M1+Platt + 简单分差模型参数
│   ├── round8_v3_rules.json            # V3.0 冻结规则
│   ├── round6_B_challenger_params.json # 第六轮阵容挑战模型参数
│   ├── round7_B_v2_params.json         # V2.0 挑战模型参数
│   └── round4_elo_current.csv          # Elo 初始表（434场滚动至2026-12-21）
├── forward/
│   └── elo_state.json       # 最新 Elo 状态（部署后由 settle 增量更新）
│                            # predictions.jsonl 首次 poll 时在本目录新建，与原系统日志完全独立
├── baseline_v1/             # 冻结基线 V1.0 参数与说明（并行对照模型）
├── tests/                   # 固定状态 fixture + 原系统实算预期概率
└── docs/                    # 第八轮报告、迁移说明、自动化任务整理
```

路径全部相对程序所在目录（`results/`、`forward/`、`baseline_v1/`、`data/`），解压到任何位置可直接运行，不要改目录名。

## 命令说明

| 命令 | 作用 |
|---|---|
| `poll` | 抓 ESPN 当日赛程与实时比分，评估赛前/半场/Q3末/Q4剩6分钟节点；达门槛写正式预测并输出中文块，未达门槛写 eval 记录（概率可展示、不计正式）；错过 90 游戏秒窗口记 missed 不补发 |
| `settle` | 结算已结束比赛的预测，增量更新 Elo 状态 |
| `report` | 各模式/观察版统计、命中率、哈希链校验 |
| `probe` | ESPN 等数据源连通性实测 |
| `replay` | 历史回放（需自备历史数据，见缺失项） |
| `train` | 重训参数（需历史逐回合数据，见缺失项；正式部署不要重训） |

## 调度建议（通用替代方案）

节点窗口只有 90 游戏秒，**必须常驻高频 poll**，不能只靠整点定时任务：

1. 常驻循环：`python3 start.py`（每 45 秒 poll，带 flock 文件锁防并发写坏哈希链）。
2. 每日任务（cron / launchd / systemd timer / Agent Routine 均可，北京时间）：
   - 22:00 次日赛程预检查 + 当日待结算补充 + 次日赛前概率清单
   - 05:00 当日赛程复核 + 赛前概率清单（触发与否都发，未触发标不计正式）
   - 16:30 每日战报：先 poll 补记 missed → settle → report；含未触发概率清单与观察版汇总
   - 每 10 分钟看门狗：检查常驻循环存活、死了重启、兜底 poll（必须带 flock）、补推未推送的正式预测
3. 推送通道需部署方自接：`poll` 输出的正式预测中文块即推送文本；Agent 环境可由 Agent 读取日志新正式预测后转发。

详细执行逻辑与提示词要点见 `docs/automation_tasks.md`，Agent 规则见 `AGENTS.md`。

## Grok Bot 部署步骤

1. 把 zip 上传/解压到 Grok Bot 云电脑，`cd NBA_Prediction_V3.0 && python3 test_install.py` 验收全过。
2. 让 Bot 先读 `AGENTS.md` 与本 README，确认冻结规则不可改。
3. `python3 start.py` 启动常驻循环；注意云电脑空闲休眠可能造成 poll 空档——若 Bot 支持保活/常驻，开启之；看门狗 Routine 每 10 分钟检查循环与补推。
4. 建三个 Routine：22:00 预检查、05:00 赛程、16:30 战报（提示词要点见 docs/automation_tasks.md）。
5. 日志独立：本包 `forward/predictions.jsonl` 是新日志，不含也不覆盖原 Muse 系统记录；两边成绩分别统计，不要合并冒充。

## 已知限制

- 第六轮阵容挑战模型与 V2.0 需要球员评分管线，实时运行时标「不可用」不冒充；参数已打包，回放/离线有阵容特征时可用。主模型与简单分差、baseline_v1 实时可用。
- ESPN 免费接口无备用源（NBA CDN 在部分环境 403、balldontlie 需 key）；接口异常时记录数据异常、不编造比分。
- Elo 状态打包时点为 2026-12-21 滚动结果；部署后靠 `settle` 逐日增量，中间缺口比赛需先 settle 补齐再评估赛前模式。
- 历史回放全量数据（逐回合 parquet 数百 MB）未打包：`replay`/`train` 需自备同口径数据放 `data/`；一致性验收用 `tests/` 固定 fixture 代替。
- 看板（Web 空间）未打包：替代方案是 `report` 输出 + Agent 自行做展示页，数据源即 `forward/predictions.jsonl`。
- 推送通道未打包：替代方案见上「调度建议」第 3 点。
- baseline_v1 训练代码（ablation/build 脚本）未打包，只含冻结参数与说明；正式模型参数完整，不影响运行。
