# codex_nba_r15 — R15 离线验收与验证复现包

本包是 /workspace/nba_v3 部署目录的只读副本精简版，用于在任意目录离线复现：
1. R15 生产验收（run_acceptance_r15.py）：一致性、2026-12-20 ET 干跑回放、禁用字段运行时断言。
2. 验证数字复现（reproduce_validation_r15.py）：3 赛季滚动验证 A 614/729、B 543/562、C 1118/1123；留出集赛前全场 285/438=65.07%。

## 与原部署的唯一差别
- 副本中的路径改为可配置：环境变量 NBA_V3_BASE 优先；未设置时取包根目录（runtime/r15_engine.py 取其上一级，research/round15/*.py 取其上级的上级）。
- 原部署 /workspace/nba_v3 未被修改。

## 步骤
    unzip codex_nba_r15.zip
    cd codex_nba_r15
    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python run_acceptance_r15.py
    python reproduce_validation_r15.py

全程离线，不需要网络。不要运行 research/round15/run_final_r15.py：它会重新训练并覆盖本包内的 round15_candidate_params.json 与 eval_results_r15.json。

## 内容
- run_acceptance_r15.py、nba_cli.py、ops_hardening.py（验收脚本会导入后两者）
- runtime/r15_engine.py、runtime/round8_forward.py、runtime/results/*（含 r15_params.json）、runtime/baseline_v1/model_params.json
- runtime/forward/r15_state.pkl、r15_state_meta.json、elo_state.json（状态快照；验收本身从缓存重建状态，不依赖它们）
- runtime/AGENTS.md、README.md、MANIFEST.json（原 V3.0 部署包文档，描述的是 R15 之前的 M1+Platt 主模型，仅供参考）
- research/round9/cache/games_2021..2027.jsonl、research/round12/cache/games_2018..2020.jsonl
- research/round11/cache/latest_injuries_2022_2027.jsonl、research/round11/features_r11.pkl、research/round12/features_r12.pkl
- research/round15/ 研究脚本、参数、结果与报告；research/round14/eval_results_r14.json
- SHA256SUMS.txt：本包文件校验和

## 未包含（有意排除）
前向日志 predictions.jsonl、SQLite 数据库、运行日志、config/webhook_signing_key、任何密钥、伤病 PDF 原件、/workspace/nba_betting 下的任何内容。
