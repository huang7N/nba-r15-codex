你是独立验证者。请验证一套 NBA 独立胜率预测系统（模型 R15_4Ens_SmoothStern）的实现与验证结果。请严格遵守下面的限制，并在最后给出逐项结论。

## 文件
- codex_nba_r15.zip：离线验收与验证复现包（代码、参数、状态快照、研究缓存）。
- 策略说明.md：当前策略的完整说明，包括模型结构、推送规则、验证数字和已知限制。

## 硬性限制
1. 不得修改模型结构、模型参数、阈值（A 75%、B 92%、C 98%）、每日上限（A 2、B 2、C 3）或任何冻结规则。发现问题只报告，不要“修复”。
2. 不得使用任何博彩或预测市场数据：Polymarket、Predict、Kalshi、博彩赔率、让分、大小分、市场隐含概率、odds / winProbability 等字段，以及任何含市场信息的预测。
3. 不要联网获取比赛数据；本包的验收和复现都可以完全离线完成。
4. 不要运行 research/round15/run_final_r15.py（它会重新训练并覆盖包内文件）。

## 步骤
1. 解压并安装依赖：
   unzip codex_nba_r15.zip
   cd codex_nba_r15
   python3 -m venv .venv && . .venv/bin/activate
   pip install -r requirements.txt
   （可选）sha256sum -c SHA256SUMS.txt 校验文件完整性。
   路径默认是包根目录；如需放到别处，可设置环境变量 NBA_V3_BASE。
2. 运行生产验收：
   python run_acceptance_r15.py
   期望最后输出 “ALL R15 ACCEPTANCE TESTS PASSED!”，其中一致性测试覆盖美东 2026-12-18 至 12-22 共 39 场。
3. 复现验证数字：
   python reproduce_validation_r15.py
   期望：
   - 3 赛季滚动验证（2023-24 至 2025-26）：Mode A 614/729 = 84.22%，Mode B 543/562 = 96.62%，Mode C 1118/1123 = 99.55%。
   - 复用参考留出集（2026-27，n=438）：赛前全场 285/438 = 65.07%；留出集正式规则模拟 A 63/80、B 64/65、C 122/122。
   期望最后输出 “VALIDATION REPRODUCTION: ALL MATCH”。
4. 禁用数据与泄漏审计：
   - 检查 runtime/r15_engine.py、runtime/round8_forward.py、nba_cli.py、ops_hardening.py 以及研究缓存（games_*.jsonl、features_r11.pkl、features_r12.pkl、latest_injuries_2022_2027.jsonl），确认没有任何赔率、让分、大小分、市场隐含概率或 winProbability 字段进入特征或模型。
   - 检查 r15_engine.py 的 BANNED_KEYS 防护覆盖范围是否足够（例如是否只检查顶层键）。
   - 检查未来数据泄漏：状态是否只吸收已结束且时间早于被预测比赛的比赛；休息/背靠背是否只使用赛程日之前的日期；伤病特征是否只使用开赛前至少 15 分钟发布的官方伤病 PDF；滚动验证中每个验证赛季是否只用更早赛季训练。
5. 推送规则逻辑检查（runtime/round8_forward.py 的 RULES、node_for_event、evaluate，以及 nba_cli.py）：
   - 门槛与每日上限是否与冻结规则一致；每日上限是否按美东赛程日计算。
   - 是否只取第一次满足条件的事件，同一场同一模式是否只推一次。
   - 同一场 S 级（B）之后触发 S+ 级（C）是否允许再推并注明此前概率。
   - 错过的节点是否记为 missed 且不补发；C97 对照与观察版是否只记录不推送。
   - 达到每日上限后是否记为 cap_exhausted 而不是推送。
6. 对照《策略说明.md》，检查说明与代码是否一致，特别留意说明中“已知限制”列出的各项。

## 报告格式
- 每一步：实际输出的关键数字、是否与期望一致。
- 发现的差异：逐条列出，注明文件与行号、影响范围（是否影响正式预测概率或推送）。
- 无法验证的事项：说明原因。
- 总结论：验证是否通过。
