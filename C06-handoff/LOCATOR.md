# C06 回访索引（LOCATOR）

本目录是 C06 移交的自包含证据包。所有路径相对于 `/workspace/C06-handoff/`（另有软链 `/workspace/c06-handoff` 指向本目录；报告副本 `/workspace/C06-交接报告.md`）。

## 三个必须能回来找到的东西

1. **实际角（本次下达命令）**
   - 命令值：**+21.75°**（0.25° 网格，角行 223，正北，服务 N1=A-line 11、N2=A-line 27）。
   - 机器可读：`C06-handoff.json` → `part1_angle_command.adopted.command_deg`（含漂移区间、六格证据、最坏宽度、时钟）。
   - 全命令枚举：`tables/c06_angle_command_grid.csv`（两工位对 × 273 命令）。
   - 图：`figures/fig1_angle_evidence_map.png`（绿带＝漂移承诺三行，红圈＝挡片缺证格）。
   - 备选南命令 −22.25°：`C06-handoff.json` → `part1_angle_command.held_alternate_south_command`。

2. **原光程（A/B 与实体厚度区间）**
   - 零位四站 A：`tables/c06_station_optical_paths.csv`。
   - 返件五候选 18.5° 厚度：`tables/c06_part2_candidate_thickness.csv`。
   - 各试照 A/B/区间/反推 n：`C06-handoff.json` → `part1_angle_command.trial_recompute`。
   - 工作台台账读数（可 Verify replay）：`/workspace/c06work/ledger/coherecross.sqlite3`，9 条 `C06-01…C06-09` 标题读数，ID 见 `ledger-persistence.json`。
   - 便携恢复：`C06-CoherenceCross-case.zip` → 任意 CoherenceCross 的 **Portable cases** 恢复（含 7 原袋 + 9 读数，往返已验证）。

3. **各候选层码缺证的位置**
   - 逐格坐标（包 B61–B66 / 门 A-B / 码槽行 y=3..8 / 候选列 x∈{11,12,24,25,26} / 支持侧）：`tables/c06_b6x_missing_cells.csv`（24 行）。
   - 每候选归一码值、双支持槽 Δ、决定性矛盾、缺测格：`C06-handoff.json` → `part2_buried_return.per_package_audit.<B6x>.candidates.<列>`（分门明细在 `.gates.A.candidates` / `.gates.B.candidates`）。
   - 归属矩阵图：`figures/fig2_b6x_attribution_matrix.png`；厚度区间图：`figures/fig3_thickness_intervals.png`。
   - 挡片 4 个缺证格：`C06-handoff.json` → `part1_angle_command.blocker_missing_support_cells`。

## 原件与哈希

- `tables/c06_evidence_sha256.csv`：15 个输入 ZIP 的 SHA-256。
- `source-inputs/`：全部输入 ZIP 与 `工卡.md` 副本（自包含；原始位置 `/workspace/data/c06-angle-inputs/`）。
- `C06-handoff.json -> integrity`：收据绑定 SHA、包内成员哈希核验结果（全部 true）。

## 复算

```sh
python3.11 /workspace/c06work/scripts/build_c06_handoff.py   # 重建 JSON/CSV/图
python3.11 /workspace/c06work/scripts/persist_ledger.py     # 重建台账与便携案例包
python3.11 /workspace/scripts/offline_env.py /workspace/scripts/formal_check.py  # 工作台基线
```

本地打开台账工作台：

```sh
COHERECROSS_DATA=/workspace/c06work/ledger COHERECROSS_PORT=20793 \
  PYTHONPATH=/opt/pointwise-env/site-packages:/workspace \
  python3.11 -m coherecross.web   # 然后访问 http://127.0.0.1:20793
```

## 处置结论速查

- C06 单斜臂：**下 +21.75° 给北 N1/N2**（稳健、分辨力 ≤.034、时钟满足）；南 S1/S2 备 −22.25°，本次缺换片后新斜照，留痕待下一窗；南试照已见 S2 超厚 [0.2843,0.3070]。
- 旧返件 N1 埋层：**待补/待证**（B61→11 合格、B62→24 越限退、B63 混、B64 全越限退、B65 全合格但位置未定、B66 无相容）；不得把表面同列 11 沿用为内部同层。
