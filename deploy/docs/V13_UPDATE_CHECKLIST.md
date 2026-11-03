# v13 数据到件更新清单（待数据，PRE-V13）

> 当前 `CORRECTION` 状态 = `ACTIVE`；v13 修复后重测数据到件时，按本清单更新并翻状态。
> 工具：`deploy/scripts/update_v13_benchmarks.py`（默认 dry-run，`--apply` 才写）。

## 需要更新的文件

| 文件 | 更新内容 |
|---|---|
| `benchmarks/metrics_graph_sweep.json` | 替换为 v13 17 点（或最终点数）sweep JSON，记录 sha256 |
| `benchmarks/metrics_graph_real.json` / `metrics_eager_static_real.json` / `metrics_graph_eplb1_n16.json` | 若 v13 重跑则替换；否则标注沿用条件 |
| `deploy/docs/RESULTS.md` | 17 点 sweep 表由脚本从 JSON 重生成；A/B 表更新为 v13（若有新 A/B） |
| `deploy/docs/RESULTS_SUMMARY.md` | 新增 v13 段（N=16 现算值），旧 v11 段标注 superseded |
| `README.md` | 「在线页 v13」数字行替换 v11 行；顶部警示改为"v13 已修复/以 v13 为准" |
| `CORRECTION-20261103-capacity-overflow.md` | 状态 `ACTIVE → SUPERSEDED`，加"已被 v13 取代"与 v13 数据 sha |
| `deploy/docs/MEGAMOE_PCIE_STATUS.md` | `STATUS: PRE-V13 → V13`；P0/alignment 状态按 v13 结果更新 |
| `MANIFEST.json` | 重新生成（文件 sha、`correction_20261103` 状态、`v13_update` 段） |
| `deploy/patches/MANIFEST.json` | 仅当补丁变化时更新；否则注明 unchanged |

## 校验步骤（必须全 PASS 才算完成）

```bash
# 0) dry-run 看计划
python3 deploy/scripts/update_v13_benchmarks.py --repo . --sweep <v13_sweep.json> --dry-run
# 1) apply + 本地校验
python3 deploy/scripts/update_v13_benchmarks.py --repo . --sweep <v13_sweep.json> --apply
python3 -c "import json;m=json.load(open('MANIFEST.json'));print(m['v13_update'])"
grep -n "v13\|5 点典型工况\|5pt_bucket_aligned" README.md deploy/docs/RESULTS_SUMMARY.md CORRECTION-20261103-capacity-overflow.md
python3 -c "import json;d=json.load(open(\"benchmarks/metrics_graph_sweep.json\"));assert len(d[\"ladder\"])==5;assert d.get(\"variant\")==\"5pt_bucket_aligned\";print(\"SWEEP_5PT ok\")"
# 2) commit + push（正常 commit，不 force）
git add -A && git commit -m "data(v13): ..." && git push origin main
# 3) 远程/匿名 clone 校验
git ls-remote origin refs/heads/main
TMPH=$(mktemp -d); TMPD=$(mktemp -d)
env -i PATH=/usr/bin:/bin HOME=$TMPH GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null GIT_TERMINAL_PROMPT=0 \
  git clone -q https://gitlab.ai4everyone.top/mch/deepseek_v41f_ascend.git $TMPD/c
sha256sum $TMPD/c/benchmarks/metrics_graph_sweep.json       # 必须 = v13 5 点 sweep sha
python3 -c "import json;d=json.load(open(\"$TMPD/c/benchmarks/metrics_graph_sweep.json\"));assert len(d[\"ladder\"])==5 and d.get(\"variant\")==\"5pt_bucket_aligned\""
grep -h "v13" $TMPD/c/README.md $TMPD/c/deploy/docs/RESULTS_SUMMARY.md | head
grep -h "SUPERSEDED\|superseded" $TMPD/c/CORRECTION-20261103-capacity-overflow.md
rm -rf $TMPD $TMPH
```

## 判定行模板

```
V13_UPDATE verdict=PASS points=5 variant=5pt_bucket_aligned sweep_sha256=<sha> N16_decode_tok_s_per_gpu=<v> N16_prefill_tok_s_per_rank=<v>
REPO_LOCAL_EQUALS_REMOTE verdict=PASS
REPO_PUBLIC_CLONE verdict=PASS clone_sweep_sha256=<sha>
CORRECTION_STATUS superseded v13=<sha>
```
