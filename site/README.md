# site/ — 《LLM部署》《deepseek》《deepseek flash》三页的生成器、机读数据与两道门

- `gen_pages.py`：确定性生成器（只读 `page-data.json`，不连集群/网络；同一输入两次生成逐字节一致）。三页：
  `llm/index.html`（栏目入口）→ `llm/deepseek/index.html`（四条线总览）→ `llm/deepseek/deepseek-flash/index.html`（整体方案）。
  **2026-12-10 起（module `2026-12-10.1`，当日 `2026-12-10.2` 修订表 2 口径，`2026-12-10.3` 更新 v2.2 五点与售卖 API 实测）**：三页重写为「≤2 页 A4」精简版——删掉 ① 的历程流水与六张大表，把 ② 昇腾 950PR 更新为
  **8 卡自研 UB_MEM 两级 EP v2.2（decode 图捕获）** 的验收口径与五点性能表（N=1…32；**整节点口径**：8×950PR 是一个 EP8 实例同时服务 N 路请求，Prefill 为批内 N 路合计 tok/s、Decode 为 N 路合计 tok/s、单路用户 = 1 ÷ 每步；实测值本身就是整节点吞吐，不按单卡折算、也不乘以 8——`2026-12-10.1` 曾把 `N ÷ 每步` 误标为「tok/s/卡」，`2026-12-10.2` 全部改为「整节点」并在表注写明。`2026-12-10.3` 起表 2 为 v2.2 逐步直接计时同表重测：N=1 decode 19.58 ms/步 ≈ 51.1 tok/s/用户，旧 N=1「12.99 ms/步 ≈ 77 tok/s」是差额差分伪影已证伪；公网流式中位 19.20 ms/token ≈ 52.1 tok/s，现为售卖主上游），
  ③ B300 压成 5 行规划/门序表（仍不给任何实测数字），④ OpenRouter 改为**双入口对照**（主推 `https://api.ai4everyone.top/ascend-950pr/v1`，
  旧 K8s 线 `/v1` 保留、12-10 现读探针 503）。入口清单、限电口径与能力事实的权威来源是 `docs/openrouter-950pr-provider.md` 与
  `ascend/deploy/serving/README.md`。版式打印优先：表格 7.5pt、正文 8.6pt、A4 9mm 页边距。
- `page-data.json`：唯一易变事实源（schema `deepseek-flash-site/1`）。键：`captured_at` / `edited_at` / `module_version`；
  `card`（`ascend_pill`、`deepseek_row`、`index_highlights`）；`k8s`（线上形态、验收、边界、`observed_at`/`observed` 现读、`api` 旧售卖入口）；
  `ascend`（形态、正确性、等价口径说明、`perf_unit`/`perf_headers`/`perf_rows`/`perf_note`、`api_note`；表 2 表头固定为整节点口径：`整节点 Prefill（tok/s）` / `decode 每步（ms）` / `整节点 Decode（tok/s）` / `单路用户（tok/s）` / `decode 相对 PCIe 基线`）；`openrouter.ascend`（Base/Models URL、验证时刻、
  `checks_total=14`、`model_requests=10`、`max_tokens_sum=496`、`verify_seconds=14.8`、能力/不支持/未声明、限电 `limits`）；`b300`（`status_label` + 5 行 `rows`）。
- `out/`：生成物（三页 HTML + `MANIFEST.json`）。**不要手改**；改 `page-data.json` / `gen_pages.py` 后重生成并跑两道门。
- `check_page_sanitized.py`：**脱敏门**。扫描 `out/**/*.html`、`portal-module/module.json`、`page-data.json`；禁止 IPv4、集群/节点/站点名、内部绝对路径、
  设施术语（含 frp、Caddy、SNI、证书 等）、集群对象名、工单式判定码（含 `verdict=`）、镜像摘要与运行时开关名（含 `sha256`、`engram`、`eplb`、`rdma` 等）、
  16 位以上十六进制串。公开页只给对外摘要，逐条判定行留在 `docs/`、`ascend/`、`k8s/`、`openrouter/`。
- `check_a4_budget.py`：**A4 预算门（2026-12-10 owner「压缩到 2 页 A4 以内」）**。用无头 Chromium（Playwright，`~/.cache/ms-playwright` 的 chromium）
  按 A4、9mm 页边距、打印背景把三页**按阅读顺序内联拼成一份连续文档**打印成 PDF，`pdfinfo` 的 `Pages` 即「本组三页合计页数」，必须 ≤2；
  同时逐页单独打印的页数也须 ≤2。`--evidence DIR` 可把 `cluster.html`、`cluster.pdf` 与逐页 PDF 留在证据目录供人工复核/转图。
  判定行：`SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2 per_page=llm:1,deepseek:1,flash:2 ...`。
- `portal-module/module.json` + `repo-fragment.json`：module 登记与仓库侧登记片段（由 `gen_pages.py --module-dir … --repo-fragment …` 一并写出，内容同源）。
  发布走 opensource 站点的 module release 路线（见 `docs/PLAN-20261208-consolidation-and-k8s-deploy.md` 表 9-2 与 `ascend/deploy/serving/README.md` §6 的页面发布记录）。

## 用法

```bash
cd /data/dev/wt-dsi-openrouter-20261209
python3 -B site/gen_pages.py --data site/page-data.json --out site/out \
  --module-dir site/portal-module --repo-fragment site/portal-module/repo-fragment.json
python3 -B site/check_page_sanitized.py            # PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0
python3 -B site/check_a4_budget.py \
  --evidence /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/a4-final \
  --json-out /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/a4-final.json
# 确定性：连跑两次，比较三页 sha256 与 out/MANIFEST.json 不变
python3 -B site/check_page_sanitized.py --selftest      # 脱敏门阴性反证
```

## 2026-12-10 首轮记录

- 首轮压缩渲染（`a4-run1`）：`SITE_A4_BUDGET verdict=PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2`（一次通过）；
  同轮脱敏门首跑 FAIL 1 条：`page-data.json` 的键名 `serving_note` 命中 `token:serving_`（键名不是页面文案，但门扫描整个数据文件）→ 改名 `api_note` 后 PASS。
- 页面可见字符数（去标签）：flash 9,364 → 3,761；`llm/index.html` 408、`llm/deepseek/index.html` 920；三页合计 5,089 字符、连续打印 2 页 A4。
- 旧页面里的「7 卡 EP7 回退 / 最新版本页 v13.8 / 昇腾 EP7：174.8 tok/s/GPU（N=16）」等表述已全部删除或改为历史口径说明；
  不再链接旧的 7 卡版本页（其字节与版本仍由原流水线管理，属归档历史，不作为现状引用）。

## 2026-12-10 二次修订（module `2026-12-10.2`：表 2 改为整节点口径）

- 触发：owner「《昇腾 950PR 五点性能》我关心的是整个节点的推理性能，不要按单卡计算」。`2026-12-10.1` 把 `N ÷ 每步墙钟` 标成「tok/s/卡」是口径标错：
  8×950PR 是一个 EP8 实例，8 卡协同同一批 N 路请求，不是 8 个独立副本；`ub950-ubmem-5pt-v2.json` 的 `prefill_tok_s_per_rank` 与 `decode_tok_s_per_gpu`
  实测值就是整节点吞吐（脚本里的 `*_agg7 = EP ×` 是按"每 rank 独立 N 路 × 8 副本"外推的名义值，不入公开页）。
- 修订后判定行：`SITE_GEN verdict=PASS pages=3 bytes=25692`（flash `68e4a1ee1aa54066` 14,251 B、deepseek `26679e24c1d84dc1` 6,567 B、llm 不变）；
  两次生成 sha `5fa15ace559ea9e4` MATCH；`PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0`；`SITE_A4_BUDGET verdict=PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2`
  （`a4-node-v2`、`a4-node-final`；线上回读字节复测 `a4-live-2` 同 PASS）；flash 页 `tok/s/卡` / `tok/s/GPU` / `Prefill tok/s/rank` 出现 0 次。
- 发布：`MODULE_RELEASE PASS pages=3 registry_sha256=147a2d9b59cdf499` → `OPENSOURCE_INDEX_COMPOSE PASS index_sha=41c9687c4b78997c` →
  `OPENSOURCE_SYNC PASS checked=4 unchanged=1 changed=3 recorded=3`（deepseek v9→v10、flash v9→v10、首页镜像 v17→v18（上游原生 v16）、llm/index 保持 v6）→
  `mch/web@4254e79ad`（先因远端前进被祖先检查拦下一次，rebase 到 `455ffa485` 后推送）。

## 2026-12-10 三次修订（module `2026-12-10.3`：v2.2 五点逐步直接计时 + 售卖 API 实测）

- 触发：v2.2（N=1 decode 专项优化 + 生产回灌）完成后，公网 API 服务 2026-12-10 16:01 复验 14/14，流式 3×64 token 实测 TTFT 中位 647.36 ms、
  decode 中位 19.203 ms/token（52.08 tok/s）；同时 v2.2 同表同口径五点重测完成（N=1 19.58 ms/step ≈ 51.1 tok/s/用户，旧 N=1 12.99 ms/77 tok/s
  经证实为 margin 差分伪影）。
- `page-data.json` 更新：`captured_at=2026-12-10T16:01+08:00`、`module_version=2026-12-10.3`；表 2 五点换 v2.2 逐步直接计时同表重测（N=1…32，
  含 PCIe 回退同口径列与更正说明）；卡片/首页 highlights/`api_note`/`openrouter.ascend` 更新为 API 流式中位（TTFT 647 ms、decode 19.20 ms/token）
  与公网复验（2026-12-10T16:01:24+08:00、14 项全过、10 请求/上限 496 token、14.8 s）；`latency_note` 增加冷 prompt 形状首次一次性编译时延
  （17–21 s，缓存后消失）与非 SLA 说明。脱敏：不使用任何内部组件/路径/设施词与判定码，发布前跑 `check_page_sanitized.py --selftest` 与正式扫描。
- `gen_pages.py`：表 2 数值从 `page-data.json` 同源读取（N=1 步长/tok/s 不再散落硬编码），版本串统一取 `ascend.ep_version`（v2.2）。
- 发布收口（2026-12-10 16:09–16:12 +08，全部判定行与证据见 PLAN §4.11 表 J3）：
  `mch/deepseek_infer@163015c9b599e196e0e953d33d72ca701504e9e0` → `MODULE_RELEASE verdict=PASS module=deepseek-flash pages=3 skipped=0 registry_sha256=963e63aa9ea398fc`
  → `OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 layout=live-v1 index_sha=0fcb58108dd25ebc`（尾部本地台账写 `PermissionError` 已知残留 rc=2，线上已生效）
  → `OPENSOURCE_SYNC verdict=PASS ... changed=3 recorded=3`（web `affb9444921ce28d446f52852bd29d1ff7995cb6`：index v18→v19、deepseek v10→v11、flash v10→v11，llm/index unchanged）
  → 公网三页逐字节 MATCH（llm `20147451f8b1fb57`、deepseek `f3b6c9f8bacb4a47`、flash `2cbccbdf88461acc`），线上 `PAGE_SANITIZED verdict=PASS files=3 findings=0`
  + `SITE_A4_BUDGET verdict=PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2`；本地生成门记录：`SITE_GEN verdict=PASS bytes=26237`、两次生成确定性 MATCH、
  `PAGE_SANITIZED_SELFTEST PASS`、`SITE_A4_BUDGET` 首轮超页 FAIL（3 页）→ 文案去重后 run3 PASS（run2 浏览器 render_error 均留证）。
