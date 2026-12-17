# site/ — 《LLM部署》《deepseek》《deepseek flash》三主页面 + deepseek flash 三子页的生成器、机读数据与两道门

> 2026-12-16（module `2026-12-16.1`）：`deepseek flash` 新增 3 个独立子页 `950pr / rtx-pro-4500 / openrouter`，原页对应详情移入子页；主页面保留部署线总览、子页卡、B300 与口径。子页单独打印均 ≤2 页 A4，主三页连续打印仍 ≤2 页 A4。

- `gen_pages.py`：确定性生成器（只读 `page-data.json`，不连集群/网络；同一输入两次生成逐字节一致）。页面：
  `llm/index.html`（栏目入口）→ `llm/deepseek/index.html`（四条线总览）→ `llm/deepseek/deepseek-flash/index.html`（总览）；子页：
  `llm/deepseek/deepseek-flash/950pr/index.html`（950PR 性能/形态/附录 A）、`.../rtx-pro-4500/index.html`（K8s RTX Pro 4500）、`.../openrouter/index.html`（OpenRouter 售卖入口与限电）。
  **2026-12-10 起（module `2026-12-10.1`，当日 `2026-12-10.2` 修订表 2 口径，`2026-12-10.3` 更新 v2.2 五点与售卖 API 实测，`2026-12-10.4` 更新 v2.3 五点同表 + 冷形状预编译覆盖；`2026-12-12.1` 更新 v2.4 五点同窗口重测 + 售卖服务复验）**：三页重写为「≤2 页 A4」精简版——删掉 ① 的历程流水与六张大表，把 ② 昇腾 950PR 更新为
  **8 卡自研 UB_MEM 两级 EP v2.4（decode 图捕获 + 动态 prefill 融合）** 的验收口径与五点性能表（N=1…32；**整节点口径**：8×950PR 是一个 EP8 实例同时服务 N 路请求，Prefill 为短/长提示词增量边际 tok/s、Decode 为 N 路合计 tok/s、单路用户 = 1 ÷ 每步；实测值本身就是整节点吞吐，不按单卡折算、也不乘以 8——`2026-12-10.1` 曾把 `N ÷ 每步` 误标为「tok/s/卡」，`2026-12-10.2` 全部改为「整节点」并在表注写明。`2026-12-10.3` 起表 2 改为逐步直接计时同表重测、旧 N=1「12.99 ms/步 ≈ 77 tok/s」差额差分伪影证伪；`2026-12-10.4` 为 v2.3 同表重测；`2026-12-12.1` 为 v2.4 同窗口基线/候选/PCIe 交替重测：N=1 decode 19.69 ms/步 ≈ 50.8 tok/s/用户、N=4 decode 30.42 ms/步（较 v2.3 −34.5%）与 prefill 边际 +281.2%、生产单图 18.76 ms/步 ≈ 53.3，同表 PCIe decode 全 N 落后 5.5–41.0%），
  ③ B300 压成 5 行规划/门序表（仍不给任何实测数字），④ OpenRouter 改为**双入口对照**（主推 `https://api.ai4everyone.top/ascend-950pr/v1`，
  旧 K8s 线 `/v1` 保留、12-10 现读探针 503）。入口清单、限电口径与能力事实的权威来源是 `docs/openrouter-950pr-provider.md` 与
  `ascend/deploy/serving/README.md`。版式打印优先：表格 7.5pt、正文 8.6pt、A4 9mm 页边距。
- `page-data.json`：唯一易变事实源（schema `deepseek-flash-site/1`）。键：`captured_at` / `edited_at` / `module_version`；
  `card`（`ascend_pill`、`deepseek_row`、`index_highlights`）；`k8s`（线上形态、验收、边界、`observed_at`/`observed` 现读、`api` 旧售卖入口）；
  `ascend`（形态、正确性、等价口径说明、`perf_unit`/`perf_headers`/`perf_rows`/`perf_note`、`api_note`；表 2 表头固定为整节点口径：`整节点 Prefill（tok/s）` / `decode 每步（ms）` / `整节点 Decode（tok/s）` / `单路用户（tok/s）` / `decode 相对 PCIe 基线`）；`openrouter.ascend`（Base/Models URL、验证时刻、
  `checks_total=14`、`model_requests=10`、`max_tokens_sum=496`、`verify_seconds=14.8`、能力/不支持/未声明、限电 `limits`）；`b300`（`status_label` + 5 行 `rows`）。
- `out/`：生成物（六页 HTML + `MANIFEST.json`）。**不要手改**；改 `page-data.json` / `gen_pages.py` 后重生成并跑两道门。
- `check_page_sanitized.py`：**脱敏门**。扫描 `out/**/*.html`、`portal-module/module.json`、`page-data.json`；禁止 IPv4、集群/节点/站点名、内部绝对路径、
  设施术语（含 frp、Caddy、SNI、证书 等）、集群对象名、工单式判定码（含 `verdict=`）、镜像摘要与运行时开关名（含 `sha256`、`engram`、`eplb`、`rdma` 等）、
  16 位以上十六进制串。公开页只给对外摘要，逐条判定行留在 `docs/`、`ascend/`、`k8s/`、`openrouter/`。
- `check_a4_budget.py`：**A4 预算门（2026-12-10 owner「压缩到 2 页 A4 以内」）**。用无头 Chromium（Playwright，`~/.cache/ms-playwright` 的 chromium）
  按 A4、9mm 页边距、打印背景把三页**按阅读顺序内联拼成一份连续文档**打印成 PDF，`pdfinfo` 的 `Pages` 即「本组三页合计页数」，必须 ≤2；
  同时逐页单独打印（含 3 个子页）的页数也须 ≤2。`--evidence DIR` 可把 `cluster.html`、`cluster.pdf` 与逐页 PDF 留在证据目录供人工复核/转图。
  判定行：`SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2 per_page=llm:1,deepseek:1,flash:1 subpages=950pr:1,rtx:1,openrouter:1 ...`。
- `portal-module/module.json` + `repo-fragment.json`：module 登记与仓库侧登记片段（由 `gen_pages.py --module-dir … --repo-fragment …` 一并写出，内容同源）。
  发布走 opensource 站点的 module release 路线（见 `docs/PLAN-20261208-consolidation-and-k8s-deploy.md` 表 9-2 与 `ascend/deploy/serving/README.md` §6 的页面发布记录）。

## 用法

```bash
cd /data/dev/wt-dsi-openrouter-20261209
python3 -B site/gen_pages.py --data site/page-data.json --out site/out \
  --module-dir site/portal-module --repo-fragment site/portal-module/repo-fragment.json
python3 -B site/check_page_sanitized.py            # PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0
python3 -B site/check_a4_budget.py \
  --evidence /data/dev/tmp/ascend-ub950-n4opt-20261211/site_evidence/a4_v24_r3 \
  --json-out /data/dev/tmp/ascend-ub950-n4opt-20261211/site_evidence/a4_v24_r3.json
# 确定性：连跑两次，比较三页 sha256 与 out/MANIFEST.json 不变
python3 -B site/check_page_sanitized.py --selftest      # 脱敏门阴性反证
```

> 证据落点：3FS 于 2026-12-11 起不可用，新证据根统一 `/data/dev/tmp/ascend-ub950-n4opt-20261211/`；
> 2026-12-10 及更早记录中的 `/hf3fs-jd/...` 路径为历史留证，不再要求当前存在。

## 2026-12-15 修订（module `2026-12-15.1`：合并 7 卡开发机历史页入附录 A + 页首表 1）

- 触发：owner 要求将 `/projects/opensource/llm-deploy/index.html` 入口下的页面合并为《deepseek flash》单页；主线保留四条部署线，历史 7 卡 950PR 开发机只进附录 A。本副本基线为 module `2026-12-13.2`（`out/MANIFEST.json` 与 `portal-module/module.json` 一致）；下方 `[待公网发布] 2026-12-13` 段落是更早的本地记录，不描述本轮基线。
- 页面变更（`gen_pages.py` + `page-data.json`）：
  - 页首新增 **表 1：DeepSeek 推理部署线一览**（K8s / 昇腾 950PR ×8 v2.5 / B300 / OpenRouter；五列：部署线/形态/状态（验收/现态，含时间）/口径边界/详见）；KPI 与状态拆开验收与当前态：K8s `已验收（单组非 HA，12-08）` + `当前公网 503 · 未在服务（12-10 18:01）`；950PR `已验收 · 主上游` + `2026-12-13 18:22 服务验收完成` + 非 SLA；B300 `规划中 · 未实施`；OpenRouter 950PR `已公网验证`，K8s 线入口保留当前 503。
  - 保留 **表 2**（950PR v2.5 五点）、**表 3**（B300 规划）、**表 4**（OpenRouter 售卖入口）；表 2 注压缩为六点必读口径（整节点 / 重复与统计 / 相对基线 / Prefill / 不可混读 / 时延量级），保留不按单卡折算、NPU 利用率未采集、PCIe 单 run 不可称两轮、+0.2830%～+1.1289% 与 ±1% 漂移重叠、第 6 列是耗时降幅非吞吐提升、N=1 五点口径与生产 profile 不可混读、N=4 边际 Prefill −6.256%（严格时间 −6.194%）、N=32 跨 3 步、历史不可混比。
  - 新增 **附录 A：7 卡 950PR 开发机历史实验（历史/实验，非生产，不与表 2 混比）** 与 **附表 A1**：7×950PR PCIe 开发机（无 UB）、EP7 + HCCL 回退、Graph-safe 7/7、112 路并发（7×16）、v13.5 N=16 的 Prefill 1674.5 tok/s/卡、Decode 174.8 tok/s/卡、单路 10.93 tok/s、TTFT_est 999 ms、TTFT_batch 2526.1 ms、v6 历史峰值 11696/8589 tok/s（仅历史对照，v6 旧配置）、v13.6–v13.8 为 gated 门控版本默认关闭（OFF）；冻结 2026-11-08。
  - 脱敏：不含 IP、SSH、frps、TLS、`/home/mch` 等内部路径、旧仓库 a5 命令、判定码、哈希或运行时开关；旧页复杂实验表、SVG、版本调优与复现命令不合并。
  - 页脚增加 `分类门户 llm-deploy` 链接（`../../../llm-deploy/index.html`）；面包屑链接保持；`title` / `h1` 仍为 `deepseek flash`。
  - `page-data.json`：新增 `history_7card` 块，`load_data` 校验 4 行 × 3 列、冻结日期 2026-11-08 与必需历史事实；`edited_at=2026-12-15T11:20:00+08:00`、`module_version=2026-12-15.1`、`captured_at` 保持 `2026-12-13T18:22:42+08:00`；`build_registry` 的 summary 增加附录 A 说明。
  - 打印版式：三页连续 ≤2 页 A4；打印字号/间距小幅收紧（正文 8pt、表格 6.9pt、页边距 9mm 不变），表 1–4 与附录 A 仍可见。
- 本地门禁与产物（私有副本日志在 `logs/`，A4 证据在 `tmp/a4_final/`）：
  - `SITE_GEN verdict=PASS pages=3 bytes=30402 edited_at=2026-12-15T11:20:00+08:00 release_ready=yes`；`SITE_GEN_GUARD_SELFTEST verdict=PASS want=7 caught=7`；两次生成 6 个文件 sha256 MATCH（`logs/hashes_final_run1.txt` / `logs/hashes_final_run2.txt`）。
  - 生成物 sha256（前 16 位）：llm `e611d94da79d62bf`、deepseek `1c1d6ffe45744802`、flash `f34d0ae8ee977ac6`；`MANIFEST.json` `2fc36bb19d161c52`；`module.json` `2b28c1a7efe67776`；`repo-fragment.json` `4ace9323b910f647`。
  - `PAGE_SANITIZED_SELFTEST verdict=PASS want=8 caught=8 clean_sample_findings=0`；`PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0`。
  - `SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2 per_page=llm:1,deepseek:1,flash:2 cluster_pdf_bytes=760966`。
- 发布状态：**本地合并与门禁已通过，尚未发布**。本轮只写私有副本，不联网、不 ssh、不 git push；正式发布由 owner 走 opensource module-release 路线，并在发布前现读确认 `module_version 2026-12-15.1` 未被占用。发布命令（本任务未执行）：
  ```bash
  python3 -B site/gen_pages.py --data site/page-data.json --out site/out \
    --module-dir site/portal-module --repo-fragment site/portal-module/repo-fragment.json
  python3 -B site/check_page_sanitized.py --selftest && python3 -B site/check_page_sanitized.py
  python3 -B site/check_a4_budget.py --evidence /data/dev/tmp/<EVIDENCE_DIR>
  # 然后按既有 module_release / compose / 公网回读流程发布并留证
  ```
- 上游文档待同步（不在本副本）：`docs/PLAN-20261209-ascend-ul950pr-ub-deploy.md`（补记 module `2026-12-15.1` 合并范围、门禁判定行与发布/回滚状态）；`docs/openrouter-950pr-provider.md`、`ascend/deploy/serving/README.md` 如需引用新表号，补附录 A / 附表 A1；分类门户 `llm-deploy/index.html` 与栏目页 `llm/deepseek/index.html` 按 IA 建议同步卡片状态（本任务不改）；旧 `ascend-950pr-dsv41f.html` 历史页脱敏/重定向待办。

## 2026-12-12 修订（module `2026-12-12.1`：v2.4 五点同窗口重测 + 售卖服务复验）

- 触发：v2.4（N=4 decode 静态融合 C1 + 动态 prefill/TTFT 融合 C2 + serving TLS 接纳修复）完成部署与服务验收
  （PLAN §4.14 表 V/W/X/Y）：同窗口官方五点 ubmem N=1/4/8/16/32 decode 19.69/30.42/41.21/55.81/80.99 ms、
  prefill 1214.3/13260.3/3407.5/2409.0/1955.4 tok/s、TTFT 272.48/319.12/514.08/929.03/1849.73 ms；N=4 decode −34.5%、
  prefill 边际 +281.2%、TTFT −19.5%，N=1/8/16/32 不回退；同表 PCIe decode 全 N 落后 5.5–41.0%；
  生产 profile 18.7821/18.7614 ms/步；公网 full 14/14（2026-12-12T22:34:46+08:00，10 请求/上限 496 token，17.9 s）、
  limits 8/8（22:35:03）、`/metrics` 本机+公网 PASS、新进程冷形状缓存 0 增长、流式两轮 3×64 中位 TTFT 566.5–808.7 ms、
  decode 20.35–22.33 ms/token（样本差异大、非 SLA）。
- `page-data.json` 更新：`captured_at=2026-12-12T22:35+08:00`、`module_version=2026-12-12.1`、`ep_version=v2.4`；表 2 换
  v2.4 同窗口五点（PCIe 对照列全部为「快」5.5–41.0%）；`perf_note` 写明 Prefill 为短/长提示词增量边际口径与同窗口交替重测；
  卡片/首页 highlights/`openrouter.ascend` 更新为 `verified_at=2026-12-12T22:34:46+08:00`、`latency_note`、能力与限电参数不变；
  K8s 线现读保持 12-10 18:01 503 记录不变。`gen_pages.py`：KPI ② 与表 1 行 ② 从 `page-data.json` 同源读取 N=1/N=4 步长；
  ④ 与表 4 状态日期从 `verified_at` 派生；页脚精简一行以留出 A4 预算。脱敏政策不变（无内部组件/路径/设施词/判定码/开关名）。
- 门（证据 `EVN/site_evidence/`）：`SITE_GEN verdict=PASS pages=3 bytes=26099`（llm `e63c3fdccbef99ec`、deepseek
  `af024050616743c6`、flash `5e807572e7ea915d`），两次生成 sha256 MATCH；`PAGE_SANITIZED_SELFTEST PASS want=8 caught=8`、
  `PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0`；**A4 首轮 FAIL**（cluster_pages=3，留证 `a4_v24.json`）与
  **二次 FAIL**（仅 flash 页脚溢出到第 3 页，留证 `a4_v24_r2.json`）→ 文案精简后第三次
  `SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2 per_page=llm:1,deepseek:1,flash:2 cluster_pdf_bytes=749246`。
- 发布收口（22:38–22:45 +08，证据 `EVN/site_evidence/`、`EVN/web_evidence/`）：
  `mch/deepseek_infer@2c61cc58a0c3047ca5c86fc6e322c245823468f5`（`76d0284..2c61cc5`，祖先检查 + `ls-remote` 回读
  `PUSH_VERIFY=PASS`）→ `MODULE_RELEASE verdict=PASS module=deepseek-flash pages=3 skipped=0
  registry_sha256=87827aa3336c0c6c`（dry-run PASS；三页 update 为 `e63c3fdc`/`af024050`/`5e807572`）→
  `OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 layout=live-v1 index_sha=2021ab8d7c2d42e6`（PUBLIC_READ×3；
  infra 身份 rc=0，台账 v16→v17）→ `OPENSOURCE_SYNC verdict=PASS upstream=77 checked=4 unchanged=0 changed=4 recorded=4
  repaired=0 skipped_non_upstream=0 failed=0 mode=write deferred=0`（mch/web `445b7773a7df8a8016bd6301c89c8307e9b144aa`：
  index v20→v21 镜像 live `96468487cf47`（上游原生 v17）、llm/index v6→v7、deepseek v12→v13、flash v12→v13；门
  `LOCAL_PATH_ANNOTATION PASS pages=745`、`PAGE_VERSIONS PASS pages=103`、`PAGE_VERSION_INJECT PASS ok=26 needs=0`、
  `OPENSOURCE_PAGES PASS live drift=0 problems=0`（`upstream_drift=7` 非本组单列）；`WEB_PRECOMMIT verdict=PASS checks=11
  staged=5`；push `6ea61dcaa..445b7773a` `PUSH_VERIFY=PASS`；`/data/dev/web` ff 至 445b7773a 且干净）
  → `OPENSOURCE_PUBLISH verdict=PASS pages=3 published=0 skipped=3 failed=0 … skipped_upstream=3 helper_ok=2
  helper_layout=live-v1`（dry-run 预检，三页均 managed_upstream）→ 公网三页匿名逐字节 MATCH（llm `e63c3fdccbef99ec`、
  deepseek `af024050616743c6`、flash `5e807572e7ea915d`），根首页 sha `2021ab8d7c2d42e6`（41,329 B）断言「UB_MEM v2.4」
  「N=4 decode 30.4 ms/步（−34.5%）」「单路 50.8 tok/s/用户」各 ×1、旧 v2.3 值 0；线上字节
  `PAGE_SANITIZED verdict=PASS files=5 findings=0`、`SITE_A4_BUDGET verdict=PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2
  cluster_pdf_bytes=749245`；infra 页面链 `CHAIN_CHECK verdict=PASS`。首轮失败留证：A4 run1/run2 FAIL、`LIVE_VERIFY`
  首轮断言字串笔误、web hook install cwd 误报、发布 dry-run 首轮误用 infra 版参数（详见 PLAN §4.14 / EVN 台账）。

## [待公网发布] 2026-12-13 修订（v2.5：动态 prefill 五开关 + mHC T≤64 融合；module `[待发布前现读 live/registry 确认未占用；候选 2026-12-13.1，占用或跨日则重定日期段]`）

- **前置（已完成部分）**：生产部署+服务验收已完成并回填 PLAN §4.15——`DEPLOYV25_VERDICT=PASS t=2026-12-13T18:08:42+08:00`（`MainPID=2052646 NRestarts=0 npu_ok=8`、warm 1358→1365、三文件 sha `51fadaa6…`/`2372e6f6…`/`ab669896…`、`_C.so 755caa8e…` 未重编、`mhc_probe=skipped` 未记为 PASS）、`SERVICE_GATE_V25_VERDICT=PASS t=2026-12-13T18:22:42+08:00`（full 14/14、limits 8/8、四缓存 pre=post_cold=final `969/1284/1365/1393`、journal 0）。证据 `EVN/deploywin_v25_20261213T1756/`、`EVN/service_evidence/v25_20261213T1830/run_20261213T182209_all/`。
- **仍未齐（不得发布）**：owner 未拍板 **O4**（Prefill 展示形式与表 2 第 6 列/`perf_headers[5]` 方案；N=4 边际 prefill 10825.880 vs 同窗基线 11548.400 = −6.256%（字段中位；时间中位 −6.194%）须如实保留、禁隐藏、禁混旧 v2.4 13260.3）；公网 **U4** 未恢复（443/13002 refused、frps2 无监听、根因未定）⇒ 不得 push/module_release/compose/CHAIN_CHECK。module 版本 `[待公网恢复后现读 live/registry 确认未占用]`（仅本地四源 16:06 检索占用 0，live=UNKNOWN；候选 `2026-12-13.1`，跨日重定日期段；`T2/page-release-map/release_checklist.md`）。
- **本轮不改不发布**：`site/page-data.json`、`gen_pages.py`、`site/out` 全部未改（基线：`page-data.json 054bc3bf…`、module `2026-12-12.1`、`out/MANIFEST.json 71b494a9…`、三页 `e63c3fdc…`/`af024050…`/`5e807572…`）；页面性能 `perf_rows`/`perf_note` 真源仍为 W4b 同窗筛选五点（筛选≠生产验收），部署/验收不重跑 official 性能。
- **待回填（O4 拍板 + 公网 U4 恢复后）**：`page-data.json` 的 `captured_at`（候选=服务验收完成时刻 2026-12-13T18:22:42+08:00）/`edited_at`/`module_version`、`openrouter.ascend` 验收/能力/limits 字段（现读 config 白名单：`max_output_tokens=1024`、`default_max_output_tokens=512`、`max_concurrent=4`、`max_model_len=32768`、`duty_cycle_max=0.5`、`duty_window_seconds=300`、`retry_after_seconds=30`、`serial=true`↔`max_num_seqs=1`、`max_body_kib=256`↔`max_body_bytes=262144`；运行值来自 config、非硬编码、非 SLA；探针不覆盖 413/context/duty/Retry-After 数值断言）、`k8s` 限电字段保持 12-10 现读与 503 现读；`perf_headers[5]` 更名与披露（每臂 2 run×3×16、固定顺序非 ABBA、±1% 漂移、字段口径、PCIe 单 run 无重复、N=1 不可写 TTFT 全领先、51.06 tok/s 为五点实验口径非服务 `profile_n1`（生产部署窗口 r1/r2 中位 19.1961/18.8086 ms，`steps_9=13`）、`partial=true` 为脚本残留）；生成门/脱敏/A4/发布收口/回滚点/首轮失败按既有模板逐项留证（`SITE_GEN`/`PAGE_SANITIZED`/`SITE_A4_BUDGET`/`MODULE_RELEASE`/`CHAIN_CHECK` 均 `[待发布后回填]`，未现读未 PASS 不得写发布完成；凭据只记路径不写值）。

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

## 2026-12-10 四次修订（module `2026-12-10.4`：v2.3 五点同表重测 + 冷形状预编译实测）

- 触发：v2.3 遗留 ROI 收口完成（PLAN §4.12：ROI-1 DeepGEMM 预编译缓存根覆盖 30,317 调用 / 1,284 条目，服务 6 个新 prompt
  形状 37–2057 token 首 token 0.17–1.39 s、三处缓存零增长；ROI-2 UB 段拷贝 2.07× + 五点同表 ubmem/pcie 重测；
  ROI-3 AIVEC 334 根因与 DP 图形状安全三层修复/守护；ROI-4 `/metrics` 与功耗实测）。
- `page-data.json` 更新：`captured_at=2026-12-10T18:20+08:00`、`module_version=2026-12-10.4`、`ep_version=v2.3`；表 2 换 v2.3
  同表五点（N=1 19.82 ms/步 ≈ 50.5 tok/s/用户；N=32 88.35 ms，相对 PCIe 慢 2.7%；Prefill N=1/4/8/16/32 = 1140.4/3530.2/
  2154.9/1754.6/1511.9 tok/s）；卡片/首页 highlights/api_note/latency_note 更新为生产单图 18.83 ms/步、公网 full 复验
  2026-12-10T18:17:12+08:00（14/14、10 请求/上限 496 token、11.8 s）、流式两次中位 TTFT 609–712 ms 与
  decode 14.7–22.3 ms/token（采样差异大、非 SLA）、新提示词长度首次 0.2–1.4 s 不再付十秒级编译；K8s 现读更新为 18:01 503。
- 门：`SITE_GEN verdict=PASS pages=3 bytes=26286`（llm `20147451f8b1fb57`、deepseek `2a0cb5015881b626`、flash
  `b878289e58c63c5b`），两次生成 sha MATCH；`PAGE_SANITIZED_SELFTEST verdict=PASS want=8 caught=8`、
  `PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0`；**A4 首轮 FAIL**（cluster_pages=3，留证
  `a4-2026-12-10.4-run1-FAIL.json`）→ 文案精简后 `SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2
  per_page=llm:1,deepseek:1,flash:2 cluster_pdf_bytes=761612`。
- 发布收口（18:20–18:26 +08，全部判定行见 PLAN §4.12 表 J4）：`mch/deepseek_infer@ef28cb1f07c38c20f24718bec1033685016ff54f`
  → `MODULE_RELEASE verdict=PASS module=deepseek-flash pages=3 skipped=0 registry_sha256=a9bad0f0f716d1dd`（dry-run PASS；
  首轮真发漏 `--i-confirm` rc=2 留证）→ `OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 layout=live-v1
  index_sha=5e4c7bdc9e39e41e`（以 infra 身份运行 **rc=0**，本地台账 v15→v16 前进，PermissionError 残留清零）
  → `OPENSOURCE_SYNC verdict=PASS upstream=77 checked=4 unchanged=1 changed=3 recorded=3`（web
  `76912f9bc2f78a12e8e940a4f21d26bf9eeb120c`：index v19→v20 镜像 live `759792ecc37f`、native v16；deepseek v11→v12；
  flash v11→v12；llm/index unchanged v6；`WEB_PRECOMMIT PASS checks=11 staged=4`）
  → 公共三页匿名逐字节 MATCH（llm `20147451f8b1fb57`、deepseek `2a0cb5015881b626`、flash `b878289e58c63c5b`），根首页
  sha `5e4c7bdc9e39e41e` 含「UB_MEM v2.3」「50.5 tok/s/用户」；线上字节 `PAGE_SANITIZED PASS files=5 findings=0`、
  `SITE_A4_BUDGET PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2`；`publish_opensource --dry-run` PASS
  （3 页均 managed_upstream skip；首轮以 infra 运行时默认证据目录权限失败留证）；`/data/dev/web` fast-forward 至
  `76912f9bc` 且工作树干净。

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
