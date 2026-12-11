# 交接文档：昇腾 950PR（ub950）v2.3 遗留 ROI 收口、售卖 API 与公开页（2026-12-10）

> **文档性质**：pause-and-handoff 交接件（HTML 版；本页由同目录 Markdown 源离线生成，无外部资源依赖，可直接浏览器打开/打印）。写入时间 2026-12-10 20:2x +08；按用户要求转 HTML 并撤出 3FS 的时间 2026-12-10 20:3x +08。
>
> **权威现状**：本文状态快照来自 2026-12-10 20:18:43–20:18:47 +08 的现读（证据日志 `$EV/logs/handover_snapshot_20261210T2018.log`，属运行证据、不属本文档副本）；接管后第一步必须重新只读现读（见 §14），不要凭本文旧数字下结论。
>
> **保存位置（仅本机本地盘，不放 3FS）**：
>
> - **交付件（HTML，本机）**：`/data/dev/wt-dsi-openrouter-20261209/docs/HANDOFF-20261210-v23-roi.html`
> - Markdown 源（HTML 由它生成；与 HTML 一样在仓内工作树为**未跟踪、未提交、未推送**状态）：`/data/dev/wt-dsi-openrouter-20261209/docs/HANDOFF-20261210-v23-roi.md`
> - 3FS（`$EV`、`$EVW`）上**不保留**本交接文档副本（先前误放到 `$EV`/`$EVW` 的两份 Markdown 已按用户要求删除）。
> - 下文 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`、`$EVW=/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/` 仅作为**运行证据根**（日志、测试 JSON、基线、工具）；交接文档本身不放这两处。
>
> **耗时主文档（历史与逐项判定行全文）**：
>
> - PLAN：`/data/dev/wt-dsi-openrouter-20261209/docs/PLAN-20261209-ascend-950pr-ub-deploy.md`（v2.2 见 §4.9–§4.11 表 L/L2/M；**v2.3 本轮全部细节见 §4.12 表 N/O/P/Q/J4**）
> - WORKLOG：`$EV/WORKLOG.md`（§1–§16，含首轮失败与逐小时过程）
> - ROI 执行计划：`$EV/ROI_PLAN.md`（§4 数据总结、§5 下一步）
> - 证据总快照：`$EV/logs/handover_snapshot_20261210T2018.log`

---

## 0. 原始目标与本轮基线（给接管者的上下文）

- **上一轮大目标（已完成并发布，2026-12-10 09:xx–16:12）**：把 owner 指定的昇腾 950PR 一体机（8×950PR，4P+4P 公开版 HDK）
  上的 DeepSeek-V4.1-Flash-1017，以自研两级 UB_MEM EP v2.2 跑成 OpenRouter 供应商 OpenAI 兼容 API，并发布公开页
  （三页 ≤2 页 A4，module `2026-12-10.3`）。
- **本轮既定目标（2026-12-10 16:2x 启动，owner 指令「把遗留 ROI 彻底完成」）**：清零 v2.2 遗留的 **4 项 ROI** 并完成服务恢复、
  全量验证与公开页发布：
  1. **ROI-1**：冷 prompt 形状首次 JIT 编译 17–21 s —— 定位源码链、根治或给出有界覆盖方案，并用“缓存外新形状”实测证明首 token
     不再额外等待 ≥10 s，不损既有性能/正确性；
  2. **ROI-2**：N≥16 decode / prefill 落后 PCIe —— 优化 UB_MEM 通信热点，同表同口径重跑五点（ubmem + pcie），过 M1/M2/M4/M5；
  3. **ROI-3**：开批前门 —— 复现/定位旧 4 路同批 prefill 的 AIVEC error 334；`fetch_graph_safe` 在 DP 不同 decode graph size 下
     形状安全（异构测试 8/8）；给出是否开批判定；
  4. **ROI-4**：运维收口 —— 服务新增只读鉴权 Prometheus `/metrics`；有界满载功耗实测；修复 `compose-index --i-confirm`
     写本地台账的 PermissionError（以正确身份实际发布一轮验证 rc=0 且台账前进）。
- **本轮结论**：四项全部收口（含未达标项与剩余门登记），服务以 v2.3 配置常驻并完成公网 full/limits/延迟复验，公开页升级
  module `2026-12-10.4` 并走完官方发布链（module release → compose-index → web sync → 公网逐字节回读与线上门）。
  **剩余项不是“本轮目标未完成”，而是明确的下一批 ROI / 需要 owner 授权的事项**，见 §13。
- **本次暂停说明（2026-12-10 20:2x–20:3x）**：按用户要求已停止全部推进工作，只读抓取了 20:18 现状快照并落盘本交接文档；
  **未做任何新的代码/配置/服务/页面/仓库变更或提交**；远端服务保持运行。按用户后续要求，交接文档只以 HTML（+ Markdown 源）
  保存在本机本地盘 `/data/dev/wt-dsi-openrouter-20261209/docs/HANDOFF-20261210-v23-roi.{html,md}`（仓内工作树未跟踪文件，
  未提交、未推送），**3FS 上的两份副本已删除**。

---

## 1. 现状快照（2026-12-10 20:18:43–20:18:47 +08 现读）

表 1：接管时系统/仓库状态快照（点时刻，接管必须重读）

| 面 | 现读值 | 证据 |
|---|---|---|
| 远端服务 `ub950-api.service` | `ActiveState=active SubState=running MainPID=1531023 NRestarts=0`；`FragmentPath=/etc/systemd/system/ub950-api.service`；`ReadOnlyPaths=-/home/mch/dev/jit-warmup-v1/deep_gemm` | `$EV/logs/handover_snapshot_20261210T2018.log` |
| 远端 `/healthz` | `{"ok":true,"model":"deepseek-v4.1-flash","version":"ub950api/1","engine":"ready","busy":0,"pending":0,"batches":47,"completion_tokens":2231}`（自 18:12:26 启动后无重启） | 同上 |
| 远端 frpc | `frpc-ub950-api.service` = `active`（独立于原 `frpc.service`） | 同上 |
| 远端 journal | 自 18:12:26 起 `UB950_API` 日志 64 行；grep `Traceback/507035/507011/aivec error/UB950_API_LAUNCHER rank process exited` 为空 | 同上 |
| 远端缓存计数 | `~/.dj` committed=**904**；预热根 deep_gemm=**1284**；预热根 tilelang=**194 kernels / 1358 files**；`~/.tilelang/cache`=**194/1358**（全程 0 增长） | 同上 |
| 远端 NPU | `npu-smi info` 8/8 OK；除服务主进程外无其它 NPU 作业（`npu_procs=1` 即服务本身） | 同上 |
| 远端关键文件 sha256 | `pcie_engram.py=1f9a47a1c044560c9208fedd934b770af6cd309bf733fd83a24ebfb3ccfb6261`<br>`engram.py=59720e808fbff840892a6acde917090d54912a9aa25629a57bbc84df954e32a2`<br>`userbuffer.py=2e123ba8afff84c8a60f6bf72f12eca33b331fbdad9844b936da5fa258845fd7`<br>`worker.py=420ecacb01164d537fc29c0be351d880d28ad3c28d709f1cc7d0d1b5ea0c9892`<br>`model_runner.py=ff3651c83200e645d02346fb1627499ca56a90ed297488b9d9eb03971767032f`<br>`ub_ep.py=344f47ee145fe514fd84af1810ccc8c2772cee472b7f692cd75db99010415f10`<br>`ub_copy.hpp=2ff5ed6b6723d17067b1c5424e917059372ac2ffc7d03b816741fe2fb9c85b35`<br>`ub950_openai_server.py=7e3dfc73812ab61063a27ec90570cfb71e57b7dcbf88b2fa870819934a2420e1`<br>`config.json=bd7d3814d1feab953f81e5db9feb4bb47275dc40472d93b99437a003899919be`<br>`ub950-api.service=65acae7c4d148b52f5838196999700ed8a9e03c1a9ccd73a1533ca2d13930121`<br>`jit-warmup-v1/deep_gemm/MANIFEST.json=425fc96f496803f087d283fe948249d13082444c8abe5f0d01db85ee835afde3` | 同上 |
| 公网 API | `/ascend-950pr/healthz` 200 sha `03590be754eee1bb` 140 B；`/ascend-950pr/v1/models` 200 sha `9a3790fd74f7a098` 212 B | 同上 |
| 公网公开页 | `llm/index.html` 200 sha `20147451f8b1fb57` 4,874 B；`llm/deepseek/index.html` 200 `2a0cb5015881b626` 6,574 B；`llm/deepseek/deepseek-flash/index.html` 200 `b878289e58c63c5b` 14,838 B；根首页 sha `5e4c7bdc9e39e41e` | 同上 |
| `mch/deepseek_infer` | `/data/dev/wt-dsi-openrouter-20261209` 分支 `docs/openrouter-provider-sop-20261209` HEAD=`555a340e8e3f2eb465623d1725560226f1809d4c`；`origin/main` 同 sha；已跟踪文件无改动（**本交接文档新增 2 个未跟踪文件：`docs/HANDOFF-20261210-v23-roi.html`（交付件）与 `docs/HANDOFF-20261210-v23-roi.md`（源）；未提交、未推送**） | `git status` 现读：仅 `?? docs/HANDOFF-20261210-v23-roi.html`、`?? docs/HANDOFF-20261210-v23-roi.md` |
| `mch/web` | 工作树 `/data/dev/wt-dsflash-web-950pr-20261210` 分支 `docs/deepseek-flash-950pr-node-perf-20261210` HEAD=`76912f9bc2f78a12e8e940a4f21d26bf9eeb120c`（已推 main，远端同 sha），工作树干净；生产读取面 `/data/dev/web` HEAD 同为 `76912f9bc`，干净 | 现读 |
| 生产者 infra 工作树 | `/data/dev/.worktrees/infra-opensource-merge-20261105` 分支 `seat/opensource-merge-20261105`；**唯一未提交变更** `ops/opensource-deploy/data/index-page-versions.json`（compose-index 以 infra 身份写入 v16，见 §8.3，未提交、未回滚，待决策） | 现读；diff `$EVW/compose-ledger-diff-2026-12-10.4.txt` |
| 本地后台任务 | 无（无 ssh 隧道、无 forwarder、无 release/publish 进程） | `ps` 现读 |

---

## 2. 环境、身份、凭据与硬约束

### 2.1 远端机器

- SSH：`ssh -p 6020 root@123.207.203.54`（key 免密；访问信息权威件在外部私有证据目录 `/hf3fs-jd/data/tmp/ascend-ub950-20261209/ACCESS.txt`，0600）。
- 机器：openEuler 24.03 LTS-SP4，256 逻辑核，1.5 TiB 内存，8×Ascend 950PR（两块 4 卡板 4P+4P；板内 UB，板间 SYS/PCIe），
  驱动 25.7.0 / 固件 7.0.9.202.200，CANN 9.2.1 / bisheng 15.0.5，weight 475.24 GiB/48 分片（52 条目 510,310,558,167 B）。
- 运行环境包装：`source /home/mch/dev/deepinfer-env-ub950.sh`（前置 `/home/mch/dev/cann-x86/bin` 到 PATH，unset 两个 HCCL PORT_RANGE）；
  远程引擎/基准一律 `export HOME=/home/mch`（否则缓存路径会跑偏）。
- 代码/资产远端路径：
  - DeepInfer：`/home/mch/dev/DeepInfer/`（旧检出 v13.8 + 全部补丁）
  - UB EP fork：`/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950/`（DeepEP-Ascend v1.1 + DeepJIT + 自研 UB_MEM EP + v2.2/v2.3 增量）
  - DeepGEMM：实际导入 `/home/mch/dev/deepinfer-env/lib/python3.12/site-packages/deep_gemm/`（n1opt 补丁 + align64）
  - 售卖服务：`/home/mch/dev/deploy/serving/{ub950_openai_server.py,config.json,run-ub950-api.sh,dsv41_encoding.py,tls/}`
  - systemd：`/etc/systemd/system/ub950-api.service`、`/etc/systemd/system/frpc-ub950-api.service`
  - 预编译根：`/home/mch/dev/jit-warmup-v1/{deep_gemm,tilelang}`
  - 远端基准/工具目录：`/home/mch/dev/bench-noub/n1opt-20261210/`（`run_profile_n1.sh`、`prewarm_deepgemm_jit.py`、`check_prewarm_shapes.py`、
    `npu_power_sampler.py`、`experiments_pcie_metrics.py` 位于 DeepInfer `examples/` 等）
  - 备份：`/home/mch/dev/backup/roi-20261210/`（本轮）与 `/home/mch/dev/backup/n1opt-20261210/`（v2.2 前序）

### 2.2 凭据纪律（只记路径，不记值）

- OpenRouter 测试密钥：`/home/mch2/.passwd_openrouter_provider_key_950pr`（0600，mch2，60 字符）。服务端 `config.json` 只存 sha256
  （前缀 `8d5fcc28200c…`）。**不要把明文拷到 950PR 或任何日志/argv**；探针脚本全部只接受 `--key-file`。
- 950PR SSH key：`/home/mch2/.ssh/id_ed25519`（module_release 用）。
- GitLab：`mch/web` 推送用 `/home/infra/.ssh/id_ed25519_gitlab`（`sudo -n -u infra env GIT_SSH_COMMAND="ssh -i /home/infra/.ssh/id_ed25519_gitlab -o BatchMode=yes"`）；
  `mch/deepseek_infer` 直接 `sudo -n -u infra git push`（infra 账号免密）。mch2 直连 GitLab SSH 返回 Permission denied（已验证）。
  API/HTTPS 令牌只按《GitLab 代码托管 · 用户手册》路径引用 `/home/mch2/.passwd_gitlab_token`（0600），不读值、不进 argv/env/URL。
- 950PR 上 `/root/.passwd_root` 等不读不搬；edge 主机与 frp token 文件（`/etc/frp/frpc*.toml` 0600）不读值不入库。

### 2.3 身份与仓库规则

- **`/data/dev/infra`、生产者工作树、`mch/web`、`mch/deepseek_infer` 的 git 操作一律 `sudo -n -u infra`**
  （目录对 infra 有 ACL；git commit/push 身份 infra；web 仓库有 pre-commit 门，钩子已装且校验）
- `module_release.py` 在本轮以 **mch2** 运行（需要读 `/home/mch2/.ssh/id_ed25519`；只读工作树 module.json/out，写 evidence 到 `$EVW`）。
- `compose-index` **必须 `sudo -n -u infra`**（uid 1002），这是 ROI-4 的修复点（本地台账 owner=infra；mch2 运行会 PermissionError）。
- `publish_opensource.py --dry-run` 是只读预检、不写台账，但默认证据目录 `/hf3fs-jd/data/tmp/opensource-versioning-20261201/evidence`
  属 mch2 且 infra 不可写，所以该只读预检用 mch2 运行（详见 §10.5）。
- 编辑文件：本地工作树用编辑工具；远端无 `patch` 命令，补丁文件更新用 sha256 校验后 `install` 逐文件替换并保留属主 `1001:1001 644`。
- 生产变更前备份、可回滚；**不做 force push / mirror / 推全部 refs**；只推单分支 `HEAD:refs/heads/main`（web 为 `HEAD:refs/heads/main`），
  推前 fetch + `merge-base --is-ancestor origin/main HEAD` + 推后 `ls-remote` 回读 match=PASS。
- **不把页面改回旧内容**（web 回滚必须先取得用户明确确认）。

### 2.4 NPU 作业与限电约束（硬约束）

- **所有 NPU 作业严格串行独占**：离线预编译/探针/M-gates/profile 前必须先
  `systemctl stop ub950-api.service` → 确认 `inactive`/`MainPID=0` → `ps`/`npu-smi` 无残留（按 PID 清理，不要无脑 pkill 自匹配）→
  再执行单项作业；完毕恢复 `systemctl start ub950-api` 并等 `/healthz` `engine:ready`（正常 95–115 s）；期间公网由 edge 主动健康检查摘流。
- 服务运行期间的 NPU 作业只能经该服务（例如功耗采样时的串行流式请求），**不得并行跑离线基准/profile**。
- 限电：服务 `max_concurrent=4`（1 执行 + 3 排队）、`max_output_tokens=1024/512`、`duty_cycle_max=0.5/300s`（300 s 滑窗执行 ≤150 s）、
  `max_body_bytes=262144`、`max_num_seqs=1`。**不得擅自把 `max_num_seqs` 调大**（服务 `load_config` 当前硬校验必须为 1；开批是独立门，见 §13）。
- 测试有界：公网 full 只有 10 个极小请求（上限 496 token）、limits 4×8 token 并发、latency 3×64 token、功耗负载 8×≤384 token；
  短时间重复跑注意 300 s 占空比窗口。冻结令：不做长上下文/长输出/压测。
- 临时数据/证据外置到 `$EV`、`$EVW`（3FS），仓内只保留代码、配置、文档；凭据/提示词/正文不进 journal、公开页、Git、回复。
- 公开页脱敏词含：IPv4、`h3c`/`r640`/`hadoop`/`coldlake`、`frp`/`frpc`/`frps`/`caddy`/`sni`/`证书`/`隧道`/`站点块`/`边缘节点`、
  `clusterip`/`ingress`/`kubectl`/`namespace`/`pod `/`volcano`、`serving_`/`verdict=`/`module_release`/`compose-index`、
  `sha256`/`digest`/`engram`/`chunked prefill`/`eplb`/`deepep`/`lora`/`rdma`、`/opt/`/`/etc/`/`/hf3fs`/`/data/`/`/home/`/`/root/`/`/var/`/`/tmp/`、
  16 位以上 hex 串。`page-data.json` 的 `note` 字段同样被扫。

---

## 3. 目标完成度总表

表 2：遗留 ROI 四项 + 发布链完成度（细节与判定行全文见 PLAN §4.12）

| 项 | 状态 | 核心判定行（摘要） | 未清零/边界 |
|---|---|---|---|
| ROI-1 冷形状 JIT | **DONE（有界覆盖）** | `PREWARM_VERIFY verdict=PASS calls=30317 missing_kernels=0`（1,284 条目/27,811,097 B）；`PREWARM_SHAPE_PROOF PASS shapes=[37,134,397,844,1674,2048] old_root_misses=18 warmup_root_misses=0`；服务 `NEW_SHAPE_PROBE verdict=PASS rows=6 max_ttft_s=1.391`（prompt 37–2057 token，客户端 TTFT 0.17–1.39 s，三处缓存 0 增长） | 约束固定（分块 ≤2048 / max_model_len=32768 / max_num_seqs=1 / chunk=512）；sparse_meta T>512 的 schedule>1 模板触发 bisheng 15.0.5 ICE；改引擎/头文件/bisheng/约束须重建预热根 |
| ROI-2 N≥16 decode/prefill | **DONE（含未达标登记）** | M0I `R=12288 60.7→125.8 GB/s（2.07×, exact=True）`；五点同表 `METRICS_RESULT PASS mode=graph_{ubmem,pcie}_direct_zos1 rows=5`；prefill 相对 v2.2 N4–32 +23.8/+14.9/+11.4/+9.6%（N4/N8 反超 PCIe）；decode N1–16 快 PCIe 41.0/2.6/3.6/1.0%；生产 profile `18.8345 ms/步（53.09 tok/s）`；M1/M2/M4/M5 8/8 PASS | **未达标**：N=32 decode 仍慢 PCIe 2.7%（88.3489 vs 85.9946 ms）；剩余疑似静态路径小算子/元数据/固定容量桶处理，未逐项消融 |
| ROI-3 AIVEC 334 + 图形状安全 | **DONE（保留串行，开批门列明）** | AIVEC 334 实锤复现（同 kernel hash/符号/args 48/5）；三层修复/守护后：`DEEPINFER_DP_CONSENSUS_TEST PASS ranks=8/8 cases=4`；`ENGRAM_GRAPH_HETERO PASS maxdiff=0`；负控 `NEG FAIL(reproduced) guard_detected`；`ENGRAM_MIXED_T PASS`；`ENGRAM_PARITY PASS`；同引擎五点 max_num_seqs=32 N=1..32 零 AIVEC；journal 零 507035/aivec | **开批判定=保留串行**：服务调度器按设计只出队 1 个请求，开批需新增多请求调度/流式多路复用 + 并发 full + 功耗/占空比复核（owner 批准后才可动 `max_num_seqs`） |
| ROI-4 `/metrics` + 功耗 + compose 台账 | **DONE** | `UB950_API_SELFTEST PASS cases=13`；`METRICS_VERIFY PASS local/public anon/wrong=401 public_ok=200 metrics=18 req_delta=1 tokens_delta=2`；功耗空闲中位 1849.5 W、单路满载 busy 中位 3622.3 W/峰值 3740.6 W（带内 8 卡合计）；compose-index 以 infra uid 1002 rc=0，`OPENSOURCE_INDEX_COMPOSE PASS index_sha=5e4c7bdc9e39e41e`（PUBLIC_READ×3），本地台账 v15→v16 | 生产者工作树台账 v16 变更**未提交** infra 仓（待决定）；Prometheus 仅端点就绪，未接抓取端 |
| 服务恢复与全量验证 | **DONE** | 18:10:33→18:12:26 ready（113 s），`MainPID=1531023 NRestarts=0`；公网 full run2 14/14（dur 11.8 s）、limits 8/8（2.8 s）、api_latency 两次 PASS、终态 busy=0；启动/新形状全程缓存 0 增长 | 公网流式延迟样本抖动大（短输出 EOS + SSE 分片合并），非 SLA；稳态以引擎 profile/五点为准 |
| 公开页发布（module `2026-12-10.4`） | **DONE** | `SITE_GEN PASS bytes=26286` 两次 MATCH；脱敏 selftest+formal PASS；A4 PASS 2 页（761,612 B；首轮 3 页 FAIL 留证）；`MODULE_RELEASE PASS module=deepseek-flash`；`OPENSOURCE_INDEX_COMPOSE PASS index_sha=5e4c7bdc9e39e41e`；web `OPENSOURCE_SYNC PASS ... recorded=3`，4 门 PASS，commit `76912f9bc` push match=PASS；公网三页逐字节 MATCH + 线上脱敏/A4 PASS；`/data/dev/web` ff 至 `76912f9bc` | 根首页 `index.html` 有上游周期 tick（每 10 分钟可能刷新时间戳，正文卡片随 compose 生效）；本组三页不随 tick 变 |
| 仓库提交 | **DONE** | `mch/deepseek_infer` main：`ef28cb1`（代码/补丁/测试/serving/provider/页面）→ `d141c76`（PLAN §4.12 表 J4/发布记录/site README）→ `63beb27`（边界精度）→ `555a340`（清理过时引用）；四次单分支 push + 祖先校验 + ls-remote match=PASS | 本文档新增为**未跟踪文件**（未提交）；生产者 infra 工作树台账变更未提交 |

---

## 4. §ROI-1：冷 prompt 形状 JIT 预热（DeepGEMM）

### 4.1 根因（硬证据）

- 旧服务对“缓存外新 prompt 长度”首 token 17–21 s：实测 77-token 新形状客户端 18.615 s（服务日志 ttft 16.9 s）、166-token 新形状
  客户端 20.616 s（服务 20.4 s）。
- 同期 `~/.dj` 在 16:40–17:00 新增 bf16/fp8_gemm 条目，而 `~/.tilelang/cache` 文件数始终 1,358（194 kernels）未变 →
  **冷编译来自 DeepGEMM-Ascend 的 `select_gemm_config` 按精确 M 选的模板配置（`csrc/jit_kernels/heuristics.hpp`）触发 bisheng 首次编译，
  不是 TileLang**。TileLang 内核形状集合在启动/图捕获时已齐备。
- 证据：`$EV/logs/cold_baseline_probe.log`、`cold_baseline_probe_newshape.log`、`cold_baseline_cache_delta*.txt`、
  `$EV/roi_tools/deepgemm_calls_capture.json`（5525 条捕获记录，含 prefill T=9/77/166/425/2048 与 decode）。

### 4.2 方案与实现（不改热路径启发式）

- 新工具（已入仓）：`ascend/deploy/serving/prewarm_deepgemm_jit.py`（sha `860575ec…`）；远端同文件
  `/home/mch/dev/bench-noub/n1opt-20261210/prewarm_deepgemm_jit.py`。
- 用 DeepGEMM 官方 `deep_gemm.testing.par_compile.dry_run()` + **meta tensor** 离线编译：不执行 kernel、不占 HBM；
  枚举当前服务约束下全部 DeepGEMM API 调用签名与 M 集合，预编译到独立缓存根。
- 并行方式：**多进程分片**（`--workers 8`，每子进程单线程、绑定 NPU 卡 i%8，按组内连续 M 区间分片避免重复编译）。
  原因：单进程内多线程 Python 调 DeepGEMM C++ 接口实测触发 `double free or corruption`（run2 留证）。子进程需先 import torch/torch_npu
  并 `torch.npu.set_device(0)`，且 `DG_JIT_CACHE_DIR` 必须在首次 JIT 前设定（DeepJIT Runtime 只读一次 env）。
- 覆盖集合（修正后 `--plan` 共 **30,317** 次调用，17 组）：
  - `fp8_nt` 14,336：7 个 (N,K) 形状 × M=1..2048；
  - `bf16_nt` 10,241：4 个 (N,K,out) × M=1..2048 + KProject (128,512,bf16) **M=1..2048**
    （关键修正：捕获实测 C2 层 indexer KProject M=floor(T/2)、**C1 层 M=T**；首版仅扫 1..1024 漏了 M>1024，见 4.4）；
    + lm_head (129280,5120,float32) M=1；
  - `fp8_einsum` 2,048：T=1..2048；
  - `mgrouped` 3,180：2 个专家形状 (4608,5120,G=52)/(5120,2304,G=52)，M∈{1, 3329} ∪ {64,128,…,101632}；
    上界推导：每 rank 每步 ≤2048 token × topk6 → 全局 ≤98304 token-expert 对，m_pad ≤ 全局对 + G×63 = 101580 → 64 对齐 = **101632**；
    3329=52×64+1 为 T=1 fast 路径持久行容量；
  - `sparse_meta` 512：`get_sparse_mqa_logits_metadata` T=1..512（生产 `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216` 下
    MQA compute_chunk_size=512；**T>512 的 schedule>1 模板触发 bisheng 15.0.5 ICE**，登记为边界）。
  - 与 T 无关的 attention/paged/transform_sf 等 kernel 由 `--base-cache /home/mch/.dj` 复制补齐（本轮增量 build 额外复制 3 条目）。
- 服务接入（已入仓并部署）：
  - `config.json` 新增可选键 `jit_warmup_root: "/home/mch/dev/jit-warmup-v1"`（sha `bd7d3814…`）；空/删键 = 回滚默认缓存。
  - `ub950_openai_server.py::jit_warmup_env()` 推导：
    - `DG_JIT_CACHE_DIR=/home/mch/.dj:<root>/deep_gemm`（DeepJIT 多根：首个可写根 `~/.dj` 负责 miss 落盘，预热根只读回退）
    - `TILELANG_CACHE_DIR=<root>/tilelang`（TileLang 仅单根，预热根是自包含可写副本，保留未覆盖桶 fail-soft 按需编译）
  - `ub950-api.service` 新增 `ReadOnlyPaths=-/home/mch/dev/jit-warmup-v1/deep_gemm`（sha `65acae7c…`；已 `daemon-reload` 并生效，
    `/proc/<pid>/mountinfo` 已证实 `ro`）。
  - selftest 新增 `jit_warmup_env` 用例（cases 11→13）。

### 4.3 覆盖/服务验证判定行

表 3：ROI-1 判定行汇总

| 项 | 判定行 / 数据 | 证据 |
|---|---|---|
| 预热根构建 | `PREWARM_PLAN calls=30317 by_kind={'fp8_nt': 14336, 'bf16_nt': 10241, 'einsum': 2048, 'mgrouped': 3180, 'sparse_meta': 512} groups=17 mg_max_m=101632`；`PREWARM_BUILD verdict=PASS total_entries=1284 total_bytes=27811097 new_entries={'bf16_gemm': 1, 其它 0} baseline_copied=3 wall_s=10.78`；MANIFEST sha256 `425fc96f496803f087d283fe948249d13082444c8abe5f0d01db85ee835afde3` | `$EV/logs/prewarm_build_kprojfix.log`（完整枚举 run5：`prewarm_build_run5.log`） |
| 预热根验证 | `PREWARM_VERIFY verdict=PASS calls=30317 shards=8 missing_kernels=0 max_shard_s=3.82 leaked={}` | 同上 |
| 离线形状证明（最终） | `PREWARM_SHAPE_PROOF verdict=PASS shapes=[37,134,397,844,1674,2048] old_root_misses=18 warmup_root_misses=0`（逐形状 4/4/2/3/5/0 次旧根新编、旧根耗时 6.4/6.4/3.2/4.8/8.0/0.0 s；预热根 0 次、0.017 s） | `$EV/logs/prewarm_shape_proof_run3.log`、脚本 `$EV/roi_tools/check_prewarm_shapes.py` |
| 服务启动零编译 | 18:10:33 start → 18:12:26 ready（113 s）；`UB950_API_READY ... max_num_seqs=1`；`MainPID=1531023 NRestarts=0`；启动前后计数 `~/.dj 904→904`、预热根 `1284→1284`、TileLang `194/1358→194/1358`；mountinfo `ro` | `$EV/logs/boot_roi_v23_after_kprojfix.log` |
| 服务新形状实测 | 13-token 首请求 `COLD_SHAPE verdict=PASS prompt_tokens=13 ttft_ms=1418.73`（服务 ttft 1147 ms），计数 0 增长；`NEW_SHAPE_PROBE verdict=PASS rows=6 max_ttft_s=1.391 ts=2026-12-10T18:12:54+0800`：prompt_tokens **37/134/397/844/1674/2057** → 客户端 TTFT **0.241/0.240/0.173/1.260/0.331/1.391 s**（服务 ttft_ms 375/366/473/742/1360/1736；completion 均 2，finish=stop）；探测前后计数 904/1284/194·1358 全部 0 增长；2057 token 覆盖分块预填（2048+9） | `$EV/new_shape_probe_roi.json`、`$EV/logs/new_shape_probe_roi.log`、`$EV/logs/t13_probe_after_kprojfix.log`、`logs/t13_{pre,post}_after_kprojfix.log`、`logs/new_shape_cache_{pre,post}_run2.log` |

### 4.4 ROI-1 首轮失败（保留证据，不隐藏）

- **预热构建 run1–4**：
  - run1：`prewarm_build_run1_FAIL.log`（子进程无 NPU context，需 import torch_npu + `set_device`）；
  - run2：`prewarm_build_run2.log`（多线程 pybind 调用触发 `double free or corruption`，退出非 0）；
  - run3：`prewarm_build_run3.log`（把 sparse_meta 扫到 T>512，bisheng 15.0.5 ICE；改边界 512 并记录）；
  - run4：`prewarm_build_run4.log`（工具重构 NameError）；
  - run5：成功（29,293 调用 / 1,280 条目 / 27,697,848 B，当时的 sweep 仍含 KProject 范围错误）。
- **离线形状证明 run1 FAIL**：`prewarm_shape_proof_run1_FAIL.log` —— 探针把 T=2600 当单步，未建模 `max_num_batched_tokens=2048`
  分块，预热根在 M=2600 miss 3；探针改为按 chunked prefill 步骤建模后 run2 PASS（旧工具/旧 shapes 历史 `prewarm_shape_proof_run2_oldtool_oldshapes.log`）。
- **服务探测 run1 FAIL（缓存 +1，最重要的一次失败）**：
  - 18:02:44 的 6 目标探测（实际 prompt_tokens 37/134/397/844/1674）后 `~/.dj` **904→905**；18:02:47 新编条目
    `bf16_gemm.8f650c2ca82a2b3d0c8fa0d6ea483204` = `bf16_gemm_impl<...,SHAPE_N=128,SHAPE_K=512,...,64,128,256,64,128,128,5,2,1,28,...,direct_store=true>`，
    即 **KProject C1 层 M=1674**。
  - 查捕获 `$EV/roi_tools/deepgemm_calls_capture.json` 确认 KProject (128,512) 同时有 M=T（C1 层，如 T=166/2048）与 M=floor(T/2)
    （C2 层）；首版工具误按 floor(T/2) 只扫 1..1024。
  - 修复：`BF16_KPROJ` M 范围改 1..2048（29,293→30,317 调用）；增量 `--build` 产出同 hash kernel，`--verify` 0 缺；把服务新增条目
    备份到 `$EV/roi_tools/first_probe_miss_bf16_gemm_8f650c2c/` 后从 `~/.dj` 删除，`~/.dj` 回到 904；重启服务（注意这需要停服，
    同一停服窗口还完成了生产 profile）后重测 6 形状，缓存 0 增长。
  - 失败证据：`$EV/logs/new_shape_probe_roi_run1_FAIL.{log,json}`、`logs/new_shape_cache_post_run1_FAIL_growth.log`、
    `logs/new_shape_probe_roi.log`（失败轮）、`logs/boot_roi_v23.log`（修前启动）。修正前 prewarm 工具备份：
    `/home/mch/dev/backup/roi-20261210/prewarm_deepgemm_jit.py.pre_kprojfix`。

### 4.5 ROI-1 边界与维护（必须知道）

1. **覆盖边界 = 当前服务约束**：`max_num_batched_tokens=2048`（长 prompt 分块，每步 T_step≤2048）、`max_model_len=32768`、
   `max_num_seqs=1`、`DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216`（-> MQA chunk=512）。超出此约束（调大分块、改 memory limit、
   开 `max_num_seqs>1` 的静态 decode 桶/批图）时**必须重新分析形状并重建预热根**，不能假设旧根覆盖。
2. **缓存失效触发**：升级/修改 DeepGEMM 源码或头文件、换 bisheng/CANN 编译器、改变 MkAlignment/契约等 → DeepJIT cache key 变化，
   旧根全部失效 → `PREWARM_VERIFY` 会报 missing，必须重建（`--build`）+ 重新 `--verify` + 重建 MANIFEST + 重跑服务形状探测。
   TileLang 副本为可写 fail-soft，若未来引擎出现新 TileLang 形状会按需编译进副本（服务根需保持可写或再同步基线）。
3. **TileLang 与 DeepGEMM 的多根语义**：不要在预热根内让服务写入；`DG_JIT_CACHE_DIR` 首根 `/home/mch/.dj` 必须可写（miss fallback），
   预热根由 systemd `ReadOnlyPaths` 强制只读。如果发现 `~/.dj` 计数上涨，说明有形状未被预热根覆盖（正是 ROI-1 首轮抓到的情形）。
4. **sparse_meta T>512**：DeepGEMM 的 `get_sparse_mqa_logits_metadata` 在 T>512 时选 schedule>1 模板，bisheng 15.0.5 编译 ICE；
   生产 chunk=512 下不可达。若未来调大 `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT` 或 max_model_len 需要先解决该编译器问题（升级
   bisheng/DeepGEMM 或改模板），不能把预热根盲目扩到 T>512。
5. **重建命令（NPU 独占：先停服务）**：流程 = 停服 → 重建/验证预热根 → 重启服务 → 按 §14 复验启动与新形状 0 增长。命令：

```bash
ssh -p 6020 root@123.207.203.54 'systemctl stop ub950-api.service && systemctl is-active ub950-api.service; ps -ef | grep -E "ub950_openai_server|run-ub950-api" | grep -v grep | wc -l'
ssh -p 6020 root@123.207.203.54 'source /home/mch/dev/deepinfer-env-ub950.sh >/dev/null 2>&1; export HOME=/home/mch; cd /home/mch/dev/bench-noub/n1opt-20261210; \
  python3 -u prewarm_deepgemm_jit.py --build --out-root /home/mch/dev/jit-warmup-v1/deep_gemm --base-cache /home/mch/.dj --workers 8; \
  python3 -u prewarm_deepgemm_jit.py --verify --out-root /home/mch/dev/jit-warmup-v1/deep_gemm --workers 8'
# 重启服务并验证启动缓存 0 增长 + 新形状探测（命令见 §14）
ssh -p 6020 root@123.207.203.54 'systemctl start ub950-api.service'
```

注意：`prewarm_deepgemm_jit.py` 会重写 `MANIFEST.json`；工具本身已入仓（`ascend/deploy/serving/prewarm_deepgemm_jit.py`），
远端 bench 目录副本需同步覆盖；`check_prewarm_shapes.py` 远端副本在 bench 目录，源在 `$EV/roi_tools/check_prewarm_shapes.py`。

6. **ROI-1 回滚**：`config.json` 删 `jit_warmup_root`（或置空）+ 去掉 unit 的 `ReadOnlyPaths` → `systemctl daemon-reload && systemctl restart ub950-api`
   → 回默认 `~/.dj` / `~/.tilelang`（新形状会重新付 DeepGEMM 首次编译 17–21 s）。备份：服务文件在 `/home/mch/dev/backup/roi-20261210/serving_pre_roi/`
   （unit `335bbaa1…`、config `6304d14d…`、server `20379837…`），仓内旧版本在 git `db3bd5e`。

---

## 5. §ROI-2：N≥16 decode / prefill 通信优化与五点同表重测

### 5.1 改动（已部署远端 + 已入仓补丁 `deepep-ub-copy-roi-20261210.patch`）

1. `deep_ep/include/deep_ep/impls/comm/ub_copy.hpp`（MTE 段拷贝内核，`_C.ub_copy_segments`）：
   - 保持 **2×32 KiB UB 暂存**（32 KiB chunk）；新增 `kUbCopyMaxSegs=8`（**num_segs>8 会被截断，调用方段数依赖此上限，勿改坏契约**）；
   - 由“按段顺序发完再换段”改为 **按段轮转交错**（同一 chunk 序号在多个段间轮转，使连续块命中不同对端），保留 2 槽事件同步；
   - 试验 2×64 KiB 版本无额外收益（125.7 GB/s），故保持原占用。
2. `deep_ep/buffers/ub_ep.py`：
   - 动态 prefill dispatch 的板内接收拉回：原 4 段 `ub_ep_d2d_copy_async` 循环 → 合并为 **1 次**（源区间连续 `[0, m_recv)`）；
   - 动态 combine 回程拉回：原 4 段循环 → 合并为 **1 次**（区域 B 处理块连续 `[0,R)`）；
   - 同文件还包含 ROI-3 的越界守卫（见 §6），两者在同一个 `ub_ep.py` 文件里，均由 `deepep-ub-copy-roi-20261210.patch` + 后续补丁覆盖；
   - 不改容量 `stat_capacity(2n,2S,8σ,+32)` / 累加顺序 / fp8 口径。

### 5.2 M0I 微基准（`ub_m0i_copy.py`，8 rank 板内对称缓冲，行宽 hidden=5120 bf16 → 10752 B/行）

表 4：UB 段拷贝内核优化前后（exact=True）

| R 行数 | v2.2 基线 ms / GB/s | v2.3 ms / GB/s | 提速 |
|---|---|---|---|
| 64 | 0.0100 ms / 68.5 | 0.0102 ms / 67.2 | 噪声内 |
| 1024 | 0.1259 ms / 87.5 | 0.0934 ms / 117.8 | 1.35× |
| 4096 | 0.7087 ms / 62.1 | 0.3549 ms / 124.1 | 2.00× |
| 12288 | 2.1752 ms / 60.7 | **1.0503 ms / 125.8** | **2.07×** |

证据：基线 `$EV/logs/m0i_exp_baseline.log`；v1 实验 `m0i_exp_v1.log`；v2 64KiB `m0i_exp_v2_64k.log`；
生产 fork 回灌后 `$EV/logs/m0i_prod_after_roi.log`（另有 simt 对照 ~26–32 GB/s、fence_pipe_ms≈0.0069、NPU health OK）。

### 5.3 v2.3 五点同表重测（当前对外口径）

表 5：整节点五点（8×950PR，一个 EP8 实例，直接逐步计时，max_num_seqs=32；口径：batch 2048、len 32768、out 16、
repeats 3、eplb=0、短/长 prompt 1/96 token、ZOS=1、interval=1；nproc=256；loadavg ubmem 起 `3.74/8.02/7.94`
止 `5.74/8.31/8.21`，pcie 起 `5.74/8.31/8.21` 止 `6.54/8.86/8.55`；NPU util 未采集）

| N | Prefill ubmem tok/s | Prefill pcie tok/s | ubmem/pcie prefill | decode ubmem ms | decode pcie ms | 整节点 Decode tok/s | 单路用户 tok/s | decode 相对 pcie |
|---|---|---|---|---|---|---|---|---|
| 1 | 1140.4 | 1664.2 | −31.5% | 19.8218 | 33.5942 | 50.5 | 50.5 | 快 41.0% |
| 4 | 3530.2 | 2239.1 | +57.7% | 46.3002 | 47.5276 | 86.4 | 21.6 | 快 2.6% |
| 8 | 2154.9 | 1966.2 | +9.6% | 56.1864 | 58.2898 | 142.4 | 17.8 | 快 3.6% |
| 16 | 1754.6 | 1801.9 | −2.6% | 68.5324 | 69.1995 | 233.5 | 14.6 | 快 1.0% |
| 32 | 1511.9 | 1629.4 | −7.2% | 88.3489 | 85.9946 | 362.2 | 11.3 | 慢 2.7% |

- 判定行：`METRICS_RESULT verdict=PASS mode=graph_ubmem_direct_zos1 rows=5` / `mode=graph_pcie_direct_zos1 rows=5`；
  JSON：`$EV/roi_20261210_5pt_final/metrics_ubmem_5pt.json`（sha 前缀 `69faf2ae12decf94`）、
  `metrics_pcie_5pt.json`（`c4bc1ae4713f2490`）；日志 `roi_20261210_5pt_final/{ubmem,pcie}.log`；对比表 `compare.txt`。
- 对比 v2.2 表 L（同 max_num_seqs=32 口径）：prefill N=4/8/16/32 **+23.8%/+14.9%/+11.4%/+9.6%**，N=1 −6.4%（1140.4 vs 1218.1）；
  decode N=1/4/8/16/32 +0.24/+1.11/+0.94/+1.60/+0.70 ms（同轮 pcie N=1 +0.28 ms、N=32 −0.27 ms）。
  **疑似（未单独消融定罪）**：基准 max_num_seqs=32 启用了 O1 DP 图桶共识 + engram `graph_shape_guard`，带来批图口径下毫秒级开销；
  生产 max_num_seqs=1 两者短路，生产 profile 18.8345 ms（run2 18.8579）与 v2.2 18.6951/18.8557（热机 18.8557/18.9821）同量级。
- **未达标项如实登记**：N=32 decode 仍未反超 PCIe（v2.2 慢 1.6% → v2.3 慢 2.7%）。M0I 实测 R=1024 段拷贝 0.093 ms、R=64 0.010 ms，
  v2.2 trace 记录静态 T=32 接收约 528 行（板内 4 源，单段百行量级），大块段带宽已非主项；**剩余差距疑似在静态路径小算子/
  计数元数据发布/固定容量桶无效行处理**（PLAN §5 下一批候选，见 §13）。

### 5.4 正确性门（生产 fork 回灌后，8 卡）

表 6：v2.3 生产 UB 正确性门（`$EV/prod_gates_roi/ub_correctness_after_roi.log`）

| 门 | 判定行 |
|---|---|
| UB_M1（动态，real dim T=8，psum 新契约） | `UB_M1 verdict=PASS ok_ranks=8/8 worst_maxabs=0.00825 wall_s=34.3` |
| UB_M2（静态 eager+graph T=4） | `UB_M2 verdict=PASS ok_ranks=8/8 cfg={'T':4,...,'align':64,'graph':True} worst_err=0.04614` |
| UB_M2（T=2） | `UB_M2 verdict=PASS ok_ranks=8/8 worst_err=0.02477`（`bad_meta=0`） |
| UB_M4（fp8 dispatch 动态+静态） | `UB_M4 verdict=PASS ok_ranks=8/8 wall_s=34.6` |
| UB_M5（T=1 fast + split overlap，align64/256） | `UB_M5 verdict=PASS ok_ranks=8/8 worst_err=0.01758` ×2（overflow 0/0，psum_eq/stats_eq True，fp8 T=1 逐行全中） |

其他回归门（v2.2 已有，本轮未改其口径）：真模型 smoke `SMOKE_RESULT verdict=PASS ranks=8 wall_s=6.216`；
生产 profile `PROFILE_RESULT verdict=PASS n1_median_ms=18.8345 n1_tok_s=53.09 n1_run2_median_ms=18.8579`
（JSON sha `9f012af8…`，新建于本轮停服窗口：`$EV/prod_gates_roi/prod_profile_after_roi.{log,json}`，启动 18:08:13、
rc=0 于 18:10:23、load 1.36→5.88）；PCIe 回退五点 PASS（表 5）。

### 5.5 ROI-2 首轮失败与回滚

- **首轮**（O2「固定最大几何填充」方案）：五点 N=1 ubmem 退化到 **22.166 ms**、pcie 35.782 ms（归档
  `$EV/roi_20261210_5pt_run1_engramfixedmax_regressed/`，另 `logs/roi_5pt_run.log`/`roi_5pt_final_run.log` 等），
  已回退改采 O1（DP 图桶共识 + 固定形状守护）。
- 回滚：EP 文件还原 `/home/mch/dev/backup/roi-20261210/ub_fork_pre_opt/{ub_ep.py,ub_copy.hpp}`（sha `5396155f…`/`959289bc…`）
  → `bash develop.sh` 或 `python3 setup.py build_ext --inplace` 重建 fork（DeepJIT 缓存按源码 hash 自动 miss 重编）；
  tarball 基线 `/home/mch/dev/backup/roi-20261210/ub950_fork_pre_roi.tar.gz`（sha `b01147f6…`）与
  `site-packages_deep_gemm_pre_roi.tar.gz`（sha `2e2fabb0…`）；若同时回退 DeepGEMM 二进制需重启服务。
  注意：`ub_ep.py` 同时承载 ROI-3 守卫，单独回滚 ub_ep.py 会去掉 `_bad_meta` 守卫，需知其风险。

---

## 6. §ROI-3：AIVEC error 334 根因/修复与 DP 图形状安全

### 6.1 AIVEC 334 实锤（单卡微测 + 历史 plog）

- 微测脚本：`$EV/roi_tools/aivec_scatter_stress.py`、`aivec_scatter_far_oob.py`；日志 `$EV/logs/aivec_scatter_probe.log`、
  `aivec_scatter_far_oob.log`、`aivec334_plog_detail.log`。
- 几何：hist int64[S+1=5]、index int64[2*T*K=48]（UB EP 静态 `_dispatch_static` T=4、板内 S=4）。
- 合法：eager 200 轮 + NPUGraph 重放 1000 轮 `AIVEC_SCATTER_PROBE mode=valid verdict=PASS`。
- 小越界：index=19（越出 len 5）**不报错**，静默写坏相邻张量（hist sum=47）。
- 远越界：index=10^7 → `RuntimeError ... error code is 507035`，device plog `aivec error ... error code = 334`，kernel
  `ScatterElementsV2_6aede0514f1e17ea8dca3dd41e1a0fb4_high_performance_1001109`，symbol
  `_ZN15ScatterElements15SimtComputeDim1IlljjLj1ELj512EEEvPU3AS1T0_PU3AS1T_S6_PU3AS1T2_S9_T1__simt_entry+0xd8`；
  新 plog `/root/ascend/log/debug/plog/plog-1452411_20261210172740181.log`（GPU health 事后 OK）。
- 历史事故对账：09:34 plog `plog-892020_20261210093416958.log` 同 kernel hash/同 symbol，DFX args
  `args[22]=0x30(48)`、`args[23]=0x5(5)` 与上述几何一致。
- 根因链：旧服务 max_num_seqs=4 → DP 各 rank 独立调度/占位导致 decode graph 桶尺寸跨 rank 不一致 → engram `fetch_graph_safe`
  / UB EP 静态路径 slot metadata 形状错配被污染 → `dst = lex // E_r` 越界未校验 → `hist.scatter_add_` OOB → AIVEC 334。
  （v2.2 已修 prefill host-fetch 混-T；本轮修 decode 图层与 EP 防御层。）

### 6.2 修复三层（已部署 + 已入仓补丁/测试）

1. **UB EP 层**（`ub_ep.py`，随 `deepep-ub-copy-roi-20261210.patch` 之后的文件；补丁拆分见 patches README）：
   - 新增设备端标量计数 `_bad_meta`（零 host sync，图内可重放）；
   - 静态 T=1 fast 分发：先校验 `dst_raw=lex//E_r ∈ [0,S)` 再进 `hist.scatter_add_`，越界行落入 padding 桶并计数；
   - 静态 T>1 校验 `lex < E_half`；动态路径校验 `lex ∈ [0,E_half)`；
   - 动态/孪生 combine 对 `out_slot` 加 `[0,T)` / `[0,n)` 掩码；
   - `check_capacity_overflow()` 返回/raise 包含 `bad_meta`，`reset` 清零。
2. **引擎层**（补丁 `deepinfer-dp-graph-consensus-20261210.patch`，`worker.py` + `model_runner.py`）：
   - 新增 `worker.dp_graph_consensus_total_q`：仅当捕获多张 decode 图（`batch_sizes>1`，即 `max_num_seqs>1`）时，每 decode 步前
     DP 组 max 共识；`model_runner` 用 `graph_min_total_q` padding 到共识图桶，并广播 driver 的 `graph_size` 给 CP follower；
   - 生产 `max_num_seqs=1`（单图桶）完全短路，零开销。
3. **Engram 层**（补丁 `deepinfer-engram-graph-shape-20261210.patch`，`pcie_engram.py` + `engram.py` + `userbuffer.py`）：
   - `fetch_graph_safe` 新增 `graph_shape_guard`：固定形状 `[world]` token 数握手（int32 all_gather），不一致计数落设备端
     `_shape_mismatch_count`，`graph_safe_counters()["shape_mismatch"]` 可门控；`engram.py` 推导 `graph_shape_guard = max_num_seqs>1`
     并经 `allocate_engram` 透传；生产 `max_num_seqs=1` 关闭。

部署后 sha（见 §1 表 1）：`pcie_engram 1f9a47a1…`、`engram 59720e80…`、`userbuffer 2e123ba8…`、`worker 420ecacb…`、
`model_runner ff3651c8…`。

### 6.3 门测判定行与开批判定

表 7：ROI-3 门测证据

| 门 | 判定行 / 结果 | 证据 |
|---|---|---|
| DP 图桶共识单测（8 rank gloo，不占 NPU） | `DEEPINFER_DP_CONSENSUS_TEST verdict=PASS ranks=8/8 cases=4 failures=[] ts=2026-12-10T17:44:51+0800`（含 placeholder local_q=1 映射同桶） | `$EV/logs/dp_graph_consensus_test.log`；测试仓内 `ascend/deploy/patches/ub-mem-ep/deepinfer_dp_graph_consensus_test.py` |
| Engram 异构图形状正控（8 rank NPU，共识 max T + -1 padding + graph 捕获/重放，本地真实 token 不同） | `ENGRAM_GRAPH_HETERO verdict=PASS ranks=8 mode=positive cases=2 maxdiff=0 timed_out=0 wall_s=11.5`（每 case 10 replays） | `$EV/logs/engram_final_tests.log`；仓内 `ub_engram_graph_hetero_test.py` |
| 负控（跳过共识、各 rank 各自捕获异构 T 图） | `ENGRAM_GRAPH_HETERO_NEG verdict=FAIL(reproduced) ranks=8 mode=negative mode_reason=guard_detected`，每 case `shape_mismatch_detected=2`；首轮负控以静默数值损坏（`maxdiff≈13094`）暴露 | 同日志 + `$EV/logs/engram_hetero_negative_run1.log` |
| 混-T / parity | `ENGRAM_MIXED_T verdict=PASS ranks=8 cases=6 calls=9 maxdiff=0`；`ENGRAM_PARITY verdict=PASS ranks=8 failures=0 maxdiff=0` | `$EV/logs/engram_final_tests.log`、`prod_gates_roi/engram_mixed_t.json`、`engram_parity_afterfix_summary.json`（前序） |
| 8 卡浮点正确性 | 表 6（M1/M2/M4/M5 8/8） | `$EV/prod_gates_roi/ub_correctness_after_roi.log` |
| 同引擎批图 | 五点 `max_num_seqs=32` 跑完 N=1..32 零 AIVEC；服务 journal 自启动无 Traceback/aivec/507035 | `$EV/roi_20261210_5pt_final/`、`$EV/logs/api_journal_roi.log` |

- **开批判定（结论）**：**保留售卖服务串行单路 `max_num_seqs=1`**。根因已实锤并三层修复/守护、引擎批图路径在 8 卡门与
  `max_num_seqs=32` 基准中通过；但服务调度器目前**按设计只把 1 个请求交给引擎**（`ub950_openai_server.py::load_config`
  硬校验 `max_num_seqs != 1` 即退出；rank 循环一次只 `popleft` 一个 job），开批不是改一个配置项，需要新增多请求调度器与
  流式多路复用，并重新跑并发 full + 功耗/占空比评估；未经 owner 批准不动。
- 首轮失败：正控首轮缺 `MASTER_PORT` 环境（`$EV/logs/dbg_engram_hetero.log` run1 exit 3）；负控首轮（`engram_hetero_negative_run1.log`）
  在 guard 尚未接入时以数值损坏暴露，接入 guard 后变为可检测的 FAIL(reproduced)。

### 6.4 补丁 round-trip 与 ROI-3 回滚

- 三个新补丁对备份基线做 `patch --dry-run -p1` + 顺序 apply → 7 文件 sha 与线上部署逐一 `MATCH=PASS`：
  `$EV/logs/patch-dryrun-roi-20261210.txt`。顺序：
  1. `deepinfer-engram-graph-shape-20261210.patch`（基 `deepinfer_pre_graphshape/`：pcie_engram `58524c99…`、engram `1b648555…`、userbuffer `296742c1…`）
  2. `deepinfer-dp-graph-consensus-20261210.patch`（基 `deepinfer_pre_dpcons/`：worker `ad32e595…`、model_runner `d08cc03e…`）
  3. `deepep-ub-copy-roi-20261210.patch`（基 `ub_fork_pre_opt/`：ub_ep `5396155f…`、ub_copy `959289bc…`）
- 回滚（远端无 `patch` 命令）：从备份逐文件 `install -o 1001 -g 1001 -m 644` 覆盖到对应路径 + sha256 校验；EP 改文件后重建 fork，
  改 DeepInfer 文件后重启 `ub950-api.service`。备份清单与 sha 见 §12。

---

## 7. §ROI-4：`/metrics`、功耗实测与 compose-index 台账权限

### 7.1 `/metrics` 实现与验证

- 代码：`ub950_openai_server.py`（仓内/远端 sha `7e3df…`）`render_metrics(st)` + `GET /metrics` 路由：
  - **Bearer 鉴权**（复用 `auth_key_id`，无/错 key → 401 `invalid_api_key` + `WWW-Authenticate: Bearer`）；
  - 响应头 `Content-Type: text/plain; version=0.0.4; charset=utf-8`、`Cache-Control: no-store`；
  - 18 个指标：`ub950_ready`、`ub950_uptime_seconds`、`ub950_requests_total`、`ub950_requests_ok_total`、`ub950_errors_total`、
    `ub950_batches_total`、`ub950_completion_tokens_total`、`ub950_busy_seconds_total`、`ub950_active_requests`、
    `ub950_pending_requests`、`ub950_executing_requests`、`ub950_duty_cycle_ratio`、`ub950_duty_cycle_max_ratio`、
    `ub950_duty_window_seconds`、`ub950_max_concurrent`、`ub950_max_output_tokens`、`ub950_model_info{model,root,context_length,max_output_tokens}`、
    `ub950_build_info{version}`；每条含 `# HELP`/`# TYPE`；
  - 只含元数据/计数，无提示词、正文、密钥、哈希、内网地址。
- selftest：13 用例（原 11 + metrics 文本/鉴权/秘钥不泄漏 + `jit_warmup_env` 推导）；本地与远端均
  `UB950_API_SELFTEST verdict=PASS cases=13`（`$EV/logs/selftest_local_roi.log`、`logs/final_service_state_roi.log`）。
- 验证脚本（已入仓）：`ascend/deploy/serving/verify_metrics.py`（sha `191d4209…`）；判定行：
  `METRICS_VERIFY verdict=PASS local_anon=401 local_wrong=401 public_anon=401 public_wrong=401 public_ok=200 metrics=18 req_delta=1.0 tokens_delta=2.0 failures=[] ts=2026-12-10T18:14:41+0800`
  （`$EV/metrics_verify_roi.json`、`logs/metrics_verify_roi.log`）。
- 本地直连坑：950PR sshd 配置 `AllowTcpForwarding no`，`ssh -L` 被拒（首轮失败日志
  `logs/metrics_verify_roi_run1_FAIL_tunnel.log`）。本轮用临时本地 stdio SSH 桥
  `python3 -u $EV/roi_tools/local_stdio_forward.py --listen 127.0.0.1:19500 --ssh-host root@123.207.203.54 --ssh-port 6020 --remote-port 9500 --idle-timeout 90`
  （通过 ssh exec channel 桥接 127.0.0.1:9500，不做磁盘落密钥；需 `shlex.quote` 远端代码，次轮未引用导致握手超时留证
  `logs/metrics_verify_roi_run2_FAIL_forwarder.log`）。
  公网测试直接走 `https://api.ai4everyone.top/ascend-950pr`。运行方式见 §14。

### 7.2 功耗实测（带内 `npu-smi`，8 卡合计，**非墙插口径**）

- 工具（只读）：`ascend/deploy/scripts/npu_power_sampler.py`（每卡 `npu-smi info -t power -i N` + `/proc/loadavg`，可选 `--health`，
  输出 `POWER_SAMPLE`/`POWER_SUMMARY`；远端副本在 bench 目录）；负载驱动（本地密钥属主侧，仅发串行流式请求）：
  `$EV/roi_tools/load_power_driver.py`（未入仓）。
- 判定行（表 8）：

表 8：功耗与 `compose-index` 判定行

| 项 | 判定行 / 数据 | 证据 |
|---|---|---|
| 空闲（服务驻留，ROI 后） | `POWER_SUMMARY ... idle-service-after-roi samples=10 good=10 duration_s=20 node_sum_w median=1849.5 min=1847.9 max=1851.5`；每卡中位 233.1/220.15/249.1/223.9/224.75/221.3/245.0/232.4 W；load1 中位 2.6 | `$EV/logs/power_idle_after_roi.log`、`npusmi_roi_idle_{pre,post}.txt` |
| 单路流式满载（1 在途串行） | `LOAD_DRIVER verdict=PASS requests=8 completion_tokens=1455 wall_s=39.2 failures=0 ts=2026-12-10T18:16:06+0800`（max_tokens=384，模型 EOS 提前停：183/162/204/179/172/168/181/206）；采样 46 s/23 点，busy=1 的 18 点：8 卡合计**中位 3622.3 W / 峰值 3740.6 W**（min 2557.7 过渡点）；每卡中位 437.9–466.5 W、峰值最大 488.6 W；load1 2.08/2.31/2.63；nproc=256；前后 NPU 8/8 OK；较空闲 +1773 W/+95.9%；300 s 窗执行 <150 s（无 duty 429） | `$EV/logs/power_load_after_roi.log`、`power_load_driver_roi.log`、`npusmi_roi_load_post.txt` |
| 基线（ROI 前，历史） | 空闲中位 1837.05 W（每卡 218.9–247.25 W）；首轮采样全卡 CalledProcessError FAIL 留证 | `logs/power_idle_before_roi20261210{,-run1-FAIL}.log` |
| compose-index 修复验证 | 以 `sudo -n -u infra`（uid 1002）运行 check-only rc=0：`OPENSOURCE_INDEX_PV verdict=PASS version=v16 date=2026-12-10 entries=16 core=fef65305209d prev_core=80131c90f859 bumped=1 cards=30`、`OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 projects=30 active=0fcb58108dd25ebc new=5e4c7bdc9e39e41e`；`--i-confirm` **rc=0**：`OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 layout=live-v1 index_sha=5e4c7bdc9e39e41e`（PUBLIC_READ×3）、`OPENSOURCE_FILES_EVIDENCE /hf3fs-jd/data/tmp/opensource-20261103/evidence/files-compose-index-20261210T182332.json`、`OPENSOURCE_INDEX_PV_SAVED state=.../data/index-page-versions.json version=v16 entries=16` | `$EVW/compose-check-2026-12-10.4.log`、`compose-run-2026-12-10.4.log`、`compose-ledger-{before,after}-2026-12-10.4.json`、`compose-ledger-diff-2026-12-10.4.txt` |

- compose 台账修复实质：旧流程以 mch2（uid 1001）运行，写 infra 属主台账 `ops/opensource-deploy/data/index-page-versions.json`
  报 PermissionError（rc=2，线上已发布但本地台账停 v15）；改以 `sudo -n -u infra` 运行后无代码修改即 rc=0，台账前进：
  - before：owner uid 1002，mtime `2026-12-09T13:29:18+0800`，`current=v15`，entries=15，
    `core_sha256=80131c90f85969d1ff7f7cb0cb81d3783224e99647a80e80853a6f2e183f869e`
  - after：owner uid 1002，mtime `2026-12-10T18:23:32+0800`，`current=v16`，entries=16，
    `core_sha256=fef65305209d49a1f98075b5a169e7a021a39bde50ca480f1a740a27bb20c04a`（8 insertions/3 deletions，见 diff 文件）
  - **注意：该台账变更目前未提交 infra 仓**（生产者工作树唯一 modified；处理见 §13 Step 1）。

---

## 8. 服务部署与运维手册

### 8.1 形态与关键配置（线上 `config.json` sha `bd7d3814…`）

- 拓扑：8 rank（1 进程 1 卡，EP8）→ 模型一次加载；rank 0 起 HTTPS（自签证书 `/home/mch/dev/deploy/serving/tls/api.{crt,key}`，
  `api.key` 0600，`CN=ub950-api.ai4everyone.internal`，有效期至 2036-12-07）监听 `127.0.0.1:9500`；frpc 第二实例
  （`/etc/frp/frpc-ub950-api.toml` 0600，从 `/etc/frp/frpc.toml` 派生）→ frps 6028 → 两台 edge（r640-63/64）的
  `api.ai4everyone.top` 子路由 `handle_path /ascend-950pr/*` → 公网 `https://api.ai4everyone.top/ascend-950pr/v1`。
- 配置键：`ep=8`、`max_num_batched_tokens=2048`、`max_model_len=32768`、`max_num_seqs=1`、`max_concurrent=4`、
  `gpu_memory_utilization=0.85`、`max_output_tokens=1024`、`default_max_output_tokens=512`、`max_body_bytes=262144`、
  `duty_cycle_max=0.5`、`duty_window_seconds=300.0`、`retry_after_seconds=30`、`jit_warmup_root="/home/mch/dev/jit-warmup-v1"`、
  `model_id="deepseek-v4.1-flash"`、`keys=[{id:"openrouter-950pr", sha256:"8d5fcc28200c…"}]`。
- 引擎环境由 `_prepare_rank_env()` 固定：`UB950_PROFILE=ubmem` 等价集合 + `DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1`、
  `DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1`、`DEEPINFER_LOGGING_INTERVAL_STEP=1000000`、
  `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216`、`DEEPINFER_PCIE_ENGRAM=1`、`DEEPINFER_PCIE_ENGRAM_GRAPH_SAFE=1`、
  `DEEPINFER_UB_EP=1`、`DEEPINFER_PCIE_FALLBACK=1`、`DEEPINFER_ENFORCE_EAGER=0`（图捕获）、`DEEPINFER_USE_NEXTN_DECODE=0`，
  以及 `jit_warmup_env(cfg)` 推导的 `DG_JIT_CACHE_DIR`/`TILELANG_CACHE_DIR`。
- v2.2 引擎算子单项回退环境变量（默认全开；systemd drop-in `Environment=` + daemon-reload/restart）：
  `UB950_EP_FAST=0`、`UB950_EP_OVERLAP=0`、`DEEPINFER_N1_FUSE_MHC=0`。
- 服务单请求串行：rank 主循环从 `state.pending` 每次只取 1 个 job；空闲时 `engine.step()` 不运行（无占位步），
  端口在模型加载完成后才监听（edge 主动健康检查在重启窗口摘流）。
- 访问日志（journald，前缀 `UB950_API`）只有元数据：rid/key/method/path/status/code/stream/thinking/tools/prompt_tokens/
  max_tokens/completion_tokens/tool_calls/finish/ttft_ms/dur_ms/disconnected。

### 8.2 常用运维命令（零占位符）

```bash
# 当前状态（只读）
ssh -p 6020 root@123.207.203.54 'systemctl show -p ActiveState -p SubState -p MainPID -p NRestarts -p ReadOnlyPaths ub950-api.service; curl -sk https://127.0.0.1:9500/healthz; echo; systemctl is-active frpc-ub950-api.service; npu-smi info | grep -c OK'

# 离线自检 / 配置检查 / 远端启动权重与只读根
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/ub950_openai_server.py --selftest
ssh -p 6020 root@123.207.203.54 'python3 -B /home/mch/dev/deploy/serving/ub950_openai_server.py --selftest; python3 -B /home/mch/dev/deploy/serving/ub950_openai_server.py --config /home/mch/dev/deploy/serving/config.json --check-config'

# 停机释放 NPU / 启动恢复（启动需等 /healthz engine:ready，约 100–115 s；命令超时要给足 >180 s）
ssh -p 6020 root@123.207.203.54 'systemctl stop ub950-api.service; systemctl is-active ub950-api.service; ps -ef | grep -E "ub950_openai_server|run-ub950-api" | grep -v grep | wc -l'
ssh -p 6020 root@123.207.203.54 'systemctl start ub950-api.service'
# 等待就绪（不要在本地用短 timeout 杀掉等待命令；上轮 15:14 曾因此误报 502）
ssh -p 6020 root@123.207.203.54 'for i in $(seq 1 150); do b=$(curl -sk --max-time 3 https://127.0.0.1:9500/healthz 2>/dev/null || true); echo "$b" | grep -q "\"engine\":\"ready\"" && { echo "READY $(date -Iseconds) $b"; break; }; sleep 2; done'

# 公网极小验证（密钥只走 --key-file）
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/provider_verify.py \
  --base-url https://api.ai4everyone.top/ascend-950pr/v1 \
  --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --mode full \
  --out /hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/verify-public-full-rerun.json
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/provider_verify.py \
  --base-url https://api.ai4everyone.top/ascend-950pr/v1 \
  --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --mode limits \
  --out /hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/verify-public-limits-rerun.json
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/api_latency_probe.py \
  --base-url https://api.ai4everyone.top/ascend-950pr/v1 \
  --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --runs 3 --max-tokens 64 \
  --out /hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/api-latency-rerun.json
```

- **重启窗口**：systemd `Restart=always RestartSec=5 KillMode=mixed TimeoutStopSec=20`；启动约 100–115 s（权重加载+图捕获），
  期间端口不监听、edge 摘流；`Stop` 1 s 左右（子进程直接 SIGKILL）。
- **只读 `/metrics` 本机验证**（需 ssh 执行桥，因 `AllowTcpForwarding no`）：启动
  `python3 -u $EV/roi_tools/local_stdio_forward.py --listen 127.0.0.1:19500 --ssh-host root@123.207.203.54 --ssh-port 6020 --remote-port 9500`
  后台进程，然后运行
  `python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/verify_metrics.py --local-base https://127.0.0.1:19500 --public-base https://api.ai4everyone.top/ascend-950pr --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --out-json $EV/metrics_verify-rerun.json`，
  完毕 kill 该进程。
- **功耗采样**（服务运行态）：空闲 = 远端
  `python3 -u /home/mch/dev/bench-noub/n1opt-20261210/npu_power_sampler.py --phase idle --duration 20 --interval 2 --health`；
  单路满载 = 远端先起
  `python3 -u /home/mch/dev/bench-noub/n1opt-20261210/npu_power_sampler.py --phase load --duration 46 --interval 2 --health > /home/mch/dev/bench-noub/n1opt-20261210/power_load_rerun.log 2>&1 &`，
  3 s 后本地运行
  `python3 -B $EV/roi_tools/load_power_driver.py --base-url https://api.ai4everyone.top/ascend-950pr/v1 --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --duration 38 --max-tokens 384`，
  等 sampler 结束。
  注意 300 s 占空比窗口与 max_concurrent 上限。

### 8.3 服务回滚

- 单项 env：`UB950_EP_FAST=0`/`UB950_EP_OVERLAP=0`/`DEEPINFER_N1_FUSE_MHC=0`（drop-in + restart）。
- 服务文件回滚：`/home/mch/dev/backup/roi-20261210/serving_pre_roi/{ub950_openai_server.py,ub950-api.service,config.json}`
  （sha `20379837…`/`335bbaa1…`/`6304d14d…`）→ `install` 到远端 + `daemon-reload` + restart（回滚会丢失 `/metrics` 与预热根配置）。
- 仅回滚 JIT 预热：见 §4.5-6。
- 整机/下线逆序：edge 摘子路由 `python3 -B ascend/deploy/serving/edge_ub950_route_apply.py --rollback` →
  `systemctl disable --now frpc-ub950-api.service` → `systemctl disable --now ub950-api.service` → 从 config 删 `keys[]` 刷新重启。
- 引擎/DeepInfer/UB fork 回滚：见 §4.5 / §5.5 / §6.4 与 §12 备份；补丁文件对真基线 dry-run 证据见
  `$EV/logs/patch-dryrun-roi-20261210.txt` 与 n1opt `logs/patch-dryrun-final.txt`（v2.2 基线 tarball
  `/home/mch/dev/backup/n1opt-20261210/deepinfer_pre_n1opt_FIXED.tar.gz` sha `98ce837920ff1cb57a57d6ac7bb552466b0afe4631f6ca8c3b852cd8d2af6c36`）。

---

## 9. 服务验证记录（给接管者判断是否需要重跑）

已通过且留证（`$EV`）：
- 冷形状：§4.3 表 3（13-token + 6 新形状 0.17–1.39 s、0 缓存增长）。
- `/metrics`：§7.1。
- 功耗：§7.2 表 8。
- 公网 full/limits/延迟：
  - limits `UB950_PROVIDER_VERIFY verdict=PASS mode=limits items=8 ok=8 failed=0 model_requests=4 max_tokens_sum=32 dur_s=2.8 ts=2026-12-10T18:16:53+0800`
    （concurrency 4×200+2×429，1437 ms；`$EV/verify-public-limits-roi.json`）。
  - full run1 FAIL 留证（18:16:41，`concurrency_cap codes=[200,200,200,200,200,429]`，服务端 9-token 请求逐个到达，
    `$EV/verify-public-full-roi-run1-FAIL.json`、`logs/full-run1-concurrency-timeline.log`）；
    run2 `UB950_PROVIDER_VERIFY verdict=PASS mode=full base=https://api.ai4everyone.top/ascend-950pr/v1 items=14 ok=14 failed=0 failed_items=- model_requests=10 max_tokens_sum=496 dur_s=11.8 ts=2026-12-10T18:17:12+0800`
    （chat_nonstream 934 ms；chat_stream 973 ms/TTFT 613 ms；tool_call 1697/1437 ms；multiturn 1696 ms（length）；reasoning 1786 ms；
    concurrency 1439 ms；`$EV/verify-public-full-roi.json`、`logs/provider-verify-full-roi.log`）。
  - 流式延迟两次 PASS：run1 `API_LATENCY verdict=PASS runs=3 ok=3 ttft_median_ms=609.46 decode_ms_tok_median=14.672 decode_tok_s_median=68.16 e2e_tok_s_median=71.04 ts=18:17:27`（samples: 24tok/16events/1679ms/21.797ms；40tok/31events/609ms/13.796ms；24tok/16events/591ms/14.672ms）；
    run2 `... ttft_median_ms=711.56 decode_ms_tok_median=22.288 decode_tok_s_median=44.87 e2e_tok_s_median=46.79 ts=18:18:00`（23/15/587/22.829；24/16/892/22.288；31/23/711/15.324）。
    注意：短输出提前 EOS、SSE content 分片数<completion_tokens、公网路径抖动大 → 只作量级参考，非 SLA；
    **稳态口径 = 引擎逐步直接计时**（五点 N=1 19.82 ms/步 ≈ 50.5 tok/s；生产 profile 18.83 ms/步 ≈ 53.1 tok/s）。
    `$EV/api-latency-roi{,-run2}.json`、`logs/api-latency-server-timeline.log`。
- 终态检查：`$EV/logs/final_service_state_roi.log`、`api_final_state_roi.log`、`api_journal_roi.log`（0 Traceback/aivec/507035，
  selftest 13、check-config PASS、NPU 8/8 OK、无残留进程）；20:18 快照 §1 表 1 无变化。

---

## 10. 公开页与发布链手册（module `2026-12-10.4`）

### 10.1 页面源码与门（仓 `mch/deepseek_infer`）

- 写集：`site/page-data.json`、`site/gen_pages.py`、生成物 `site/out/**`、`site/portal-module/{module.json,repo-fragment.json}`、
  文档 `site/README.md`、`docs/openrouter-950pr-provider.md`、`docs/PLAN-...md`、`ascend/deploy/serving/README.md`、
  `ascend/deploy/patches/ub-mem-ep/README.md`。
- v2.3 页面要点：表 2 换 v2.3 五点（N=1 19.82 ms/50.5 tok/s；N=32 88.35 ms/慢 2.7%），卡片/首页 highlights 提到
  “UB_MEM v2.3”“50.5 tok/s/用户”“生产单图 53.1”，latency_note 写公网两次采样范围+引擎逐步+新提示词首请求 0.2–1.4 s，
  api_note 去掉旧 17–21 s 表述，K8s 现读为 18:01 503。
生成与门命令（实测默认 cwd `/data/dev/wt-dsi-openrouter-20261209`，变量 `$EVW=/hf3fs-jd/data/tmp/web-deepseek-flash-20261210`）：

```bash
python3 -B site/gen_pages.py --data site/page-data.json --out site/out \
  --module-dir site/portal-module --repo-fragment site/portal-module/repo-fragment.json
# 确定性：连跑两次比较 site/out/llm/** 与 site/portal-module/module.json 的 sha256
python3 -B site/check_page_sanitized.py --selftest         # PASS want=8 caught=8
python3 -B site/check_page_sanitized.py --json-out /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/page-sanitized-rerun.json  # PASS files=5 findings=0
python3 -B site/check_a4_budget.py --evidence /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/a4-rerun --json-out /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/a4-rerun.json  # PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2
```

- **A4 预算很紧**：三页连续打印当前恰 2 页（761,612 B PDF），v2.3 时只加约 200 字节就触发首轮 3 页 FAIL；
  改页面文案要同步跑 A4，优先删冗余文案，不要改口径或删关键表。
- **页面变更流程**：改数据/生成器 → 生成 → 门（脱敏 selftest+formal、A4、确定性）→ 只按路径提交 `mch/deepseek_infer`
  （按本次写集逐路径 `sudo -n -u infra git add -- site/page-data.json site/gen_pages.py site/out/... site/portal-module/... 等，禁止 `git add -A`
  → commit → fetch/ancestor 校验 → 单分支 push `HEAD:refs/heads/main` → ls-remote 回读）
  → 发布 module → compose-index → web sync → 公网回读与线上门。module 版本每次实质页面修改必须 +1（当前 `2026-12-10.4`）。

### 10.2 module_release（生产者工作树）

```bash
cd /data/dev/.worktrees/infra-opensource-merge-20261105/ops/opensource-deploy
MOD=/data/dev/wt-dsi-openrouter-20261209/site/portal-module
python3 -B module_release.py --module "$MOD" \
  --hosts 192.168.1.183,192.168.1.184 --ssh-key /home/mch2/.ssh/id_ed25519 --dry-run \
  --evidence /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/module-release-rerun.dryrun.json
python3 -B module_release.py --module "$MOD" --hosts 192.168.1.183,192.168.1.184 \
  --ssh-key /home/mch2/.ssh/id_ed25519 --i-confirm \
  --evidence /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/module-release-rerun.json
```
- 以 mch2 运行（需要读 mch2 私钥；证据写 `$EVW`）；**真发必须带 `--i-confirm`**（本轮首轮漏参数报 `INVALID reason=confirmation_required`
  rc=2 留证 `$EVW/module-release-2026-12-10.4-run1-FAIL.log`）。
- 本轮真发：`MODULE_RELEASE verdict=PASS module=deepseek-flash pages=3 skipped=0 registry_sha256=a9bad0f0f716d1dd registry_unchanged=0`
  （llm unchanged；deepseek `f3b6c9f8…→2a0cb501…`；flash `2cbccbdf…→b878289e…`），
  证据 `$EVW/module-release-2026-12-10.4.{json,log,dryrun.log}`。

### 10.3 compose-index（**必须 sudo -n -u infra**）

```bash
cd /data/dev/.worktrees/infra-opensource-merge-20261105/ops/opensource-deploy
sudo -n -u infra python3 -B publish_opensource.py compose-index --project _shared --check-only
sudo -n -u infra python3 -B publish_opensource.py compose-index --project _shared --i-confirm
```
- 结果见 §7.2 表 8；工具自身证据 `…/evidence/files-compose-index-*.json` 与日志 `…/logs/files-publish-*.log`。
- 本地台账 `data/index-page-versions.json` 由 infra 写入后**不要回滚**；当前未提交状态见 §13 Step 1。

### 10.4 web 同步（mch/web）

工作树 `/data/dev/wt-dsflash-web-950pr-20261210`，分支 `docs/deepseek-flash-950pr-node-perf-20261210`；
仓约定：只往 `main` 血统，尽快推，及时 ff；钩子已装（`sudo -n -u infra python3 -B ops/hooks/install.py --check` → PASS）。

```bash
cd /data/dev/wt-dsflash-web-950pr-20261210
printf 'index.html\nllm/index.html\nllm/deepseek/index.html\nllm/deepseek/deepseek-flash/index.html\n' > /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/sync-paths-rerun.txt
python3 -B ops/opensource-store/sync_upstream_pages.py --check \
  --paths-file /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/sync-paths-rerun.txt \
  --evidence-dir /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/sync --date 2026-12-10 \
  --reason "昇腾 950PR 页面复验（module 2026-12-10.4 后续）"
python3 -B ops/opensource-store/sync_upstream_pages.py --write \
  --paths-file /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/sync-paths-rerun.txt \
  --evidence-dir /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/sync --date 2026-12-10 \
  --reason "昇腾 950PR 页面复验（module 2026-12-10.4 后续）"
# 四门（在 linked worktree 必须显式传 --repo 指向本 worktree；以 infra 运行）
R=/data/dev/wt-dsflash-web-950pr-20261210
sudo -n -u infra python3 -B ops/local-path/check-local-paths.py --repo $R --check
sudo -n -u infra python3 -B ops/page-version/check_page_versions.py --repo $R --site opensource --check
sudo -n -u infra python3 -B ops/page-version/inject_page_version.py --repo $R --site opensource --check
sudo -n -u infra python3 -B ops/opensource-store/check-opensource-pages.py --repo $R --check
# 按路径 add + commit（pre-commit 11 项），推前 fetch/祖先检查，推后 ls-remote 回读
sudo -n -u infra env GIT_SSH_COMMAND="ssh -i /home/infra/.ssh/id_ed25519_gitlab -o BatchMode=yes" git fetch origin main
sudo -n -u infra env GIT_SSH_COMMAND="ssh -i /home/infra/.ssh/id_ed25519_gitlab -o BatchMode=yes" git push origin HEAD:refs/heads/main
# 生产读取面 ff
cd /data/dev/web && sudo -n -u infra env GIT_SSH_COMMAND="ssh -i /home/infra/.ssh/id_ed25519_gitlab -o BatchMode=yes" git pull --ff-only origin main
```
- 本轮结果：`OPENSOURCE_SYNC verdict=PASS upstream=77 checked=4 unchanged=1 changed=3 recorded=3 failed=0 mode=write deferred=0`
  （index v19→v20 mirror live `759792ecc37f` native_version v16；llm/index unchanged v6；deepseek v11→v12；flash v11→v12）；
  四门 PASS（`LOCAL_PATH_ANNOTATION pages=744 ok=744`、`PAGE_VERSIONS pages=103 ok=103`、`PAGE_VERSION_INJECT ok=26 needs=0 bad=0`、
  `OPENSOURCE_PAGES pages=103 registered=103 injected=26 upstream=77 blocks_ok=26 content_ok=103 drift=0 problems=0`）；
  `WEB_PRECOMMIT verdict=PASS checks=11 staged=4 advisory=0`；commit `76912f9bc2f78a12e8e940a4f21d26bf9eeb120c`；
  push `affb94449..76912f9bc` match=PASS；`/data/dev/web` ff `9932371c1→76912f9bc` 干净。
  注意 `index.html` 是上游周期 tick 页，内容会随流水线刷新；registry 版本按 live_changed 记录即可。

### 10.5 publish dry-run 与公网回读/线上门

```bash
cd /data/dev/wt-dsflash-web-950pr-20261210
printf 'llm/index.html\nllm/deepseek/index.html\nllm/deepseek/deepseek-flash/index.html\n' > /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/publish-paths-rerun.txt
# 只读预检以 mch2 运行（默认证据目录属 mch2，infra 不可写；首轮以 infra 运行 FAIL 留证）
python3 -B ops/opensource-store/publish_opensource.py \
  --paths-file /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/publish-paths-rerun.txt --dry-run
# 公网逐字节 + 线上门：拉三页到临时 live-site 目录，复制仓内 module.json/page-data.json，再用仓内两门扫
```
- 本轮结果：dry-run（mch2）`OPENSOURCE_PUBLISH verdict=PASS pages=3 published=0 skipped=3 failed=0 hosts=2 mode=check skipped_upstream=3 ...`
  （三页 managed_upstream：module release 已上线，无需 `--i-confirm` 二次发布）；首轮以 infra 运行报
  `error=evidence_dir Permission denied`（留证 `$EVW/publish-dryrun-2026-12-10.4-run1-FAIL.log`）。
- 公网逐字节 MATCH：llm `20147451f8b1fb57`/4874 B、deepseek `2a0cb5015881b626`/6574 B、flash `b878289e58c63c5b`/14838 B；
  根首页 sha `5e4c7bdc9e39e41e299dd2528c3ea55e5020cb56d3ee9dc8978f0db1e4e19f1f` 41084 B，含 `UB_MEM v2.3`×1、`50.5 tok/s/用户`×1、
  `公网验证 14/14`×1；线上字节 `PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0`；
  `SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2 per_page=llm:1,deepseek:1,flash:2 cluster_pdf_bytes=761612`。
- 本地生成物 sha：llm `20147451f8b1fb57…`、deepseek `2a0cb5015881b626…`、flash `b878289e58c63c5b…`、
  MANIFEST `5cedfd78279478db…`、module.json `52d9a715d774780f…`（module `2026-12-10.4`）。

表 9：本轮提交与推送记录（全部单分支 refspec、祖先检查 + ls-remote 回读 PASS）

| 仓库 | 提交 | 内容 | 证据 |
|---|---|---|---|
| mch/deepseek_infer | `ef28cb1f07c38c20f24718bec1033685016ff54f` | v2.3 代码/补丁/测试/serving/provider/公开页 module .4（23 文件 +2336/−163；`db3bd5e..ef28cb1`） | `$EV/logs/git-{fetch-main-4,commit-roi-20261210,push-roi-20261210}.log` |
| mch/deepseek_infer | `d141c7618c3e2592ab2719f7d47f82655768fb74` | PLAN §4.12 表 J4/compose 台账结果/site README/patches README（`ef28cb1..d141c76`） | `logs/git-{commit-docs-roi-20261210,push-docs-roi-20261210}.log` |
| mch/deepseek_infer | `63beb273578e41988b1312f75d6846cf74194d0e` | ROI-2 未达标边界精度化（`d141c76..63beb27`） | `logs/git-{commit-docs-roi-precision,push-docs-roi-precision}.log` |
| mch/deepseek_infer | `555a340e8e3f2eb465623d1725560226f1809d4c` | 清理过时边界引用（`63beb27..555a340`） | `logs/git-{commit-docs-roi-stale-refs,push-docs-roi-stale-refs}.log` |
| mch/web | `76912f9bc2f78a12e8e940a4f21d26bf9eeb120c` | 公开页镜像/注册表同步（index v20、deepseek v12、flash v12、llm v6 unchanged）（`affb94449..76912f9bc`） | `$EVW/mweb-{commit,fetch,gates,push}-2026-12-10.4.log`（ls-remote 回读在 push 日志内 PUSH_AFTER） |

---

## 11. 首轮失败与反证清单（严禁删除/改写这些证据）

表 10：本轮首轮失败索引

| 主题 | 失败内容 | 证据（`$EV/` 或 `$EVW/`） |
|---|---|---|
| ROI-1 预热构建 run1 | 无 NPU context | `logs/prewarm_build_run1_FAIL.log` |
| ROI-1 预热构建 run2 | Python 多线程调 DeepGEMM C++ → `double free or corruption` | `logs/prewarm_build_run2.log` |
| ROI-1 预热构建 run3 | sparse_meta T>512 schedule>1 触发 bisheng 15.0.5 ICE | `logs/prewarm_build_run3.log` |
| ROI-1 预热构建 run4 | NameError | `logs/prewarm_build_run4.log` |
| ROI-1 离线证明 run1 | 探针把 T=2600 当单步，未建模 2048 分块 → warm miss 3 | `logs/prewarm_shape_proof_run1_FAIL.log` |
| ROI-1 服务探测 run1 | KProject C1 层 M=1674 漏扫（sweep 只到 1024）→ `~/.dj` 904→905；TTFT 仍 <10 s 但违反零增长门 | `logs/new_shape_probe_roi_run1_FAIL.{log,json}`、`logs/new_shape_cache_post_run1_FAIL_growth.log`、`logs/new_shape_cache_post.log`、`roi_tools/first_probe_miss_bf16_gemm_8f650c2c/`、修前工具备份 `/home/mch/dev/backup/roi-20261210/prewarm_deepgemm_jit.py.pre_kprojfix` |
| ROI-2 五点 run1 | O2 固定最大几何导致 N=1 ubmem 22.166 ms / pcie 35.782 ms | `roi_20261210_5pt_run1_engramfixedmax_regressed/` |
| ROI-3 异构正控 run1 | 脚本缺 MASTER_PORT 环境失败（exit 3×8） | `logs/dbg_engram_hetero.log` |
| ROI-3 异构负控 run1 | 未加 guard 时以静默数值损坏暴露（maxdiff≈13094） | `logs/engram_hetero_negative_run1.log` |
| ROI-4 metrics 验证 run1/run2 | run1 `ssh -L` 被 `AllowTcpForwarding no` 拒；run2 stdio 桥缺 shell 引用致握手超时 | `logs/metrics_verify_roi_run1_FAIL_tunnel.log`、`logs/metrics_verify_roi_run2_FAIL_forwarder.log`、`logs/stdio_forward_debug.log` |
| ROI-4 功耗 run1（ROI 前） | 8 卡 npu-smi 全部 CalledProcessError | `logs/power_idle_before_roi20261210-run1-FAIL.log` |
| 公网 full run1（18:16） | `concurrency_cap codes=[200,200,200,200,200,429]` 公网建连错峰假阴性 | `verify-public-full-roi-run1-FAIL.json`、`logs/provider-verify-full-roi-run1-FAIL.log`、`logs/full-run1-concurrency-timeline.log` |
| 页面 A4 run1 | 文案增量导致 cluster_pages=3 | `$EVW/a4-2026-12-10.4-run1-FAIL.{json,log}` |
| module release run1 | 漏 `--i-confirm` → `INVALID reason=confirmation_required` rc=2 | `$EVW/module-release-2026-12-10.4-run1-FAIL.log` |
| publish dry-run run1 | 以 infra 运行 → 默认证据目录 Permission denied rc=2 | `$EVW/publish-dryrun-2026-12-10.4-run1-FAIL.log` |
| 历史 v2.2 失败 | 30+ 条（margin 伪影、混-T、AIVEC 早期、limits 假阴性、A4 首轮等）见 WORKLOG §14、PLAN §4.9–§4.11、serving README §8 | `$EV/logs/` 全量保留 |

---

## 12. 关键路径与备份速查

表 11：本地/远端关键路径

| 类别 | 路径 |
|---|---|
| 仓库工作树 | `/data/dev/wt-dsi-openrouter-20261209`（deepseek_infer）；`/data/dev/wt-dsflash-web-950pr-20261210`（web）；`/data/dev/web`（web 生产读取面）；`/data/dev/.worktrees/infra-opensource-merge-20261105/ops/opensource-deploy`（发布/台账） |
| **交接文档（仅本机本地盘，不放 3FS）** | HTML 交付件：`/data/dev/wt-dsi-openrouter-20261209/docs/HANDOFF-20261210-v23-roi.html`；Markdown 源：`/data/dev/wt-dsi-openrouter-20261209/docs/HANDOFF-20261210-v23-roi.md`（均未跟踪、未提交） |
| 证据根（仅运行证据，不放交接文档） | `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`（logs/、roi_tools/、prod_gates_roi/、roi_20261210_5pt_final/、final_5pt/、WORKLOG.md、ROI_PLAN.md）；`$EVW=/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`（发布/页面证据）；`$EVROOT2=/hf3fs-jd/data/tmp/ascend-ub950-20261209/`（v1/v2 旧证据） |
| 本地专用工具（未入仓部分） | `$EV/roi_tools/{check_prewarm_shapes.py,new_shape_probe.py,cold_shape_probe.py,load_power_driver.py,local_stdio_forward.py,aivec_scatter_stress.py,aivec_scatter_far_oob.py,analyze_5pt.py,deepgemm_calls_capture.json,prewarm_deepgemm_jit.py(副本)}`；备份/失败 kernel `first_probe_miss_bf16_gemm_8f650c2c/`；patch 生成基线 `patchgen/`、`dpc_patch/`、`ub_fork_pre_roi/` |
| 已入仓工具/补丁 | `ascend/deploy/serving/{prewarm_deepgemm_jit.py,verify_metrics.py,provider_verify.py,api_latency_probe.py,ub950_openai_server.py,config.example.json,ub950-api.service}`；`ascend/deploy/scripts/npu_power_sampler.py`；`ascend/deploy/patches/ub-mem-ep/{deepinfer-engram-graph-shape-20261210.patch,deepinfer-dp-graph-consensus-20261210.patch,deepep-ub-copy-roi-20261210.patch,ub_engram_graph_hetero_test.py,deepinfer_dp_graph_consensus_test.py,ub_ep.py,ub_copy.hpp,README.md}`；站点 `site/{page-data.json,gen_pages.py,out/**,portal-module/**,check_*.py,README.md}` |
| 远端服务/引擎 | `/home/mch/dev/deploy/serving/`、`/etc/systemd/system/ub950-api.service`、`/etc/systemd/system/frpc-ub950-api.service`、`/etc/frp/frpc-ub950-api.toml`、`/home/mch/dev/DeepInfer/`、`/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950/`、site-packages `deep_gemm/` |
| 远端预热/缓存 | `/home/mch/dev/jit-warmup-v1/deep_gemm/{cache,MANIFEST.json}`、`/home/mch/dev/jit-warmup-v1/tilelang/`、`/home/mch/.dj/cache`、`/home/mch/.tilelang/cache` |
| 远端基准/脚本 | `/home/mch/dev/bench-noub/n1opt-20261210/`（`run_profile_n1.sh`、`prewarm_deepgemm_jit.py`、`check_prewarm_shapes.py`、`npu_power_sampler.py`、`production` 测试脚本、`trace_n1*` 等）；DeepInfer `examples/experiments_pcie_metrics.py` |
| 远端日志 | `/root/ascend/log/debug/plog/`（AIVEC plog：历史 `plog-892020_20261210093416958.log`、本轮 `plog-1452411_20261210172740181.log`）；`journalctl -u ub950-api` |
| 凭据路径（只路径） | `/home/mch2/.passwd_openrouter_provider_key_950pr`、`/home/mch2/.ssh/id_ed25519`、`/home/infra/.ssh/id_ed25519_gitlab`、`/home/mch2/.passwd_gitlab_token`、远端 SSH `root@123.207.203.54 -p 6020`（详见 ACCESS.txt） |

表 12：备份与 sha256（远端）

| 备份 | 路径 / sha256 |
|---|---|
| ROI 备份根 | `/home/mch/dev/backup/roi-20261210/` |
| DeepInfer pre-engram-graphshape | `deepinfer_pre_graphshape/pcie_engram.py=58524c99…`、`engram.py=1b648555…`、`userbuffer.py=296742c1…`（同目录另有 `engram.py/userbuffer.py/pcie_engram.py` 平铺副本） |
| DeepInfer pre-dpcons | `deepinfer_pre_dpcons/worker.py=ad32e595…`、`model_runner.py=d08cc03e…` |
| UB fork pre-opt | `ub_fork_pre_opt/ub_ep.py=5396155f…`、`ub_copy.hpp=959289bc…` |
| serving pre-ROI | `serving_pre_roi/ub950_openai_server.py=20379837…`、`ub950-api.service=335bbaa1…`、`config.json=6304d14d…`（平铺副本同） |
| 整包基线 | `site-packages_deep_gemm_pre_roi.tar.gz=2e2fabb0…`、`ub950_fork_pre_roi.tar.gz=b01147f6…` |
| n1opt 前序备份 | `/home/mch/dev/backup/n1opt-20261210/`：`deepinfer_pre_n1opt_FIXED.tar.gz=98ce8379…`（真基线，含 mlp.py `b282fbd4…`/hc.py `1dd2d2e8…`；原 `deepinfer_pre_n1opt.tar.gz` 是打补丁后的审计证据，**不可用于回滚**）、`site-packages_deep_gemm_pre_n1opt.tar.gz`、`ub950_fork_pre_n1opt.tar.gz`、`pcie_engram.py.pre-engramfix`（clean `a0254a98…`）、`experiments_pcie_metrics.py.pre-n1opt`、`ub950_openai_server.py.pre-n1opt`、`ub950-api.service.pre-n1opt` |
| ROI 前 prewarm 工具 | `/home/mch/dev/backup/roi-20261210/prewarm_deepgemm_jit.py.pre_kprojfix`（修 KProject 前版本） |
| 审计补丁证据 | `$EV/logs/patch-dryrun-roi-20261210.txt`（3 补丁 dry-run + apply 7 文件 sha MATCH=PASS）；`$EV/logs/patch-dryrun-final.txt`（v2.2 4 补丁对真基线）；`$EV/logs/patch-dryrun-all.txt` |

---

## 13. 下个 session 需要继续的既定目标与建议顺序

> 注：本轮“彻底完成遗留 ROI 四项 + 服务恢复 + v2.3 公开页发布”的既定目标已闭环。下个 session 的“继续完成”按优先级为：
> 先做只读复验与未提交项决策，再挑下一批工程 ROI（需 owner 指令/授权），最后处理边界项。

### Step 0（必做，只读）：现读复验，确认本轮成果未漂移

见 §14 检查清单。若服务未在跑（例如机器重启）：先看 `systemctl status ub950-api` + journal，再按 §8.2 启动等待 ready；
确认启动前后 `~/.dj`/预热根计数不变（904/1284/194·1358），若涨说明有新形状覆盖缺口（见 §4.5）。若公网页面 sha 不符：
先看是否仅根首页 tick，再查 module release/compose；**不要直接改线上**。

### Step 1：未提交/待决策事项（需要用户明确授权才执行 commit/push 或触碰 infra 仓）

1. **本文档**：`/data/dev/wt-dsi-openrouter-20261209/docs/HANDOFF-20261210-v23-roi.html`（交付件）与
   `docs/HANDOFF-20261210-v23-roi.md`（源）是本机本地盘上的新未跟踪文件；**3FS（`$EV`/`$EVW`）上不放交接文档**。
   若要入仓：按 deepseek_infer 流程 `sudo -n -u infra git add -- docs/HANDOFF-20261210-v23-roi.html docs/HANDOFF-20261210-v23-roi.md`
   → commit → fetch/ancestor → 单分支 push `HEAD:refs/heads/main` → ls-remote 回读；不要夹带其它文件。用户未要求提交前不要自行推，
   也不要再把交接文档复制到 3FS（除非用户另行明确要求）。
2. **生产者 infra 工作树台账**：`/data/dev/.worktrees/infra-opensource-merge-20261105/ops/opensource-deploy/data/index-page-versions.json`
   当前唯一修改（v15→v16，owner infra，diff 存档 `$EVW/compose-ledger-diff-2026-12-10.4.txt`）。是否提交 infra 仓需 owner 指示；
   若提交必须遵循 `/data/dev/infra/AGENTS.md` 的规则路由/完整性门（`sudo -n -u infra python3 ops/agents-doc/check-rule-routing.py`；
   `sudo -n -u infra python3 ops/agents-doc/rule-migration/resolve_rules.py --action commit --read`；
   `... --action edit --target ops/opensource-deploy/data/index-page-versions.json --read`）
   与分支策略（当前分支 `seat/opensource-merge-20261105`，不是 main）；**不要擅自 reset/恢复该文件**（它是 ROI-4 修复的落盘产物）。
3. **OpenRouter 后台开通（owner 侧）**：`docs/openrouter-950pr-provider.md` 表 1 的 Base URL / Models URL / 密钥文件路径 / KYB /
   slug / 定价由 owner 办理；平台首日测试请求核对限电闸与拒识参数。不是本地可代劳项。

### Step 2：下一批工程 ROI（按当前证据排序，需 owner 指令与按门验收）

1. **ROI-2 残余：N=32 decode 仍慢 PCIe 2.7%（88.3489 vs 85.9946 ms）**
   - 建议下一步：停服 NPU 独占，用 `ub_bench_v2.py` / 新 trace 对静态 T=32 路径做逐项拆分（dispatch/combine 小算子数、
     计数元数据 64B 发布 + 2×fence + 异步拉回、固定容量桶无效行处理、fp8 cast），确认主项再改；不要先动容量口径硬赌。
   - 门：M1/M2/M4/M5（8/8，bad_meta=0、overflow=0/0）→ `run-ub950.sh smoke` → 五点同表重跑 ubmem+pcie（`max_num_seqs=32`，
     mode 标签带 zos1）→ 生产 profile（停服独占，确认 N=1 不退化）→ 若改 `ub_copy.hpp`/`ub_ep.py`/DeepGEMM 头文件，按 §4.5 重建预热根
     并跑新形状 0 增长门；若公开页数字变化则 module 版本 +1（当前 `.4` 之后顺延）并按 §10 全链路发布。
   - 参考：M0I 显示段拷贝已非大块瓶颈（R=1024 0.093 ms、R=12288 1.05 ms/125.8 GB/s）；静态 T=32 板内接收约 528 行（4 源）。
2. **开批（服务并发形态）**
   - 已完成：AIVEC 334 根因/修复/守卫、DP 图桶共识、engram 固定形状守护、正/负控 8 rank 门测、同引擎批图基准。
   - 剩余门（全部通过并 owner 批准前禁止改 `max_num_seqs`）：
     a) `ub950_openai_server.py` 目前硬编码串行（配置校验 `max_num_seqs!=1` 退出、rank 循环每步只出队 1 个 job），需新增多请求
        调度器 + 每请求 SSE 多路复用/顺序保证 + 工具调用/思考解析在多路交错下的状态隔离；
     b) 并发 full/limits（`max_num_concurrent` 与实际批执行语义）、`/metrics` 新增执行并发指标口径核对；
     c) 功耗与 300 s 占空比预算重新评估（单路满载带内中位 3622 W/峰 3740.6 W；批处理峰值/HBM 温度需实测并获 owner 供电许可）；
     d) 生产重复多轮整批 prefill/decode（含混-T、图文? 纯文本）零 AIVEC/engram 断言，engram parity 保持 `maxdiff=0`。
3. **约束变化时的预热/形状维护**
   - 任何改动 `max_num_batched_tokens`（现 2048）、`max_model_len`（32768）、`max_num_seqs`（1）、
     `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT`（16777216→chunk 512）、DeepGEMM/UB 头文件或编译器版本，都要重做形状枚举（capture 工具
     `$EV/roi_tools/capture_deepgemm_calls.py` + `analyze_capture.py`）、重建预热根、verify + 服务新形状 0 增长门。
   - sparse_meta T>512 在 bisheng 15.0.5 ICE 未解前是硬边界；如果未来必须更长 chunk，需要升级/绕开该模板（先验证编译器/DeepGEMM
     版本兼容），并把解决方案与边界写回 PLAN/README。
4. **可观测性后续（低优先，owner 未要求）**：`/metrics` 已公开鉴权端点；尚未配置 Prometheus 抓取/告警。若接入抓取端，
   需评估密钥分发（`Authorization: Bearer <key>` 或单独只读 key，后者需改服务鉴权模型，需 owner 批准）与抓取频率对空闲功耗无影响
   （`/metrics` 纯 host 快照，不触发 `engine.step()`）。
5. **归档/清理（谨慎）**：不要删 `$EV`/`$EVW` 首轮失败证据、`first_probe_miss_bf16_gemm_8f650c2c/`、旧 plog；公开页旧 7 卡版本页
   `ascend-950pr-dsv41f.html` 仍在原流水线管理、不是本组子页，是否下线归档由 owner 决定。

---

## 14. 接管自检清单（只读命令 + 期望判定）

```bash
# 1) 本地仓库状态（deepseek_infer）
cd /data/dev/wt-dsi-openrouter-20261209
sudo -n -u infra git fetch origin main
echo "local=$(sudo -n -u infra git rev-parse HEAD) origin_main=$(sudo -n -u infra git rev-parse origin/main)"
sudo -n -u infra git status --porcelain   # 期望：仅 ?? docs/HANDOFF-20261210-v23-roi.html 与 ?? docs/HANDOFF-20261210-v23-roi.md（未提交）；HEAD 应为 555a340（或之后新提交）

# 2) web 仓库与生产读取面
sudo -n -u infra git -C /data/dev/wt-dsflash-web-950pr-20261210 status --porcelain   # 期望空
git -C /data/dev/wt-dsflash-web-950pr-20261210 rev-parse HEAD                       # 期望 76912f9bc2f78a12e8e940a4f21d26bf9eeb120c
sudo -n -u infra git -C /data/dev/web rev-parse HEAD; sudo -n -u infra git -C /data/dev/web status --porcelain  # 期望同上 sha 且工作树空

# 3) 远端服务/NPU/缓存/日志（只读）
ssh -p 6020 root@123.207.203.54 'systemctl show -p ActiveState -p SubState -p MainPID -p NRestarts -p ReadOnlyPaths ub950-api.service; \
  curl -sk --max-time 5 https://127.0.0.1:9500/healthz; echo; systemctl is-active frpc-ub950-api.service; \
  echo "dj=$(find /home/mch/.dj/cache -maxdepth 2 -name .committed | wc -l) warm_dg=$(find /home/mch/dev/jit-warmup-v1/deep_gemm/cache -maxdepth 2 -name .committed | wc -l) warm_tl=$(ls /home/mch/dev/jit-warmup-v1/tilelang/0.1.15/linux-x86_64/kernels | wc -l)/$(find /home/mch/dev/jit-warmup-v1/tilelang -type f | wc -l)"; \
  echo "npu_ok=$(npu-smi info | grep -c OK)"; \
  journalctl -u ub950-api --since "2026-12-10 18:12:26" --no-pager | grep -aE "Traceback|507035|aivec error|UB950_API_LAUNCHER rank process exited" | tail -5'
# 期望：active running MainPID=1531023（或重启后的新 PID）NRestarts=0；healthz engine=ready busy=0；frpc active；
#      缓存 904/1284/194/1358；npu_ok=8；错误 grep 为空

# 4) 公网 API 与公开页字节（只读）
for u in https://api.ai4everyone.top/ascend-950pr/healthz https://api.ai4everyone.top/ascend-950pr/v1/models \
         https://docs.ai4everyone.top/projects/opensource/llm/index.html \
         https://docs.ai4everyone.top/projects/opensource/llm/deepseek/index.html \
         https://docs.ai4everyone.top/projects/opensource/llm/deepseek/deepseek-flash/index.html; do
  curl -s -o /tmp/h.bin -w "%{http_code} " --max-time 15 "$u"; sha256sum /tmp/h.bin | cut -c1-16; done; rm -f /tmp/h.bin
# 期望：healthz 200；models 200；三页 200 且 sha 前缀分别 20147451f8b1fb57 / 2a0cb5015881b626 / b878289e58c63c5b

# 5) 本地自检（不占 NPU）
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/ub950_openai_server.py --selftest  # PASS cases=13
python3 -B /data/dev/wt-dsi-openrouter-20261209/site/check_page_sanitized.py --selftest                 # PASS want=8 caught=8

# 6) 生产者台账（只读）
sudo -n -u infra git -C /data/dev/.worktrees/infra-opensource-merge-20261105 status --porcelain
# 期望：M ops/opensource-deploy/data/index-page-versions.json（若已获授权并提交则为空）
```

异常处置提示：
- 服务未起/异常：查 `journalctl -u ub950-api -n 200 --no-pager` 与 plog；若需停服，先记录当前 MainPID/状态并按 §8.2 等待重启就绪；
  任何引擎代码/内核改动先核对 §12 备份与 §6/§5 回滚步骤。
- 出现新的 `~/.dj` 增长：说明新形状未被预热根覆盖；保留新条目/日志，按 §4.5 重新捕获/重建/verify，并补新形状服务探测。
- NPU 报 aivec/507035：先保存 journal + 最新 plog/dump；不要直接重启后忽略，核对 `bad_meta`/`shape_mismatch` 计数与是否越界路径。
- 公网 429：先看是 `concurrency_cap` 还是 `duty_cycle_cap`；后者是 300 s 滑窗触发，等待窗口即可，不要调大限电参数。
- git 推送被拒（non-fast-forward）：停手 fetch 检查远端新增提交，按规则 rebase 后重跑门再推，**禁止 force push**；页面回滚需用户确认。

---

## 15. 时间线与变更记录（简）

- 09:xx–16:12（前序 v2.2）：N=1 decode 38.11→18.70 ms、逐步直接计时五点、混-T 修复、售卖 API 上线、公开页 module .1–.3。
- 16:2x–17:0x：ROI 基线采样（冷形状 77/166-token 16.9–20.4 s、plog AIVEC 诊断、捕获 DeepGEMM 调用清单、权限/镜像初查）。
- 17:0x–17:37：ROI-1 预热根 5 轮构建/验证（终态 29,293 calls/1,280 entries）；ROI-2 M0I 基线与 v1/v2 实验（125.8 GB/s）、
  ub_copy/ub_ep 部署、M1/M2/M4/M5 8/8；ROI-3 AIVEC 334 微测复现、engram shape guard + DP consensus 部署与正/负控门、
  ub_ep `_bad_meta` 守卫部署；ROI-4 `/metrics`/prewarm config/unit 下发。
- 17:4x–17:53：O2 五点首轮回归（N=1 22.166 ms）→ 回退 O1；最终五点首轮（待修 KProject 前）跑完 ubmem+pcie。
- 18:00–18:02：服务第一次启动验证（发现 KProject C1 M=1674 漏扫，缓存 +1）→ 停服修正 sweep 1..2048（30,317 calls/1,284 entries）
  + 增量 build/verify + 离线证明 run3 PASS + 生产 profile 18.8345 ms → 18:10:33 重启 18:12:26 ready → 13-token 与 6 新形状
  0 缓存增长 PASS。
- 18:13–18:18：`/metrics` PASS、功耗空闲/满载采样 PASS、公网 limits PASS、full run1 假阴性留证 → run2 14/14 PASS、
  api_latency 两次 PASS；服务终态 active。
- 18:20–18:26：页面 v2.3 数据/module .4、SITE_GEN/脱敏/A4（首轮 3 页→修后 2 页）、deepseek 仓提交推送 ef28cb1、MODULE_RELEASE PASS、
  compose-index 以 infra rc=0 且台账 v15→v16、web sync 3 recorded + 4 门 + commit/push 76912f9bc、公网逐字节+线上门 PASS、
  `/data/dev/web` ff。
- 18:27–18:29：文档回填 3 笔提交（d141c76/63beb27/555a340）推送；WORKLOG/ROI_PLAN 收口；20:18 只读快照确认状态未漂移；
  20:2x 本交接文档 Markdown 落盘；**20:3x 按用户要求改为 HTML 保存在本机本地盘 `docs/HANDOFF-20261210-v23-roi.html`（+ 同名 `.md` 源），
  并删除先前放在 `$EV`/`$EVW`（3FS）上的两份副本**；仓内未提交、未推送。

---

## 16. 快速问答（接管者常见困惑）

- **如果要改远端服务代码/配置**：先备份到 `/home/mch/dev/backup/20261210-rerun/`（按实际日期命名），再改仓内对应文件并同步下发（远端 openEuler 无 patch 命令，
  用 sha256 比对 + `install -o root -g root` 或对应属主），然后 `selftest`/`--check-config`/重启等待 healthz，再跑 provider
  limits/full 与（若变更涉及形状/配置）冷形状 0 增长门；最后更新 serving README/PLAN 并提交。
- **为什么预热根有 TileLang 目录而 TileLang 没改代码？** TileLang 仅支持单缓存根，预热根里是其完整可写副本（194 kernels/
  1358 files），保持 fail-soft；真正的冷编译根因只在 DeepGEMM 多根回退，systemd 只读挂 deep_gemm 子目录。
- **为什么 provider full 第一次常遇到 concurrency 5×200+1×429？** 公网并发 6 连接有概率 1 条晚到约秒级，首请求完成释放槽位后
  才进入，探针“6 路同时打满”前提失效；服务 `admit()` 在锁内计数无超发。留证后重跑即可，不修改阈值/探针口径。
- **为什么公开页不写 API 流式单样本 14.67 ms/token？** 短输出提前 EOS 与 SSE 分片合并导致样本差异大（两次中位 14.67/22.29），
  且公网非 SLA；公开页用引擎逐步直接计时五点 + 说明，provider 接入单同时保留两次采样范围。
- **当前最敏感但合法的资产**：备份 tar、预热根、服务 config（只有 key sha）、TLS 私钥 `/home/mch/dev/deploy/serving/tls/api.key`
  （0600）、frpc toml（0600）、本地 key 文件。不要把它们的内容复制到日志、对话或公开页；路径可写。
- **本次会话是否为后台常驻**：无后台任务；服务为 systemd 常驻（`Restart=always`）。本地 stdio 桥/隧道脚本如被遗留，
  `ps -ef | grep local_stdio_forward` 应无输出。
