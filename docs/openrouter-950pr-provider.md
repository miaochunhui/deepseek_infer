# OpenRouter 供应商接入单：昇腾 950PR 线（当前主推售卖入口）

- **首版 / 定稿 / v2.2 复验 / v2.3 复验**：2026-12-10（+08；首装 09:49，v2.2 回灌与恢复修复后复验 16:01，v2.3 遗留 ROI 收口后
  复验 18:17）。部署件、首轮失败与修复记录见 [`ascend/deploy/serving/README.md`](../ascend/deploy/serving/README.md)；算子、预编译与
  性能口径见 PLAN §4.9/§4.11/§4.12；旧的 K8s RTX PRO 4500（h3c 24 卡）线接入单仍是
  [`SOP-openrouter-token-sales.md`](SOP-openrouter-token-sales.md)（入口 `/v1` 保留）。
- **一句话**：8×昇腾 950PR（自研 UB_MEM EP v2.3，graph decode，JIT 预热覆盖全部允许 prompt 形状）以单路串行形态常驻，经
  `api.ai4everyone.top/ascend-950pr/*` 子路由对外提供 OpenAI 兼容 API，模型 `deepseek-v4.1-flash`，当前已验证可交付给 OpenRouter。

## 表 1：OpenRouter「API and testing」表单填写值

| 表单字段 | 填什么 | 口径 / 说明 |
|---|---|---|
| OpenAI-compatible base URL | `https://api.ai4everyone.top/ascend-950pr/v1` | 只实现 `POST /v1/chat/completions`（非流式 + SSE 流式）与 `GET /v1/models`；其余 404 |
| Regional base URLs | 留空 | 单区域、单机 |
| Models API URL | `https://api.ai4everyone.top/ascend-950pr/v1/models` | 匿名 200，返回 `deepseek-v4.1-flash`（`context_length=32768`、`max_output_tokens=1024`） |
| Benchmarks URL | 留空 | 公开性能摘要见公开页《deepseek flash》§2（口径：v2.3，引擎逐步直接计时，N=1/4/8/16/32，同表整节点与同节点 PCIe 对照） |
| API key | 从文件 `/home/mch2/.passwd_openrouter_provider_key_950pr` 复制（0600，mch2，60 字符） | 明文只在属主本机与该文件；950PR 的 `config.json` 只存 sha256（前缀 `8d5fcc28200c`）；勿经聊天/工单/文档转手 |
| 健康探针（可选） | `https://api.ai4everyone.top/ascend-950pr/healthz` | 匿名 200 即引擎就绪；服务重启到就绪约 100 s，期间 edge 主动健康检查自动摘流 |

## 表 2：给平台的模型事实（如实、保守）

| 项 | 值 | 依据 |
|---|---|---|
| 模型 id | `deepseek-v4.1-flash`（上游权重 `deepseek-ai/DeepSeek-V4.1-Flash-1017`，552B MoE，475.24 GiB/48 分片） | `/v1/models`；listing slug 由 OpenRouter 分配 |
| 接受的 `model` 别名 | `deepseek-v4.1-flash`、`deepseek-v4.1-flash-1017`，可带一级前缀（如 `deepseek/deepseek-v4.1-flash`、`deepseek-ai/DeepSeek-V4.1-Flash-1017`），忽略大小写；其余 `404 model_not_found` | `ub950_openai_server.py` 的 `MODEL_RE` 与 selftest |
| 模态 | 纯文本（图片/音频块 → 400 `unsupported_parameter`） | 同上 |
| 上下文 / 输出上限 | 上下文 32768 token；`max_tokens`/`max_completion_tokens` 缺省 512，上限 1024，并按 `32768 - prompt_tokens` 钳制；超上下文 400 `context_length_exceeded` | 配置 `max_model_len=32768`、`max_output_tokens=1024`、`default_max_output_tokens=512` |
| 流式 | 支持。SSE 逐 token 真流式（`Transfer-Encoding: chunked`），结束发 `finish_reason` 与 `data: [DONE]`；`stream_options.include_usage`（或 OpenRouter 的 `usage.include`）为真时追加 usage 分片 | 公网验证 `chat_stream`、`tool_call_stream` |
| 工具调用 | 支持 `tools`（function，≤64 个）+ `tool_choice=auto`（缺省）/`none`；非流式、流式与多轮 `role=tool` 回填均已验证；`finish_reason=tool_calls`；`arguments` 是 JSON 字符串 | 公网验证 `tool_call_nonstream` / `tool_call_stream` / `tool_multiturn` |
| 思考模式 | **默认关闭**（chat 模式直接作答）。传 `reasoning: {"effort": "minimal|low|medium|high|xhigh|max" 或 1–100, "exclude": bool}` / `reasoning_effort` / `thinking: true` 切到 thinking 模式，返回 `reasoning_content`；`exclude: true` 不展示但仍消耗上下文 | 公网验证 `reasoning_thinking`（effort=low）；effort=high/xhigh/max、`exclude=true` 仅离线/单元级验证 |
| 采样参数 | `temperature`(0–2；0 为贪心)、`top_p`、`top_k`（扩展）、`seed`、`max_tokens`/`max_completion_tokens`、`stream`、`stream_options.include_usage`、`user`（忽略） | — |
| **不支持（返回 400 `unsupported_parameter`，不静默忽略）** | `n>1`、非空 `stop`、`logprobs`/`top_logprobs`、非 0 的 `presence_penalty`/`frequency_penalty`、`response_format` 非 `{"type":"text"}`（**无 json_object / json_schema 约束解码**）、`tool_choice=required` 或指定函数、`best_of>1`、旧式 `function_call`、图片/音频 | 公网验证 `bad_param_400`（stop）+ 离线 selftest 覆盖其余 |
| 未声明（代码有解析但未用真模型实测） | 一次回复返回多个工具调用（并行工具调用）；`seed` 的逐位可复现性；长输出（>64 token 的完整回答）；长上下文（>425 token prompt 的端到端时延） | 不向 OpenRouter 勾选/声明 |
| 单路时延与吞吐（参考，非 SLA；**整节点口径**） | 引擎侧整节点（8×950PR 作为一个 EP8 实例同时服务 1 路）逐步直接计时：v2.3 五点同表口径 **19.82 ms/token ≈ 50.5 tok/s/用户**（batch 2048、len 32768、out 16、repeats 3，NPU util 未采；同表 PCIe 33.59 ms，快 41.0%；N=4/8/16 相对 PCIe 快 2.6%/3.6%/1.0%，N=32 慢 2.7%），生产等价单图形态 profile **18.83 ms/步 ≈ 53.1 tok/s/用户**。公网（2026-12-10 18:17–18:18，同一服务）两次 3×64 token 流式均 PASS：首 token 中位 **609 / 712 ms**（含公网两跳与排队），客户端 decode 中位 **14.67 / 22.29 ms/token（68.2 / 44.9 tok/s/用户）**——短输出提前 EOS（completion 23–40 token）、公网 SSE 正文分片合并与路由抖动导致两次样本差异大，只作量级参考；稳态不构成 SLA。**新提示词形状**：服务通过离线预编译缓存根（DeepGEMM 30,317 次 API 调用覆盖 / 1,284 条目，`--verify missing_kernels=0`）覆盖当前服务约束下全部允许形状，实测 6 个全新 prompt 长度（37/134/397/844/1674/2057 token）首 token 客户端 TTFT **0.17–1.39 s**、三处缓存零增长，**不再付旧版 17–21 s 首次新形状编译等待**；边界：改引擎/编译器或调大分块/并发上限须重建预热根（见 serving README §7）。旧 12.99 ms/77 tok/s 是差额差分伪影，不再引用。8 卡协同同一请求，不是 8 个独立副本：不按单卡折算，也不把整节点值乘以 8 | `$EV/api-latency-roi{,-run2}.json`、`$EV/new_shape_probe_roi.json`、`$EV/roi_20261210_5pt_final/metrics_ubmem_5pt.json`、`$EV/prod_gates_roi/prod_profile_after_roi.json`、PLAN §4.12 表 N/表 O、公开页《deepseek flash》表 2 |

## 表 3：限电与拒绝行为（"严格限制耗电"的机械落地，口径：950PR `config.json` 2026-12-10）

| 闸 | 值 | 行为 |
|---|---|---|
| 执行形态 | 串行单路（`max_num_seqs=1`） | 一次只跑 1 个请求（8 卡 EP8 同服一路），其余已接纳请求排队逐个跑；单用户体验最快（生产等价引擎直接计时 N=1 18.83 ms/步 ≈ 53.1 tok/s，五点短 prompt 口径 19.82 ms/步 ≈ 50.5 tok/s，见上表单路时延行）。v2.2 的 4 路同批 AIVEC error 334 已在 v2.3 定位根因并由三层修复/守护（UB EP `_bad_meta` 越界守卫 + DP 图桶共识 + 形状守护，8 卡门测全过，PLAN §4.12 表 P）；仍保留串行的剩余门是服务调度器按设计强制单请求出队，开批需新增多请求调度/流式多路复用并复核并发 full + 功耗占空比 |
| `max_concurrent` | 4 | 已接纳 = 1 执行 + 3 排队；第 5 路起 `429 concurrency_cap` + `Retry-After: 30` |
| 观测端点 | `GET /metrics`（Bearer 鉴权，无/错 key → 401） | 只读 Prometheus 0.0.4 元数据/计数/占空比（18 指标，无提示词、正文、密钥或其哈希、内网地址）；selftest 13 用例覆盖；本机+公网 `METRICS_VERIFY PASS`（计数随 1 次小请求 +1）。抓取端需携带 `Authorization: Bearer <key>` |
| `max_output_tokens` / `default_max_output_tokens` | 1024 / 512 | 单请求最多 1024 个输出 token；未指定按 512 |
| `max_body_bytes` | 262144（256 KiB） | 超限 `413 body_too_large`（edge 层另有 1 MB 粗闸） |
| `duty_cycle_max` / `duty_window_seconds` | 0.5 / 300 s | 任意 300 s 滑窗内"有请求在执行"的墙钟 ≤150 s；超限 `429 duty_cycle_cap` + `Retry-After: 30`（按到达瞬时判定，不预约） |
| `retry_after_seconds` | 30 | 两类 429 都带 |

- 供电紧张时的正确动作是**先摘公网流量**（serving README §9 步 1 → 步 2），再考虑停服务；三道闸只是第一层。
- 功耗实测（v2.3，带内 `npu-smi` 8 卡功率合计，**不含 CPU/风扇/主板/墙插**；nproc=256、load1≈2.1–2.6）：空闲（无请求，引擎不跑步、8 卡只驻留权重）中位 **1849.5 W**（每卡 220–249 W）；单路流式满载（8 次串行请求、1455 completion token、39.2 s，busy 18 采样）中位 **3622.3 W**、峰值 **3740.6 W**（每卡中位 438–467 W、峰值 488.6 W，较空闲 +1773 W / +95.9%）；观测前后 NPU 健康 8/8 OK；300 s 窗执行时长 <150 s 上限。证据 PLAN §4.12 表 Q、`$EV/logs/power_*.log`。
- 单路串行把峰值并发钉在 1；空闲时引擎一步都不跑（无占位 decode）。

## 表 4：验收判定行（2026-12-10，+08；v2.1 首装证据 `/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`，v2.2 回灌后证据 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`）

| 项 | 判定行 | 证据 |
|---|---|---|
| **v2.3 公网 full 复验**（TLS + 两台 edge + 中继 + 950PR；10 个极小模型请求，上限合计 496 token） | `UB950_PROVIDER_VERIFY verdict=PASS mode=full base=https://api.ai4everyone.top/ascend-950pr/v1 items=14 ok=14 failed=0 failed_items=- model_requests=10 max_tokens_sum=496 dur_s=11.8 ts=2026-12-10T18:17:12+0800`（chat_nonstream 934 ms；chat_stream 973 ms/TTFT 613 ms；tool_call 1697/1437 ms；multiturn 1696 ms；reasoning 1786 ms；concurrency 4×200+2×429 1439 ms）。**首轮失败留证**：run1（18:16:41）`concurrency_cap codes=[200,200,200,200,200,429]` 与 v2.2 limits run1 同型公网建连错峰假阴性（服务端 9-token 请求逐个到达，日志留证），原 JSON 保留 | `$EV/verify-public-full-roi.json`、`$EV/verify-public-full-roi-run1-FAIL.json`、`$EV/logs/provider-verify-full-roi{,-run1-FAIL}.log`、`$EV/logs/full-run1-concurrency-timeline.log` |
| **v2.3 公网 limits** | `UB950_PROVIDER_VERIFY verdict=PASS mode=limits ... items=8 ok=8 failed=0 model_requests=4 max_tokens_sum=32 dur_s=2.8 ts=2026-12-10T18:16:53+0800`（concurrency 4×200+2×429 1437 ms） | `$EV/verify-public-limits-roi.json`、`$EV/logs/provider-verify-limits-roi.log` |
| **v2.3 冷形状 JIT（6 个新 prompt 长度）** | `NEW_SHAPE_PROBE verdict=PASS rows=6 max_ttft_s=1.391 ts=2026-12-10T18:12:54+0800`：prompt_tokens 37/134/397/844/1674/2057 → 客户端 TTFT 0.241/0.240/0.173/1.260/0.331/1.391 s；首请求 13-token `COLD_SHAPE PASS ttft_ms=1418.73`；探测前后缓存 904/1284/194·1358 全部 0 增长；离线 `PREWARM_SHAPE_PROOF PASS shapes=[37,134,397,844,1674,2048] old_root_misses=18 warmup_root_misses=0`；预热根 `PREWARM_VERIFY PASS calls=30317 missing_kernels=0` | `$EV/new_shape_probe_roi.json`、`$EV/logs/new_shape_probe_roi.log`、`$EV/logs/prewarm_shape_proof_run3.log`、`$EV/logs/boot_roi_v23_after_kprojfix.log`、PLAN §4.12 表 N |
| **v2.3 `/metrics` 与功耗** | `METRICS_VERIFY verdict=PASS local_anon=401 local_wrong=401 public_anon=401 public_wrong=401 public_ok=200 metrics=18 req_delta=1.0 tokens_delta=2.0 failures=[] ts=2026-12-10T18:14:41+0800`；功耗带内 8 卡合计空闲中位 1849.5 W、单路满载 busy 中位 3622.3 W / 峰值 3740.6 W（+1773 W，NPU 8/8 OK；非墙插） | `$EV/metrics_verify_roi.json`、`$EV/logs/metrics_verify_roi.log`、`$EV/logs/power_idle_after_roi.log`、`$EV/logs/power_load_after_roi.log`、`$EV/logs/power_load_driver_roi.log` |
| **v2.3 公网流式延迟/吞吐**（3×max_tokens=64，两次） | run1 `API_LATENCY verdict=PASS runs=3 ok=3 ttft_median_ms=609.46 decode_ms_tok_median=14.672 decode_tok_s_median=68.16 e2e_tok_s_median=71.04 ts=18:17:27`；run2 `... ttft_median_ms=711.56 decode_ms_tok_median=22.288 decode_tok_s_median=44.87 e2e_tok_s_median=46.79 ts=18:18:00`（短输出提前 EOS、SSE 分片合并与路由抖动致差异大，非 SLA；稳态引擎直接计时 18.83–19.82 ms/步 ≈ 50.5–53.1 tok/s） | `$EV/api-latency-roi.json`、`$EV/api-latency-roi-run2.json`、`$EV/logs/api-latency-server-timeline.log` |
| **v2.3 门测与生产 profile** | `DEEPINFER_DP_CONSENSUS_TEST PASS ranks=8/8 cases=4`；`ENGRAM_GRAPH_HETERO PASS ranks=8 mode=positive maxdiff=0` + 负控 `NEG FAIL(reproduced) guard_detected`；`ENGRAM_MIXED_T PASS`、`ENGRAM_PARITY PASS`、UB M1/M2/M4/M5 8/8（bad_meta=0）；`PROFILE_RESULT verdict=PASS n1_median_ms=18.8345 n1_tok_s=53.09 n1_run2_median_ms=18.8579`；五点同表 ubmem N1 19.8218 ms（pcie 33.5942，快 41.0%） | `$EV/logs/{dp_graph_consensus_test,engram_final_tests}.log`、`$EV/prod_gates_roi/{ub_correctness_after_roi,prod_profile_after_roi}.log`、`$EV/roi_20261210_5pt_final/` |
| v2.3 就绪与终态 | 18:10:33 start → 18:12:26 ready（113 s，`UB950_API_READY`）；验证后 `ActiveState=active MainPID=1531023 NRestarts=0 busy=0 pending=0 batches=47 completion_tokens=2231`，缓存 904/1284/194·1358，journal 无 Traceback/aivec/507035；远端 selftest 13 / config PASS | `$EV/logs/boot_roi_v23_after_kprojfix.log`、`$EV/logs/final_service_state_roi.log`、`$EV/logs/api_journal_roi.log` |
| （历史）v2.2 公网 full 复验 | `UB950_PROVIDER_VERIFY verdict=PASS mode=full ... items=14 ok=14 failed=0 model_requests=10 max_tokens_sum=496 dur_s=14.8 ts=2026-12-10T16:01:24+0800`；v2.2 limits run2 8/8（run1 假阴性留证）、`API_LATENCY PASS ... ttft_median_ms=647.36 decode_ms_tok_median=19.203` | `$EV/verify-public-full-n1opt.json`、`$EV/api-latency-n1opt.json`、`$EV/prod_gates/engram_*.json` |
| （历史）v2.1 首装公网定稿验证 | `UB950_PROVIDER_VERIFY verdict=PASS mode=full ... items=14 ok=14 failed=0 model_requests=10 max_tokens_sum=496 dur_s=17.5 ts=2026-12-10T09:49:48+0800`；服务就绪 `UB950_API_READY 2026-12-10T09:45:43+0800` | `verify-public-full-1.json` |
| 两台 edge 子路由与共存站点 canary | `EDGE_UB950_APPLY verdict=PASS edges=2 action=apply stamp=20261210T094853`；r640-63/64 各 `verdict=PASS blocks=203->203 probes=docs=401,gitlab=200,dsh-alpha-mch=401,api=503 route_probes=api@950/healthz=200,api@950/v1/models=200` | `edge_apply_2.log` |
| 离线自检 | `UB950_API_SELFTEST verdict=PASS cases=13`（v2.3 新增 `/metrics` 文本/鉴权/秘钥不泄漏与 JIT 预热 env 推导用例；v2.1 为 11 例；不占 NPU，任意机器可跑） | 本仓 `python3 -B ascend/deploy/serving/ub950_openai_server.py --selftest` |

首轮失败与规避过程完整记在 serving README §8（含 4 路同批 AIVEC 334 根因与三层修复、假死、边门误报、端口 6095 被过滤、v2.2 回灌首轮 502/冷形状编译/预填形状错配失败、16:01 与 18:16 limits/full run1 公网建连错峰假阴性、v2.3 预编译 KProject 范围首轮漏扫与修正），不在此重复；旧 12.99 ms/77 tok/s 已证伪，不再作为验收值。

## 复跑验证（零占位符）

注意：v2.3 起服务使用离线预编译缓存根（`jit_warmup_root`）覆盖当前约束下全部允许 prompt 形状，**新 prompt 长度首 token 不再付
17–21 s 一次性编译时延**（实测 6 个新形状 0.17–1.39 s、缓存零增长；覆盖边界与重建条件见 serving README §7 与 PLAN §4.12 表 N）。
已热形状 full 约 12–15 s。300 s 滑窗占空比上限 50%，短时间内重复跑 full 需隔开窗口。公网 limits/full 的并发闸依赖 6 条公网连接
同时到达，若个别连接晚到而在首请求完成后才进服务端，会合理出现 5×200+1×429（16:01/18:16 两次留证），复核以 full 的并发项与
limits 重跑为准。

```bash
# 离线自检（任意机器，<1 s，不占 NPU）
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/ub950_openai_server.py --selftest

# 公网完整验证（3 个排队 + 约 10 个极小模型请求，上限合计 496 token；约 12–15 s）
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/provider_verify.py \
  --base-url https://api.ai4everyone.top/ascend-950pr/v1 \
  --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --mode full \
  --out /hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/verify-public-full-rerun.json

# 只测闸与匿名探针（不产生正常对话请求；4 个 8-token 并发 + 2 个 429）
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/provider_verify.py \
  --base-url https://api.ai4everyone.top/ascend-950pr/v1 \
  --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --mode limits \
  --out /hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/verify-public-limits-rerun.json

# 公网流式端到端延迟/吞吐（有界：3 次 × max_tokens=64，SSE 逐 token 计时）
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/api_latency_probe.py \
  --base-url https://api.ai4everyone.top/ascend-950pr/v1 \
  --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --runs 3 --max-tokens 64 \
  --out /hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/api-latency-n1opt.json

# /metrics 鉴权/语法/计数器/防泄漏（本机 127.0.0.1:9500 需在 950PR 本机跑，或经 SSH 转发/stdio 桥；密钥只在属主侧读取）
python3 -B /data/dev/wt-dsi-openrouter-20261209/ascend/deploy/serving/verify_metrics.py \
  --local-base https://127.0.0.1:9500 \
  --public-base https://api.ai4everyone.top/ascend-950pr \
  --key-file /home/mch2/.passwd_openrouter_provider_key_950pr \
  --out-json /hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/metrics_verify-rerun.json

# 直接 curl（密钥从文件读，不进 argv）
curl -sS https://api.ai4everyone.top/ascend-950pr/v1/chat/completions \
  -H "Authorization: Bearer $(cat /home/mch2/.passwd_openrouter_provider_key_950pr)" \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"max_tokens":32,"stream":true}'
```

## 与旧 h3c 线（`/v1`）的关系

| 维度 | 950PR 线（主推，本文档） | K8s RTX PRO 4500 线（旧，SOP-openrouter-token-sales.md） |
|---|---|---|
| Base URL | `https://api.ai4everyone.top/ascend-950pr/v1` | `https://api.ai4everyone.top/v1` |
| 密钥 | `/home/mch2/.passwd_openrouter_provider_key_950pr`（独立一把） | `/home/mch2/.passwd_openrouter_provider_key` |
| 2026-12-10 09:10–09:49 现读 | 公网验证 14/14 PASS，持续在服务 | 根路径 `/healthz`、`/v1/models` 返回 503（Caddy 无健康上游；h3c 线未在服务，疑为按限电停机，以 SOP 台账为准） |
| 限电 | 4 路在途（串行执行）+ 输出 ≤1024 + 300 s 占空比 ≤50% | 并发 1 + 输出 ≤512 + 300 s 占空比 ≤20% |
| 能力 | 流式、工具调用（含流式/多轮）、thinking 模式；**无** JSON 约束解码 | 流式、工具调用、`tool_choice` 强制函数、json_schema strict；未声明并行工具/ json_object/ tool_choice=required|none |

给 OpenRouter 提交时以 950PR 线为主条目；旧 `/v1` 线在其恢复并由 owner 确认前不要作为可用端点提交。两条线共用同一域名与证书，**子路由前缀不同、密钥不同**，互不影响。

## 回滚 / 下线

见 `ascend/deploy/serving/README.md` §9（edge `--rollback` → 停 `frpc-ub950-api` → 停 `ub950-api` → 吊销密钥，逐级可停）。
