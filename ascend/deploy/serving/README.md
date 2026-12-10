# serving/ — 8×昇腾 950PR 的 OpenAI 兼容售卖前端（OpenRouter 供应商接入）

本目录把 950PR 上的 DeepSeek-V4.1-Flash-1017 验证形态（自研 UB_MEM EP v2.2，graph decode）做成可交付给 OpenRouter 的
OpenAI 兼容 API：常驻 systemd 服务 → 本机自签 TLS → frp 第二隧道 → 两台 edge 的 `api.ai4everyone.top` 子路由
`/ascend-950pr/*`。供应商侧填写值、能力清单与验收判定行见 [`docs/openrouter-950pr-provider.md`](../../../docs/openrouter-950pr-provider.md)；
算子与性能口径见 [`../patches/ub-mem-ep/README.md`](../patches/ub-mem-ep/README.md) 与 PLAN §4.9。

## 1. 交付件

表 1：本目录文件（远端同名文件由这些源件 scp 下发）

| 文件 | 跑在哪 | 作用 |
|---|---|---|
| `ub950_openai_server.py` | 950PR `/home/mch/dev/deploy/serving/` | 服务本体：8 rank（1 进程 1 卡，EP8）加载一次模型；rank 0 起 HTTPS 并串行调度请求；`--selftest` 11 组离线用例、`--print-example`、`--check-config` |
| `dsv41_encoding.py` | 同上 | 对话模板编码（`encode_messages` / `merge_tool_messages`），与 `k8s/h3c-serving/upstream/sglang-encoding-dsv41.py` 同字节；模型自带分词器无 chat template |
| `run-ub950-api.sh` | 同上 | 启动包装：source `deepinfer-env-ub950.sh` 后 exec 服务；用法 `bash run-ub950-api.sh <config.json>` |
| `config.example.json` | 950PR `/home/mch/dev/deploy/serving/config.json`（0640） | 运行配置真源；线上只把测试密钥的 sha256 写进 `keys[].sha256`，明文不落盘到 950PR |
| `ub950-api.service` | 950PR `/etc/systemd/system/` | `Restart=always`、`KillMode=mixed`；启动到 `/healthz` 就绪约 95–105 s（权重加载 + 8 rank 图捕获 1.4 s） |
| `frpc-ub950-api.service` + `setup_frpc_tunnel.py` | 950PR `/etc/systemd/system/`、`/home/mch/dev/deploy/serving/` | 独立的第二个 frpc 实例（**不碰**原有 `frpc.service`/a5 SSH 隧道）：`127.0.0.1:9500 → frps:6028`；配置 `/etc/frp/frpc-ub950-api.toml`（0600）由 `setup_frpc_tunnel.py` 从 `/etc/frp/frpc.toml` 进程内派生（含同一 frp token，不打印、不入库） |
| `remote_edge_ub950_route_install.py` + `edge_ub950_route_apply.py` | hadoop6 驱动两台 edge（r640-63/64） | 在 `api.ai4everyone.top` 站点块内原地插入 `handle_path /ascend-950pr/*` 子路由：备份 → 缩水闸 → validate → restart → 共存站点 canary + 新路由探针，失败自动还原；`--rollback` 逆操作 |
| `provider_verify.py` | hadoop6（密钥文件属主侧）或 950PR 本机 | OpenRouter 视角验证器：`--mode limits|smoke|full`；密钥只走 `--key-file`，不进 argv/日志/结果 JSON；全部为极小有界请求 |
| `api_latency_probe.py` | 密钥文件属主侧 | 有界流式端到端延迟/吞吐探针（默认 3 次 × max_tokens=64）：TTFT、相邻 token 间隔、客户端 decode tok/s；结果 JSON 落 3FS；判定行 `API_LATENCY verdict=PASS|FAIL ...` |

## 2. 线上拓扑（2026-12-10 起）

```
OpenRouter / 买方
  └─ HTTPS  https://api.ai4everyone.top/ascend-950pr/v1/...   （Let's Encrypt 证书，两台 edge 终结 TLS）
       └─ edge Caddy：handle_path /ascend-950pr/* 剥离前缀 → https://123.207.203.54:6028（回源走 TLS，自签、仅校验连通）
            └─ frps(6028) ⇄ frpc-ub950-api（950PR 主动出站 443 到 frps，沿用原隧道同款 NAT 穿透）
                 └─ https://127.0.0.1:9500  ub950_openai_server（自签证书 api.crt，仅本机监听）
                      └─ 8×Ascend 950PR EP8：DeepInfer v13.8 + UBMemEPBuffer，batch=1 decode 图
```

- 公网只有 443（既有 `api.ai4everyone.top`）与 frps 中继端口 6028；950PR 不直接暴露公网。回源段用自签 TLS 是因为
  edge→中继要走公网，不能让 Bearer key 与提示词明文过网。`/ascend-950pr/healthz`、`/ascend-950pr/v1/models` 匿名可读（与 h3c 线同口径）。
- 旧 `/v1`（h3c 24 卡线）站点块原有 `reverse_proxy` 四网关逐字节保留；2026-12-10 09:49 现读旧 `/healthz` 为 503（h3c 线未在服务），
  950PR 子路由不依赖它。
- 公网中继端口：先试 6095 被云侧防火墙过滤（frpc 显示 `start proxy success` 但对端不可达），改为同段已放行的 6028 后可达；
  `123.207.203.54` 上 6001/6002/6006/6009/6011/6012/6014/6016/6020/6024–6027 为其它既有代理占用，**不要复用**。

## 3. 运行配置（线上 `config.json`，口径：2026-12-10 定稿）

表 2：配置键与线上值

| 键 | 线上值 | 说明 |
|---|---|---|
| `ep` / `max_num_seqs` | 8 / 1 | 8 卡 EP8 成组；只捕获 batch=1 的 decode 图（v2.2 生产等价 profile 实测 18.6951 ms/step ≈ 53.49 tok/s/用户；公网流式中位 19.203 ms/token ≈ 52.08 tok/s，见 §6 表 3） |
| `max_num_batched_tokens` / `max_model_len` | 2048 / 32768 | 与五点指标同配置（`out_tokens=16`、`eplb=0`、`gpu_memory_utilization=0.85`） |
| `max_concurrent` | 4 | 已接纳上限 = 1 路执行 + 3 路排队；第 5 路起 `429 concurrency_cap` |
| `max_output_tokens` / `default_max_output_tokens` | 1024 / 512 | 缺省 512；超限钳到 1024，再按 `32768 - prompt_tokens` 钳制 |
| `max_body_bytes` | 262144 | 256 KiB，超限 413 |
| `duty_cycle_max` / `duty_window_seconds` / `retry_after_seconds` | 0.5 / 300 s / 30 s | 任意 300 s 滑窗内"有请求在执行"的墙钟 ≤150 s；超限 `429 duty_cycle_cap` + `Retry-After: 30` |
| `tls_cert` / `tls_key` | `/home/mch/dev/deploy/serving/tls/api.{crt,key}` | 自签 RSA-2048/SHA-256，有效期至 2036-12-07，`CN=ub950-api.ai4everyone.internal`；`api.key` 0600 |
| `keys[]` | `[{"id":"openrouter-950pr","sha256":"8d5fcc28200c…"}]` | 测试密钥明文在 `/home/mch2/.passwd_openrouter_provider_key_950pr`（0600，mch2，60 字符）；服务端只存 sha256 |

引擎环境在 `_prepare_rank_env()` 里固定为 `UB950_PROFILE=ubmem` 等价集合，另加两项关键差异：
`DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1`、`DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1`（否则空闲后每次 generate 先空转 ~70 个占位
decode step ≈ 2.7 s，见 `examples/experiments_engine_overhead_probe.py`）与 `DEEPINFER_LOGGING_INTERVAL_STEP=1000000`（关逐步统计日志）。
v2.2 的单项优化默认全开，可用环境变量逐项回退（无需改配置键）：`UB950_EP_FAST=0`（T=1 设备端融合 EP 路径）、
`UB950_EP_OVERLAP=0`（combine 侧流与 shared expert 重叠）、`DEEPINFER_N1_FUSE_MHC=0`（mHC T=1 融合核）；
服务下用 systemd drop-in `Environment=...` 并 `daemon-reload && restart`（`_prepare_rank_env` 不覆盖这三个变量）。整体/二进制回滚见
`patches/ub-mem-ep/README.md`「回滚」与 §9。
服务只在有待处理请求时才调 `engine.step()`：**空闲时一步都不跑**，不空转占位 decode（空闲 8 卡仅驻留权重，`npu-smi` 约 220–245 W/卡）。

## 4. 接口与行为

- `GET /healthz`（匿名）→ 200 即引擎已就绪；端口在模型加载完成前不监听（edge 主动健康检查在重启窗口自动摘流回挂）。
- `GET /v1/models`（匿名）→ `deepseek-v4.1-flash`（含 `context_length=32768`、`max_output_tokens=1024`、`root=deepseek-ai/DeepSeek-V4.1-Flash-1017`）。
- `POST /v1/chat/completions`（`Authorization: Bearer <key>`）→ 非流式 JSON / 流式 SSE（真逐 token，`Transfer-Encoding: chunked`）。
  - `model` 正则 `^(?:[A-Za-z0-9_.-]+/)?deepseek-v4\.1-flash(?:-1017)?$`（忽略大小写，允许 OpenRouter 传一级前缀别名），其余 404 `model_not_found`。
  - 采样：`temperature`（0–2，0 为贪心）、`top_p`、`top_k`（扩展）、`seed`、`max_tokens` / `max_completion_tokens`；缺省 `temperature=1.0, top_p=1.0`。
  - **默认 chat 模式**（模板以 `<｜Assistant｜></think>` 开头，直接作答，不含思维链）；传 `reasoning: {"effort": "minimal|low|medium|high|xhigh|max" 或 1–100, "enabled": bool, "exclude": bool}`、`reasoning_effort` 或 `thinking: true` 切到 thinking 模式，
    `reasoning_content` 增量输出，`exclude=true` 时照常推理但剥离展示（上下文仍消耗）。模板里 `low/high/xhigh/max` 映射到 25/50/75/100，`minimal=10`、`medium=50`。
  - 工具：`tools`（≤64 个 function）挂到首条 system（无则补空 system）；`tool_choice` 仅 `auto`（缺省）/`none`。模型按 DSML 块输出，服务解析成 `tool_calls`（`arguments` 为 JSON 字符串，`string="true"` 保原文、`string="false"` 走 `json.loads`），`finish_reason=tool_calls`；多轮时 `assistant.tool_calls` + `role=tool`（`merge_tool_messages` 合并进 user `<tool_result>`）已实测。
  - 结束：EOS（id 1）或 `<|EOT|>`（解析层截断）→ `stop`；到 `max_tokens` → `length`；工具调用 → `tool_calls`。
  - 显式 400 `unsupported_parameter`（不静默忽略）：`n>1`、非空 `stop`、`logprobs`/`top_logprobs`、`presence_penalty`/`frequency_penalty` 非 0、`response_format` 非 `text`、图片/音频块、`tool_choice=required|指定函数`、`best_of>1`、旧式 `function_call`。
  - 访问日志（journald，前缀 `UB950_API`）只有元数据：`rid/key/method/path/status/code/stream/thinking/tools/prompt_tokens/max_tokens/completion_tokens/tool_calls/finish/ttft_ms/dur_ms/disconnected`，无提示词/正文/Authorization。

## 5. 首次部署与复部署

```bash
# 0) 本地自检与语法
python3 -B ascend/deploy/serving/ub950_openai_server.py --selftest          # UB950_API_SELFTEST verdict=PASS cases=11

# 1) 下发到 950PR（ACCESS.txt 在私有证据目录；root@<host> -p 6020）
ssh -p 6020 root@123.207.203.54 'mkdir -p /home/mch/dev/deploy/serving /home/mch/dev/ub950-api-evidence'
scp -P 6020 ascend/deploy/serving/{ub950_openai_server.py,dsv41_encoding.py,run-ub950-api.sh,provider_verify.py,setup_frpc_tunnel.py} root@123.207.203.54:/home/mch/dev/deploy/serving/
# config.json：从 config.example.json 复制后填 keys[].sha256、tls_cert/tls_key（0640）；不要把明文密钥传上去
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/deploy/serving && chmod 755 run-ub950-api.sh && mkdir -p tls && chmod 700 tls && cd tls && \
  openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 3650 -subj "/CN=ub950-api.ai4everyone.internal" \
    -addext "subjectAltName=IP:127.0.0.1,DNS:ub950-api.internal" -keyout api.key -out api.crt && chmod 600 api.key'

# 2) systemd 服务 + 第二 frpc 隧道
scp -P 6020 ascend/deploy/serving/ub950-api.service ascend/deploy/serving/frpc-ub950-api.service root@123.207.203.54:/etc/systemd/system/
# setup_frpc_tunnel.py：见 §8 首轮失败 6（从 /etc/frp/frpc.toml 派生 /etc/frp/frpc-ub950-api.toml，0600，remotePort=6028）
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/deploy/serving && python3 -B setup_frpc_tunnel.py --remote-port 6028 --local-port 9500 && \
  systemctl daemon-reload && systemctl enable --now ub950-api.service frpc-ub950-api.service'
# 等 ~100 s：curl -sk https://127.0.0.1:9500/healthz  → {"ok":true,...,"engine":"ready"}

# 3) edge 子路由（hadoop6 上，非 infra 身份会自动 sudo -n -u infra；先确认公网 6028 可达）
curl -sk https://123.207.203.54:6028/healthz
python3 -B ascend/deploy/serving/edge_ub950_route_apply.py

# 4) 公网验收（在密钥属主侧跑；10 个极小模型请求，上限合计 496 token，实测 ~18 s）
python3 -B ascend/deploy/serving/provider_verify.py \
  --base-url https://api.ai4everyone.top/ascend-950pr/v1 \
  --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --mode full \
  --out /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/verify-public-full-1.json

# 5) 公网流式端到端延迟/吞吐（有界：3 次 × max_tokens=64；密钥只按文件读）
python3 -B ascend/deploy/serving/api_latency_probe.py \
  --base-url https://api.ai4everyone.top/ascend-950pr/v1 \
  --key-file /home/mch2/.passwd_openrouter_provider_key_950pr --runs 3 --max-tokens 64 \
  --out /hf3fs-jd/data/tmp/web-deepseek-flash-20261210/api-latency-n1opt.json
```

v2.2 复部署注意：更新远端 `/home/mch/dev/deploy/serving/ub950_openai_server.py` 与 `/etc/systemd/system/ub950-api.service`
后需 `systemctl daemon-reload`；引擎算子/内核侧回灌步骤见 `../patches/ub-mem-ep/README.md`（含备份与回滚）。

## 6. 判定行与证据（v2.1 首装证据 `/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`；v2.2 回灌与修复证据 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`）

表 3：验收判定行（时间 +08）

| 时刻 | 项 | 判定行 | 证据 |
|---|---|---|---|
| 09:33:59 | 本机 smoke（HTTP，3 个模型请求，上限 144 token） | `UB950_PROVIDER_VERIFY verdict=PASS mode=smoke ... items=10 ok=10 failed=0 model_requests=3 max_tokens_sum=144 dur_s=5.4` | `verify-local-smoke-2.json` |
| 09:41:12 | 本机 limits（4 路同批，单次通过） | `UB950_PROVIDER_VERIFY verdict=PASS mode=limits items=8 ok=8 ... model_requests=4 max_tokens_sum=32 dur_s=1.0` | `verify-local-limits-1.json` |
| 09:45:43 | 950PR 服务就绪（TLS、串行单路） | `UB950_API_READY 2026-12-10T09:45:43+0800 scheme=https listen=127.0.0.1:9500 model=deepseek-v4.1-flash ep=8 max_num_seqs=1 max_concurrent=4 max_model_len=32768 max_output=1024 duty=0.5/300s` | `journalctl -u ub950-api` |
| 09:48:53 | 两台 edge 子路由 | `EDGE_UB950_APPLY verdict=PASS edges=2 action=apply stamp=20261210T094853`；`r640-63`/`r640-64` 各 `UB950_EDGE_ROUTE verdict=PASS ... blocks=203->203 probes=docs=401,gitlab=200,dsh-alpha-mch=401,api=503 route_probes=api@950/healthz=200,api@950/v1/models=200` | `edge_apply_2.log` |
| 09:49:30–09:49:48 | **v2.1 公网定稿验证**（TLS+edge+frp，full，10 个模型请求，上限合计 496 token） | `UB950_PROVIDER_VERIFY verdict=PASS mode=full base=https://api.ai4everyone.top/ascend-950pr/v1 items=14 ok=14 failed=0 failed_items=- model_requests=10 max_tokens_sum=496 dur_s=17.5 ts=2026-12-10T09:49:48+0800` | `verify-public-full-1.json`、`public-verify-server-tail.log` |
| 09:49:49 | 验证后服务状态 | `/healthz` → `batches=10 completion_tokens=278 busy=0`，`MainPID` 未变、无重启 | `public-verify-server-tail.log` |
| 16:01:06 | v2.2 混-T 修复版服务就绪（start 15:59:34，~92 s） | `/healthz` → `{"ok":true,"model":"deepseek-v4.1-flash","engine":"ready",...}`；`MainPID=1320466 NRestarts=0` | `$EV/logs/boot_afterfix.log` |
| 16:01:09 | 公网 limits run1（**首轮 FAIL 留证**，7/8） | `concurrency_cap FAIL codes=[200,200,200,200,200,429] dur_ms=2754` → 公网建连错峰假阴性（见 §8 第 8(d) 条；admit 锁内计数无超发，原 JSON 保留） | `$EV/verify-limits-n1opt-afterengramfix-run1.json`、`$EV/logs/verify-limits-n1opt-afterengramfix-run1.log`、`$EV/logs/limits-run1-timeline.log` |
| 16:01:24 | **v2.2 公网 full 复验**（10 个模型请求，上限 496 token；prompt 形状已热） | `UB950_PROVIDER_VERIFY verdict=PASS mode=full base=https://api.ai4everyone.top/ascend-950pr/v1 items=14 ok=14 failed=0 failed_items=- model_requests=10 max_tokens_sum=496 dur_s=14.8 ts=2026-12-10T16:01:24+0800` | `$EV/verify-public-full-n1opt.json`、`$EV/logs/provider-verify-full-afterengramfix.log` |
| 16:01:29 | 公网 limits run2 | `UB950_PROVIDER_VERIFY verdict=PASS mode=limits ... items=8 ok=8 failed=0 model_requests=4 max_tokens_sum=32 dur_s=4.6 ts=2026-12-10T16:01:29+0800`，concurrency 4×200+2×429 | `$EV/verify-limits-n1opt-afterengramfix-run2.json`、`$EV/logs/verify-limits-n1opt-afterengramfix-run2.log` |
| 16:01:32 | 公网流式延迟/吞吐（3×max_tokens=64，已热形状） | `API_LATENCY verdict=PASS runs=3 ok=3 ttft_median_ms=647.36 decode_ms_tok_median=19.203 decode_tok_s_median=52.08 e2e_tok_s_median=53.09`；样本 TTFT 647.36/972.43/631.97 ms、decode 19.203/12.898/23.55 ms/tok | `$EV/api-latency-n1opt.json`、`$EV/logs/api-latency-n1opt.log` |
| 16:01:37 | 验证后服务状态 | `ActiveState=active MainPID=1320466 NRestarts=0 busy=0 batches=22 completion_tokens=388`，journal 无 Traceback/507035 | `$EV/logs/api_tail_afterfix.log`、`$EV/logs/api_journal_afterfix.log` |

公网定稿的 14 项：`healthz_anon`、`models_anon`、`auth_missing_401`、`auth_wrong_401`、`bad_model_404`、`bad_param_400`、`unknown_path_404`、
`chat_nonstream`（17 token，TTFT 1347 ms，总 1990 ms）、`chat_stream`（20 token，16 分片，TTFT 717 ms，总 1364 ms）、`tool_call_nonstream`
（`get_weather {"city":"杭州","days":2}`，55 token，2258 ms）、`tool_call_stream`（55 token，2222 ms）、`tool_multiturn`（表格化天气回答）、
`reasoning_thinking`（`reasoning 107 字符 + 鸡 5 只，兔 3 只。`，stop）、`concurrency_cap`（6 并发送达 → 4×200 逐个跑完 + 2×429 `concurrency_cap`，1680 ms）。

v2.2 复验（2026-12-10 16:01，混-T 修复后，已热形状）：公网 full 14/14（10 请求/上限 496 token，dur 14.8 s），其中
`chat_nonstream` 1389 ms（12+22 tok）、`chat_stream` 914 ms / TTFT 598 ms / 19 chunks、`tool_call_nonstream` 1519 ms /
`tool_call_stream` 2002 ms / TTFT 1352 ms（316+55 tok）、`tool_multiturn` 1701 ms（425+64）、`reasoning_thinking` 2246 ms（60+70）、
`concurrency_cap` 4×200+2×429 1516 ms；公网流式 3 样本 TTFT 中位 **647.36 ms**（631.97–972.43 ms）、decode 中位
**19.203 ms/token（52.08 tok/s）**（单样本 12.898/23.55 ms 受公网 SSE 分片突发影响：completion_tokens 24/25/24 vs content delta
16/17/16 个），与引擎逐步直接计时 18.6951–19.5839 ms（53.49–51.06 tok/s）一致；冷形状首次请求额外 17–21 s 编译时延见 §7。

## 7. 已知边界

- **不是模型级等价声明**：同一 PCIe 基线两次运行的教师强制 logprob 对照 mean|Δ|≈0.52、top1 77%，跨形态（ubmem vs pcie）≈1.52、top1 68%，
  贪心 token 对照因采样归一与 NPU 数值抖动无效；正确性以 M1/M2/M4/M5 独立参考对拍（全 8/8 PASS）、DeepGEMM 官方 m-grouped/hyperconnection
  测试与真模型 smoke/graph profile 为准（PLAN §4.9/§4.11）。旧口径 N=1「12.99 ms/step ≈ 77 tok/s」是 margin 差分伪影，已纠正为逐步
  直接计时与 API 流式中位（19.203 ms/token ≈ 52.08 tok/s；公网单样本 SSE 分片突发可偏高/偏低，不作稳态口径）。
- **单机单组，无高可用**：8 卡一盘棋，任一卡/进程故障整组重启（systemd 自动，约 100 s 不可用）；不构成 SLA。
- **串行单路（不开批）**：见 §8 第 3 条；`max_num_seqs=4` 的批处理在本机 DeepInfer/UB_MEM 上踩到 AIVEC 内核异常，未定位前不启用。
- **验证范围**：只验证了短输出（≤64 token）与短/中 prompt（≤425 token）；`max_model_len=32768` 是配置上限，未做长上下文/长输出/压测（冻结令）。
- **冷形状一次性编译（既有行为，2026-12-10 实测登记）**：DeepInfer/TileLang 按 prompt token 形状 JIT 编译，首次遇到尚未编译过的
  prompt token 长度时，首 token 会多出一次性编译时延（实测 60/316/425 token 新形状各约 17–21 s）；编译产物落盘缓存后同形状
  命中即回到 0.4–1.4 s 量级。因此“首 token 约 0.4–1.4 s”只对已预热形状成立，任意新形状首请求并非该量级；把常用形状预热或
  改为动态形状内核列为后续 ROI 项。
- **Engram prefill host-fetch 混-T 修复**：v2.2 恢复首检暴露 `pcie_engram.py::fetch` 既有缺陷（基线与 v2.2 同签名 aivec 341/507035）。
  根因：纯文本请求注入空 `multi_modal_data` → `Sequence.schedulable=False` 等异步 worker；8 个 DP rank 独立调度 + ANY 投票使
  同一步部分 rank 做 T=9 真实 prefill、其余 rank 陪跑 T=1 空 prompt 占位，而 host fetch 的 metadata all_gather 假定各 rank T 相同
  → 形状错配污染 counts/meta → 越界。修复补丁 `patches/ub-mem-ep/deepinfer-engram-fetch-mixedt-20261210.patch`（组内 `T_max`
  握手 + `owner=-1` 补齐 + counts 由 meta_all 推导，仅影响 prefill；初版误归因 HCCL 流同步的补丁已废弃删除）；
  混-T 门 `ub_engram_fetch_mixed_t_test.py` 8 rank 全 PASS `maxdiff=0`；回滚备份
  `/home/mch/dev/backup/n1opt-20261210/pcie_engram.py.pre-engramfix`（clean sha a0254a98…）。
- **Engram decode 图形状一致性（开批前约束）**：`fetch_graph_safe` 按各 rank 自身 decode graph size 做静态 all_gather，DP 下各 rank
  graph size 必须一致；当前售卖服务固定 `max_num_seqs=1`（全 rank 图尺寸恒 1）。把 `max_num_seqs` 开大（如 4/32）前须先统一
  跨 rank 的 decode 图形状，并重跑 engram parity 与 full 验证。
- **算力/功耗**：8 卡同时为一路请求服务（EP8 需全组）；空闲驻留约 1.8–2.0 kW，有流量时更高；限电靠 `max_concurrent`、输出上限、占空比与"先摘流量"。
- **凭据**：测试密钥一把，OpenRouter 后台填入前未做过第三方可用性验证；轮换 = config.json 换 `keys[]`（可新旧并存）→ `systemctl restart ub950-api`（约 100 s）。

## 8. 首轮失败与定稿记录（全部留证）

1. **09:18 起服失败 `ImportError: cannot import name 'UBMemEPBuffer' from 'deep_ep'`**（`server-run1.log`）：`PYTHONPATH` 只在解释器启动时影响
   `sys.path`，运行时改 `os.environ` 无效，驱动 Worker 仍在进程内 `import deep_ep`。修法：`rank_main` 把自研 fork 目录放到 `sys.path[0]`（同时保留
   `PYTHONPATH` 供子进程），`UB950_API_LAUNCHER rank process exited [(0,1),(4,1)]` 记录在案。
2. **09:27–09:30 服务假死**（`verify-local-smoke-1.json`，`verdict=FAIL ... chat_nonstream=TimeoutError; chat_stream/tool_call=429 duty_cycle_cap`）：
   `launch()` 里 rank 0 在创建管道 1..7 之前就拷贝了 `parent_ends[:]`，拿到空列表 → 从不向其余 7 个 rank 广播 JOB，rank 0 独自进 EP8 集合通信永久等待。
   修法：先建好 8 根管道再起进程；另加 `PR_SET_PDEATHSIG=SIGKILL` 防孤儿占卡。
3. **09:34 与 09:41 两次 `4 路并发同批 prefill` 触发 NPU 异常**（`verify-local-full-1.json` 13/14、`verify-local-full-2.json` 12/14；后者另有测试脚本
   `reasoning_thinking` 上限 64 太小把答案截断的问题，已放宽到 160）：Python 侧表现为 `copy_between_host_and_device_opapi ... 507011`，
   device plog 显示 `aivec error, core id 0, error code = 334`、fault kernel `ScatterElementsV2_..._high_performance_...`，两次分别落在
   NPU 4 与 NPU 2；`--mode limits` 单独首跑曾通过一次（`verify-local-limits-1.json`）。**根因未定位在内核侧**（疑与多请求短 prompt 同批的
   `scatter_add_`/`ScatterElementsV2` 路径有关），按"无硬证据只标疑似"。规避：改串行单路（`max_num_seqs=1`，`max_concurrent=4` 排队），
   之后 950PR 实例 10 个模型请求（含 4 路并发闸）零复现。**后续要开批必须先定位该内核异常并重跑 full。**
4. **launcher 停机挂死**：`multiprocessing` 的 atexit 会无限 join 子进程，卡在驱动里的 rank 让 `systemctl stop` 拖到 SIGKILL 超时（日志
   `Failed with result 'timeout'`、`NRestarts` 不增）。修法：退出路径一律 `os._exit`，检测到 rank 异常立刻 SIGKILL 其余并退出让 systemd 整组重启。
5. **edge 缩水闸首跑误报**（`edge_apply_1.log` `reason=shrink_gate:reverse_proxy_235_to_237`）：插入片段注释里含 `reverse_proxy` 字样被计数；改写注释后
   `edge_apply_2.log` PASS。
6. **公网中继端口 6095 被过滤**：frpc 报 `start proxy success` 但外网不可达（`123.207.203.54` 只放行部分端口）；改为 6028 后 `curl -sk https://123.207.203.54:6028/healthz` 200。
7. **回源加密**：首版服务只监听 HTTP；edge→中继公网段会明文携带 Bearer key 与提示词，定稿前改为服务端自签 TLS + edge `https://` 回源（`tls_insecure_skip_verify`）。
8. **2026-12-10 15:17 v2.2 回灌后首轮恢复验证 FAIL（14/3）**，全部留证 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`：
   (a) 我的启动等待命令被外层 `timeout 60` 提前杀掉，`provider_verify --mode full` 在 `UB950_API_READY`（15:16:39）前开跑，
   前 10 项拿到 502（`logs/provider-verify-full-run1-FAIL.log`）；后续等待改为足额超时；
   (b) 服务就绪后 3 个请求成功但 TTFT 17–21 s：新 prompt 形状（60/316/425 token）首次触发 TileLang/DeepGEMM 一次性 JIT 编译
   （既有架构行为，见 §7 冷形状边界；旧服务 09:49 快是 09:34/09:41 本机 full 已预热同形状缓存）；
   (c) 第 4 请求（concurrency "hi" 9 token）触发 `RuntimeError ... error code 507035`，plog fault kernel
   `ScatterUpdate_..._high_precision`、aivec error 341，rank0 `os._exit(3)` 后 systemd 重启。查得与 **11:30 基线 v2.1 profile**
   `main_empty`（空 mmd）失败同签名同代码行：DP 下同一步各 rank prompt T 不同（15:47 同毫秒 trace：3 rank T=9、5 rank T=1
   空 prompt 占位；空 mmd 使 `Sequence.schedulable=False` 依赖异步 multimodal worker，各 rank 独立调度 + ANY 投票触发），
   `pcie_engram.py::fetch` 的 metadata all_gather 按局部 T 发起（432 vs 48 int32）形状错配，污染 post-all_gather
   meta/counts，`max_served` 偏小导致 weight/SF slot 越界。首版 15:31 误归因 HCCL 流同步（`COUNTS_META_MISMATCH` 是形状错配的
   表象，同步补丁未修根因，15:33 仍失败），已废弃；改用 clean 基线 + 组内 `T_max` 补齐的
   `../patches/ub-mem-ep/deepinfer-engram-fetch-mixedt-20261210.patch`（备份 `pcie_engram.py.pre-engramfix`、`pre-mixedtfix`），
   混-T 门 8 rank PASS `maxdiff=0` + parity 7/7 `maxdiff=0`，服务复验见 §6 表 3。
   (d) 16:01 修复后 `limits run1` FAIL（7/8，`concurrency_cap codes=[200,200,200,200,200,429]`）：`EngineState.admit()` 在
   `state.cond` 锁内检查并递增 `active`（`max_concurrent=4`），服务端无超发；由日志 `dur_ms` 反推请求到达时刻：前 4 路 200
   于 10.042–10.220 s 到达、10.266 s 第 5 路命中上限 429、首请求 11.193 s 完成释放槽位后第 5 条成功请求 11.353 s 才到达
   （公网并发建连晚到 ~1.3 s，疑 edge→frp→TLS 握手抖动）→ 探针“6 路同时打满”假设不成立的假阴性，绝非上限失效；随后
   full 与 limits run2 的 concurrency 项均 4×200+2×429 PASS，FAIL JSON 原样保留（`$EV/verify-limits-n1opt-afterengramfix-run1.json`）。

## 9. 回滚 / 下线（逆序，每步可独立停下并回读）

1. **摘公网子路由**（秒级，两台 edge）：`python3 -B ascend/deploy/serving/edge_ub950_route_apply.py --rollback` → 两行 `UB950_EDGE_ROUTE ... verdict=ROLLED_BACK`
   + `EDGE_UB950_APPLY verdict=PASS action=rollback`；公网 `/ascend-950pr/*` 回到旧语义（落到 h3c 线/404），950PR 服务不受影响。备份文件
   `/etc/gitlab-edge/Caddyfile.bak-preub950-<stamp>`（各 edge 本地 0600）。
2. **摘中继**：`ssh -p 6020 root@123.207.203.54 'systemctl disable --now frpc-ub950-api.service'` → 6028 不再可达（原 `frpc.service`/6020 不受影响）。
3. **停服务释放 8 卡**：`ssh -p 6020 root@123.207.203.54 'systemctl disable --now ub950-api.service'` → 约 1 s 内 rank 全退（SIGTERM 处理为直接 SIGKILL 子进程后 `os._exit`）。
4. **吊销密钥**：从 `config.json` 删对应 `keys[]` 条目并 `systemctl restart ub950-api`（约 100 s；期间不可用，无旧 key 并存需求时可直接做）。
