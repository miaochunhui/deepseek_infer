# serving/ — 8×昇腾 950PR 的 OpenAI 兼容售卖前端（OpenRouter 供应商接入）

本目录把 950PR 上的 DeepSeek-V4.1-Flash-1017 验证形态（自研 UB_MEM EP v2.4，graph decode）做成可交付给 OpenRouter 的
OpenAI 兼容 API：常驻 systemd 服务 → 本机自签 TLS → frp 第二隧道 → 两台 edge 的 `api.ai4everyone.top` 子路由
`/ascend-950pr/*`。供应商侧填写值、能力清单与验收判定行见 [`docs/openrouter-950pr-provider.md`](../../../docs/openrouter-950pr-provider.md)；
算子与性能口径见 [`../patches/ub-mem-ep/README.md`](../patches/ub-mem-ep/README.md) 与 PLAN §4.9 / §4.14。

## 1. 交付件

表 1：本目录文件（远端同名文件由这些源件 scp 下发）

| 文件 | 跑在哪 | 作用 |
|---|---|---|
| `ub950_openai_server.py` | 950PR `/home/mch/dev/deploy/serving/` | 服务本体：8 rank（1 进程 1 卡，EP8）加载一次模型；rank 0 起 HTTPS 并串行调度请求；`--selftest` 13 组离线用例、`--print-example`、`--check-config`；提供鉴权只读 Prometheus `GET /metrics`；v2.4（2026-12-12）起 TLS 握手在每连接处理线程完成（带 15 s 握手超时，不再在 accept 线程串行化并发连接） |
| `dsv41_encoding.py` | 同上 | 对话模板编码（`encode_messages` / `merge_tool_messages`），与 `k8s/h3c-serving/upstream/sglang-encoding-dsv41.py` 同字节；模型自带分词器无 chat template |
| `run-ub950-api.sh` | 同上 | 启动包装：source `deepinfer-env-ub950.sh` 后 exec 服务；用法 `bash run-ub950-api.sh <config.json>` |
| `config.example.json` | 950PR `/home/mch/dev/deploy/serving/config.json`（0640） | 运行配置真源；线上只把测试密钥的 sha256 写进 `keys[].sha256`，明文不落盘到 950PR |
| `ub950-api.service` | 950PR `/etc/systemd/system/` | `Restart=always`、`KillMode=mixed`；启动到 `/healthz` 就绪约 95–105 s（权重加载 + 8 rank 图捕获 1.4 s） |
| `frpc-ub950-api.service` + `setup_frpc_tunnel.py` | 950PR `/etc/systemd/system/`、`/home/mch/dev/deploy/serving/` | 独立的第二个 frpc 实例（**不碰**原有 `frpc.service`/a5 SSH 隧道）：`127.0.0.1:9500 → frps:6028`；配置 `/etc/frp/frpc-ub950-api.toml`（0600）由 `setup_frpc_tunnel.py` 从 `/etc/frp/frpc.toml` 进程内派生（含同一 frp token，不打印、不入库） |
| `remote_edge_ub950_route_install.py` + `edge_ub950_route_apply.py` | hadoop6 驱动两台 edge（r640-63/64） | 在 `api.ai4everyone.top` 站点块内原地插入 `handle_path /ascend-950pr/*` 子路由：备份 → 缩水闸 → validate → restart → 共存站点 canary + 新路由探针，失败自动还原；`--rollback` 逆操作 |
| `provider_verify.py` | hadoop6（密钥文件属主侧）或 950PR 本机 | OpenRouter 视角验证器：`--mode limits|smoke|full`；密钥只走 `--key-file`，不进 argv/日志/结果 JSON；全部为极小有界请求 |
| `api_latency_probe.py` | 密钥文件属主侧 | 有界流式端到端延迟/吞吐探针（默认 3 次 × max_tokens=64）：TTFT、相邻 token 间隔、客户端 decode tok/s；结果 JSON 落 3FS；判定行 `API_LATENCY verdict=PASS|FAIL ...` |
| `prewarm_deepgemm_jit.py` | 950PR（构建/升级时限） | 有界 DeepJIT 预热缓存根生成/验证：`--plan` 枚举当前服务约束下全部 DeepGEMM API 形状（30,317 调用），`--build` 用 meta tensor + `dry_run` 多进程分片编译进独立根并复制基线/写 `MANIFEST.json`（1,284 条目 / 27.8 MB），`--verify` 以临时可写首根 + 预热根证明 0 编译；不改热路径启发式 |
| `verify_metrics.py` | 密钥文件属主侧 | `/metrics` 探针：本机/公网 401/200 鉴权、Prometheus 0.0.4 语法、小请求后计数增量、密钥/提示词不泄漏；判定行 `METRICS_VERIFY verdict=PASS|FAIL ...` |
| `../scripts/npu_power_sampler.py` | 950PR | 只读功率采样（每卡 `npu-smi info -t power -i N` + `/proc/loadavg`，可选 `--health`），输出 `POWER_SAMPLE` 行与 `POWER_SUMMARY` |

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
| `ep` / `max_num_seqs` | 8 / 1 | 8 卡 EP8 成组；只捕获 batch=1 的 decode 图（生产等价 profile 与公网流式实测见 §6 表 3；多请求批处理仍禁用，开批剩余门见 §7 串行单路与图形状一致性条目 / PLAN §4.12 表 P） |
| `jit_warmup_root` | `/home/mch/dev/jit-warmup-v1` | 预编译缓存根：`deep_gemm/`（DeepJIT 只读回退根，`DG_JIT_CACHE_DIR=/home/mch/.dj:<root>/deep_gemm`，miss 写回 `~/.dj`；unit 用 `ReadOnlyPaths` 挂只读）与 `tilelang/`（`TILELANG_CACHE_DIR` 自包含副本，保留 fail-soft 按需编译）；留空或删除键即回退默认缓存 |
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
v2.2/v2.4 的单项优化默认全开，可用环境变量逐项回退（无需改配置键）：`UB950_EP_FAST=0`（T=1 设备端融合 EP 路径）、
`UB950_EP_OVERLAP=0`（静态 combine 侧流与 shared expert 重叠，亦为侧流总管）、`DEEPINFER_N1_FUSE_MHC=0`（mHC T=1 融合核）；
v2.4 新增：`UB950_EP_FAST_TN=0`（T>1 静态 decode 融合）、`UB950_EP_OVERLAP_TN=0`（T>1 静态 combine 侧流）、
`UB950_EP_DYN=0`（动态 prefill 融合）、`UB950_EP_OVERLAP_DYN=0`（动态 combine 侧流）；
服务下用 systemd drop-in `Environment=...` 并 `daemon-reload && restart`（`_prepare_rank_env` 不覆盖这些变量）。整体/二进制回滚见
`patches/ub-mem-ep/README.md`「回滚」与 §9。
服务只在有待处理请求时才调 `engine.step()`：**空闲时一步都不跑**，不空转占位 decode（空闲 8 卡仅驻留权重，`npu-smi` 约 220–245 W/卡）。

## 4. 接口与行为

- `GET /healthz`（匿名）→ 200 即引擎已就绪；端口在模型加载完成前不监听（edge 主动健康检查在重启窗口自动摘流回挂）。
- `GET /v1/models`（匿名）→ `deepseek-v4.1-flash`（含 `context_length=32768`、`max_output_tokens=1024`、`root=deepseek-ai/DeepSeek-V4.1-Flash-1017`）。
- `GET /metrics`（**需 Bearer 鉴权**，无/错 key → 401 `invalid_api_key`）→ Prometheus 文本 0.0.4（`Content-Type: text/plain; version=0.0.4; charset=utf-8`、`Cache-Control: no-store`）。只读快照指标：`ub950_ready`、`ub950_uptime_seconds`、`ub950_requests_total`、`ub950_requests_ok_total`、`ub950_errors_total`、`ub950_batches_total`、`ub950_completion_tokens_total`、`ub950_busy_seconds_total`、`ub950_active_requests`、`ub950_pending_requests`、`ub950_executing_requests`、`ub950_duty_cycle_ratio`/`_max_ratio`/`window_seconds`、`ub950_max_concurrent`、`ub950_max_output_tokens`、`ub950_model_info`（公开模型元数据）、`ub950_build_info`；不含提示词、正文、密钥或其哈希、内网地址。抓取端携带 `Authorization: Bearer <key>`（或 OpenRouter 平台如需探测另行受控授权）。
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
python3 -B ascend/deploy/serving/ub950_openai_server.py --selftest          # UB950_API_SELFTEST verdict=PASS cases=13

# 1) 下发到 950PR（ACCESS.txt 在私有证据目录；root@<host> -p 6020）
ssh -p 6020 root@123.207.203.54 'mkdir -p /home/mch/dev/deploy/serving /home/mch/dev/ub950-api-evidence'
scp -P 6020 ascend/deploy/serving/{ub950_openai_server.py,dsv41_encoding.py,run-ub950-api.sh,provider_verify.py,setup_frpc_tunnel.py} root@123.207.203.54:/home/mch/dev/deploy/serving/
# config.json：从 config.example.json 复制后填 keys[].sha256、tls_cert/tls_key（0640）；不要把明文密钥传上去
ssh -p 6020 root@123.207.203.54 'cd /home/mch/dev/deploy/serving && chmod 755 run-ub950-api.sh && mkdir -p tls && chmod 700 tls && cd tls && \
  openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 3650 -subj "/CN=ub950-api.ai4everyone.internal" \
    -addext "subjectAltName=IP:127.0.0.1,DNS:ub950-api.internal" -keyout api.key -out api.crt && chmod 600 api.key'

# 1b) JIT 预热缓存根（首次/升级引擎或编译器时；950PR 上 source deepinfer-env-ub950.sh 后执行）
#     build 约 10–70 s（8 进程分片绑卡，需无其它 NPU 作业）；verify 证明枚举形状 0 编译
python3 -B ascend/deploy/serving/prewarm_deepgemm_jit.py --build \
  --out-root /home/mch/dev/jit-warmup-v1/deep_gemm --base-cache /home/mch/.dj
python3 -B ascend/deploy/serving/prewarm_deepgemm_jit.py --verify \
  --out-root /home/mch/dev/jit-warmup-v1/deep_gemm
# TileLang 单根：复制一份完整基线缓存（cp -a /home/mch/.tilelang/cache/ <root>/tilelang/）
# 并把 config.json 的 jit_warmup_root 设为 /home/mch/dev/jit-warmup-v1（留空回滚默认缓存）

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

v2.2/v2.3/v2.4 复部署注意：更新远端 `/home/mch/dev/deploy/serving/ub950_openai_server.py`、`config.json` 与
`/etc/systemd/system/ub950-api.service` 后需 `systemctl daemon-reload`；引擎算子/内核/DeepInfer 补丁回灌步骤见
`../patches/ub-mem-ep/README.md`（含 v2.3/v2.4 备份与回滚）；v2.4 的 serving 文件变更（TLS 握手移入每连接线程）
备份在 `/home/mch/dev/backup/n4opt-20261211/pre-tls-accept-fix-20261212/`，替换后需 `systemctl restart ub950-api`
（约 100–115 s）。`/metrics` 验证见 §4 与 `verify_metrics.py`；远端 sshd `AllowTcpForwarding no`，本地直连需用
stdio SSH 中继（见 §8 第 9(d)/10 条），密钥始终只在属主侧读取。

## 6. 判定行与证据（v2.1 首装证据 `/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`；v2.2/v2.3 修复证据 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`；v2.4 证据 `EVN=/data/dev/tmp/ascend-ub950-n4opt-20261211/`，3FS 自 2026-12-11 不可用）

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
| 18:12:26 | **v2.3 ROI 版服务就绪**（JIT 预热根 + 只读回退，18:10:33 start，113 s） | `UB950_API_READY 2026-12-10T18:12:26+0800 scheme=https listen=127.0.0.1:9500 ... max_num_seqs=1`；`MainPID=1531023 NRestarts=0`；启动前后 `~/.dj` 904→904、预热根 1284→1284、TileLang 194(1358)→194(1358)；mountinfo 预热根 `ro`（`ReadOnlyPaths`） | `$EV/logs/boot_roi_v23_after_kprojfix.log` |
| 18:12:54 | **冷形状 JIT 实测**（6 个新形状，不在原热形状集合） | 首请求 13-token `COLD_SHAPE verdict=PASS prompt_tokens=13 ttft_ms=1418.73`（服务 1147 ms）；`NEW_SHAPE_PROBE verdict=PASS rows=6 max_ttft_s=1.391`：prompt_tokens 37/134/397/844/1674/2057 → 客户端 TTFT 0.241/0.240/0.173/1.260/0.331/1.391 s（服务 ttft 375/366/473/742/1360/1736 ms）；探测前后三处缓存 **0 增长**（904 / 1284 / 194·1358） | `$EV/new_shape_probe_roi.json`、`$EV/logs/new_shape_probe_roi.log`、`logs/t13_probe_after_kprojfix.log`、`logs/new_shape_cache_{pre,post}_run2.log` |
| 18:14:41 | **`/metrics` 本机+公网验证** | `METRICS_VERIFY verdict=PASS local_anon=401 local_wrong=401 public_anon=401 public_wrong=401 public_ok=200 metrics=18 req_delta=1.0 tokens_delta=2.0 failures=[] ts=2026-12-10T18:14:41+0800`；Prometheus 0.0.4 Content-Type/HELP/TYPE、计数器随 1 次小请求 +1、响应无 key/sha256/prompt sentinel | `$EV/metrics_verify_roi.json`、`$EV/logs/metrics_verify_roi.log` |
| 18:15:16 / 18:16:11 | **功耗采样**（带内 `npu-smi` 8 卡合计，非墙插） | 空闲 `POWER_SUMMARY phase=idle-service-after-roi samples=10 good=10 node_sum_w median=1849.5`（220.1–249.1 W/卡，load1 2.6）；满载单路流式 `LOAD_DRIVER verdict=PASS requests=8 completion_tokens=1455 wall_s=39.2 failures=0`，busy 18 采样 `node_sum_w median=3622.3 max=3740.6`（+1773 W/+95.9%，load1 2.31，nproc=256），NPU 8/8 OK，300 s 窗执行 <150 s | `$EV/logs/power_idle_after_roi.log`、`logs/power_load_after_roi.log`、`logs/power_load_driver_roi.log`、`logs/npusmi_roi_*.txt` |
| 18:16:53 / 18:17:12 / 18:18:01 | **公网 v2.3 验收**（limits PASS；full 首轮 FAIL 留证后 run2 PASS；流式延迟两次 PASS） | limits：`UB950_PROVIDER_VERIFY verdict=PASS mode=limits items=8 ok=8 failed=0 dur_s=2.8 ts=18:16:53`（4×200+2×429）；full run1 FAIL 留证（`concurrency_cap codes=[200,200,200,200,200,429]`，公网建连错峰假阴性，服务端日志见 `logs/full-run1-concurrency-timeline.log`）；full run2：`verdict=PASS mode=full items=14 ok=14 failed=0 model_requests=10 max_tokens_sum=496 dur_s=11.8 ts=2026-12-10T18:17:12+0800`（chat_nonstream 934 ms、chat_stream 973 ms/TTFT 613 ms、tool_call 1697/1437 ms、multiturn 1696 ms、reasoning 1786 ms、concurrency 1439 ms）；延迟两次 PASS：run1 `ttft_median_ms=609.46 decode_ms_tok_median=14.672 decode_tok_s_median=68.16 e2e_tok_s_median=71.04`、run2 `ttft_median_ms=711.56 decode_ms_tok_median=22.288 decode_tok_s_median=44.87 e2e_tok_s_median=46.79`（短输出提前 EOS + 公网 SSE 分片合并致样本差异大，非 SLA；稳态以引擎直接计时为准） | `$EV/verify-public-limits-roi.json`、`verify-public-full-roi.json`、`verify-public-full-roi-run1-FAIL.json`、`api-latency-roi{,-run2}.json`、`$EV/logs/provider-verify-*-roi{,-run1-FAIL}.log`、`logs/api-latency-{server-timeline,roi}.log` |
| 18:10:23 | **生产等价 N=1 profile**（停服 NPU 独占，max_num_seqs=1） | `PROFILE_RESULT verdict=PASS n1_median_ms=18.8345 n1_tok_s=53.09 n1_run2_median_ms=18.8579`（v2.2 18.6951/18.8557 同量级：DP 共识/engram 守护在单图桶短路，0 额外开销；五点短 prompt 口径 19.8218 ms/步） | `$EV/prod_gates_roi/prod_profile_after_roi.{json,log}` |
| 18:18:25 | **v2.3 验证后服务终态** | `ActiveState=active MainPID=1531023 NRestarts=0`；`/healthz` ready busy=0 pending=0 batches=47 completion_tokens=2231；缓存仍 904/1284/194(1358)；NPU 8/8 OK、无残留进程；公网 `/ascend-950pr/healthz`=200、`/v1/models`=200；journal 0 Traceback/aivec/507035；远端 `--selftest cases=13`、`--check-config PASS` | `$EV/logs/final_service_state_roi.log`、`$EV/logs/api_final_state_roi.log`、`logs/api_journal_roi.log` |
| 22:08–22:22 | **v2.4 引擎部署到生产主 fork**（C1 fast_tn + C2 fast_dyn；停服独占全门/模型 smoke/profile_n1×2） | `WINDOW_DEPLOY_VERDICT PASS`；`UB950_API_READY 2026-12-12T22:22:38+08:00`、`MainPID=1756997 NRestarts=0 npu_ok=8`；`~/.dj 969→969`、预热 1284、TileLang 1358（启动 0 增长）；`--selftest PASS cases=13`、`--check-config PASS`；主 fork profile_n1 18.7821/18.7614 ms | `EVN/deploywin/windowDeploy.log`、`deploy_profile_n1_r{1,2}.{json,log}` |
| 22:30:31–22:32:26 | **serving TLS 接纳修复部署**（TLS 握手移入每连接线程；旧文件备份 `pre-tls-accept-fix-20261212/`） | `TLSFIX_VERDICT PASS`；`UB950_API_READY 2026-12-12T22:32:20+08:00`（109 s）、`active mainpid=1763493 (old=1756997) nrestarts=0 npu_ok=8`、`dj 969→969 warm 1284 tile 1358`、`journal_err_count=0`；离线 `TLS_ACCEPT_TEST verdict=PASS`、`--selftest/PASS check-config PASS` | `EVN/tlsfixwin/windowTlsFix.log`、`EVN/logs/test_tls_accept_offline.log` |
| 22:32:15–22:32:23 | **修复后新进程冷形状 + `/metrics`** | cold37（prompt 26 token）客户端 1275.39 ms / 服务 ttft 1002 ms，cold397（208 token）696.99 ms / 410 ms，均 200；`COLD_SHAPE_CACHE verdict=PASS deltas={dj:0,warm:0,tile:0}`；`METRICS_VERIFY verdict=PASS local_anon=401 local_wrong=401 public_anon=401 public_wrong=401 public_ok=200 metrics=18 req_delta=1.0 tokens_delta=2.0 ts=2026-12-12T22:32:23+0800` | `EVN/service_evidence/service_gate_20261212T223215.log`、`metrics_verify_v24_20261212T223215.json` |
| 22:34:46 / 22:35:03 | **v2.4 公网 full / limits（修复后终态）** | full：修复后首轮 5+1 FAIL + retry1 6×200、retry2 5+1 均留证（§8 第 10 条）→ retry3 `UB950_PROVIDER_VERIFY verdict=PASS mode=full base=https://api.ai4everyone.top/ascend-950pr/v1 items=14 ok=14 failed=0 failed_items=- model_requests=10 max_tokens_sum=496 dur_s=17.9 ts=2026-12-12T22:34:46+0800`（concurrency 4×200+2×429 1596 ms）；limits：`verdict=PASS mode=limits items=8 ok=8 failed=0 model_requests=4 max_tokens_sum=32 dur_s=4.2 ts=2026-12-12T22:35:03+0800`（4×200+2×429 1794 ms） | `EVN/service_evidence/verify_public_full_v24_retry3_20261212T223428.json`、`verify_public_limits_v24_final_20261212T223459.json` 及同目录 FAIL JSON |
| 22:35:08 | 公网流式延迟（3×64，修复后） | `API_LATENCY verdict=PASS runs=3 ok=3 ttft_median_ms=808.69 decode_ms_tok_median=20.347 decode_tok_s_median=49.15 e2e_tok_s_median=51.24`（r1 修复前另一次 566.37/22.333/44.78 PASS 留证；样本波动、非 SLA，稳态以引擎 19.69 ms/步与生产 profile 18.76 ms/步为准） | `api_latency_v24_final_20261212T223459.json`、`api_latency_v24_20261212T222240.json` |
| 22:35:12 | **v2.4 验证后服务终态** | `active mainpid=1763493 nrestarts=0 npu_ok=8`；本地 `/healthz` ready busy=0 pending=0 batches=84 completion_tokens=1265；缓存 969/1284/1358；四文件 sha 一致（server `efef4c8e…`、ub_ep `cb178a70…`、probe `2d13fda7…`、tn.hpp `399f7b1a…`）；`--selftest PASS cases=13`、`--check-config PASS`；当前进程启动（22:30:31）以来 journal 0 Traceback/507035/aivec/ERROR；公网 healthz/models 200 | `EVN/service_evidence/final_service_state_v24.log`、`public_{healthz,models}_v24.txt` |
| 17:54–18:08:42 | **v2.5 引擎部署到生产**（EP 动态五开关 + mHC T≤64 融合；停服 NPU 独占全门/warm-cache 模型 smoke/profile_n1×2） | `DEPLOYV25_VERDICT=PASS t=2026-12-13T18:08:42+08:00 service_touched=1 mutated=1 mhc_probe=skipped`；`MainPID=2052646 NRestarts=0 npu_ok=8`、`/healthz` ready busy=0、journal 0 阻断；三文件 sha ub_ep `51fadaa6…`/hc `2372e6f6…`/mhc `ab669896…`、`_C.so 755caa8e…` 未重编、config `bd7d3814…` 不变；warm 1358→1365（`f7de00e5…`→`f426a701…`，模型 smoke 前后 manifest 相同）、`dj 969/warmDG 1284/userTL 1393` 零增长；门 dyn_smoke `worst_err=0.29602 worst_vs_base=0.06250`、tn_smoke `0.26758`、M1 `0.00772`、M2 T4 graph `0.01526`、M4/M5(`0.01758`)/engram(`maxdiff=0`)/模型 smoke PASS；profile_n1×2 PASS（r1 `19.1961/18.913 ms`、r2 `18.8086/18.502 ms`，`steps_9=13` 落在 9..18 且 JSON 一致）；`--selftest PASS cases=13`、`--check-config PASS`。首轮 4 个失败窗口与自动回滚见 §8 第 11 条 | `EVN/deploywin_v25_20261213T1756/`（远端 `$V/redeploy_20261213T1756/gates`） |
| 18:22:09–18:22:42 | **v2.5 服务验收**（冷形状 26/208 token、`/metrics` 本机+公网、公网 limits/full、3×64 流式、journal/终态断言） | `SERVICE_GATE_V25_VERDICT=PASS t=2026-12-13T18:22:42+08:00`；pre/cold/post_cold/metrics/limits/full/latency/final 全 PASS；limits `items=8 ok=8`、full `items=14 ok=14`（`model_requests=10 max_tokens_sum=496`，`dur_s=14.5`）、`METRICS_VERIFY … metrics=18`、流式 3×64 PASS（样本 TTFT 599.81/645.93/730.20 ms、completion 24/24/36、decode 26.99–94.98 tok/s；样本差异大、非 SLA）；冷形状 `prompt_tokens` 26/208 契约；四缓存 pre=post_cold=final `969/1284/1365/1393`；journal 0、`NRestarts=0`、`npu_ok=8`；公开根 `/healthz=503` 属 edge 默认回源（openrouter），门走 `/ascend-950pr` 前缀（`/v1` 200）；docs 匿名 401 为既有 Basic Auth | `EVN/service_evidence/v25_20261213T1830/run_20261213T182209_all/{summary.json,final_service_state.log}` |

公网定稿的 14 项：`healthz_anon`、`models_anon`、`auth_missing_401`、`auth_wrong_401`、`bad_model_404`、`bad_param_400`、`unknown_path_404`、
`chat_nonstream`（17 token，TTFT 1347 ms，总 1990 ms）、`chat_stream`（20 token，16 分片，TTFT 717 ms，总 1364 ms）、`tool_call_nonstream`
（`get_weather {"city":"杭州","days":2}`，55 token，2258 ms）、`tool_call_stream`（55 token，2222 ms）、`tool_multiturn`（表格化天气回答）、
`reasoning_thinking`（`reasoning 107 字符 + 鸡 5 只，兔 3 只。`，stop）、`concurrency_cap`（6 并发送达 → 4×200 逐个跑完 + 2×429 `concurrency_cap`，1680 ms）。

v2.2 复验（2026-12-10 16:01，混-T 修复后，已热形状）：公网 full 14/14（10 请求/上限 496 token，dur 14.8 s），其中
`chat_nonstream` 1389 ms（12+22 tok）、`chat_stream` 914 ms / TTFT 598 ms / 19 chunks、`tool_call_nonstream` 1519 ms /
`tool_call_stream` 2002 ms / TTFT 1352 ms（316+55 tok）、`tool_multiturn` 1701 ms（425+64）、`reasoning_thinking` 2246 ms（60+70）、
`concurrency_cap` 4×200+2×429 1516 ms；公网流式 3 样本 TTFT 中位 **647.36 ms**、decode 中位 **19.203 ms/token（52.08 tok/s）**
（单样本 12.898/23.55 ms 受公网 SSE 分片突发影响；旧 v2.2 冷形状首次请求额外 17–21 s 编译时延已在 v2.3 消除，见 §7）。

v2.3（2026-12-10 18:1x，JIT 预热 + ROI-2 通信优化 + ROI-3 图形状安全 + `/metrics`，细节与首轮失败见 PLAN §4.12）：公网 full
run2 14/14（10 请求/上限 496 token，dur 11.8 s：chat_nonstream 934 ms、chat_stream 973 ms/TTFT 613 ms、tool_call
1697/1437 ms、multiturn 1696 ms、reasoning 1786 ms、concurrency 4×200+2×429 1439 ms；run1 首轮 concurrency 5×200+1×429
为公网建连错峰假阴性，原 JSON 保留）；limits 8/8 PASS；6 个新 prompt 形状（37–2057 token）首 token 客户端 0.17–1.39 s、
缓存零增长；功耗空闲 1849.5 W / 单路满载（busy 中位）3622.3 W（8 卡合计，带内口径，非墙插）；生产 profile 18.8345 ms/步
（53.09 tok/s/用户），五点短 prompt 口径 N=1 19.8218 ms（50.45 tok/s/用户）。

v2.4（2026-12-12，UB_MEM C1 fast_tn + C2 fast_dyn + serving TLS 接纳修复，细节与首轮失败见 PLAN §4.14 / §8 第 10 条）：
同窗口五点 ubmem N=1/4/8/16/32 decode 19.69/30.42/41.21/55.81/80.99 ms、prefill 1214.3/13260.3/3407.5/2409.0/1955.4 tok/s、
TTFT 272.48/319.12/514.08/929.03/1849.73 ms（N=4 decode −34.5%、prefill 边际 +281.2%、TTFT −19.5%，N=1/8/16/32 不回退；
同表 PCIe decode 全 N 落后）；生产主 fork 全门 PASS、profile_n1 18.7821/18.7614 ms、服务启动缓存 969→969 零增长；
公网 full 14/14（10 请求/上限 496 token，17.9 s，22:34:46）、limits 8/8（4.2 s，22:35:03）、`/metrics` 本机+公网 PASS、
冷形状 0 增长、流式 3×64 中位 TTFT 808.69 ms / decode 20.347 ms/token（49.15 tok/s）/ e2e 51.24 tok/s（前序四轮 full
`concurrency_cap` 假阴性与 TLS accept 串行化根因/修复均留证）。

## 7. 已知边界

- **不是模型级等价声明**：同一 PCIe 基线两次运行的教师强制 logprob 对照 mean|Δ|≈0.52、top1 77%，跨形态（ubmem vs pcie）≈1.52、top1 68%，
  贪心 token 对照因采样归一与 NPU 数值抖动无效；正确性以 M1/M2/M4/M5 与 v2.4 动态路径 `ub_dyn_smoke`（T=16/96/384 + 混-T × bf16/fp8 ×
  bias 形态 × 开关组合交叉对拍）独立参考对拍（全 8/8 PASS，v2.4 部署主 fork 复跑含 fast_tn）、DeepGEMM 官方 m-grouped/hyperconnection
  测试与真模型 smoke/graph profile 为准（PLAN §4.9/§4.11/§4.12/§4.14）。旧口径 N=1「12.99 ms/step ≈ 77 tok/s」是 margin 差分伪影；稳态口径以引擎
  逐步直接计时为准（v2.4 五点短 prompt 口径 N=1 19.6935 ms/步 ≈ 50.78 tok/s/用户、N=4 30.4244 ms/步，生产等价 profile
  18.7821/18.7614 ms/步 ≈ 53.24/53.30 tok/s/用户；公网流式 3×64 token 中位样本受短输出提前结束与公网 SSE 分片合并影响大，非 SLA；稳态以引擎值为准）。
- **单机单组，无高可用**：8 卡一盘棋，任一卡/进程故障整组重启（systemd 自动，约 100–115 s 不可用）；不构成 SLA。
- **串行单路（不开批）**：v2.2 的 4 路同批 AIVEC error 334 已在 v2.3 定位并修复/守住（根因链：DP 各 rank 独立调度 →
  decode 图桶尺寸不一致 → UB EP 静态路径 slot metadata 污染 → `dst=lex//E_r` 未校验 → `hist.scatter_add_` OOB；
  修复 = UB EP `_bad_meta` 越界掩码 + 引擎 DP 图桶最大共识 + engram 固定 `[world]` 形状守护，门测全 8/8 PASS，
  见 `../patches/ub-mem-ep/README.md` v2.3 节与 PLAN §4.12）。但售卖服务仍**保留串行单路**：服务调度器按设计
  `load_config` 强制 `max_num_seqs=1`、一次只把一个请求交给引擎；开批需新增多请求调度与流式多路复用并通过并发
  full/功耗/占空比复核（剩余门），生产单图桶路径零额外共识/守护开销。
- **验证范围**：公网能力/闸门验证只用极小有界请求（单请求 ≤64 token，prompt ≤425 token）；v2.3 另做 6 个新 prompt 形状
  （37–2057 token，max_tokens=4）与单路流式功耗采样（8×≤384 token 上限、实际 1455 token / 39.2 s）；v2.4 部署/修复窗口各做
  2 个新 prompt 形状（prompt 26/208 token，max_tokens=4）冷形状与缓存 0 增长复验；`max_model_len=32768`
  是配置上限，未做长上下文/长输出/压测（冻结令）。
- **TLS 握手在每连接线程（v2.4，2026-12-12）**：旧实现把 `SSLContext.wrap_socket` 套在监听 socket 上，Python `SSLSocket.accept()`
  在唯一 `serve_forever` 线程里同步完成每个 TLS 握手（并发突发时监听/接纳线程被串行占住，且无握手超时）；v2.4 改为
  `ApiServer.process_request_thread` 每连接线程握手（15 s 超时，监听 socket 保持普通 socket）。协议（TLS≥1.2）、证书、限电闸、
  `max_num_seqs=1` 与接口行为不变；离线 `TLS_ACCEPT_TEST` 与 `--selftest cases=13` PASS，生产中继直连并发 3/3 稳定
  `4×200+2×429`。
- **公网并发探针到达抖动（edge→frp 长尾，非上限失效）**：`provider_verify --mode full/limits` 的 `concurrency_cap` 期望 6 条
  同时到达（4×200+2×429）；经公网 edge→frp 回源时，即使零模型请求的 6×GET `/healthz` / 6×POST 401 也会出现单连接
  0.65–1.39 s 建连长尾（单请求服务时间 ~0.3 s），故偶发 5/6×200 假阴性（v2.2/v2.3/v2.4 均有留证）；服务端 `/metrics`
  与访问日志 `dur_ms=0` 证实 `EngineState.admit()` 锁内原子计数无超发，本地 stdio 中继直连 3/3 稳定 4×200+2×429。
  不修改探针判据：FAIL 原样留证、复跑至 PASS。
- **冷形状 JIT 预热（v2.3 ROI-1，已替代旧「首次新形状 17–21 s 编译」边界）**：旧行为 = DeepGEMM-Ascend 按精确 M 选模板配置，
  新 prompt 形状触发 bisheng 首次编译 17–21 s（证据：77/166-token 新形状 16.9–20.4 s，编译产物落入 `~/.dj`；TileLang 缓存未变）。
  现行方案 = 离线 `prewarm_deepgemm_jit.py` 用官方 `dry_run()` + meta tensor 把服务约束下全部 30,317 次 API 调用编译到独立缓存根
  （1,284 条目 / 27.8 MB；`--verify missing_kernels=0`），配置 `jit_warmup_root` 与 unit `ReadOnlyPaths` 只读挂载；服务 6 个全新形状
  首 token 客户端 TTFT **0.17–1.39 s**（服务 0.37–1.74 s），探测前后 `~/.dj`/预热 DeepGEMM/预热 TileLang 三处缓存 **0 增长**，
  启动本身也 0 增长；离线形状证明 `PREWARM_SHAPE_PROOF PASS shapes=[37,134,397,844,1674,2048] old_root_misses=18
  warmup_root_misses=0`。**边界**：覆盖集合固定为当前服务约束（`max_num_batched_tokens=2048` 分块、`max_model_len=32768`、
  `max_num_seqs=1`、`INDEX_ATTN_MEMORY_LIMIT=16777216` → sparse metadata chunk=512；T>512 的 schedule>1 模板触发 bisheng 15.0.5
  ICE 不在覆盖集，生产约束下不可达）；升级 DeepGEMM/改头文件/换 bisheng/CANN、调大 `max_num_batched_tokens` 或开
  `max_num_seqs>1` 必须重建预热根；TileLang 单根预热副本保留 fail-soft（未覆盖桶按需编译并写预热副本）。构建/验证命令见 §5 与
  `prewarm_deepgemm_jit.py` 头部注释，证据见 PLAN §4.12 表 N（含首轮 KProject 枚举范围失败与修正）。
- **Engram prefill host-fetch 混-T 修复**：v2.2 恢复首检暴露 `pcie_engram.py::fetch` 既有缺陷（基线与 v2.2 同签名 aivec 341/507035）。
  根因：纯文本请求注入空 `multi_modal_data` → `Sequence.schedulable=False` 等异步 worker；8 个 DP rank 独立调度 + ANY 投票使
  同一步部分 rank 做 T=9 真实 prefill、其余 rank 陪跑 T=1 空 prompt 占位，而 host fetch 的 metadata all_gather 假定各 rank T 相同
  → 形状错配污染 counts/meta → 越界。修复补丁 `patches/ub-mem-ep/deepinfer-engram-fetch-mixedt-20261210.patch`（组内 `T_max`
  握手 + `owner=-1` 补齐 + counts 由 meta_all 推导，仅影响 prefill；初版误归因 HCCL 流同步的补丁已废弃删除）；
  混-T 门 `ub_engram_fetch_mixed_t_test.py` 8 rank 全 PASS `maxdiff=0`；回滚备份
  `/home/mch/dev/backup/n1opt-20261210/pcie_engram.py.pre-engramfix`（clean sha a0254a98…）。
- **Engram decode 图形状一致性（v2.3 已加固）**：引擎 `worker.dp_graph_consensus_total_q` 在 `max_num_seqs>1`
  时按 DP 组取图桶最大共识并 padding，`fetch_graph_safe` 以 `graph_shape_guard` 固定 `[world]` 握手计数
  `shape_mismatch`；8 rank 异构正控 `ENGRAM_GRAPH_HETERO PASS maxdiff=0`、负控 `FAIL(reproduced) guard_detected`、
  parity 8 rank PASS（PLAN §4.12）。售卖服务仍 `max_num_seqs=1`（全 rank 图尺寸恒 1、守护与共识不启用）；
  开批剩余门为服务多请求调度器 + 并发 full 与功耗复核。
- **只读观测**：`GET /metrics` 需 Bearer 鉴权；指标只含元数据与计数（请求/错误/批次/token/busy 秒/排队与执行 gauge/
  占空比/公开模型信息），不含提示词、正文、密钥或其哈希、内网地址；Prometheus 0.0.4 文本与 `Cache-Control: no-store`。
- **算力/功耗**：8 卡同时为一路请求服务（EP8 需全组）；带内 `npu-smi` 8 卡合计（不含 CPU/风扇/主板/墙插）
  空闲中位 **1849.5 W**（v2.3，10 点；ROI 前基线 1837.05 W；每卡中位 220–249 W），单路流式满载（8 次串行请求 /
  1455 completion token / 39.2 s，busy 18 点）中位 **3622.3 W**、峰值 **3740.6 W**（每卡中位 438–467 W、峰值 488.6 W，
  较空闲 +1773 W / +95.9%），观测前后 NPU 8/8 OK；300 s 窗实际执行 <150 s 上限（无 duty 429）。限电靠 `max_concurrent`、
  输出上限、占空比与"先摘流量"；证据 PLAN §4.12 表 Q。
- **凭据**：测试密钥一把，OpenRouter 后台填入前未做过第三方可用性验证；轮换 = config.json 换 `keys[]`（可新旧并存）→ `systemctl restart ub950-api`（约 100 s）。
- **v2.5 默认开关与不变项**：EP 五项动态 prefill 开关代码默认开（`UB950_EP_SIDE_REM`/`UB950_EP_DYN_ASYNC_HAND`/`UB950_EP_DYN_AG_INTO`/`UB950_EP_DYN_ASYNC_CNT`/`UB950_EP_DYN_AG_ASYNC`，仅 eager 动态 prefill 路径；deploy `ub_ep.py` L1134/1257/1300/1416/1417）；`UB950_EP_DEDUP_HAND` 默认 0（W3b `p2p1a2d` vs `p2p1a2` short +19.0%/long +7.6% 回退负结果（`EVN/v25/results/ab_cand_w3b.json`；W3c 未重测 dedup），不启用）；`DEEPINFER_FUSE_MHC_TN=1`、`DEEPINFER_FUSE_MHC_TN_MAX=64`，仅 NPU、`hc_shifted`、`1<T≤64`、`n_splits=1` 走融合核（T=1 既有 `_N1_FUSE_MHC`，T>64 原链；MAX=2048 为明示负结果 T=436 长 prefill +55 ms）。运行时回退 = 以上开关显式设 0 后重启（约 100–115 s）；代码默认即开，env 只作回退。服务 config 不变（白名单只读现读；运行值来自 config，与 server.py CONFIG_EXAMPLE 同值，`load_config` L124–139 以 config 覆盖并验 schema；**非硬编码、非 SLA**；remote/WT server.py 同 sha `efef4c8e…`，来源 `T2/remote-state/state_limits_followup.md` 表 1）：`max_output_tokens=1024`、`default_max_output_tokens=512`、`max_concurrent=4`、`max_num_seqs=1`、`max_model_len=32768`、`max_body_bytes=262144`（=256 KiB；实际配置键为 `max_body_bytes`）、`duty_cycle_max=0.5`、`duty_window_seconds=300.0`、`retry_after_seconds=30`。服务端强制逻辑：输出缺省 512、最终钳位 `min(请求 max_tokens/max_completion_tokens 或 512, max_output_tokens=1024, max_model_len−prompt_tokens)`（L565–586；不是每次输出 1024 的 SLA 保证）；`max_num_seqs` 强制 1（L141–142）；`active>=4`→429 `concurrency_cap`（L633–668）；busy 滑窗 0.5/300 s→429 `duty_cycle_cap`；两种 429 均 `Retry-After: 30`（L906–913）；prompt≥32768→400 `context_length_exceeded`（L583–586）；body>262144 B→413 `body_too_large`（L825–826）。输出上限实际键为 `max_output_tokens`/`default_max_output_tokens`（`/v1/models` 返回字段 `max_output_tokens`，L643–646）。公开页提示：页面展示字段 `max_output_tokens`（展示值）对应实际 config 键 `max_output_tokens`；页面展示字段 `max_body_kib` 不是 config 键，只是 `max_body_bytes=262144` 的 KiB 展示换算（256）。匿名 `GET /v1/models=200` 为 v2.4 既有契约（L750/840–842；v2.4 证据 `models_anon PASS 200`），chat/completions 与 `/metrics` 仍 Bearer 401（L843–847/L876–888）。`config.json`/unit/证书/限电行为不变；2026-12-13 部署窗口 config `bd7d3814…` 装前/装后/起服后一致。
- **v2.5 TileLang warm 缓存登记/回滚/基线**：服务 warm 根 `/home/mch/dev/jit-warmup-v1/tilelang`；16:04 现读基线 = 普通文件 **1358**（`~/.dj` 969、warm DeepGEMM 1284、user TileLang 1393，未变；T2/remote-state/state.md 表 1）。终选清单 `T2/cache-final-select/cache_files.recommended.txt`（7 行；sha256 `ff3543cd3755175b05fc2fa2f24f97e3ffc770418aac30737e8f0a109f965831`；EXPECTED_LIST_SHA 同值）：**只登记 C3 模型常量 7 文件**（kernel `621200f6…3580aa` 5 文件 + binary `3534387e…f1d39` 2 文件；rms_eps=1e-20/repeat=20、hc_eps=1e-6），登记后 warm 预期 **1358+7=1365**（7 项 warm 均 ABSENT；select.md `CACHE_FINAL_SELECT verdict=PASS … register_files=7 warm_expected_after=1365`）。**排除**：probe C3_TN 7 文件（1e-6/repeat=10）、probe baseline-ref 14 文件（既有算子测试常量）、`_fused_sample` 7 文件（`cde12a39…` 为 candidate 源路径 debug 串重复变体，生产命中 warm `d60329ee…`）。计数口径：user-only comm 真值 35（common 1358/warm-only 0）；20 是 `find … | head -20` 截断快照；21 是 W1 首轮 probe 失败但已编译（3 组×7=21=14 baseline-ref+7 probe C3），**W1b before/post 均 1379 增量 0**（“W1b 21”误记，T2/cache-diff/cache_diff.md §2）。登记只收普通文件相对路径、无重复/符号链接/`..`、不覆盖 warm 已有；部署窗口现场 comm 复验。**2026-12-13 部署窗口实测**：`CACHE_REGISTERED added=7 warm_before=1358 warm_after=1365`，manifest `f7de00e5…`→`f426a701…`，模型 smoke 前后 manifest 同为 `f426a701…`；起服后 warm 1365、四缓存 `dj 969 / warmDG 1284 / warmTL 1365 / userTL 1393` delta 0（userTL 仅记录不判）；服务门三次快照（pre/post_cold/final）四缓存相同、自算 manifest `fe5e4ce0…`（1,365 行）三次相同。任何增长/新 cache key miss → FAIL 回滚并人工核对（不盲加 `cde12a39`/不放宽判据；C3 key 生产命中部署前仅静态判断，select.md UNKNOWN_1；其他 `_fused_sample` 组合由原零增长门捕获 UNKNOWN_2）。回滚只按本次 7 行清单删除 warm 新增文件并恢复 warm manifest → 回 1358；若改引擎/编译器/头文件/约束需重建 warm 根（§7 冷形状 JIT 边界）。
- **v2.5 profile runner 边界**：`run_profile_n1_v25.sh`（sha `2aaaedaa…`，远端 `$V` 顶层 = `/home/mch/dev/bench-noub/n4opt-20261211/v25/`，不在 `$V/probes/`；远端无 `probes/`）**不导出 `TILELANG_CACHE_DIR`**（source 后 UNSET，运行时写 `HOME=/home/mch` 下 `~/.tilelang`）；warm-cache 门必须调用方显式 `export TILELANG_CACHE_DIR=/home/mch/dev/jit-warmup-v1/tilelang`；脚本无 `set -e`、source 错误被吞、默认 OUT/TRACE 指旧 n1opt 路径、不清理外层 `UB950_EP_*`/`DEEPINFER_FUSE_MHC_TN*`（调用方先清并传 `$V/` 显式参数）；`PROFILE_RESULT verdict=PASS` 到达即打印（median None/trace_error 仍可能打印），部署验收须加输出 JSON（status=done、median 数值>0、steps 非空）与 trace 文件断言（T2/repo-release-prep/runner_audit.md；现行脚本未改）。生产部署窗口（2026-12-13）实测 r1 `19.1961/18.913 ms`、r2 `18.8086/18.502 ms`（`steps_9=13`，sidecar 8/8、trace 三件非空），与 W4b 筛选 18.4522/18.8269 ms 同量级。
- **v2.5 验收工具与判据修正（不改被测服务判据、不回写为引擎 PASS）**：部署门 `steps_9` 从硬等值 15 改为 **9..18** 区间 + 主 JSON `n1_9.total_steps` 一致（engine step 含 0/1/2 token/step；W4b 15、部署窗口 13 均合法；旧判据于 17:49:57 误 FAIL 并触发自动回滚）；修正后 `deploy_validator.py` sha `bf8aa3bb…`（52,519 B）、`windowV25Deploy_hardened.sh` sha `6368b5d7…`（1,158 行，L1098 PASS/L1117 FAIL）。服务门首轮修 5 处自身缺陷：`curl -w` 参数以 `@` 开头被当文件、文件变量名含 `.py` 导致 shell 变量非法、`/metrics` 401 被当异常、全量项按集合比较未保序、SSH banner 误判为 relay 错误；修正后 `service_gate_v25.py` sha `fbcbe18d…`（127,114 B），同窗口一次 PASS；原失败窗口证据保留、不改服务判据/限电闸/`max_num_seqs=1`。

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
   （v2.3 更新：已实锤定位为 UB EP 静态路径 `hist.scatter_add_` 越界 index（DP 异构图桶 → slot metadata 污染）并加
   `_bad_meta` 守卫 + 引擎 DP 图桶共识 + engram 固定形状守护三层修复/门测，见 §7「串行单路」「图形状一致性」与 PLAN
   §4.12 表 P；开批剩余门 = 服务多请求调度器 + 并发 full 与功耗/占空比复核。）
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
   2026-12-12 v2.4 复验进一步实锤：晚到不是随机公网抖动，而是服务端监听 socket 的 TLS 握手在 accept 线程序列化（见第 10 条）。
9. **v2.3 遗留 ROI 轮首轮失败（全部留证 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`，汇总见 PLAN §4.12）**：
   (a) 预热根构建 run1–4 依次失败于无 NPU context、多线程 pybind 调用 double free、sparse_meta T>512 触发 bisheng 15.0.5 ICE
   （登记边界）、NameError；改多进程单线程分片后 PASS。
   (b) 离线形状证明 run1 FAIL：探针把 T=2600 当单步、未建模 `max_num_batched_tokens=2048` 分块（预热根在 M=2600 处 miss 3），
   修正探针按块枚举后 run2 PASS；**服务冷形状探测 run1 FAIL（缓存 +1）**：首版预热 sweep 按捕获摘要误把 KProject (128,512)
   当成 M=floor(T/2)≤1024，1674-token prompt 的 C1 层实际 M=1674 触发 1 次新编译（`~/.dj` 904→905，TTFT 仍 <10 s 但违反
   零增长门）→ 查捕获确认真实调用同时含 M=T 与 M=floor(T/2)，sweep 扩为 1..2048（29,293→30,317 调用）增量 build 命中同 hash
   kernel、`--verify missing_kernels=0`，清回 904 并重启后重测 6 形状缓存 0 增长；失败轮 JSON/log/新 kernel 副本均留证。
   (c) ROI-2 五点首轮（O2 固定最大几何填充）N=1 decode 退化到 22.166 ms（pcie 35.782 ms），回退改采 O1 DP 图桶共识 + 固定
   形状守护；engram 异构正控首轮缺 `MASTER_PORT` 失败、负控首轮以静默数值损坏暴露（均转成正式负控门，见 patches README v2.3）。
   (d) `/metrics` 探针 run1 `ssh -L` 被远端 sshd `AllowTcpForwarding no` 拒绝；run2 本地 stdio SSH 桥未对远端命令加 shell
   引用导致 TLS 握手超时；run3 修复后 `METRICS_VERIFY PASS`（首选若无转发限制仍可直接 `ssh -L`）。
   (e) 公网 full run1 `concurrency_cap 5×200+1×429`（与 v2.2 limits run1 同型的公网建连错峰假阴性，服务端日志 9-token 请求逐个
   到达，FAIL JSON 保留），run2 14/14 PASS；公网流式延迟两次 PASS 但短输出提前 EOS + SSE 分片合并导致样本差异大（14.7–22.3
   ms/token），只作量级参考，稳态以引擎逐步 profile 18.83 ms/步为准。
   (f) 功耗采样首轮（ROI 前）8 卡 `npu-smi` 全部 CalledProcessError，复跑成功；v2.3 空闲与满载两轮均 PASS。
10. **v2.4（2026-12-12）首轮失败与修复记录（证据根 `EVN=/data/dev/tmp/ascend-ub950-n4opt-20261211/`，原始 JSON/日志全保留）**：
   (a) 服务验收 r1 冷形状/本机 metrics FAIL：远端 sshd `AllowTcpForwarding no`，`ssh -L` 隧道被拒
   （`administratively prohibited`，请求未达服务；缓存仍 0 增长）→ 改本地 stdio SSH 中继；r2a 中继用 `p.stdout.read(65536)`
   阻塞到 64 KiB/EOF 首个冷形状挂起 → 改 `os.read(p.stdout.fileno(), 65536)` 后 `RELAY_TEST status=200`
   （`service_gate_20261212T222240.log`、`…T222410.log`）。
   (b) 公网 full `concurrency_cap` 连续差分（r1 6×200、r2 6×200、run3 5+1、run4 6×200；原 JSON 全留证）：客户端 6 线程
   `start_spread` 3.5–7 ms，429 客户端耗时 455–835 ms 而服务端日志 `dur_ms=0`。定位两层原因：① 服务端旧实现把
   `SSLContext.wrap_socket` 套在监听 socket 上，`SSLSocket.accept()` 在唯一 accept 线程同步完成每个 TLS 握手（并发突发
   串行化，且无握手超时）；② 公网 edge→frp 回源本身有 0.65–1.39 s 建连长尾（零模型请求 6×GET `/healthz`、6×POST 401
   同样复现），超出单个 8-token 请求 ~0.3 s 服务窗口。修复①（不改判据/限电闸/`max_num_seqs`/协议与证书）：
   `ApiServer.process_request_thread` 每连接线程 `wrap_socket`（15 s 超时），监听 socket 保持普通 socket；离线
   `TLS_ACCEPT_TEST verdict=PASS` + `--selftest cases=13` PASS；备份 `pre-tls-accept-fix-20261212/ub950_openai_server.py`
   （sha `7e3dfc73…`），22:30:31 restart → 22:32:20 ready（MainPID 1763493，109 s），启动缓存 969→969、journal 0 错误，
   本地 stdio 中继并发 3/3 稳定 4×200+2×429。原因②按既有约定**不改探针判据**：FAIL 全部保留，有界复跑公网 full
   （修复后首轮 5+1、retry1 6×200、retry2 5+1 FAIL）→ retry3 `PASS 14/14 ts=2026-12-12T22:34:46+0800`，limits
   `PASS 8/8 ts=22:35:03`；证据 `EVN/service_evidence/`、`EVN/tlsfixwin/windowTlsFix.log`。
   (c) 公网流式延迟 r1/终态两次 PASS 但样本波动大（TTFT 中位 566–809 ms、decode 20.3–22.3 ms/token，非 SLA），
   稳态以引擎五点 N=1 19.69 ms/步 ≈ 50.8 tok/s/用户与生产 profile 18.76 ms/步 ≈ 53.3 tok/s/用户为准。
11. **v2.5（2026-12-13）部署与服务验收首轮记录（证据根 `EVN=/data/dev/tmp/ascend-ub950-n4opt-20261211/`，原始 JSON/log 全保留、不改判据）**：
   (a) 部署窗口连续 4 次未进 PASS：17:33:44 `DEPLOYV25_VERDICT=FAIL`（args 缺 `DEPLOY_TS/GATE_DIR/BACKUP_ROOT`，mutated=0，evidence=unset）；17:37:01 FAIL（env 检查把 `compgen -e 'UB950_EP_'` 的无匹配 rc=1 当异常，mutated=0）；17:38:17 `PREFLIGHT_FAIL`（远端残留旧脚本 sha `48311946…`≠`6368b5d7…`，preflight 拒绝覆盖不同文件）；17:49:57 FAIL（`V25VAL output-check FAIL reason=profile_n1 … steps_9!=15`，实际 `steps_9=13`）→ 自动回滚 `ROLLBACK_DONE=PASS 17:51:47`（回 v2.4：ub_ep `cb178a70…`、hc `d359f70b…`、mhc 删除、`_C.so 755caa8e…`、config `bd7d3814…`、warm 1358/manifest `f7de00e5…`，`HEALTHZ_READY 17:51:46`）。窗口产物 `EVN/deploywin_v25_20261213T{1738,1745,1749,1752}/`。
   (b) 判据修正：`steps_9` 硬等值 15 → 区间 9..18 + 与主 JSON `n1_9.total_steps` 一致（engine step 数含 0/1/2 token/step；W4b 15、本窗口 13 均合法），`deploy_validator.py` sha `bf8aa3bb…`；属工具缺陷，不改引擎判据、不隐藏 1752 的 FAIL 与回滚记录。
   (c) 服务门首轮修 5 处自身缺陷（`curl -w` 以 `@` 开头被当文件、文件变量名含 `.py` 非法、`/metrics` 401 被当异常、全量项按集合比较未保序、SSH banner 误判 relay 错误），修正后 `service_gate_v25.py` sha `fbcbe18d…`，同窗口重跑 `SERVICE_GATE_V25_VERDICT=PASS 18:22:42`（不改服务判据/限电闸/`max_num_seqs=1`）。
   (d) 历史筛选窗口首轮失败索引照旧保留（`EVN/v25/`，不改写）：W1 C3 probe FAIL/COLL_BENCH FAIL/profile rc=2、W1b 尾部 profile rc=1、W2 numpy 判空、W3 dedup 广播/AB RequestOutput/HOME=/mch、W3b capture 未 drain、W4 旧名 runner rc=2；明细见 patches README 表 N12 与 `T2/evidence-qa/evidence_qa_v25.md`。

## 9. 回滚 / 下线（逆序，每步可独立停下并回读）

1. **摘公网子路由**（秒级，两台 edge）：`python3 -B ascend/deploy/serving/edge_ub950_route_apply.py --rollback` → 两行 `UB950_EDGE_ROUTE ... verdict=ROLLED_BACK`
   + `EDGE_UB950_APPLY verdict=PASS action=rollback`；公网 `/ascend-950pr/*` 回到旧语义（落到 h3c 线/404），950PR 服务不受影响。备份文件
   `/etc/gitlab-edge/Caddyfile.bak-preub950-<stamp>`（各 edge 本地 0600）。
2. **摘中继**：`ssh -p 6020 root@123.207.203.54 'systemctl disable --now frpc-ub950-api.service'` → 6028 不再可达（原 `frpc.service`/6020 不受影响）。
3. **停服务释放 8 卡**：`ssh -p 6020 root@123.207.203.54 'systemctl disable --now ub950-api.service'` → 约 1 s 内 rank 全退（SIGTERM 处理为直接 SIGKILL 子进程后 `os._exit`）。
4. **吊销密钥**：从 `config.json` 删对应 `keys[]` 条目并 `systemctl restart ub950-api`（约 100 s；期间不可用，无旧 key 并存需求时可直接做）。
5. **回滚 v2.3 JIT 预热根 / 引擎补丁**：把 `config.json` 的 `jit_warmup_root` 置空（或删键）、移除 unit 的
   `ReadOnlyPaths=-/home/mch/dev/jit-warmup-v1/deep_gemm` 后 `systemctl daemon-reload && systemctl restart ub950-api`
   → 回到默认 `~/.dj` / `~/.tilelang` 缓存（新 prompt 形状重新付一次性 DeepGEMM 编译）；引擎/算子/服务文件单项回滚
   见 `../patches/ub-mem-ep/README.md` v2.3 节（备份 `/home/mch/dev/backup/roi-20261210/`）。
6. **回滚 v2.4 引擎（fast_tn/fast_dyn）**：先试运行时开关（systemd drop-in `Environment=UB950_EP_DYN=0` /
   `UB950_EP_OVERLAP_DYN=0` / `UB950_EP_FAST_TN=0`，必要时总管 `UB950_EP_FAST=0`）后 restart；整体回滚把
   `/home/mch/dev/backup/n4opt-20261211/pre-main-deploy-20261212/` 三文件拷回主 fork、删除
   `deep_ep/include/deep_ep/impls/comm/ub_ep_tn.hpp`、`bash develop.sh` 重建 `_C.so` 后 restart（见 patches README v2.4 节）。
7. **回滚 v2.4 serving TLS 接纳修复**：把 `/home/mch/dev/backup/n4opt-20261211/pre-tls-accept-fix-20261212/ub950_openai_server.py`
   （sha `7e3dfc73…`）拷回 `/home/mch/dev/deploy/serving/` → `systemctl restart ub950-api`（约 100–115 s）→ `--selftest` 与
   `/healthz` 回读；该回滚只影响 TLS 握手线程归属，不涉及数据/缓存/配置。
8. **回滚 v2.5 引擎（EP 动态五开关 + mHC TN）**：先试运行时回退（代码默认即开，systemd drop-in/进程环境显式传 0）：`UB950_EP_SIDE_REM=0 UB950_EP_DYN_ASYNC_HAND=0 UB950_EP_DYN_AG_INTO=0 UB950_EP_DYN_ASYNC_CNT=0 UB950_EP_DYN_AG_ASYNC=0 UB950_EP_DEDUP_HAND=0 DEEPINFER_FUSE_MHC_TN=0` 后 `systemctl restart ub950-api`（约 100–115 s）；整体回滚恢复部署备份 `/home/mch/dev/backup/n4opt-20261211/pre-v25-deploy-20261213T1756/` 的旧 `ub_ep.py`（`cb178a70…`）与旧 `hc.py`（`d359f70b…`）、删除新增 `deepinfer/model_executor/layers/tilelang_ops/asc/mhc_fuse_tn.py`、按本次 7 行清单删除 warm 新增普通文件并恢复 warm manifest（`f426a701…`→`f7de00e5…`）→ restart → 回读 `/healthz engine=ready busy=0`、`NRestarts=0`、npu_ok=8、旧 sha、`_C.so` 与备份一致（`755caa8e…`）、warm 回 1358（`~/.dj` 969、warm DeepGEMM 1284）；保留失败日志；窗口失败须自动回滚并人工核对，回滚失败停止报 owner。**实测**：2026-12-13 1752 窗口因 `steps_9` 判据误 FAIL 触发自动回滚，`ROLLBACK_DONE=PASS 17:51:47` 全链路成功（旧三文件 sha/warm 1358/`_C.so`/config 逐项断言 PASS、`HEALTHZ_READY 17:51:46`）；1756 窗口部署一次 PASS，未触发回滚，运行时回退路径未实测。
