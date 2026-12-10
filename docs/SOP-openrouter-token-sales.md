# SOP：OpenRouter 供应商路径（卖 token）——上线、验证、限电与回滚

> **2026-12-10 更新（现读）**：现行主推售卖入口已改为 **昇腾 950PR 线**（`https://api.ai4everyone.top/ascend-950pr/v1`，独立密钥
> `/home/mch2/.passwd_openrouter_provider_key_950pr`，公网 full 14/14 PASS），接入单见 [`openrouter-950pr-provider.md`](openrouter-950pr-provider.md)，
> 部署与回滚见 [`ascend/deploy/serving/README.md`](../ascend/deploy/serving/README.md)。本文件的 h3c / K8s RTX PRO 4500 线（Base URL `https://api.ai4everyone.top/v1`）
> 入口配置仍保留在 edge 站点块里，但 2026-12-10 09:10–09:49 +08 现读根路径 `/healthz`、`/v1/models` 均返回 503（无健康上游，h3c 线未在服务），
> 在恢复并由 owner 确认前不要作为可用端点提交给 OpenRouter；下文 h3c 线的内容保留作历史台账与该线恢复时的操作手册。

- **适用对象**：h3c K8s 线上的 `v41f-flash-openai`（served model `deepseek-v4.1-flash`）经公网网关 `api.ai4everyone.top` 以供应商身份接入 OpenRouter 出售 token。
- **首版**：2026-12-09（+08）。部署件在 [`openrouter/`](../openrouter/README.md) 与 [`k8s/tools/llm_gateway.py`](../k8s/tools/llm_gateway.py)；执行台账在 [`docs/PLAN-20261208-consolidation-and-k8s-deploy.md`](PLAN-20261208-consolidation-and-k8s-deploy.md) §9。
- **owner 指令原文（本 SOP 的授权边界）**：①「我只是希望把这个路径走通测试，严格限制耗电」；②「只能做极简测试，严格控制GPU功率」；③「要把在OpenRouter上卖token的流程做成SOP提交推送，并且在…deepseek-flash/index.html上简要描述」。

## 表 1：三条硬约束（贯穿全流程，优先于其它章节）

| # | 约束 | 落地做法（口径） |
|---|---|---|
| 1 | **性能测试冻结** | 不做压测 / 并发档 / 长上下文档 / 复测；性能中间结果不发布、不进本仓与公开页。任何"验证"不得以打流量的方式进行 |
| 2 | **极简测试、严格控制 GPU 功率** | 验收只发有界极小请求（本 SOP 全流程共 **2 个** 8-token 模型请求，实测各返回 `completion_tokens=2`、约 0.6 s）；其余探针全部不经 GPU（`/healthz` 只探上游 `/health`，其余为 404/401 拦截验证）。原因：该模型每个 token 都由 24 张在用 GPU 协同计算（TP24/EP24），**有流量即 24 卡高功耗**；压测期间曾致机柜超电 |
| 3 | **新公网入口 = 生产变更** | 执行前须有 owner 明确授权；每步带回滚锚点与判定行；变更窗口做 canary（每台 edge 重启前后探共存站点） |

- 执行身份：统一在 hadoop6 上以 `infra` 身份驱动（`sudo -n -u infra …`）；到节点 / edge 用 `infra` SSH key（`/home/infra/.ssh/id_ed25519`）；edge 上 root 动作经远端 `sudo -n`。
- 凭据纪律：provider key 明文只在 `/home/mch2/.passwd_openrouter_provider_key`（0600，属主 mch2，55 字符）；四节点配置只存其 sha256；临时请求头文件 0600、用完即删；key 不进 argv / 日志 / 仓库 / 聊天。

## 表 2：一页速览

| 项 | 值（口径：2026-12-09 11:52 +08 现读） |
|---|---|
| OpenAI-compatible base URL | `https://api.ai4everyone.top/v1` |
| Models API URL | `https://api.ai4everyone.top/v1/models`（匿名 200；实时透传上游并改写上下文标注） |
| 暴露路由 | `GET /v1/models`、`GET /healthz`（匿名）；`POST /v1/chat/completions`（`Authorization: Bearer <key>`）；其余一律 404 |
| 严格限电参数 | 并发 **1**；单请求输出 ≤**512** token；请求体 ≤**128 KiB**；任意 300 s 滑窗内处理时间占比 ≤**20%**（≈60 s）；429 带 `Retry-After: 30` |
| 能力与对外口径 | 上下文标 **32768**（服务端上限 131072，不对外放开）；输出上限 512；流式支持；**工具调用与 JSON 约束解码已于 2026-12-09 功能验证通过**（§2 F；6/6 用例，经公网网关、6 个极小请求）；并行多工具调用、`json_object` / 正则约束、`tool_choice=required / none` **未验证不声明** |
| 证书 | Let's Encrypt，`CN=api.ai4everyone.top`（SAN 仅此一名），到期 2027-03-09；两台 edge `/opt/docs-site/runtime/tls/api.{crt,key}` 字节一致（crt `f469ac3cc125` / key `697bc8ca5d92`，sha256 前 12 位） |
| DNS | `api.ai4everyone.top A 43.135.70.136` TTL 600，DNSPod RecordId `2477170066` |
| edge 站点块 | `api.ai4everyone.top:{$EDGE_PORT:18445}`（`bind 127.0.0.1`，`tls` 自有证书，`request_body max 1MB`，`reverse_proxy` 四网关 `192.168.1.190–193:30080`，`lb_policy first` + 主动健康检查 `/healthz`，`flush_interval -1`）；站点块 202 → 203 |
| 验收判定行 | `OPENROUTER_PUBLIC_VERIFY ts=2026-12-09T11:52:03+0800 host=api.ai4everyone.top pinned_ip=43.135.70.136 verdict=PASS items=14 failed=0 info=2` |
| 回滚 | 见 §7（edge 块 `--rollback` → DNSPod 删记录 → 停网关 → 删证书；逆序、每步可停） |

## §1 架构与信任边界

```
client ──DNS A 43.135.70.136──▶ :443 (公网入口, frps2 隧道)
   └─▶ edge 127.0.0.1:18445  [gitlab-edge Caddy：SNI 站点块 api.ai4everyone.top，TLS 在此终止]
          └─reverse_proxy (lb_policy first + health_uri /healthz, 10s/3s, fail_duration 15s)─▶ 192.168.1.190–193:30080
                └─▶ llm-gateway.service (h3c0–h3c3, systemd, User=infra) ──▶ ClusterIP v41f-flash-openai:8082 ─▶ leader Pod :30000
```

- **网关是唯一的对外进程**。它只认三条路由（表 2），不代理上游诊断端点（`/get_server_info`、`/metrics`、`/server_info`、`/health` 实测全部 404）；剥掉 OpenRouter 内部字段（`provider`/`transforms`/`models`/`route`/`plugins`）；把 `model` 改写为 `deepseek-v4.1-flash`。
- **上游服务本体（LeaderWorkerSet / Service / Pod / 权重）不在本 SOP 变更范围内**；停服见 `k8s/RUNBOOK-restore.md` §7（需 owner 另批）。
- 网关与上游的取舍：上游是单组四节点 TP24，丢任一节点即停（HA UNMET）；网关和 Caddy 只提供进程级故障切换，救不了上游。

## §2 步骤 A→E（顺序固定；时间与判定行为 2026-12-09 实测）

### A. 网关部署到 h3c0–h3c3（≈11:40，先做：它是 C 的健康检查对象）

```bash
cd /data/dev/deepseek_infer && python3 -B k8s/tools/llm_gateway.py --selftest      # → LLM_GATEWAY_SELFTEST verdict=PASS checks=3 failed=0
# 生成线上 config.json：以 openrouter/config.example.json 为模板，把 keys[0].sha256 占位替换为
#   printf %s "$(cat /home/mch2/.passwd_openrouter_provider_key)" | sha256sum | cut -d' ' -f1
# 存为 llm_gateway.config.json（勿打印进日志；落节点路径 /opt/llm-gateway/config.json，0640 root:infra）
for n in h3c0 h3c1 h3c2 h3c3; do
  A() { sudo -n -u infra ssh -o BatchMode=yes -i /home/infra/.ssh/id_ed25519 infra@$n "$@"; }
  A 'cat > /tmp/llm_gateway.py.new'                    < k8s/tools/llm_gateway.py
  A 'cat > /tmp/llm_gateway.config.json.new'           < llm_gateway.config.json
  A 'cat > /tmp/llm-gateway.service.new'               < openrouter/llm-gateway.service
  A 'sudo -n install -d -m 755 -o root -g root /opt/llm-gateway &&
     sudo -n install -m 644 -o root -g root /tmp/llm_gateway.py.new /opt/llm-gateway/llm_gateway.py &&
     sudo -n install -m 640 -o root -g infra /tmp/llm_gateway.config.json.new /opt/llm-gateway/config.json &&
     sudo -n install -m 644 -o root -g root /tmp/llm-gateway.service.new /etc/systemd/system/llm-gateway.service &&
     sudo -n systemctl daemon-reload && sudo -n systemctl enable --now llm-gateway &&
     rm -f /tmp/llm_gateway.py.new /tmp/llm_gateway.config.json.new /tmp/llm-gateway.service.new;
     printf "%s svc=%s health=%s\n" "$(cat /etc/hostname)" "$(systemctl is-active llm-gateway)" "$(curl -sS -m 8 http://127.0.0.1:30080/healthz)"'
done
```

- **判定行（实测）**：四节点均 `svc=active`、`health={"ok": true, "gateway": "llmgw/1", …}`；三方哈希节点与本地一致：gateway `8974953d5fa2ab19` / config `7a460a5b0dd3a926` / unit `5ab04e1ffa81e432`（sha256 前 16 位）。
- **C 之前的前置门（实测）**：两台 edge 各 `curl -sS -m 6 -o /dev/null -w '%{http_code}' http://192.168.1.19{0..3}:30080/healthz` → 全部 `200`（8/8），且 `/v1/models` 返回含 `deepseek-v4.1-flash`。
- **回滚**：四节点 `systemctl disable --now llm-gateway && rm -rf /opt/llm-gateway /etc/systemd/system/llm-gateway.service && systemctl daemon-reload`；判据 `systemctl is-active llm-gateway` = `inactive`、`:30080` 无监听。网关无状态，重启/回滚不涉及 K8s 对象。

### B. 签证书 `api.ai4everyone.top`（≈11:42:36–11:44:43，工具自报耗时 127.5 s；先于 C）

工具是 infra 仓 `ops/dsh/r640-cert-install.py`（acme.sh `dns_tencent`，DNS-01，CA 钉 Let's Encrypt，`--dnssleep 90`）。用 `infra` 仓 `origin/master` 版本（实测 sha256 前 16 位 `9f54924877375dc1`）；在 .183 上以 root 跑，`NO_RESTART=1` 表示**只装证书、不重启服务**（把重启集中到 C 一次）：

```bash
A64() { sudo -n -u infra ssh -o BatchMode=yes -i /home/infra/.ssh/id_ed25519 "$@"; }
sudo -n -u infra git -C /data/dev/infra show origin/master:ops/dsh/r640-cert-install.py | A64 infra@192.168.1.183 'cat > /tmp/r640-cert-install-20261209.py && chmod 644 /tmp/r640-cert-install-20261209.py'
A64 infra@192.168.1.183 'sudo -n flock /var/lock/dsh-acme.lock env NO_RESTART=1 python3 /tmp/r640-cert-install-20261209.py --peers 192.168.1.184 --dnssleep 90 --json-out /tmp/r640-cert-api-20261209.json api.ai4everyone.top'
```

- **判定行（实测）**：`R640_CERT_OK installed=1 skipped=0 failed=0 peers=192.168.1.184`；`subject=CN = api.ai4everyone.top`、`SAN=DNS:api.ai4everyone.top`、`notAfter=Mar 9 02:46:07 2027 GMT`、issuer `Let's Encrypt YE2`；落盘 `/opt/docs-site/runtime/tls/api.crt`（0644 docsweb，4825 B）与 `api.key`（0600 docsweb，227 B），两台 edge `sha256` 一致。
- **顺序原因**：Caddyfile 引用了未落地的证书会让 Caddy 起不来、全站 443 失联（2026-09-08 事故记录见 `ops/devha5-container/registry-enable/edge-registry-site.caddy`）→ 必须先 B 后 C，且 C 的工具在 `validate` 失败时不重启、直接还原。
- **回滚**：C 摘块之后删 `tls/api.*`（两台）；acme.sh 的续期/部署脚本（本次为 .183 `/root/deploy-api-cert.sh`）按需清理。**有站点块引用时不得删证书文件。**

### C. 两台 edge 原地插入站点块（11:46:15–11:46:28；工具自带备份、缩水闸、validate、canary、自动还原）

前置事实：线上 `/etc/gitlab-edge/Caddyfile`（改前 4963 行，sha256 前 16 位 `68b08070008d65c7`）与 infra 仓 `ops/gitlab-ha/edge/Caddyfile` 副本（4426 行）**已漂移**（历史存量，非本次造成）→ **禁止**用 `06-edge-public.sh --install` 从仓内副本整装（会一次抹掉线上 537 行）；改用 [`openrouter/edge/`](../openrouter/edge) 的原地插入器。

```bash
R=/hf3fs-jd/data/tmp/k8s-repair-20261010/s1/openrouter-20261209        # infra 可写证据根（驱动与安装器副本落这里）
cd /data/dev/deepseek_infer
sudo -n -u infra install -m 644 openrouter/edge/remote_edge_block_install.py openrouter/edge/edge_openrouter_block_apply.py $R/
sudo -n -u infra python3 -B $R/edge_openrouter_block_apply.py          # 先 .183 后 .184；后者失败自动 --rollback 前者
```

- 安装器行为（`remote_edge_block_install.py`，edge 上 root）：读原文 → 已有标记则 `verdict=ALREADY`（幂等）→ 备份 `Caddyfile.bak-preopenrouter-<stamp>`（0600）→ 追加站点块 → **缩水闸**（站点块正则计数必须恰好 +1，否则 FAIL 不写）→ `/usr/local/bin/caddy-edge validate --config /etc/gitlab-edge/Caddyfile --envfile /opt/docs-site/runtime/caddy.env`（失败：还原、**不重启**）→ `systemctl restart gitlab-edge` → 等待 `active` → 探针（docs / gitlab / dsh-alpha-mch 三个共存站点 + 本站 `/healthz`）；任一探针失败：还原备份、再次重启、回探。
- **判定行（实测，两台同形）**：`OPENROUTER_EDGE_BLOCK host=r640-63 verdict=PASS action=inserted blocks_before=202 blocks_after=203 unit=active probes=docs=401,gitlab=200,dsh-alpha-mch=401,api=200 backup=Caddyfile.bak-preopenrouter-20261209T114615`；总 `EDGE_APPLY verdict=PASS edges=2 stamp=20261209T114615`。事后回读：两台 Caddyfile 同为 4986 行、sha256 前 16 位 `f8abdf385d2eb85c`、`gitlab-edge active`、各 1 份备份。
- **已知影响面**：每次 `restart gitlab-edge` 会让当时全部 202 个站点有一次约 1–3 s 的握手抖动；两台各重启一次（先 .183 后 .184）。
- **回滚（每台）**：`A64 infra@<edge> 'sudo -n python3 /tmp/openrouter_edge_block_install.py --rollback'`（不带参数 = 恢复最新备份）→ 判定 `OPENROUTER_EDGE_BLOCK host=… verdict=ROLLED_BACK … unit=active probes=…`；Caddyfile 回到备份字节（本次备前为 `68b08070008d65c7`）。
- 仓内副本 `ops/gitlab-ha/edge/Caddyfile` 的 537 行漂移收敛不在本 SOP 内（属 infra 仓另案）。

### D. DNSPod A 记录（11:47:00–11:47:03）

工具是 infra 仓 `origin/master` 的 `ops/dsh/subdomain-dns-add-r640.py`（默认 `--value 43.135.70.136 --ttl 600`；幂等、缺省 dry-run、写后 `DescribeRecordList` 复读）。注意 `/data/dev/infra` 工作树里的同名文件是旧版（sha 不同），要用 `git archive origin/master` 取件：

```bash
R=/hf3fs-jd/data/tmp/k8s-repair-20261010/s1/openrouter-20261209
sudo -n -u infra mkdir -p $R/repo $R/dns
sudo -n -u infra git -C /data/dev/infra archive -o $R/repo/src.tar origin/master ops/dsh/subdomain-dns-add-r640.py ops/tencent-cloud/tc_api.py
sudo -n -u infra tar -xf $R/repo/src.tar -C $R/repo && sudo -n -u infra rm -f $R/repo/src.tar
sudo -n -u infra python3 -B $R/repo/ops/dsh/subdomain-dns-add-r640.py --domains api.ai4everyone.top --evidence-dir $R/dns           # dry-run
sudo -n -u infra python3 -B $R/repo/ops/dsh/subdomain-dns-add-r640.py --domains api.ai4everyone.top --evidence-dir $R/dns --apply   # 真写
```

- **判定行（实测）**：dry-run `SUBDOMAIN_DNS_ADD_OK added=1 existing=0 failed=0 value=43.135.70.136 mode=dry-run`；apply `[CREATE] api.ai4everyone.top A 43.135.70.136 ttl=600 line=默认 (RecordId=2477170066)`、`RECHECK ok=1 mismatch=0`、`SUBDOMAIN_DNS_ADD_OK added=1 existing=0 failed=0 value=43.135.70.136 mode=apply`。重复执行会走 `SKIP`（同值幂等）；同子域异值默认拒绝（需 `--update`）。
- `[WARN] 日志目录不可写，只打 stdout`：缺省 log-dir（`/hf3fs-jd/data/tmp/subdomain-dns-add-r640/logs`）不可写时回退 stdout，不影响判定；留证以 `--evidence-dir` 的 DNSPod dump（`dnspod-ai4everyone.top-{before,after}-<ts>.json`）为准。
- **回滚**：DNSPod 删除 `RecordId 2477170066`（同凭据链 `DescribeRecordList` 复核不存在）。

### E. 公网回读（11:52:03 PASS）

```bash
python3 -B /data/dev/deepseek_infer/openrouter/public_verify.py      # 以密钥文件属主（mch2）身份运行；落 public_verify.result-<ts>.json
```

- 判定口径：`dns_public_resolvers` = 114 / 8.8.8.8 / 223.5.5.5 三家全 ok；`dns_public_doh` = 阿里 / Cloudflare / DNSPod 三家 DoH 至少一家 ok；其余 12 项全部 `--resolve api.ai4everyone.top:443:43.135.70.136` 固定 A 值直连公网入口（TLS `verify_return_error`、models、4 个端点 404、无密钥 401、带密钥非流式 + 流式各 1 个 8-token 请求、3 个共存站点 canary）。
- **判定行（实测）**：`OPENROUTER_PUBLIC_VERIFY ts=2026-12-09T11:52:03+0800 host=api.ai4everyone.top pinned_ip=43.135.70.136 verdict=PASS items=14 failed=0 info=2`（`tls_verify subject=CN = api.ai4everyone.top issuer=… Let's Encrypt, CN = YE2 verify=0`；`models_public http=200 ids=['deepseek-v4.1-flash'] ctx=[32768]`；`chat_key_200 http=200 t=0.56s content='4' completion_tokens=2`；`stream_key_200 http=200 t=0.59s bytes=1071 done=1`）。
- INFO 两项不参与判定：`hadoop6_sysresolver`、`hadoop6_plain_curl`（见失败留痕 §9 第 2 条；round3 时两者已恢复为 `A=43.135.70.136` / `http=200`）。
- 网关侧对照：四节点任一 `sudo -n journalctl -u llm-gateway -o cat | grep LLM_GW`，可见与上表逐项对应的 `path/status/outcome` 行（`get_server_info` 等 4 行 404、`auth_failed` 1 行、`status=200 outcome=ok` 2 行带 `key=openrouter-20261209`）。**没有更多模型请求。**

### F.（可选）能力验证：工具调用 + JSON 约束解码（2026-12-09 首跑 6/6 PASS）

```bash
# 离线自检（不发请求）：期望 OPENROUTER_FUNCTION_VERIFY_SELFTEST verdict=PASS cases=13 failed=0
python3 -B openrouter/function_verify.py --selftest
# 真实验证（以密钥文件属主 mch2 身份；6 个极小请求经公网网关、串行，脚本按网关占空比滑窗自动配速）
python3 -B openrouter/function_verify.py --evidence-dir /hf3fs-jd/data/tmp/deepseek-infer-20261209/openrouter
```

- **用例（6 个请求，输出上限合计 800 token）**：T1 非流式工具调用（`tool_choice=auto`，模型名用一级前缀别名）→ 结构化 `tool_calls` + `finish_reason=tool_calls`；T2 流式同题 → 增量拼装与非流式等价 + 结束标记；T3 把工具结果以 `role=tool` 回传 → 使用该结果的最终答复、不再发起调用；T4 `tool_choice` 以对象形式强制指定函数（配一个无关问题）→ 恰好调用被指定的函数；J1 / J2 `response_format=json_schema`（`strict` 小对象：字符串 + 枚举 + 带范围整数）非流式 / 流式 → 内容通过本地 schema 校验。
- **判定行（2026-12-09 14:12:50 +08 实测）**：`OPENROUTER_FUNCTION_VERIFY ts=2026-12-09T14:12:50+0800 host=api.ai4everyone.top verdict=PASS items=6 failed=0 model_requests=6 duty_waits=0 busy_seconds_total=26.1`；网关侧对照 6 条 `POST … status=200 outcome=ok`（`max_tokens` 160/160/128/160/96/96 与 `stream` 0/1/0/0/0/1 与用例一一对应，见收到请求那台的 `journalctl -u llm-gateway`）。
- **通过后可如实声明**：工具调用（非流式 / 流式 / 多轮 / 强制指定函数）与 JSON 约束解码（`json_schema` strict，非流式 / 流式）。**仍未验证、不要声明**：并行多工具调用（一次返回多个 `tool_calls`）、`response_format` 的 `json_object` 与正则模式、`tool_choice=required / none`。平台侧对这些未验证形态的接受阈值以其文档为准，我方未验证。
- **这是功能验证，不是性能测试**：只落「通过 / 不通过 + 响应结构」，不产生、不发布任何耗时 / 吞吐数字。脚本的占空比配速是网关准入规则的本地镜像（任意 300 s 滑窗内处理时间占比 < 20% 才发下一个请求）；真的收到 429 时按 `Retry-After` 等待后只重试一次并留痕。

## §3 OpenRouter 后台（owner 侧；本仓不代办、不代述其状态）

表 3：供应商表单填写值（字段名取自 OpenRouter「API and testing」表单）

| 表单字段 | 填什么 | 说明 |
|---|---|---|
| OpenAI-compatible base URL | `https://api.ai4everyone.top/v1` | 网关只代理 `POST /v1/chat/completions` 与 `GET /v1/models` |
| Regional base URLs | 留空 | 单区域（公网入口 → 本地 h3c 集群） |
| Models API URL | `https://api.ai4everyone.top/v1/models` | 平台会轮询它取模型清单；匿名可读、实时透传上游后改写上下文标注 |
| Benchmarks URL | 留空 | 属"发布性能文档"，在冻结令内不做 |
| API key | 从文件 `/home/mch2/.passwd_openrouter_provider_key` 复制粘贴（勿经聊天 / 工单 / 文档转手） | 线上只有其 sha256；轮换见 §5 |

给平台的模型事实（如实、保守）：模型 id `deepseek-v4.1-flash`（listing slug 由 OpenRouter 分配；网关的 `model_regex` 接受可选的一级前缀别名，如 OpenRouter 传入 `X/deepseek-v4.1-flash` 可直通，其余一律 `404 model_not_found`）；上下文 32768、输出上限 512 token；纯文本输入/输出；支持流式（SSE 逐块透传，含 `stream_options.include_usage`）；**工具调用（非流式 / 流式 / 多轮 / `tool_choice` 强制指定函数）与 JSON 约束解码（`response_format=json_schema` strict，非流式 / 流式）已于 2026-12-09 经公网网关功能验证通过（§2 F，6/6 用例），可以如实声明**；仍未验证、不要声明：并行多工具调用、`json_object` / 正则约束、`tool_choice=required / none`；单区域；单组非高可用。定价、KYB / 条款、数据政策与审核勾选项由 owner 在后台填写。

## §4 限电参数（"严格限制耗电"的机械落地）

表 4：网关限电参数（口径：`/opt/llm-gateway/config.json`；与 `openrouter/config.example.json` 同构）

| 参数 | 当前值 | 行为（口径） |
|---|---|---|
| `max_concurrent` | 1 | 进程级并发闸；第 2 路并发立即 `429 concurrency_cap`。edge 侧 `lb_policy first`：`.190` 健康时公网流量全部落在 h3c0，故障时依次切到 `.191/.192/.193`（各进程独立计数） |
| `max_output_tokens` | 512 | `max_tokens` / `max_completion_tokens` 缺省按 512 注入、超限钳到 512、非正整数 400 |
| `max_body_bytes` | 131072 | 超过即 `413`；Caddy 层另有 `request_body max_size 1MB` 粗闸 |
| `duty_cycle_max` / `duty_window_seconds` | 0.2 / 300 | 任意 300 s 滑窗内"有请求在处理"的时间（各请求区间并集与窗口的交叠之和 ÷ 窗口）≥20%（≈60 s）时，新请求 `429 duty_cycle_cap`；按请求到达瞬时代判定，非预约 |
| `retry_after_seconds` | 30 | 429 响应的 `Retry-After` |
| `advertised_max_model_len` | 32768 | 只改写 `/v1/models` 里对外可见的 `max_model_len`（上游真实上限 131072 不变） |
| `upstream_read_timeout` | 300 s | 单请求上游读超时上限 |

- 设计依据（定性）：每 token 由 24 卡协同 → 限制并发（峰值）、单请求输出（单次能耗）、占空比（持续满载时长）。**具体性能数字未发布（冻结），不写入本仓与公开页。**
- 修改流程：改 `openrouter/config.example.json` → 按 §2 A 重新生成线上 `config.json` → 四节点滚动 `sudo -n systemctl restart llm-gateway`（无状态；重启瞬间该节点 `/healthz` 失败会被 edge 主动健康检查摘除，`fail_duration 15s` 后自动回挂）。
- **未验证项（如实）**：并发闸 / 钳制的单元自检通过（`--selftest`），本地做过 1 个非流式 + 1 个流式 + 1 个坏模型名的小请求功能验证；**429 两道闸没有为了验证而对公网打过流量**（那正是要避免的耗电），首次真实触发以线上日志为准。

## §5 运维与轮换

- **访问日志**：`sudo -n journalctl -u llm-gateway -o cat | grep LLM_GW`（在收到请求的那个节点上）。字段只有 `ts / client / method / path / status / outcome / dur_ms / key / rid / stream / in_bytes / max_tokens`；**不含**正文、提示词、`Authorization`。`client` 对公网流量恒为 `127.0.0.1`（公网连接经 frpc 回环进入本机 Caddy），**当前无法按 IP 区分公网客户端**；`key=` 是 key id（非密钥）。token 计量与对账以 OpenRouter 后台为准。
- **健康探针**：`GET https://api.ai4everyone.top/healthz`（网关探上游 `/health`，2 s 超时；上游不通返回 503）。
- **密钥轮换**：`keys[]` 可同时放新旧两把（各带 `id`）：加新 key → 四节点滚动重启 → OpenRouter 后台换成新 key → 回读验活 → 删旧 key → 再滚动重启。应急吊销 = 删条目并滚动重启（约数秒）。
- **节点重装 / 配置漂移**：`/opt/llm-gateway` 与 `llm-gateway.service` 是四节点本地 systemd 单元（不在 K8s 清单里）；重装节点后按 §2 A 重跑（幂等），并核三方哈希（表 5）。
- **监控缺口（如实）**：未接 Prometheus；网关不提供 `/metrics`（上游 SGLang `/metrics` 为 404）。

## §6 边界与已知情况

- 上游单组四节点 TP24：丢任一节点即整组停；网关 / Caddy 只做进程级切换，救不了上游；上游不可用期间网关返回 `502 upstream_unavailable` 或透传上游 5xx。
- OpenRouter 收到 429 / 5xx 的处置（重试、降权、摘流）以其平台行为为准，我方未验证。
- 长上下文：对外只标 32768；更长输入即使被接受也会长时间占用唯一并发名额（受 `upstream_read_timeout 300 s` 约束）。
- **供电紧张时的正确动作是摘流量而不是只靠闸**：先做 §7 步 1（DNS）→ 步 2（edge 块）；两步之后公网不再可达，上游服务本体继续按原状态运行。
- 本入口是"路径做通测试"性质的受控入口，不构成 SLA 或售卖承诺。

## §7 回滚 / 下线（逆序，每步可独立停下）

表 5：回滚步骤、判据与影响（口径：本文档步骤的逆序；每步后回读）

| 步 | 动作 | 判据（回读） | 影响 |
|---|---|---|---|
| 1 | DNSPod 删除 `api.ai4everyone.top` A 记录（RecordId `2477170066`） | `DescribeRecordList` 无该记录；公共解析器 `none` | 新客户端很快不可达（受各家负缓存影响）；存量连接不受影响 |
| 2 | 两台 edge `remote_edge_block_install.py --rollback`（先 .184 后 .183，或按变更时相反顺序） | 每台 `verdict=ROLLED_BACK … unit=active probes=…`；Caddyfile 回到备份字节（本次备前 sha 前 16 位 `68b08070008d65c7`） | 每台一次约 1–3 s 握手抖动 |
| 3 | 四节点 `systemctl disable --now llm-gateway && rm -rf /opt/llm-gateway /etc/systemd/system/llm-gateway.service && systemctl daemon-reload` | `systemctl is-active llm-gateway`=inactive；`ss -ltn` 无 `:30080` | 无（无状态） |
| 4 | 确认步 2 已完成（无站点块引用）后，两台删 `/opt/docs-site/runtime/tls/api.{crt,key}`；按需清理 acme.sh 续期（.183 `/root/deploy-api-cert.sh`、`/root/.acme.sh/api.ai4everyone.top_ecc`） | 仅清理 | **顺序错了会让 Caddy 起不来**：引用未落地证书 → 全站 443 失联 |
| — | 上游服务本体 | 不在本 SOP 范围：`k8s/RUNBOOK-restore.md` §7（需 owner 另批） | — |

每一步 edge 动作之后都跑同一组 canary：`docs`=401、`gitlab`（`/users/sign_in`）=200、`dsh-alpha-mch`=401（匿名口径；与 §2 C 的探针集一致）。

## 表 6：部署件与哈希（运行时三方一致；sha256 前 16 位）

| 部署件 | 仓内路径 | sha256 | 落点与权限 |
|---|---|---|---|
| 网关 | `k8s/tools/llm_gateway.py` | `8974953d5fa2ab19` | 节点 `/opt/llm-gateway/llm_gateway.py`（0644 root） |
| systemd 单元 | `openrouter/llm-gateway.service` | `5ab04e1ffa81e432` | 节点 `/etc/systemd/system/llm-gateway.service` |
| 线上配置样例 | `openrouter/config.example.json` | （占位版；线上实例 `7a460a5b0dd3a926` 含真实 key 的 sha256，**不入库**） | 节点 `/opt/llm-gateway/config.json`（0640 root:infra） |
| edge 安装器 | `openrouter/edge/remote_edge_block_install.py` | `b8048230e5e34128` | edge `/tmp/openrouter_edge_block_install.py`（infra 写入、root 执行） |
| edge 驱动 | `openrouter/edge/edge_openrouter_block_apply.py` | `a9bac12915a79e06` | hadoop6 `$R/`（infra） |
| 公网回读 + 3 个请求体 | `openrouter/public_verify.py`、`body1-chat.json`、`body2-stream.json`、`body3-badmodel.json` | `04237d600dbcd0e8`（py） | hadoop6 本目录直接跑 |
| infra 工具（引用件，不在本仓） | `ops/dsh/r640-cert-install.py`（origin/master） | `9f54924877375dc1` | .183 `/tmp/r640-cert-install-20261209.py` |
| infra 工具（引用件） | `ops/dsh/subdomain-dns-add-r640.py` + `ops/tencent-cloud/tc_api.py`（origin/master） | 脚本见 `$R/repo/ops/dsh/` | hadoop6 `$R/repo/` |

`$R` = `/hf3fs-jd/data/tmp/k8s-repair-20261010/s1/openrouter-20261209`（infra 可写证据根）。样例与线上实例只差 `keys[0].sha256` 一处（表内哈希因此不同）。

## §8 验收清单（每次重跑 A–E 后逐项打勾）

1. `LLM_GATEWAY_SELFTEST verdict=PASS`；四节点 `svc=active`、三方哈希与表 6 一致。
2. 两台 edge 到四网关 `/healthz` 全 200（8/8）。
3. `R640_CERT_OK installed=… failed=0`（或证书未到期时跳过 B）；两台 `tls/api.*` 哈希一致。
4. `EDGE_APPLY verdict=PASS edges=2`；事后两台 Caddyfile sha 相同、`gitlab-edge active`、站点块数 = 变更前 +1。
5. `SUBDOMAIN_DNS_ADD_OK … mode=apply`（或 `existing=1`）。
6. `OPENROUTER_PUBLIC_VERIFY … verdict=PASS … failed=0`，且 `completion_tokens` 为个位数（证明是极小请求）。
7. 回滚路径（§7 步 1–2 的命令与判据）在变更前已被复读过一次（本 SOP 的工具在 FAIL 时会自动执行还原，等价演练）。
8. 能力声明有实测依据：`python3 -B openrouter/function_verify.py --selftest` → `OPENROUTER_FUNCTION_VERIFY_SELFTEST verdict=PASS cases=13 failed=0`；需要刷新真实验证时跑 §2 F（6 个极小请求；当前结果 `verdict=PASS items=6 failed=0`，2026-12-09 14:12:50）。

## §9 失败与异常留痕（首轮失败不隐藏；证据原样保留）

表 7：本次执行中的失败 / 异常与处置（口径：证据目录内原始输出）

| # | 时刻（+08） | 现象 | 根因（有实锤才写根因，否则"疑似"） | 处置与结果 |
|---|---|---|---|---|
| 1 | 11:45:28、11:45:58 | `EDGE_APPLY verdict=FAIL stage=copy host=192.168.1.183 err=ssh: Could not resolve hostname :` ×2 | 驱动脚本把 ssh 目标拼成两个参数（`infra@` 与主机名分开），**两轮都没连上 edge**（ssh 报错原文即实锤，事前事后回读 Caddyfile 未变） | 生产零改动（两轮后回读：两台 Caddyfile 仍 `68b08070008d65c7`、无备份文件、unit active）；修正参数后 11:46:15 第三轮 PASS |
| 2 | 11:48:59、11:50:50 | `OPENROUTER_PUBLIC_VERIFY verdict=FAIL items=13 failed=10` ×2 | hadoop6 内网递归解析器池对该新名字的负缓存未过期（SOA minimum 180 s；池内各节点更新不同步——11:49:29 直连其一已 `NOERROR` 而 libc 路径仍 `ENOTFOUND`）：10 个失败项全部是 `http=000 Could not resolve host`；公共解析器三家与 DoH 当时均已正确 | 回读脚本改为 `--resolve` 固定 A 值（仅跳过本机过期缓存，不改网络路径），本地解析状态降级为 INFO；round3（11:52:03）`verdict=PASS … failed=0`，其后系统解析恢复（`hadoop6_plain_curl http=200`） |
| 3 | 11:52:03 | `dns_public_doh: alidns=ok cloudflare=none dnspod=ok` | cloudflare 一条为探测端（hadoop6 直连 1.1.1.1 的 DoH 端点）不可达，**不是**解析结果为空；未深究（非关键项） | 不计失败：DoH 判定口径为"至少一家 ok" |
| 4 | 11:47:00、11:44:00 | DNS 工具 `[WARN] 日志目录不可写，只打 stdout` | 缺省 log-dir 属主不是执行身份 `infra`；工具设计为回退 stdout | 不影响判定；证据以 `--evidence-dir` dump 为准 |
| 5 | 变更前 | 仓内 `ops/gitlab-ha/edge/Caddyfile` 副本（4426 行）比线上（4963 行）少 537 行 | 历史存量漂移（非本次造成） | 本次改为线上原地插入；副本收敛留作 infra 仓另案 |
| 6 | 14:1x（§2 F 开发期；**发出任何请求之前**） | `function_verify.py --selftest` 首轮 `verdict=FAIL cases=13 failed=1 failing=t2_good` | 自检夹具无误（拼装器输出逐字段正确：`name=get_weather arguments='{"city":"Beijing"}' finish=tool_calls [DONE]`）；**评估器 bug**：流式拼装结果是扁平结构（`name`/`arguments`），却被按非流式的嵌套结构（`function.{name,arguments}`）读取，误报 `name=None`。是尺子自身的问题，不是被测服务的问题 | 修评估器（不改判据）→ `cases=13 failed=0`；随后真实验证 6/6 通过、真实验证环节零首轮失败（PLAN §9.9） |

## §10 证据索引

- 本仓：`openrouter/**`（部署件与测试件）、`site/page-data.json` 的 `openrouter` 块与 `site/gen_pages.py`（公开页"对外服务入口"小节）、`docs/PLAN-20261208-consolidation-and-k8s-deploy.md` §9（本次台账）。
- hadoop6 外置证据（mch2）：`/hf3fs-jd/data/tmp/deepseek-infer-20261209/openrouter/`——`README-plan.md`（方案与授权清单）、`public_verify.out` / `public_verify.round2.out` / `public_verify.round3.out`（三轮原始输出）、`public_verify.result-20261209T115203.json`、`llm_gateway.prod.json`（线上配置原件）、`llm_gateway.test*.json` / `stream.out` / `test2.log`（本地功能验证）。
- infra 侧证据（infra）：`$R/`——`repo/`（DNS 工具取件）、`dns/dnspod-ai4everyone.top-{before,after}-20261209T114700.json`、驱动 / 安装器副本；edge 备份 `/etc/gitlab-edge/Caddyfile.bak-preopenrouter-20261209T114615`（两台，0600）；证书签发 JSON .183 `/tmp/r640-cert-api-20261209.json`。
- 能力验证证据（§2 F，2026-12-09，同在上列 hadoop6 目录）：`function_verify.run.log`（终端输出）、`function_verify.result-20261209T141224.json`（逐项判定与用例 detail）、`20261209T141224-{T1,T2,T3,T4,J1,J2}.{req.json,out,headers}`（原始请求 / 响应 / 响应头；请求体不含密钥）、`20261209T141224-T3.req.json` 内含 T1 返回的 `tool_calls` 形状（`role=tool` 多轮用例的输入）。脚本 `openrouter/function_verify.py`（`--selftest cases=13 failed=0`）。
