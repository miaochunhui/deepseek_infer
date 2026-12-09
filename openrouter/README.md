# openrouter/ — 公网网关（OpenRouter 供应商路径）部署件

流程、判据、回滚见 [`../docs/SOP-openrouter-token-sales.md`](../docs/SOP-openrouter-token-sales.md)。本目录只放可复现的部署件与测试件，**不含任何密钥**。

| 文件 | 用途 | 跑在哪 |
|---|---|---|
| `../k8s/tools/llm_gateway.py` | 网关本体（纯标准库；三条路由、鉴权、钳制、并发/占空比闸、元数据访问日志） | h3c0–h3c3 `/opt/llm-gateway/llm_gateway.py` |
| `llm-gateway.service` | systemd 单元（`infra` 身份运行，`Restart=always`） | 同上 `/etc/systemd/system/` |
| `config.example.json` | 严格限电台账样例（线上 `config.json` 0640 root:infra，`keys[].sha256` 为真实密钥哈希，不入库） | 同上 `/opt/llm-gateway/config.json` |
| `edge/remote_edge_block_install.py` | 在 edge 上以 root 运行：原地插入/回滚 `api.ai4everyone.top` 站点块；备份 → 缩水闸 → `caddy-edge validate` → `restart gitlab-edge` → canary + 本站探针，任一失败自动还原 | r640-63(.183) / r640-64(.184) |
| `edge/edge_openrouter_block_apply.py` | 以 `infra` 身份依次驱动两台 edge（先 .183 后 .184；后者失败自动回滚前者） | hadoop6 |
| `public_verify.py` + `body1-chat.json` / `body2-stream.json` / `body3-badmodel.json` | 第 5 步公网回读：匿名探针 + **仅 2 个** 8-token 模型请求；结果写 `public_verify.result-<ts>.json`；临时密钥头文件 0600、用完即删 | hadoop6（密钥文件属主） |
| `function_verify.py` | 能力验证（SOP §2 F）：工具调用 ×4（非流式 / 流式 / 多轮 / 强制指定函数）+ JSON 约束解码 ×2（`json_schema` strict 非流式 / 流式），共 6 个极小请求经公网网关；离线自检 `--selftest`（13 例）；按网关占空比滑窗自动配速；逐项判定并保留原始请求 / 响应 | hadoop6（密钥文件属主）；结果写 `function_verify.result-<ts>.json` |

注意：`edge/` 两个脚本里写死了本次的域名、四个网关地址与 canary 清单（一次性运维件）；换服务时按同结构改常量，不要直接复用。
