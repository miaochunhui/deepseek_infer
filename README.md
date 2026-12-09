# deepseek_infer — DeepSeek 推理部署统一仓

**一句话用途**：把 `DeepSeek-V4.1-Flash-1017`（下称 v41f / deepseek flash）在两套硬件上的推理部署件收在一处——**昇腾 950PR**（已验证的 EP7 回退推理）与 **h3c K8s GPU 池**（4 Pod × 6 卡 SGLang 形态）。

- 公开页：<https://docs.ai4everyone.top/projects/opensource/llm/deepseek/deepseek-flash/>（《LLM部署》→《deepseek》→《deepseek flash》）
- 部署台账与逐条判定行：[`docs/PLAN-20261208-consolidation-and-k8s-deploy.md`](docs/PLAN-20261208-consolidation-and-k8s-deploy.md)

## 表 1：两条部署线现状（口径见「口径」列）

> 快照时刻 2026-12-08 23:18 +08。实时判定行与证据路径以 `docs/PLAN-…md` §4/§5、`k8s/RUNBOOK-restore.md` §8 与 `k8s/status/` 为准。

| 线 | 硬件 / 软件栈 | 并行形态 | 状态 | 口径与证据入口 |
|---|---|---|---|---|
| 昇腾 950PR | 7×950PR（PCIe，无 UB），CANN 9.2.1 + 950-ops，DeepInfer @`5537415` + 本仓补丁，HCCL 回退层 | EP7（cp=1, dp=7），NPU graph-safe | **可用（开发机基线，不是对外生产服务/SLA）**；最新版本 v13.8，主表数值口径 v13.5 | `ascend/README.md`、`ascend/deploy/docs/RESULTS.md`；N=16（7 rank×16=112 路）稳态；公开页 <https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f.html> |
| h3c K8s | 4 节点 × 8×RTX PRO 4500 32GB（SM120），Ubuntu 24.04，K8s v1.35.7，Volcano gang + LeaderWorkerSet；镜像 `lmsysorg/sglang@sha256:4a5d132a…`（`imagePullPolicy: Never`，节点已预置） | 4 Pod × 6 GPU = TP24 / EP24，dp-attention=3，engram 宿主表（private） | **已上线（2026-12-08 受控部署）**：22:55:55 apply → 23:05:43 四 Pod Ready（加载 9m38s）→ 23:06:26 / 23:17:48 两次真实验收通过（间隔 681.74 s，Pod UID/位置/重启集不变）。**单组非 HA；性能/并发/长上下文未测**；运行需共享 GPU 池窗口 | `k8s/README.md`、`k8s/RUNBOOK-restore.md` §8、`k8s/status/status-20261208.json`；判定行 `SERVING_ACCEPTANCE verdict=RESIDENT_ACCEPTED_HA_UNMET`、`SERVING_EVIDENCE verdict=RESIDENT_ACCEPTED_HA_UNMET … uid_changes=0`；公开页 <https://docs.ai4everyone.top/projects/opensource/llm/deepseek/deepseek-flash/> |

## 目录

```
ascend/      昇腾 950PR 部署全量内容（原 mch/deepseek_v41f_ascend，完整 git 历史经 merge 保留）
k8s/
  README.md                  h3c K8s 部署总览、现状与边界
  RUNBOOK-restore.md        受控恢复/部署运行手册（零占位符命令 + 判定行 + 回滚）
  PROVENANCE.md             各目录的来源 commit / SHA256 对照
  status/                   机读状态快照（status-*.json）
  h3c-serving/              原 infra 仓 ops/deepseek-v41-flash-serving 快照（清单 00–17、工具、交接 HANDOFF、显存分析、运行时补丁设计、历史证据）
  serving/                  S1 受控恢复执行器（preflight_assets / serving_repair / observe_startup / accept_serving / ha_assessment / runtime_launcher …）
  h3c-repair-gates/         release_serving / release_cleanup / coordinator 及测试（S1 审批绑定用）
  serving-support/          make_owner_approval.py（把 owner 明确指令落成 S1 apply 审批 JSON）
  tools/                    retire_stale_objects.py（10 月遗留 PodGroup/ConfigMap 的最小范围退役）；以及 h3c-serving/tools 下的下载/发布/压测工具
docs/
  PLAN-20261208-consolidation-and-k8s-deploy.md   五段式计划 + 现读事实 + 生产动作台账 + 决策点（§9 = OpenRouter 供应商路径台账）
  SOP-openrouter-token-sales.md                   OpenRouter 供应商路径 SOP：上线 A–E、判定行、严格限电参数、回滚（2026-12-09 首版）
site/          《LLM部署》《deepseek》《deepseek flash》三页的生成器与机读数据（发布物在 mch/web）
openrouter/    公网网关部署件：systemd 单元、严格限电配置样例、edge 站点块安装/回滚器、公网回读脚本（网关本体在 k8s/tools/llm_gateway.py）
```

## 快速入口

- 昇腾部署（从零约 10 条命令）：`ascend/README.md`
- K8s 现状与边界：`k8s/README.md`；执行/复现：`k8s/RUNBOOK-restore.md`
- 遗留对象只读预检：`sudo -n -u infra python3 -B k8s/tools/retire_stale_objects.py --check`
- 公开页再生成：见 `site/README.md`
- OpenRouter 供应商路径（公网网关 `https://api.ai4everyone.top/v1`、验证、限电、回滚）：`docs/SOP-openrouter-token-sales.md`
- 旧仓（历史保留）：<https://gitlab.ai4everyone.top/mch/deepseek_v41f_ascend>（内容已并入 `ascend/`）

## 来源、推送与权限

- 本仓 `main` 的本地历史：`ac9e019`（GitLab 初始化）→ merge `f79c522`（`mch/deepseek_v41f_ascend`，置于 `ascend/`）→ K8s 部署包、部署与验收、文档与页面源的后续提交。
- **GitLab 权限与推送统一遵循《GitLab 代码托管 · 用户手册》**：<https://docs.ai4everyone.top/projects/infra/files/docs/external/gitlab-user-guide.html>（本机源文件 `/data/dev/web/docs/external/gitlab-user-guide.html`；2026-12-09 用户令）。执行细节见其「Agent 自动化：mch2 的 GitLab Token（Git 传输 + 权限管理）与标准链路」章：
  - Token 只按路径引用（`/home/mch2/.passwd_gitlab_token`，0600；不进 argv / env / URL / 日志 / 仓库）；API 走 `--header @<0600 header 文件>`；Git 传输走 HTTPS + askpass（root，`/dev/shm` 0700，用完即删）。
  - 权限自助并留读回：2026-12-09 10:18:32 +08，`mch/deepseek_infer`（project id 222）成员 BEFORE `[mch(50)]` → `POST /projects/222/members user_id=3&access_level=40` → AFTER `[mch(50), infra(40)]`（与 `mch/web` 对 `infra` 的既有角色一致；`main` 是受保护分支，仅 Maintainers 可推可合）。
  - 推送纪律：非强制、单分支 refspec；推前确认远端历史是本地祖先；推后 `ls-remote` 独立回读（HTTPS 与 SSH 两通道）。禁止 force / mirror / 推全部 refs。
  - 2026-12-09 10:19:05 +08 首推：`ac9e019..d5c4f4f main -> main`，回读 `d5c4f4f5794fbfcf05fd562b764682dd5ec8cb34`（HTTPS 与 SSH 一致）。
- 模型权重（约 510 GB）与镜像层不进 Git；凭据、kubeconfig、token 不进 Git。

## 边界

- 昇腾页所有吞吐为 **7 rank 聚合口径**，单请求延迟未提升；无 UB 原生路径、N≥64 graph capture 超时、batch 4096 OOM 等限制见 `ascend/README.md` 与公开页。
- h3c 形态是**单个四节点 TP 组**：丢任一节点即停，不是高可用；双组热备需 ≥48 张 GPU（集群只有 32 张）。共享集群上运行前需确认窗口。
