# h3c K8s GPU 池 · DeepSeek-V4.1-Flash-1017 部署包

**一句话**：在 h3c 四节点 K8s GPU 池（4 × 8×RTX PRO 4500 32GB）上，用 **4 Pod × 6 GPU = TP24 / EP24** 的 SGLang 形态跑 `DeepSeek-V4.1-Flash-1017`；2026-12-08 起按受控链路恢复部署，执行记录见 [`RUNBOOK-restore.md`](RUNBOOK-restore.md) §8 与 [`../docs/PLAN-20261208-consolidation-and-k8s-deploy.md`](../docs/PLAN-20261208-consolidation-and-k8s-deploy.md)。

## 表 1：目标形态（口径：scheduler requests / 清单值，不是实测利用率）

| 项 | 值 | 出处 |
|---|---|---|
| 节点 | h3c0–h3c3，Ubuntu 24.04.4，K8s v1.35.7，每节点 `nvidia.com/gpu` allocatable=8（共 32），GPU 型号标签 `NVIDIA-RTX-PRO-4500-Blackwell`（显存标签 32623 MiB） | 2026-12-08 21:46 现读 `kubectl get nodes -o custom-columns` |
| 调度 | Volcano gang（PodGroup `minMember: 4`）+ LeaderWorkerSet `size: 4`，`restartPolicy: RecreateGroupOnPodRestart` | `h3c-serving/manifests/03-serving-lws.yaml` |
| 每 Pod | cpu 32 / memory 80Gi / nvidia.com/gpu 6 / rdma/hca_shared_devices 1（requests=limits） | 同上 |
| 合计 | 128 CPU / 320Gi / 24 GPU —— ResourceQuota `v41f-capacity` = 256 CPU / 320Gi / 24 GPU，**恰好零余量** | 清单 + 集群现读 |
| 引擎 | `lmsysorg/sglang@sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860`，`imagePullPolicy: Never`（节点 containerd 已预置同一 digest） | `manifest 03`；S1 工具把 pullPolicy 钉为 Never |
| 并行 | TP24 / EP24（nnodes=4, node-rank 0..3），`--enable-dp-attention --dp-size 3`，`--chunked-prefill-size 6144`，`--mem-fraction-static 0.80`，`--context-length 131072`，`--cuda-graph-max-bs-decode 64` | `serving/runtime_launcher.py` |
| engram | 宿主内存表：`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`、`LAYOUT=private`（shared 布局靠跨 rank 的 memfd，跨节点不可用） | `RUNTIME-PATCH-*.md`、`HANDOFF.md` D5–D9 |
| 权重 | `/3fs/research3fs/data/deepseek-v41-flash-serving/weights`（48 个 safetensors，475.24 GiB 张量；整树 510,313,376,139 B），hostPath PV `v41f-weights-3fs`（`type: Directory` + `mountPropagation: HostToContainer`） | `manifest 02b/03`、冷备 hydrator `/size`=510,313,511,346 B |
| 运行时补丁 | (1) vocab guard：GPU 下强制 vocab padding 对齐 TP；(2) eager-prefill trim：进 `forward_low_ratio_sources` 前把 `x/q_lora/positions` 切到真实 token 数，修 `repeat_interleave` 200≠193 断言；(3) `SGLANG_SM120_FLASHMLA_BACKEND=triton`（SM120 无可用 sparse-MLA prefill kernel） | `h3c-serving/manifests/04-entrypoint-cm.yaml`、`serving/runtime_launcher.py`、`RUNTIME-PATCH-dsv4-eager-slice.md` |
| 访问契约 | ClusterIP Service `v41f-flash-openai:8082`（selector 指向 leader Pod）；不做 NodePort/Ingress，不外暴露 | 现读 Service spec |

## 为什么是 4×6 而不是 3×8 或更大

- 权重 475.24 GiB / 32 GB 卡 → 至少 16 卡；本集群旧的 3 节点 × 8 卡 TP24 方案被实测判死，`--enable-dp-attention --dp-size 3` 的 4×6 形态在 2026-09-13 深夜跑通（`HANDOFF.md` §2.7–§2.10）。
- 每 Pod 6 个 rank 的 engram 宿主表 7.88 GiB/rank（47.3 GiB/Pod），加 SGLang/torch/CUDA 宿主开销后 64Gi 上限 OOM；每节点 memory allocatable 现读约 103.5 GiB（`108543656Ki`，2026-12-08；2026-09 交接记为 117.5 GiB），ResourceQuota 320Gi/4 = 80Gi/Pod 是可行上限（`HANDOFF.md` D5、D17 前 80Gi 实测）。
- 宿主表不能回 HBM（24 rank 实测 `Tried to allocate 7.63 GiB` OOM）；`private` 与 `shared` 总量相同，换 layout 不省内存。

## 表 2：已验证事实 vs 历史运行（口径分列）

| 事实 | 值 | 口径 / 时刻 | 证据 |
|---|---|---|---|
| **2026-12-08 受控部署（当前在线）** | 权重冷备回迁 PASS（21:52:05–22:52:19）→ 遗留对象退役 PASS（22:52:53）→ apply `CREATED_NOT_ACCEPTED`（22:55:55，plan_sha `ac7d3a48…`）→ 四 Pod Ready（23:05:43，加载 9m38s，54 帧无重启）→ HTTP 首采 `HTTP_ACCEPTED_STABILITY_PENDING`（23:06:26）→ 二采 **`RESIDENT_ACCEPTED_HA_UNMET`**（23:17:48，间隔 681.74 s）→ 全量 sha256 `PASS`（23:23:16，48/48 分片逐字节 == 历史校验和） | 单组四节点 TP24；两次真 completion 均为 `{content:"4", completion_tokens:2}`；Pod 位于 h3c2(leader)/h3c1/h3c0/h3c3、restarts=0、UID 集不变；**HA UNMET；性能/并发/长上下文未测** | `RUNBOOK-restore.md` §8、`status/status-20261208.json`；S1 证据根 `/hf3fs-jd/data/tmp/k8s-repair-20261010/s1/{apply,startup,http,evidence,assets-v41f-fullsha}-*20261208-*` |
| S1 执行器单元自检 | 50/50 PASS | CPU + 假 API；2026-12-04（本仓 15 文件与评审工作树逐字节一致）；2026-12-08 22:08 用归档副本重跑同值（`k8s/serving-support/run_s1_selftest.py`） | `$S/selftest-20261208T140821Z/unittest.log`；12-04 版见 `/hf3fs-jd/data/tmp/h3c-page-fix-20261204/serving-prep/report.md` |
| 真实端到端运行 | 4/4 Pod Ready、restarts=0、连续 ~5h46m | 2026-09-15，**shell 入口 + 运行时补丁**；用户要求停服让出 GPU；**未做压测/并发/长上下文** | `h3c-serving/HANDOFF.md` D15–D17 |
| 历史性能/容量数字 | 无可引用线上数据 | — | — |
| 2026-10 的 S1 恢复尝试 | `CREATED_NOT_ACCEPTED`（创建了 LWS/PG/launcher 但未通过验收；3FS 重建后权重丢失） | 2026-10-10 ~ 10-12；页面快照见 infra `docs/external/domains/h3c-gpu-cluster.html` | `h3c-serving/HANDOFF.md`、`k8s-repair-20261010` 证据根 |
| HA | **UNMET**：四节点单 TP 组，丢一节点即停；双组需 ≥48 GPU | 结构性事实，不随部署成功而改变 | `serving/README.md` “Independent HA Gap” |

> 当前这一次恢复/部署的实时状态、判定行与证据路径**只记在** `RUNBOOK-restore.md` §8 与 `status/status-*.json`；本表不重复容易过期的中间状态。

## 文件地图

| 路径 | 内容 |
|---|---|
| `RUNBOOK-restore.md` | 受控部署/恢复运行手册（实际执行路径，零占位符命令 + 判据 + 回滚） |
| `PROVENANCE.md` | 各目录来源 commit、文件级 SHA256 对照、外部依赖位置 |
| `status/status-20261208.json` | 机读状态快照（节点/配额/权重/guard/遗留对象/工单链） |
| `h3c-serving/` | 2026-09 原始部署包快照：`README.md`（下载/起服/压测/回滚）、`HANDOFF.md`（D1–D17 全量排障史）、`ANALYSIS-vram.md`、`RUNTIME-PATCH-dsv4-eager-slice.md`、`UPSTREAM-ISSUE-dsv4-eager-repeat-interleave.md`、`manifests/00–17`、`tools/`、`docs-src/`、`results/`、`logs/`、`upstream/` |
| `serving/` | S1 受控恢复执行器（`README.md` 是权威用法）：`preflight_assets.py`、`serving_repair.py`（check/prepare/apply/revert/verify-revert）、`runtime_launcher.py`、`observe_startup.py`、`accept_serving.py`、`ha_assessment.py`、`capture_runtime.py`、`evidence_report.py`、`watch_stability.py`、`audit_ha.py`、`verify_sources.py`、`check_patch_assembly.py`、`build_delivery.py`、测试 |
| `h3c-repair-gates/` | `release_serving.py`（主席审批回执绑定器，只写证据）、`release_cleanup.py`、`coordinator.py` 及测试 |
| `serving-support/make_owner_approval.py` | 把 owner 的明确会话指令如实落成 S1 apply 审批 JSON（填全执行器校验字段；不声称独立主席复核） |
| `serving-support/run_s1_selftest.py` | 用隔离的 ROOT 重跑归档执行器的单元自检（测试代码不改；CPU + 假 API）；2026-12-08 22:08 实测 `SERVING_SELFTEST verdict=PASS … tests=50 failures=0 errors=0` |
| `tools/retire_stale_objects.py` | 只退役两件 10 月残留（PodGroup `v41f-flash-serving`、CM `v41f-repair-python-launcher`）；`--check` 只读、`--i-confirm` 才删；带备份、UID/RV 前置、NotFound 验证 |

## 关键坑（都踩过，按代价排序）

1. **3FS 不是本地盘**：权重必须走 `hostPath: /3fs`（type `Directory`，不能 `DirectoryOrCreate`——3FS 掉线时会在系统盘造空目录，把存储故障伪装成“Pod 正常但读不到权重”）；节点上的 `/hf3fs-jd` 是软链、不存在，清单写 `/3fs/research3fs`。
2. **NFSv3 会静默挂死**：PV `mountOptions: nfsvers=3` → Pod 永久 `ContainerCreating` 且零 Event；`vers=4.2` 正常。权重卷已改 3FS hostPath，旧 NFS PV 仅保留为 `v41f-weights`（500Gi，当前为空目录）。
3. **host RAM 是硬墙**：见上节；`SGLANG_DSV41_ENGRAM_HOST_TABLE_PIN=0` 只是把静默卡死变成响亮 OOM。
4. **GPU 不在上游已验证列表**：SM120 需 `SGLANG_SM120_FLASHMLA_BACKEND=triton` + `SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=0`；eager prefill 的 `repeat_interleave` bug 由运行时补丁修掉（上游 issue 草稿在 `h3c-serving/UPSTREAM-ISSUE-*.md`）。
5. **镜像拉取会静默掉速**：`m.daocloud.io` 拉 13.8 GiB 中途掉到 ~0.19 MiB/s；改为节点间 export/import 预置，清单钉 digest + `imagePullPolicy: Never`。
6. **零余量配额**：namespace 内任何额外 Pod/探针都会被 quota 拒；gang 要求四台各 ≥6 空卡同时可用，别的线瞬时占 1 张就整组 Pending。
7. **hydrator v3 strict 策略与 uid 1002 数据集不兼容**：2026-12-08 实测 `/fetch` 以 `plan_invalid` 失败（详见 RUNBOOK §2A）；恢复该数据集走 SOP `restore-all.py`。

## 边界

- 共享集群：跑之前确认窗口与空卡；本次已获 owner 明确指令。
- 工具原件依赖 `/data/dev/infra` 布局与 infra 侧证据根（见 `PROVENANCE.md` 表 3）；本目录是逐字节归档 + 新增支撑工具，不改写评审过的执行器。
- `h3c-serving/HANDOFF.md` 等历史正文保留 2026-09 的路径表述（“本仓 manifests/…” 指现在的 `k8s/h3c-serving/manifests/…`）。
