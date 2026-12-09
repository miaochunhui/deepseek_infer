# PLAN：在带 UB 互联的昇腾 950PR 机上部署 DeepSeek-V4.1-Flash-1017（2026-12-09 起）

> 五段式计划（目标 / 方法 / 实施 / 数据说话总结 / ROI 下一步）。执行中每有实测进展即回填；判定行以命令原始输出为准。
> 访问信息（地址、端口、主机指纹）只存外置私有证据目录 `/hf3fs-jd/data/tmp/ascend-ub950-20261209/ACCESS.txt`（0600），**不写进本仓与公开页**；下文以“UB 机”指代。

## 0. 授权与边界

- **owner 指令原文**：「你可以通过ssh -p 6020 root@123.207.203.54登录昇腾950PR服务器，它是带UB互联的机型，现在在它上面部署deepseek v4.1 flash 1017」（随后补充：已添加 SSH 公钥）。
- 授权范围 = 在这台 owner 指定的机器上部署 DeepSeek-V4.1-Flash-1017（含必要的环境启用、权重校验、起服与功能验收）。
- **追加指令原文（2026-12-09 18:5x）**：「你要根据目前这台950pr一体机的硬件配置优化推理性能」→ **本机**（独立供电的 950PR 一体机，8 张 950PR、4P+4P 两块板）的推理性能优化成为在办目标：包含必要的受控测量与交替 A/B（按本仓 §5 并行实验与口径纪律：逐次判定行 → 中位、记录 nproc/loadavg、一次只动一个变量、同表同口径重跑）。
- **冻结边界（更新后的口径）**：① 与本次无关的 K8s/RTX PRO 4500 线（机柜超电那条线）继续不做性能测试、不启动压测/采样进程；② 本机在**部署验收阶段**先只做环境/功能冒烟，进入优化阶段后才做计时测量，且**公开页不发布本机性能数字**（除非 owner 另行指示）；③ 提交/推送/发布仍只在确有交付物需要收口时执行，按已建立的发布链与脱敏门办。
- 非破坏纪律：旧系统数据（未激活卷组）只读挂载审查；需要读写复用的旧资产走 bind mount，不修改旧卷内既有文件（除非有明确理由并留证）；新驱动（当前根分区）保持不动。
- 凭据：不打印、不落仓库；机器上的 `/root/.passwd_root`、`.ssh` 等不读不搬。公开页（§9.7–§9.10 脱敏政策）本轮不改；如需把新机器状态写进公开页，另行按四部分结构 + 脱敏门更新。

## 1. 目标（完成判据）

1. UB 机上的 DeepSeek-V4.1-Flash-1017 环境可用：`verify-env.py` 通过；`npu-smi` 无残留占用、显存账清晰。
2. 权重完整：`verify-model.py --sha256`（或与旧系统同一份的逐文件校验 + 总量对照 510,310,558,167 B / 52 条目）通过。
3. 多卡建组可用：`verify-hccl.py --ranks N` 通过（N 取实测可行的最大对称域；分别记录 8 与 7 的结果）。
4. 模型真实起服并完成一次正确性/冒烟请求（极小输出；记录命令与判定行）；能给出 OpenAI 兼容服务入口则记录入口形态，否则明确记录为“离线推理形态”与差距。
5. 把机器事实（8×950PR、UB 拓扑为两块 4 卡板 4P+4P、驱动/固件版本、环境复用方式、已验证/未验证项）回填本文件与总台账 PLAN-20261208 §10。
6. **性能优化（追加目标）**：围绕本机硬件事实（每板 4 卡 UB 全互联 + 板间 SYS/PCIe；EP8 下权重约 59.4 GiB/卡、显存余量比旧 7 卡机每卡多约 18 GiB；256 逻辑核分属两组 NUMA（NPU0–3 亲 0-63,128-191；NPU4–7 亲 64-127,192-255）；1.5 TiB 宿主内存；4 个 200G 级 `enp*` 口当前 NO-CARRIER 未用）建立**首版基线**（同口径各次留判定行），随后逐条消融候选优化项，只采纳在交替 A/B 下有稳定收益且不破坏正确性（ENGRAM parity / 输出一致性）的项；最终给出采纳配置、每项收益（带口径）与回退开关。
7. 优化前后都记录：命令、并发 N、输入/输出长度口径、ep/cp/dp、graph/eplb/nextn/force_topk 等开关、重复次数、nproc 与 loadavg；同一张表内不混口径。
8. 全程凭据零外泄、旧卷零破坏（只读审查 + bind 复用；旧卷内既有文件不动，必要时写新文件并留证）。

## 2. 方法（事实基础与路线选择）

### 2.1 机器现查事实（2026-12-09，只读；地址见 ACCESS.txt）

| 面 | 现读 | 口径 |
|---|---|---|
| 系统 | openEuler 24.03 LTS-SP4，kernel 6.6.0-159.4.3.154.oe2403sp4.x86_64；256 逻辑核；内存 1510 GiB total（可用 ~1498 GiB）；loadavg 1.00 | `os-release`、`nproc`、`free -g`、`uptime` |
| NPU | 8 张（`npu-smi info -l` Total Count=8；8 个 PCIe 加速器 `19e5:d806`；`/dev/davinci0..7`；每张 HBM 131072 MB，空闲 4921 MB 基线占用） | `npu-smi info`、`lspci -nn` |
| **UB 拓扑** | `hccn_tool -g -ub_connect`：各 NPU 的 UB 端口（4/5/6）UP；`npu-smi info -t topo`：**NPU0–3 两两 UB，NPU4–7 两两 UB；两组之间（如 0↔4）为 SYS**（跨 PCIe/SMP）。即**两块 4 卡板（4P+4P）**：每板 4 卡 UB 全互联，板间不是 UB | topo 表原文（见 §3 执行记录）；早先“`enp*` 口 NO-CARRIER / 无 UB class 设备”的初判**已证伪** |
| 驱动 / 固件 | 当前根分区：driver 25.7.0（`/opt/Atlas-A5-hdk-npu-driver_25.7.0_linux-x86-64.run`）+ firmware 7.0.9.202.200；旧系统曾用 25.7.rc1.12 / 7.0.9.201.200（仓库 DEPLOY.md 的已验证版本） | `/usr/local/Ascend/version.info`、`/root/.bash_history`（仅文件名线索） |
| 磁盘 | 当前根 `/` 62G 可用（69G LV）；当前 `/home` 1.67T LV（空）；另有**两个旧卷组**：`openeuler00`（home 10.41T + root 70G，PV 在 nvme0n1p1/md126p3）与 `openeuler`（home 3.42T + root 70G，PV 在 nvme1n1p3），均未激活 | `df -h`、`lsblk`、`vgs`、`lvs` |
| 预装软件 | 仅驱动/固件；**无** CANN toolkit、无 `git`/`tmux`/`rsync`/`cmake`/`docker`/`python3.12`；`python3` 3.11.6、gcc 12.3.1、make、curl、wget、jq 有；dnf 源为华为云 openEuler 24.03-LTS-SP4 | `command -v`、`dnf repolist` |
| 外网可达 | ModelScope 302（0.18 s）、PyPI 200、华为云镜像 200、gitee 200、hiascend 200、我们的 GitLab 302（0.55 s）；**GitHub 000 超时**；`files.pythonhosted.org` 000 超时 | `curl -s -o /dev/null -m 8/10 -w` |

### 2.2 旧系统资产（只读挂载 `openeuler00` 后现读）

- 旧根 `/dev/openeuler00/root`（只读挂 `/mnt/old00r`）：`/usr/local/Ascend/{cann → cann-9.2.1, cann-9.2.1, cann-9.2.0, ascend-toolkit, driver(rc1.12), firmware}`；`/root/` 下有驱动/固件安装 `.run`（rc1.12、.201）与诊断目录。
- 旧家 `/dev/openeuler00/home`（只读挂 `/mnt/old00`）：`/home/mch/dev/` 内含 **`models/DeepSeek-V4.1-Flash-1017`（52 个条目，合计 510,310,558,167 B = 510.3 GB）**、`DeepInfer/`（git main，v13.8 收口时的检出）、`deepinfer-env/`（python3.12 venv）、`gcc-toolset-14/`、`deepinfer-lib/`、`cann-x86/`、`bin/`、`wheels/`、`rpms/`、各版 `*-src/` 与 `v41f-evidence-*/`、`apply_v*.py` 同步脚本、`RUNBOOK_FIX_ASCEND_STACK.md`。
- 性质说明：这就是仓库 `ascend/deploy/docs/DEPLOY.md` 所记“2026-10-31→11-01 在 123.207.203.54（彼时 7×950PR、UB 全 DOWN）实机执行记录”的那套环境；机器重装后旧卷仍在盘上。

### 2.3 路线选择

| 路线 | 内容 | 取舍 |
|---|---|---|
| **A. 旧卷 bind 复用（采纳）** | 把旧卷以只读方式作为资产源：`/mnt/old00/mch` bind 到 `/home/mch`（读写，保持环境里写死的绝对路径 `/home/mch/dev/...` 不变）；旧根 CANN 目录（`cann-9.2.1`、`cann-9.2.0`、`ascend-toolkit`、`cann` 符号链接）bind/链接到新根 `/usr/local/Ascend/` 对应路径；驱动/固件保留**新根这一套**（25.7.0 / .202） | 墙钟最短、零大文件拷贝（510 GB 权重原地用）；风险：旧 venv（torch-npu 2.13.0rc1）与新驱动 25.7.0/固件 .202 的兼容性需实测，不行再降级处理 |
| B. 全新安装 | 在新根重装 CANN 9.2.1 + 950-ops、建 venv、重下 510 GB 权重、重建 vendor | 墙钟数小时起、受 GitHub 不可达与外网带宽影响；仅作 A 失败时的后备（安装件都在旧根 `/root` 与旧 `usr/local/Ascend`） |

**多卡形态的实测顺序**：① 先按仓库已验证的 **7 rank PCIe 回退形态**复现已知良好基线（环境/正确性证明复用有效）；② 再试 **8 rank**（本机 8 张全用）在两种模式下的建组与冒烟——`DEEPINFER_PCIE_FALLBACK=1` 回退路径，以及不带回退的引擎原生 EP/UB 路径（是否支持跨两块 4 卡板不对称 UB 域，**未验证，需实测**，结论如实记录，不预设）。

### 2.4 性能优化的候选杠杆（按“与本机硬件配置的相关度”排序；逐条实测决定去留）

| 方向 | 本机硬件依据 | 候选动作（示例，最终以实测为准） |
|---|---|---|
| 并行形态与 UB 拓扑对齐 | 每板 4 卡 UB 全互联、板间 SYS；DEPLOY.md 建议 EP8/CP1/DP8，同时注明官方 CI 为 EP16/CP8、单机 8 卡未验证 | EP8/CP1/DP8 起步；对照 CP2/DP4（让连续注意力/CP 通信尽量落在板内或成对跨板）、EP4×2 等可行形态；选通信量最大的一类走 UB 域内 |
| 显存余量换吞吐/容量 | EP8 权重约 59.4 GiB/卡（8×128 GiB HBM），比旧 7 卡机每卡多约 18 GiB | 更大的 KV/索引缓存上限、更大的 decode 批上限与 prefill 批（旧机最优 batch 2048，本机可试更宽档）、更长上下文余量 |
| NUMA 亲和与 CPU 绑核 | topo：NPU0–3 亲 CPU 0-63,128-191；NPU4–7 亲 64-127,192-255；256 逻辑核空闲 | 每个 rank 绑到本 NUMA 节点 CPU（`taskset`/`numactl --membind`）、中断/大页设置；对比默认调度 |
| 宿主内存表与页策略 | 1.5 TiB RAM（旧机未见过宿主内存压力） | 引擎宿主侧表（engram 等）保留在宿主内存并显式绑 NUMA；必要时透明大页/预取；不再受 7 卡机内存墙约束 |
| 计算图与调度开关 | 旧机 v13.x 的有效开关：nextn=0、关闭 EPLB 周期重排、graph-safe 静态 EP（C=mean+6σ+16）、v13.5 AIV 通信展开 + graph-int1、v13.8 dispatch dedup 运行门 | 沿用已验证口径做基线；逐项与本机 UB 拓扑/8 rank 交互复验（如 dispatch dedup、静态容量档、decode graph 批上限、force_topk 档位） |
| HCCL/通信配置 | 板内 UB + 板间 SYS；HCCL 可走 UB/SYS | 让板内集合通信走 UB（AIV/SDMA 展开模式、buffer 大小、建组顺序/端口），与默认配置做 A/B |
| 批处理与形状 | 线上售卖形态以低并发为主（旧线限电经验），但本机优化先看引擎真实能力 | prefill 批宽 × 输入长度档、decode 并发档（N=1…32+）、continuous batching 参数；给出“每用户吐字 / 聚合吞吐 / 首 token 延迟”三条曲线各自的最优区间与拐点 |

说明：以上为**候选清单**，不是结论；每条都要过“同口径交替 A/B、正确性不回退”才采纳。

## 3. 实施（阶段、动作、判定行；执行中回填）

| 阶段 | 动作 | 判定行 / 结果 | 状态 |
|---|---|---|---|
| P0 只读调查 | 登录与主机指纹核对；`npu-smi`、`hccn_tool`、`topo`、`vgs/lvs`、旧卷只读挂载与盘点 | 见 §2.1–§2.2（主机密钥变更已备份并更新 known_hosts，旧条目留在 `~/.ssh/known_hosts.bak-20261209-ub950`） | DONE |
| P0.5 完整 hccn/topo 取证 | 8 张卡的 `ub_connect` 逐卡输出与 `npu-smi info -t topo` 全文 | 证据 `p0.5-ub-topo.txt`：8/8 `link status: UP`，端口 4/5/6 全 UP；topo：板内 4 卡 UB、板间 SYS | DONE |
| P1 旧卷 bind 复用 | `openeuler00-home → /home/mch`（rw）；旧根 `cann-9.2.1`/`cann-9.2.0`/`ascend-toolkit` → `/usr/local/Ascend/`（ro）；新驱动 25.7.0 保留 | `ENV verdict=PASS`：`libhccl.so PASS`、`950 ops impl PASS`、`torch_npu devices PASS 8 Ascend950PR_9579`（旧 venv/torch-npu 2.13.0rc1 兼容新驱动） | DONE |
| P2 权重校验 | **弃用**单进程 `verify-model.py --sha256`（单核 ~0.55 GB/s，估计 30–45 分钟）；新建 16 进程并行校验并对 ModelScope 官方清单逐文件对照 | `MODEL_SHA256 verdict=PASS files=48 bytes=510296708312 jobs=16 wall_s=234.1 mb_per_s=2180 matched=48 mismatched=0 missing_in_local=0 missing_in_manifest=0 manifest_shards=48`（脚本 `ascend/deploy/scripts/verify_model_shards_parallel.py`，selftest 5/5） | DONE |
| P3 多卡建组 | `verify-hccl.py --ranks 8`（TLS 调整前后各一次）｜`WORLD=7` 复现 | 8 卡：`HCCL verdict=PASS ranks=8 failed=[]`（两次均 PASS）｜**7 卡（奇数）：1 秒内 `HcclAllreduce` inner error，FAIL** | DONE |
| P4 起服与功能冒烟 | 见 §4.2 尝试表 r1–r13 | 原生 EP8：通过建组 + 权重加载后被 DeepEP `num_layers > 1` 断言挡住（本机不可用）；7 卡回退：奇数卡建组失败；**8 卡回退 r13（len=16384）：`SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8 wall_s=16.534 tokens_per_s=0.48 len=16384 batch=2048`**（19:40:33 +08，`SMOKE_SAMPLE … gen_tokens=8`）| DONE |
| P6 优化基线 | 在可用的最优运行形态上建立首版基线：prefill / decode（N 档）/ TTFT 口径与判定行，记录 nproc、loadavg、开关全集 | 待执行 | TODO |
| P7 消融优化 | 按 §2.4 逐项消融（一次一个变量，交替 A/B，重复取中位；正确性回检） | 待执行 | TODO |
| P8 采纳与复验 | 固化采纳配置（env/启动脚本/一键命令），复验采纳组合；未采纳项进“别再试”清单并写判据 | 待执行 | TODO |
| P5 收口 | 更新本文件 §4–§5、总台账 §10、证据索引；若要上公开页另按脱敏政策执行 | 待执行 | TODO |

## 4. 数据说话总结

### 4.1 已确认的机器与环境事实（每一项都有命令/文件证据，存 `/hf3fs-jd/data/tmp/ascend-ub950-20261209/`）

1. **整机形态**：Atlas A5 HDK，**8× Ascend 950PR（每卡 HBM 128 GiB）**，**两块 4 卡板（4P+4P，Board ID `0x1a`，Main Board ID `0x6c(4P)`）**；`npu-smi info -t topo`：**板内 4 卡两两 UB，板间（如 NPU0↔NPU4）为 SYS**；`hccn_tool -g -ub_connect` 8/8 UP（`p0.5-ub-topo.txt`）。256 逻辑核、1510 GiB 内存、openEuler 24.03 LTS-SP4；现装驱动 25.7.0 / 固件 7.0.9.202.200。
2. **旧系统可复用**：盘上保留未激活卷组 `openeuler00`（home 10.4T + root 70G）与 `openeuler`；`openeuler00` 即 `DEPLOY.md` 所记 2026-10-31→11-01 那套开发环境：权重目录 52 项 **510,310,558,167 B**、CANN 9.2.0/9.2.1 + ascend-toolkit、DeepInfer@v13.8 状态检出、venv（torch 2.13.0+cpu / torch-npu 2.13.0rc1 / py3.12.16）、gcc-toolset-14、`cann-x86` 兼容前缀与 bisheng 包装器。bind 到标准路径后 `verify-env` 直接 PASS。
3. **权重真实性（全量）**：48 分片全量 sha256 与 ModelScope 官方清单 **48/48 一致**（`MODEL_SHA256 verdict=PASS …`）；旧脚本 `MODEL verdict=FAIL bytes=510296708312` 系其 `EXPECTED_BYTES` 常量口径与官方分片总和不符（非权重问题；常量未改，留证）。
4. **TLS/hccn 状态**：具有证书的 4 张卡为 NPU0/1/3/4（已 `-enable 0`，`tls switch[0]`）；NPU2/5/6/7 无证书（`-g -tls` → `No certificate found` rc=10；`-s -tls -enable 0` → rc=254）。后续对照实验证明 **TLS 开关不是本次各故障的主因**（关前关后 `verify-hccl` 8 卡均 PASS）。
5. **最新上游 DeepInfer（`68f0edbe`，经 astrill 备选链路取回，`ASTRiLL_FETCH ok=1 … sha256=45251d84…`）不认本机板型**：`deep_cluster/hardware/ascend.py` 的 `physical_device_count` 仅识别 `_BOARD_LAYOUT = {0x27: 4 卡, 0x2F: 8 卡}` 且依赖 `/sys/class/ubcore`（本机无此 class）；本机板 ID `0x1a` → 设备数算成 0 → `_config.py:58 ZeroDivisionError`。上游把设备组预热重排为按模型加载顺序（`start/wait/join_device_groups`），方向与我们的修复 1 一致。
6. **GitHub 出口**：US 新节点（Bandwagon）= hadoop6 本机 `vless-heartbeat-xray.service` 的 SOCKS5 `127.0.0.1:1081`（出口 IP `45.78.76.216`，经它 `github.com` → 200/1.46 s）——后续 GitHub 取件首选；astrill（`:1080`）为备选。前两次 astrill 取件失败均为证据目录不可写（700 mch2 / 755 mch2，infra 身份的 scp 写不进），改用 `fetch/`（777）后 ok=1；首败日志已留证。egress 页面含凭据链接，未抄录。

### 4.2 起服尝试与根因表（全部保留原始日志 `p4-smoke-*-attempt*.log`）

表 A：尝试记录（rN；命令与完整日志见证据目录）

| 轮次 | 配置 | 结果 | 根因（实锤）/处置 |
|---|---|---|---|
| r1 | 原生 EP8（旧检出 v13.8，未改代码） | 240 s 后 8 rank `EI0006 Get_Socket`（提示 TLS 不一致） | 初判 TLS；关 4 张有证书卡 `tls switch` 后仍不行 → 非唯一原因 |
| r2 / r4 | 同上（TLS 关闭后） | 卡在首个 8 卡组预热，240 s 后 `EI0006` | 见下“根因 1/2” |
| r3 | 同上 | `EADDRINUSE :23283` | r2 残留子进程未清；后续清理改为独立命令并避开 `pkill` 自匹配 |
| r5 / r6 | 最新上游 `68f0edbe`（未打补丁） | `ZeroDivisionError`（设备数 0） | 上游不认板型 `0x1a`/无 `ubcore`（§4.1-5）；不采用 |
| r7 / r8 | 旧检出 + 修复 1（交错预热） | 仍卡首个 8 卡组预热；`faulthandler` 栈证在 `_warm_created_group` allreduce | 见“根因 2” |
| r9 | 旧检出 + 修复 1+2，原生 EP8 | 通过建组、权重加载（`materialize 3.4 s, allocated=73.95 GiB/卡`），随后 `AssertionException DeepEP-Ascend csrc/kernels/comm/hccl.hpp:90: num_layers > 1` | **原生 DeepEP 要求全部 8 rank 同一 UBMEM 连通域；本机跨板无 UB → 原生 EP 路径在本机不可用**（与 `DEPLOY.md §5` 一致；软件无法绕过，不改 DeepEP） |
| r10 | 7 卡 PCIe 回退（照搬已验证配置，卡 0–6） | `HcclAllreduce, error code is 5`（首个 7 卡组预热） | 复现 `WORLD=7` 1 秒同样失败 → **本机不支持 7 卡（奇数）HCCL 组**（板为 4+4 成对）；已验证的 7 卡回退配置不能照搬 |
| r11 | 8 卡 PCIe 回退（`--ep 8`，全部 8 卡） | 建组、权重、`Created PCIe fallback EPBuffer 0.94 GiB, num_sms=7 (EP k/8)` 成功；JIT 编译 MLP 内核失败：`fatal error: 'type_traits' file not found` | bisheng 未经 GCC14 包装器（`PATH` 未前置 `/home/mch/dev/cann-x86/bin`）→ 修复 3：`deepinfer-env-ub950.sh` 前置 PATH（不改旧脚本） |
| r12 | 8 卡回退 + 修复 3，`--len 4096` | JIT 编译成功（TileLang `swiglu_forward_kernel` 等），profile 前向 `AssertionError index_attn.py:213: 0 < topk_blocks <= ceil(p_sum.shape[1]/block_size)` | 短上下文（4096）下候选块宽度不够（8 卡 DP=8 边界）；改 `--len 16384` 重试 |
| **r13** | 8 卡回退 + 修复 3，`--len 16384`（入口 `run-ub950.sh smoke`，日志 `p4-smoke-ep8-fallback-attempt13-PASS.log`，1310 行） | **`SMOKE_SAMPLE dp=0 sample=0 gen_tokens=8`**；**`SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8 wall_s=16.534 tokens_per_s=0.48 len=16384 batch=2048`**（19:40:33 +08；首次运行含 TileLang 48 次内核编译与图捕获，故墙钟偏大——只作功能判定，不作性能口径） | **通过**：权重加载（普通段 12–13 s、分配 75.15 GiB/卡）→ EP/Engram 缓冲 → profile 前向 → 8 个 DP 副本各出 1 条 8-token 样本。**8 卡 PCIe 回退形态 = 本机当前可用部署形态** |

**三个代码/环境修复（全部为本机一键资产，旧文件均留 `.pre-ub950` 备份，补丁在 `ascend/deploy/patches/ub950/`、证据目录同名 `.patch`）**：

| # | 文件 | 改动 | 证据 |
|---|---|---|---|
| 修复 1 交错建组+预热 | `deepinfer/model_executor/parallel_utils/parallel_state.py` | `_split_group()` 创建后立即 `_warm_created_group()`（`ub950-interleaved-warmup.patch`，+17 行） | 复现 A/B/C/D：预建 10 组再预热 → `hcclGetRootInfo error 1` 立即失败（C）；建一个预热一个 → world 2.03 s、big2 0.16 s、single 0.11 s，`REPRO verdict=PASS`（D） |
| 修复 2 去掉 HCCL 端口范围环境变量 | `deepinfer/platform.py` | `HCCL_HOST_SOCKET_PORT_RANGE=auto` / `HCCL_NPU_SOCKET_PORT_RANGE=auto` 改为仅 `DEEPINFER_HCCL_AUTO_PORT_RANGE=1` 时才设（`ub950-hccl-port-range.patch`，+4 行） | 复现 D 的环境 A/B：两者 `=auto`（±`HCCL_BUFFSIZE=16`）→ 卡死首个 8 卡预热；仅 `HCCL_BUFFSIZE=16` → 通过。修复 1+2 后 r9 通过建组与权重加载 |
| 修复 3 JIT 编译器包装器 | 新文件 `/home/mch/dev/deepinfer-env-ub950.sh`（旧 `deepinfer-env.sh` 不动） | `source` 旧环境后前置 `PATH=/home/mch/dev/cann-x86/bin:$PATH`，并 `unset` 两个 PORT_RANGE 变量 | `command -v bisheng` → `/home/mch/dev/cann-x86/bin/bisheng`；r12 JIT 编译通过 |

**结论（r13 后）**：本机可行的推理形态是 **8 卡 PCIe 回退（`DEEPINFER_PCIE_*` 开关组 + `--ep 8`）**——原生 DeepEP 路径被跨板非 UB 的硬断言排除，7 卡回退被奇数卡组建组失败排除；r13 已用该形态完成真实起服与 8-token 出词（`SMOKE_RESULT verdict=PASS ranks=8`）。

### 4.4 UB 原生可行性判定（2026-12-09 19:5x–20:0x +08；owner 指令「不允许 8 卡 PCIe 回退，有 UB 应该充分利用 UB」后的专项核查）

**触发**：r13 把 8 卡 PCIe 回退打通后，owner 明确否掉该形态，要求把 UB 用起来。随即停掉 PCIe 回退消融链（Arm B 仅完成启动即被叫停；Arm A 的 5pt 数据留作参考：对 N≤16 小幅普涨，但 N=32 的 decode 慢 3.4×，本来就不可整包采纳），转入 UB 原生路线核查。

表 B：三条“用 UB”路线的逐条判定（每条都有源码或实机证据）

| 路线 | 判定 | 证据（实锤） |
|---|---|---|
| ① 单板 4 卡原生 EP4（充分用板内 4 卡 UB 域） | **不可行：显存放不下** | r9/r11/r12/r13 实测每卡权重+运行时占用：EP8 下 75.15 GiB/卡；其中专家分片约 475.24 GiB ÷ 8 ≈ 59.4 GiB/卡（EP4 翻倍为 ~118.8 GiB），加上非分片部分与环境/Engram 缓冲后超过单卡 128 GiB HBM（131072 MB），且尚未计 KV/激活/图内存 |
| ② 8 卡原生 EP8 跨双板（旧 DeepEP，DeepInfer v13.8 配套检出） | **不可行：DeepEP 只支持单一全 UBMEM 域** | 旧 `vendor/DeepEP-Ascend/csrc/comm/handle.hpp`：`get_physical_domain_size` 固定返回 `{1, num_ranks}`，并逐 peer 断言 `has_ubmem`（`"Ascend currently requires direct UBMEM connectivity to every peer"`）；`deep_ep/comm/handle.py` 的 `allow_hybrid_mode` 被忽略、直接转调 physical 版。本机跨板无 UB（topo SYS）→ r9 在 `csrc/kernels/comm/hccl.hpp:90`（`num_layers > 1`）断言 |
| ③ 8 卡跨双板（升级到最新 DeepEP-Ascend v1.1 + 最新 DeepInfer 68f0edbe 的分级通信） | **本机固件/HDK 不支持：缺 CLOS scale-up 层与 UB_RTP 跨域链路** | 最新 DeepEP-Ascend（`f5ea3045`，2026-11-27，经 US 新节点 SOCKS `127.0.0.1:1081` 4 秒克隆成功）已实现 scale-up/scale-out 两级通信（`csrc/kernels/comm/hcomm.hpp` 的 `scaleup / scaleup_mem / scaleout` 端点，`physical_domain_size = (num_scaleout_ranks, num_scaleup_ranks)`）；README 写明跨域需 `UB_RTP` 通道、验证平台是 **950DT + CANN 9.2.0 + “PoC HDK … not a publicly distributed release”**。其自动拓扑发现（`csrc/comm/topology.cpp:78-107`）调用 HCOMM `TopoAddrInfoGet`，硬性要求 `level_list` 中存在 `net_layer == 1` 且 `net_type == "CLOS"`（否则 `TORCH_CHECK(false, "the device reports no scale-up network layer 1")`），并要求同一 scale-up 域内各 rank 共享 `net_instance_id` 与 EID。**本机实测**（新增探针 `/home/mch/dev/deploy/scripts/ub950_probe_topoaddr.py`，经 CANN `libtopoaddr.so` 对 8 张物理卡调用 `TopoAddrInfoGetSize/TopoAddrInfoGet`，8/8 rc=0、各 606 B）：每张卡只上报 **1 层 `net_layer=0, net_type="TOPO_FILE_DESC"`**（3 个端口 EID `…dfdf0020/28/30`，`net_instance_id=C8A362D08789` 即主机 eth1 MAC），**没有任何卡的 JSON 含 `net_layer=1`/`CLOS` 层**。另：最新 DeepInfer 68f0edbe 的设备枚举不认本机板型 `0x1a`（§4.1-5），即便固件就绪也需 ~1 行 fallback 补丁 |

**结论**：在“不允许 8 卡 PCIe 回退”的前提下，**这台 4P+4P 公开版 HDK 整机用当前可得的软件/固件栈跑不起整模型**——UB 只覆盖板内 4 卡（显存放不下整模型），跨板只有 SYS/PCIe；让 8 卡都用上 UB 所需的跨板 UB 互联（PoC HDK 的 CLOS/UB_RTP）在本机既无物理链路（topo 板间 SYS、四个 `enp*` 口 NO-CARRIER）也无固件上报。

**解锁选项（需 owner 决策，按 ROI 排序）**：

| 选项 | 内容 | 代价 / 风险 |
|---|---|---|
| D1（推荐先问） | 向华为/整机厂商索取**支持跨板 UB 互联（CLOS 层/UB_RTP）的 HDK 固件与连线方案**（即 DeepSeek README 所称 PoC HDK 配置）；到位后在**本机**升级到最新 DeepInfer `68f0edbe` + DeepEP-Ascend `v1.1`（含 DeepGEMM-Ascend 等子模块重建、板型 `0x1a` 枚举补丁、重编 C++ 扩展），按最新栈的验收跑原生 EP8 | 取决于厂商是否向非 PoC 客户提供；软件侧 0.5–1 天；无需换机 |
| D2 | 换/增一台**单板 8 卡或 UB 全互联域**的 950PR/950DT 整机 | 硬件采购/调配周期；软件即插即用（最新栈 r13 式验证重跑一遍即可） |
| D3（豁免才有意义） | 给“8 卡 PCIe 回退”过渡豁免：r13 已 `SMOKE_RESULT verdict=PASS ranks=8`，Arm A 已有 5pt 数据（N≤16 小幅收益、N=32 回退，需按 N 分档采纳），可继续完成 §5 的 P7/P8 | 无需新硬件/固件；但 owner 已明确不允许，默认不做 |
| D4（不建议） | 在旧栈上自研/魔改 DeepEP-Ascend 的两级 EP 通信（板内 UB + 板间 SYS） | 属于通信库内核工程（非部署调优），周期以周计、正确性与性能风险高、且与上游分叉 |

现状：远端 NPU 已清空（无余留进程）；旧检出上仍保留三项 ub950 修复与回退形态资产（可用但按指令挂起）。

### 4.3 一键资产与复现

- 远端：`/home/mch/dev/deploy/scripts/run-ub950.sh smoke|metrics …`（本仓 `ascend/deploy/scripts/run-ub950.sh` 同步）；补丁与诊断件 `ascend/deploy/patches/ub950/`；环境包装 `ascend/deploy/env/deepinfer-env-ub950.sh`；权重并行校验 `ascend/deploy/scripts/verify_model_shards_parallel.py`。
- 复现顺序：旧卷挂载与 bind（§3 P1）→ 应用两补丁（或从 `.pre-ub950` + patch 重放）→ 放好 env 包装 → `bash run-ub950.sh smoke`（期望 `SMOKE_RESULT verdict=PASS ranks=8`）。

## 5. ROI 排序的下一步与耗时

1. **P6 首版基线（DONE；结果仅作 8 卡回退形态的参考，按 owner 指令挂起）**：19:44:33–19:47:12 +08，`METRICS_RESULT verdict=PASS mode=graph_real rows=5`（8 卡回退、batch 2048、eplb=0、out_tokens=16、repeats=3、len 32768；启动 loadavg 3.25 / nproc 256；json `$EV/ub950-baseline-5pt.json`，日志 `$EV/ub950-baseline-20261209.log`）。五点值（N=1/4/8/16/32）：Prefill 1919.57/2788.54/2471.50/2066.62/1810.75 tok/s/rank；Decode step 13.61/29.85/39.39/51.81/69.91 ms；Decode 73.47/133.99/203.09/308.82/457.75 tok/s/GPU；每用户 73.47/33.50/25.39/19.30/14.30 tok/s/user；TTFT_est 63.1/166.1/346.9/787.3/1748.8 ms。**Arm A**（追加 `HCCL_OP_EXPANSION_MODE=AIV`+`CUDAGRAPH_BATCH_SIZE_INTERVAL=1`，`mode=graph_aiv_g1`，`$EV/ub950-armA-aiv-g1-5pt.json`）配对 delta：N=1/4/8/16 的 Prefill +8.0%/+4.7%/+7.0%/+8.8%、decode step −3.3%/−2.3%/−2.1%/−2.0%、TTFT_est −6.5%/−4.1%/−6.1%/−7.7%；**N=32 的 decode step 由 69.9 ms 恶化到 236.0 ms（−237.6%，即 3.4× 慢）、Prefill −15.7%** → 不可整包采纳（若将来获豁免需按 N 分档或拆因子）。单因子消融链（仅 AIV / 仅 graph-int1 / 仅 batch 4096）在 Arm B 启动后即被叫停（`$EV` 外：`/home/mch/dev/ub950-ablation-chain-20261209.log` 仅有 `CHAIN_START 19:54:24` 与 `ArmB` 启动行），未产出可比数据。
2. **P7 消融（PAUSED——等待 §4.4 的 D1–D4 决策；若获 D3 豁免再从以下清单续跑）**：
   - 并行/静态 EP：`DEEPINFER_PCIE_EP_STATIC_CAP_MODE=stat`（现基线）对照 `legacy(C=n)` 档、`DEEPINFER_PCIE_EP_STATIC_NOZERO`、`LEAN_CAST`；
   - 通信与图：`HCCL_OP_EXPANSION_MODE=AIV`、`CUDAGRAPH_BATCH_SIZE_INTERVAL=1`（旧机 v13.5 的两大来源，在本机 8 卡回退 + 板内 UB 下复验）；
   - 批处理：`max_num_batched_tokens` 档（512 / 2048 / 更宽）、decode 并发档与拐点；
   - 本机硬件相关：NUMA/CPU 绑核核对与对照（NPU0–3 亲 0-63,128-191；NPU4–7 亲 64-127,192-255；日志有 `bind_cpu gpu_id` 可按 rank 核对并与之对齐）、板内 UB 与板间 SYS 的通信落点（观察 EP 回退 dispatch/combine 是否可分区/成对以减少跨板 SYS 流量——需读 `userbuffer.py` 回退实现确认可行性）、`DEEPINFER_SAMPLER_FORCE_TOPK`（4096 现基线对照 1024）、v13.8 dispatch dedup 门（`mlp-dedup-gate-v138.patch`）。
   - 正确性回检：每采纳一批做一次 `run-ub950.sh smoke` + 需要时 `experiments_pcie_engram_parity.py`。
3. **P8 固化采纳组合**：把最优 env/开关写进 `run-ub950.sh`（或新 profile），复跑 5 点确认；未采纳项进“别再试”清单并写判据；回填本文件 §4–§5 与总台账 §10；公开页是否更新另行请示（脱敏政策不变）。
4. **硬件层面建议（交 owner 决策，不在本机软件范围）**：若要让 8 卡同处一个 UB 域（解锁原生 DeepEP EP8 与已公开的 v13.x 高吞吐路径、去掉回退开销），需换成单板 8 卡 UB 机型或补齐板间 UB 互联；当前 4P+4P 用回退形态已可服务。

耗时：P0–P3 约 1 小时（18:40–19:40 +08，含只读调查与全量权重校验 234 s）；r1–r13 起服排障约 45 分钟；P6 基线进行中，P7/P8 预计 1–2 小时。
