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

### 4.5 固件升级可行性盘点（2026-12-09 20:1x–20:4x +08；owner 指示「先尝试升级相关固件」，结论 **PAUSED——owner 选择“暂停固件升级”**）

**执行边界**：全程只读盘点 + 本机下载分析；**零安装包上传、零驱动/固件改动**。收尾现查：`driver=Version=25.7.0 fw=Version=7.0.9.202.200`、`procs=0`、`:23283` 无监听；远端无任何 `.deb`/25.9/26.2 文件。证据根：`/hf3fs-jd/data/tmp/ascend-ub950-20261209/fw/`（`repo/` 下 21 个接口 JSON、`pkg/` 与 `extract/`）。

**本机现状与回滚底牌**：当前驱动 25.7.0（`ascendhal_version=7.35.23`）+ 固件 7.0.9.202.200；`/opt/Atlas-A5-hdk-npu-driver_25.7.0_linux-x86-64.run` 与 `/opt/Atlas-A5-hdk-npu-firmware_7.0.9.202.200.run` 在盘，可直接作为回滚源。`/root/.bash_history` 显示前人曾装过更老的 `driver_25.7.0.1` + `firmware_7.0.9.203.200`，反复 `--full` 失败后卸载并回装 `.202.200`（包已删除）；旧卷 `/mnt/old00r/root` 仅有更老的 `25.7.rc1.12 / rc1.b085 / 7.0.9.201.200`。

表 C：可获取新版 HDK 的渠道逐条盘点

| 渠道 | 查到什么 | 判定 |
|---|---|---|
| 昇腾社区“固件与驱动”社区版（API `/firmware/community/downloadTree`，48 KB 落盘） | 产品线仅 310B/310P/910/A2/A3，**无 950/A5 目录**；页面原文“当前 950 系列产品为受限获取，如您需要下载配套固件与驱动，请点击商用版获取” | 社区版拿不到 950 新固件 |
| 商用版跳转 `support.huawei.com` | 弹**人工勾选校验**（“点击勾选框”），已交还用户，不绕过 | 未走通 |
| `support.huawei.cn`（华为支持站 .cn 域，浏览免校验）“Ascend HDK”产品线（pid 252764743） | 版本接口 `/supportgateway/software/v1/enterprise/aggregation/version` 列出 HDK 24.x–**26.1.3**；其中**唯一含 950 包的是最新发布的 `Ascend HDK 25.9.0`（2026-11-19，versionId 269512669）**：`Ascend-hdk-950-npu-driver_25.9.0_linux-x86-64.run`（99.49 MB，ESW2002004509）及 `.deb`（88.29 MB，ESW2002004507）、**`Ascend-hdk-950-npu-firmware_7.0.9.9.200.run`（6.14 MB，ESW2002004506）** 及 `.deb`（2.97 MB，ESW2002004508），均带 pgp/cms 签名；26.1.3 / 26.1.1 的包分类只有 A2/A3/910/310，**不含 950** | **包已定位且最新，但点击“下载”弹 Huawei Uniportal 账号登录框**（无会话直接开文档/下载同样被重定向到登录页）→ 无账号不可得；版本说明书/配套表也需登录 |
| 昇腾社区商用版接口（`downloadResources/commercial/*`、`firmware/commercial/list`，已解码 `productSeriesId`/`productModelId`/`modelId` 参数） | Atlas 350（modelId=37，加速模块）列出 HDK 版本 26.2.0 / 26.1.0 / 26.0.0，OS 仅 Velinux 2.0、Alinux 3、Tlinux 4.4（**无 openEuler**）；服务器类 Atlas 850(41) / 850E(42) / Atlas 950 SuperPoD(61) 为 26.2.0 / 26.1.0，OS 含 **openEuler 24.03 LTS SP4** | 更高版本 26.x 走该入口，但最终仍落华为支持站登录墙 |
| 公开 apt 镜像 `ascend.devcloud.huaweicloud.com/cann/debian`（免登录） | `software/26.2.rc1/x86-64/Ascend-hdk-950-npu-driver_26.2.rc1_linux-x86-64.deb`（99,084,488 B，与索引 `Size` 一致，sha256 `a93d5db169e6199ee9fe891b0efbbf0a27d84f22ae255d265190e69b29b42e0e`）**已下载并解包**。包身份 `ascend-hdk-950-npu-driver 26.2.rc1`（`Conflicts/Replaces: atlas-a5-hdk-npu-driver`），`version.info Version=26.2.rc1`；`device/` 固件镜像与现装 25.7.0 完全不同代：`device_sw.img` 31,549,410 B、`device_sw.bin` 77,451,858 B、`ub_port_cfg.bin` 92,530 B、`itrustee.img`、`imp_david_asic.bin`、`IMU_task.bin`、`microwatt.bin`（现装为 `ascend_950_device_sw.img` + `ascend_950_ubcfg.bin` 30,466 B 等）；含完整 DKMS 内核源码（`kernel/dkms.conf`，`TARGET_CHIP_ID=hi1980d`）与 preinst/postinst（内嵌 upgrade-tool 固件烧写逻辑）。**但仅 `.deb` 形态、无 950 固件独立包，面向 Debian/Ubuntu（DKMS），本机是 openEuler 24.03 SP4** | 免登录可得，但属非官方支持形态（需在 openEuler 手工编译内核模块并执行 deb 内安装脚本）；列为备选 |
| openEuler 原生 yum 源 `repo.oepkgs.net/ascend/cann`（昇腾 Yum 安装文档指向） | 950 驱动仅 `Atlas-A5-hdk-npu-driver-25.7.rc1`（与现装同代）；26.x 只有 A2/A3/310P；`/cann/run`、`/cann/rpm` 仅 CANN 9.x | 无 950 新版 rpm/run |

**暂停时的判定**：① 官方路线的 950 最新 HDK 已换代到 **25.9.0（驱动 25.9.0 + 固件 7.0.9.9.200，2026-11-19）**，包名/大小/文件 ID 已定位，但下载需 Huawei 账号登录；② 免登录可得的最新 950 包是 apt 镜像的 26.2.rc1 `.deb`（含新代固件镜像），在 openEuler 上属非官方支持；③ owner 20:4x 选择“暂停固件升级”→ 不执行任何升级。**25.9.0/26.2 固件是否带来 `net_layer=1 CLOS` 上报或 `UB_RTP` 跨板链路，目前仍属未验证**（需装后跑 `ub950_probe_topoaddr.py` 才能判）。

**若日后恢复，最短路径（官方、可回滚）**：华为账号登录 → 下载 25.9.0 驱动 `.run` + 固件 `7.0.9.9.200.run` 及签名并验签 → 记录 `npu-smi info`、`/etc/ascend_install.info`、topoaddr 基线 → 按《Atlas 350 加速卡安装指南》“覆盖安装场景：先固件、后驱动”执行（`firmware --full` → 按提示重启/热复位 → `driver --full` → 重启）→ 复验 `ub950_probe_topoaddr.py`（找 `net_layer=1/CLOS`）、8 卡 topo、旧 CANN 9.2.1/DeepInfer 兼容性 → 再决定是否上最新 DeepInfer `68f0edbe` + DeepEP v1.1。回滚：`/opt` 的 25.7.0 + 7.0.9.202.200 两个 `.run --full` 后重启。预期耗时 1–2 小时（含重启与复验）。

### 4.6 自研两级 UB EP 算子：在最新 DeepEP-Ascend v1.1 上修改的第一阶段实测（2026-12-09 20:4x–21:1x +08）

**owner 指示**：①「DeepEP 不支持，但你可以（让 agent）自己写个 EP 算子」②「你应该在最新版的 DeepEP 上修改」。据此确定技术路线：以 **DeepEP-Ascend v1.1（`f5ea3045`，2026-11-27）** 为基线做修改——板内 4 卡用 v1.1 的单域 UB 内核（`UBC_CTP` jetty + `UB_MEM`），板间 4+4 在 v1.1 内加“孪生 rank”跨板交换层走 HCCL。证据根 `/hf3fs-jd/data/tmp/ascend-ub950-20261209/epdev/`（源码 fork、探针、日志）。

**构建（成功）**：fork 工作树 `$EV/epdev/DeepEP-Ascend-ub950/`（= v1.1 + `third-party/deep_jit` ← DeepJIT `c1d103f4`，经 US 新节点 SOCKS `127.0.0.1:1081` 克隆）；远端 `/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950`（未覆盖环境里现有旧 `deep_ep`，用 `PYTHONPATH` 前置切换，回滚=不设该变量）。宿主扩展在本机用 `$CXX`=GCC 14.3.1 + CANN 9.2.1 编过（`bash develop.sh`，29 s，`build-2.log`/`build-3.log`/`build-4.log`）。为编译装了两个小件：`dnf install elfutils-devel-0.190-11`（DeepJIT `exception.hpp` 需要 `elfutils/libdwfl.h`；`libdw.so.1` 系统已有、DeepJIT 运行时 `dlopen`）；**compat 补丁 #0**：`hcomm.hpp` 补声明 `extern "C" HcommResult HcommChannelGetRemoteMems(...)`（`libhcomm.so` 导出该符号但 CANN 9.2.1 头文件未声明）。

表 D：v1.1 逐步解锁尝试与判定行（均为 950PR 机实跑；每步只推进一步）

| 步骤 | 改动/探测 | 判定行（日志） | 结论 |
|---|---|---|---|
| 0 基线 | 未修改 v1.1，官方 `tests/ep/test_ep.py` 8 卡（`--num-tokens 64 --hidden 1024 --num-topk 4 --num-experts 32 --skip-perf-test --test-first-only`） | `RuntimeError: scale-up topology discovery failed: rank 0..7: the device reports no scale-up network layer 1`（`epdev/t0-unmodified-8rank.log`，20:58:25） | 仅卡在拓扑发现（`topology.cpp:107`）；导入/JIT 运行时/HCCL 建 8 卡组均正常 |
| 0b 端点实查 | 新增 `epdev/hcomm_ep_dump.py`（ctypes 调 `HcommEndpointGetDescNum/GetDescs`，8/8 rc=0） | 每卡 4 个端点**全部是 `UB_CTP/UBC_CTP`(proto=4)**，**0 个 `UB_RTP`**；EID 尾码按板内序号循环：`…0020+d / …0028+d / …0030+d / …0051+d`；卡 d 与卡 d+4 的 EID 集完全相同 | 两块板各自是独立 4 卡 UB 平面；v1.1 的 scale-out 所需 `UB_RTP` 在本机不存在 |
| 1 | **补丁 #1** `csrc/comm/topology.cpp`：`read_local_topology()` 找不到 CLOS layer-1 时回退——取本卡首个 `UBC_CTP` 端点 EID 作为 scale-up 端点，instance=`ubb-<物理卡号/4>`（`DEEP_EP_UB_TOPO_BOARD_SIZE` 可覆盖）、plane=`plane_0`；8 卡组推出 `num_scaleup_ranks=4`、`num_scaleout_ranks=2`，4 卡板内组为单域 | 4 卡官方测试（卡 0–3）：拓扑发现通过，进到 `hcomm.hpp:235` 报 `HCOMM runtime exception ... Error code: 5, detail: not support feature`（`epdev/t1-4rank-patched.log`，20:59:34） | 拓扑回退有效；卡在 `HcommEndpointGetListenPort` |
| 1b 定位 | 新增 `epdev/hcomm_channel_probe.cpp`（GCC14 直连 `libhcomm.so`）：逐调用打印返回码 | `UBC_CTP` 端点：`EndpointCreate rc=0 / MemReg rc=0 / GetListenPort rc=0(port=33357 等) / Destroy rc=0` 全部通过；**`UB_MEM` 克隆端点：`EndpointCreate rc=0 / MemReg rc=0 / GetListenPort rc=5`** | 本版 HCOMM 的 `UB_MEM` 端点不提供监听端口（v1.1 假定可取） |
| 1c | **补丁 #1b** `hcomm.hpp::create_scaleup_endpoints`：`UB_MEM` 端点 `GetListenPort` 失败（rc≠0/port=0）时回退复用同卡 `UBC_CTP` 端点的监听端口 | 4 卡官方测试：到达通道建链等待，10 s 内失败 `Assertion exception (hcomm.hpp:511): status < HCOMM_CHANNEL_STATUS_FAILED_INTERNAL`（`epdev/t1b-4rank-portfallback.log`，21:07:19） | 端口回退有效；卡在 `HcommChannelCreate` 之后的建链状态 |
| 1d 定性 | 新增 `epdev/hcomm_pair_channel_probe.cpp`（同板 dev0↔dev1，server 先行 300/400 ms）：`ctp` 与 `mem` 两种端点 × 多引擎 | `ctp + AIV(4)`：`ChannelCreate rc=0` 后 `HcommChannelGetStatus` **立即 st=2 (=`FAILED_INTERNAL`)**（给 `lo` 加上 `::10:0:dfdf:20..23/128` 后同样失败，已撤销这些地址）；`mem + AIV`（自动端口或固定 39777）同样立即 `FAILED_INTERNAL`；`ctp + AICPU_TS(3)/AICPU(2)` 无建链结果；`CPU(0)`/`mem+AICPU_TS` 直接 `rc=5`（不支持） | 本机 HCOMM/CANN 9.2.1 + 公开版 HDK 25.7.0 上 **AIV 引擎的 UB 通道（`aiv_urma`/`aiv_ub_mem`）无法建立**，与端点/端口/包布局无关 |

**旁证（HCCP plog 与主机栈）**：建链时 HCCP 日志停在 `RaSocketInit: socket init:mode=1 ... family=10 ip=::10:0:dfdf:21` → `RaSocketListenStart: Input parameters: [0]th, phyId[1], localIp[::10:0:dfdf:21], port[0]`，之后无任何日志（`/root/ascend/log/run/plog/`）；主机内核 `6.6.0-159.4.3.154.oe2403sp4.x86_64` 无 UB 总线/网卡类设备（`/sys/bus` 无 `ub/ubcore`，`/dev` 无 `ub*`/`urma*`，`lsmod` 仅 `ubdevshm`），驱动 `host/` 无 UB 总线内核模块；`libhcomm.so` 内可见 `aiv_urma_channel` / `aiv_ub_mem_channel` / `aicpu_ts_ub_rtp_channel` 等后端。上游 README 自述：性能与功能在 **950DT + CANN 9.2.0 + 非公开 PoC HDK** 上验证，公开可用基线是面向 Atlas 850E 的 Q3 商用 HDK（经华为支持站申请获取），且“EP hybrid communication … remain unsupported”。→ **疑似→较确证的根因**：v1.1 的 EP 传输依赖 PoC/商用 HDK 才具备的 UB 内核栈与 HCOMM 通道能力；公开版 HDK 25.7.0（+openEuler 24.03 SP4）不具备，和 §4.5 暂停的固件升级（HDK 25.9.0/26.x）正相关。

**阶段性判定**：在最新 DeepEP-Ascend v1.1 上做“纯软件补丁”能解决拓扑发现与监听端口两处兼容问题（补丁 #0/#1/#1b 已留在 fork），但**建链失败发生在 HCOMM/驱动/HDB 栈内部，不是 DeepEP 源码层可绕过**；需要 HDK 升级（§4.5，待华为账号登录）或厂商 PoC/商用 HDK 才能让 v1.1 原生 UB 通道跑起来。补丁 #1 在 HDK 到位后可直接复用，并应再跑一次 `ub950_probe_topoaddr.py` 与 4 卡官方测试作为前置门。

**板内引擎补位路线（S1）与 HCCL rank graph 实查**：旧版 DeepEP-Ascend 经 **HCCL 自有通道 API**（`HcclCommMemReg` / `HcclChannelAcquire` / `HcclChannelGetRemoteMems`，见 `deepep-old/csrc/kernels/comm/hccl.hpp`）建 UB 通道而不直接调 `HcommChannelCreate`。

- S1 第 1 轮（`epdev/s1-board-group-run1-badtimeout.log`）：脚本设了 `HCCL_CONNECT_TIMEOUT=60` 被 HCCL 判为非法值（EI0001），`ok_ranks=0/8`——**测试脚本 bug，非 DeepEP 问题**，去掉该环境变量后重跑。
- S1 第 2 轮（未改旧引擎，`epdev/s1-board-group-run2-unpatched-legacy.log`，21:07:33）：**即使在单板 4 卡子组上也报 `handle.hpp:52: num_layers > 1`**（8/8 进程同错）。
- 定位探针（新增 `epdev/hccl_rankgraph_probe.py`，日志 `epdev/hccl-rankgraph-probe.log`，21:08:50）：直接调 `HcclCommGetHandleWithName / HcclRankGraphGetLayers / HcclRankGraphGetInstSizeListByLayer / HcclRankGraphGetLinks`，结果见 表 E。

表 E：HCCL rank graph 在本机各类子组上的上报（`layers=[0]`，单层扁平）

| HCCL 组 | num_layers / layers | instSizes | rank0 到各 peer 的链路协议（layer 0） |
|---|---|---|---|
| 8 卡全组 | 1 / `[0]` | `[8]` | peer 1,2,3（板内）：`UB_CTP/UBC_CTP, UB_MEM, PCIE`；peer 4,5,6,7（跨板）：**仅 `PCIE`** |
| 板 A（0–3）/ 板 B（4–7） | 1 / `[0]` | `[4]` | 全部 peer：`UB_CTP/UBC_CTP, UB_MEM, PCIE` |
| 板内 2 卡（0,1） | 1 / `[0]` | `[2]` | peer：`UB_CTP/UBC_CTP, UB_MEM, PCIE` |
| 跨板 2 卡（0,4） | 1 / `[0]` | `[2]` | peer：仅 `PCIE` |

→ 旧 DeepEP 硬编码 `layers[1]` 在本机（单层图、UB 链路直接挂在 layer 0）必然断言；**正确做法是按内容选层：取“对所有 peer 都有 `UB_MEM` 链路”的最高层**（老的多层拓扑仍取到原 UB 层，本机取到 layer 0；跨板组因跨板仅 PCIE 仍被正确拒绝）。已据此给旧引擎打 **legacy-ub 补丁**（`deepep-old/csrc/comm/handle.hpp::get_physical_domain_size` 与 `csrc/kernels/comm/hccl.hpp::HCCLContext` 两处选层逻辑；独立副本 `/home/mch/dev/ub-ep-dev/DeepEP-Ascend-legacy-ub`，不覆盖 site-packages 的旧 `deep_ep`，用 `PYTHONPATH` 前置切换），`bash develop.sh` 用 GCC 14.3.1 编过（`build_rc=0`，25 s，21:10:19）。

- S1 第 3 轮（legacy-ub 选层补丁，`epdev/s1-board-group-patched.log`，21:10:3x）：4 卡板内组 `domain(board group)=(1, 4) logical=(1, 4)` —— 选层成功；**`acquire_ubmem_channels`（3 个 peer 的 `HcclChannelAcquire(UB_MEM)` + `HcclChannelGetRemoteMems`）整步通过**，进到 jetty 阶段在 `hccl.hpp:235` 断言（旧代码要求所有 peer 的 `localEndpoint` 相同——本机 HCCL 给每个 peer 链路分配了不同的本卡 `UBC_CTP` EID，属扁平 mesh 的按端口打散）。
- S1 第 4 轮（追加补丁：去掉“本端端点必须相同”断言，所有 peer 通道统一开在首 peer 的本端端点上；`build-legacy-3.log`；`epdev/s1-board-group-patched2.log`，21:13–21:16）：jetty 端点逐个创建成功，但 `HcommChannelCreateWithConfig(COMM_ENGINE_AIV)` 之后 `HcommChannelGetStatus` 一直停在 `CONNECTING`，100 s 后触发 `hccl.hpp:349: steady_clock::now() < deadline`，`S1_RESULT verdict=FAIL … ok_ranks=0/8 wall_s=160.2`。与表 D 第 1d 行的独立探针一致：**HCOMM jetty 通道（`UBC_CTP`）在本机建不起来**（v1.1 路径立即 `FAILED_INTERNAL`，旧引擎直建挂到超时），而经 HCCL 申请的 `UB_MEM` 通道可用。

表 F：本机 950PR（公开版 HDK 25.7.0，openEuler 24.03 SP4，CANN 9.2.1）板内 4 卡数据面原语能力实测

| 原语 | 判定 | 证据 |
|---|---|---|
| HCCL 集合通信 / 跨板 PCIE P2P | ✅ 可用 | r13 `SMOKE_RESULT verdict=PASS ranks=8`；表 E |
| HCCL `UB_MEM` 通道（`HcclChannelAcquire` 取通道 + `HcclChannelGetRemoteMems` 取远端注册地址，可做板内直连 UB 对称访存） | ✅ 可获取 | S1 第 3 轮通过 `acquire_ubmem_channels`；表 E 中板内 peer 均有 `UB_MEM` 链路 |
| HCOMM jetty 通道（`UBC_CTP` 直建 / `UB_RTP` 跨板） | ❌ 无法建链 | 表 D 第 1d 行探针 + S1 第 3/4 轮 + v1.1 t1b；本机 HCOMM 端点无 `UB_RTP`，`UBC_CTP` 建链 `FAILED`/挂起 |

**对“自研 EP 算子”的含义**：DeepEP v1.1 与旧版 DeepEP 的 token 数据面都构建在 HCOMM jetty 之上，故“在 v1.1 上小改即跑通”的路径已走完并判定受固件/HDK 所限；若固件不升级，要继续纯软件推进就只能**绕开 jetty、以 HCCL `UB_MEM` 对称映射（板内远端写）+ HCCL P2P（跨板）重写 EP 的 dispatch/combine 数据面内核**（等于替换 v1.1 的 `impls/ep/*` 传输协议，属内核级工程，周期以天–周计、性能大概率低于 jetty 原生路径）。该取舍与“HDK 25.9.0/26.x 升级（需华为账号登录）”一并交 owner 决策。

**owner 决策（21:2x +08）**：选择 **B——纯软件自研 UB_MEM 数据面**（不升级固件，不等 HCOMM jetty）。

### 4.7 自研 UB_MEM 数据面 EP 算子：M0 冒烟已通过（2026-12-09 21:3x–21:47 +08）

**设计（全部落在 fork `/home/mch/dev/ub-ep-dev/DeepEP-Ascend-ub950` 上）**：
- **板内 4 卡**：每卡用 `aclrtMalloc` 分配对称缓冲并 `HcclCommMemReg` 注册到板内 4 卡 HCCL 子组；`HcclChannelAcquire(COMM_ENGINE_AIV, UB_MEM)` 取 3 个 peer 的 UB_MEM 通道，`HcclChannelGetRemoteMems` 取各卡对称缓冲的本端/远端 UB 地址 `peer_ptrs[4]`。token 行搬运用新写的 JIT Ascend C 内核 `ub_scatter`（`deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp`）：`peer_ptrs[dst_rank[i]] + dst_off[i] ← src_rows[i]`，按行散射到目标卡对称缓冲（dispatch/combine 共用同一字节散射内核），**完全绕开 HCOMM jetty**。
- **跨板 4+4**：孪生 rank（`r ↔ r^4`）之间走 HCCL（2 卡孪生子组的等长 `all_to_all_single` 或 P2P；待 M0b 选型），每步跨板只传“有跨板专家的源 token 行（x + 元数据）”，回程同理。
- **路由/打包/按专家重排+alignment padding/fp8 量化**：复用已验证的静态图安全 EP 编排逻辑（`StaticPCIeEPBuffer` 的 device-only 做法），只把其中 8 卡 `all_to_all_single` 换成“孪生交换 + 板内 UB scatter/回传”两级。
- **对外**：fork 内新增 `deep_ep/buffers/ub_ep.py`（`UBMemEPBuffer`，EPBuffer 兼容 API），DeepInfer v13.8 检出加 `DEEPINFER_UB_EP=1` 开关与 `userbuffer.py`/`environ.py` 小补丁；现有旧 `deep_ep` 与 PCIe 回退模块保持不动，可随时回滚。

**宿主侧新增（`csrc/ub_ep_probe.hpp`，已编入 fork 的 `_C`，`setup.py` libraries 加 `hccl`）**：`ub_ep_acquire(comm_name, local_ptr, num_bytes, rank_idx, num_ranks, tag)`（MemReg + 按“对所有 peer 都有 UB_MEM 链路的最高层”建 `HcclChannelDesc` + `HcclChannelAcquire` + `GetRemoteMems` → 返回 `peer_ptrs`）、`ub_ep_alloc/free/d2d_copy`、`ub_scatter_probe(...)`（DeepJIT 启动内核）。注意两点实现要点：① 本 TU 不能引入 CANN 的 `hccl_comm.h/hccl_rank_graph.h`（与 torch_npu 自带旧 HCCL 头冲突），故按本机 `offsetof` 实测 ABI 自带 POD 声明（`EndpointDesc` 160 B、`CommLink` 464 B、`HcclChannelDesc` 496 B、`CommMem` 24 B，`raws` 在 364 而非 368）；② `HcclChannelDesc.memHandles` 是“句柄数组的指针”，必须填 `&mem_handle`（变量地址）而不是句柄值本身——填错时 HCCL plog 报 `[CommMems] memHandle[(nil)] not found → ret[6]`（这是首轮 rc=6 的真因，ctypes 与 C++ 两版都踩了同一个坑，留证 `epdev/ub-m0-run{1,2,3}*.log`）。

**M0 判定行**：`UB_M0 verdict=PASS ok_ranks=8/8 wall_s=10.1`（`epdev/ub-m0.log`，21:47:18；8 个 rank 全部 `bad_rows=0 stray_bytes=0 … OK`，`expected_recv_rows` 各 2–12 行不等；JIT 首编后暖跑 scatter（6×2048 B）≈ 0.037–0.041 s 含 torch 同步）。JIT 内核经 fork 的 DeepJIT（bisheng）首次编译约 2.2 s。副作用：无（未动驱动/固件/现有 `deep_ep`）；`epdev/ub_m0_probe.py` 为可复跑脚本（`PYTHONPATH=<fork> python3 -u ub_m0_probe.py`）。

**M0b/M0c/M0d 支撑实验（均已通过并留日志在 `epdev/`）**：
- `ub_m0b_twin.py`（`ub-m0b.log`）：跨板孪生 rank（`r↔r^4`）用 `batch_isend_irecv` P2P 8/8 正确（919 KB 单向 0.11–1.25 ms；1 行小消息 ≈0.05–0.09 ms）；2 卡孪生子组上的 `all_to_all_single` 数据不对（弃用）→ 跨板腿定为 P2P。
- `ub_m0c_multisrc.py`：**散射行宽必须是 64 字节整数倍**——2064 B 行会让每行尾部 16–32 个 16-bit 字损坏（`ub-m0c.log`），2048/2112/2560 B 行逐字节精确（`ub-m0c-m*.log`、`ub-m0c-cb*.log`，cb=100/120/128/140 均 PASS）。`UBMemEPBuffer` 行宽取 `_row_len(h)=ceil((h+8)/256)*256` bf16（512 B 对齐；真模型 h=7168 → M=7200，14400 B=225×64）。
- `ub_m0d_fence.py`（`UB_M0D verdict=PASS ok_ranks=8/8`，0.04 s）：**UB 远端写是 posted（异步落地）**，内核返回≠对端可见；完成协议 = scatter 后同流追加 `ub_signal`（向各 dst 的 flag 槽写 epoch，必须用 `AscendC::WriteGmByPassDCache`）+ `ub_wait`（轮询本卡 flag 行，必须用 `AscendC::ReadGmByPassDCache`，v1.1 注释明言 `volatile` 不生成绕缓存读）。flag 区放在对称缓冲末尾 8 行（`[2*S*cb, 2*S*cb+8)` 行，按来源 rank 每 64 B 一格）。

**M1：`UBMemEPBuffer` 数值正确性（`deep_ep/buffers/ub_ep.py`，已在 fork 中导出）**：`UB_M1 verdict=PASS ok_ranks=8/8 cfg={'T': 16, 'H': 1024, 'K': 6, 'E': 64, 'ROUNDS': 3, 'MASK': 0.2} worst_maxabs=0.00730 wall_s=17.2`（`epdev/ub-m1.log`，22:26:36，三轮全部 OK）。设计要点/踩坑（均留证）：
- 行布局 `[payload(h) | out_slot i32 | lex i32 | weight f32 | origin i32 | 预留 2×i32]`（8 bf16 尾，放在列 `h..h+8`）；combine 回程行 `[y(h) | out_slot | origin | 0 | 0]`。对称缓冲区分 A（dispatch，`[src_brank*cb+pos]` 按**来源**分块）与 B（combine 回程，同理）；容量 `cb=stat_capacity(2n, S, 8σ, 32)`，各 rank 同式得出同值，溢出则 `RuntimeError` 而非静默越界。
- 孪生交接：每卡把“目的板≠本板”的 topk 条目逐条打成 origin=1 行（`out_slot=j`）经 P2P 交给孪生 rank；孪生把它与本卡 origin=0 行合并进本板 UB 散射；combine 时专家结果按 origin 分流：origin=0 → `index_add` 回本卡 token，origin=1 → 按 `j` 排序原路 P2P 退回，发起卡用本地 `rem_tok` 做 `index_add`，最后加 shared bias。
- 首轮失败清单（都已修并留日志）：`_pack_rows` shape 写错（`ub-m1-run1`）；把 `index_select().contiguous()` 临时张量的 `data_ptr()` 直接传给异步内核导致参数被回收（AI Core 507035，`ub-m1-run2`；改为局部变量持有 + fence 后设备同步）；dispatch 偏移按“目标”分块而接收按“来源”读（`d*cb+pos` → `brank*cb+pos`）；行宽未对齐到 `_row_len`（`_pack_rows` 仍按 `H+8` 分配 → 2064 B 行的老问题）；**组内位置 `pos` 必须用已排序的 `d_sorted` 计算（`arange(R)-cum[d_sorted]`），原先用未排序 `d` 再对偏移二次取排列，产生负偏移**（真正根因，`DBG d.dtype…pos_min=-43` 那条调试打印定位）；测试脚本模拟 `routed_experts_forward` 时漏乘 `recv_w`（`ub-m1-runN-missing-weights-in-test.log`）。
- DeepJIT 约束补充：每个 JIT 编译单元只能含 1 个 `__global__` 内核 → `ub_scatter.hpp` 用 `UB_IMPL_SCATTER/UB_IMPL_SIGNAL/UB_IMPL_WAIT` 宏裁剪。
- 真实形状压测（22:27）：decode 形（T=16, hidden=7168, topk=8, E=256）`UB_M1 verdict=PASS … worst_maxabs=0.00833`；prefill 尺寸（T=128）`UB_M1 verdict=PASS … worst_maxabs=0.01076`。

### 4.8 自研 UB_MEM 形态接入 DeepInfer v13.8 与真模型验证（2026-12-09 22:2x 起 +08）

**接入改动（归档 `ascend/deploy/patches/ub-mem-ep/`：`deepep-v11-ub950-fork.patch` + `deepinfer-v138-ubep-integration.patch` + `run-ub950.sh` + README）**：
- fork 端：`deep_ep/buffers/ub_ep.py`（`UBMemEPBuffer`，另存可读全文 `ub_ep.py`）、`csrc/ub_ep_probe.hpp`、`deep_ep/include/deep_ep/impls/comm/ub_scatter.hpp`。
- 旧检出端 3 文件：`environ.py` 增 `DEEPINFER_UB_EP`；`userbuffer.py::allocate_ep` 增 UB_EP 分支（`from deep_ep import UBMemEPBuffer`，日志 `Created UBMemEPBuffer (ub950 UB_MEM two-level EP) …`）；`v4_modules/mlp.py` 把 `DEEPINFER_UB_EP` 与 PCIe 回退同列（dispatch 传 bf16 激活、收端本地量化 fp8）。原文件备份 `*.pre-ubep`。
- `run-ub950.sh` 增 `UB950_PROFILE=pcie|ubmem`（默认 `pcie` 向后兼容）。`ubmem` 设 `DEEPINFER_PCIE_EP=0 DEEPINFER_UB_EP=1`、`PYTHONPATH` 前置 fork、`DEEPINFER_ENFORCE_EAGER=1`（v1 主机编排实现不可 graph 捕获 → decode 走 eager；Engram 仍由 `DEEPINFER_PCIE_ENGRAM=1` 走 `PCIeEngramBuffer`）。
- 真实模型运行参数（自基线日志读出）：`num_max_tokens_per_rank=2048, hidden=5120, num_topk=6, use_fp8_dispatch=True`。

**真模型冒烟迭代（`UB950_PROFILE=ubmem bash /home/mch/dev/deploy/scripts/run-ub950.sh smoke`；日志 `$EV/ub950-ubmem-smoke-run{1,2,…}.log`）**：
- run1（`ub950-ubmem-smoke-run1-ipcname.log`，22:29–22:31）：8/8 rank `Created UBMemEPBuffer 7.61 GiB` 成功，但首层 dispatch 的 `ub_ep_acquire` 报 `HcclChannelAcquire(UB_MEM x3) rc=2`。plog 根因 `rtSetIpcMemoryName errNo 0x500000f (507899), ptr=…, byteCount=579735552`——**用 torch 缓存分配器张量充当大块（~553 MiB）对称缓冲在引擎进程里 HCOMM 端点注册失败**（独立探针进程里 525 MB 尚可通过，属分配器/进程状态相关）。修法：对称缓冲改用 `aclrtMalloc`（`_C.ub_ep_alloc`，huge page，同旧引擎），收发用 `_C.ub_ep_d2d_copy` 把已用行块取到 torch 张量再处理；M1 复验仍 `PASS`（`worst_maxabs=0.00833`）。
- run2（`ub950-ubmem-smoke-run2-emptyfp8.log`，22:34–22:36）：**prefill 全通并进入 decode 步**，在 decode 某层 `topk_idx.shape=[1,6]` 处报 `IndexError: index 0 is out of bounds for dimension 0 with size 0`（`mlp.py:438 hidden_states[0]`）——本 rank 该层收到 0 行（`m_recv==0`，小批量 decode 很常见）时 fp8 分支返回了空 bf16 单张量而非 `(fp8, sf)` 元组。修法：`m_recv==0` 且 `use_fp8_dispatch` 时保留 1 行 dummy padded 行（对 1×hidden 零张量做 `per_token_cast`），psum 全零——与旧 `StaticPCIeEPBuffer` 的 `m_pad_max+1` 行布局一致。
- run3（**PASS**，`ub950-ubmem-smoke-PASS-20261209.log`，22:37:47 启动、22:39:17 完成建缓冲、22:40:3x 结束）：**`SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8 wall_s=17.198 tokens_per_s=0.47 len=16384 batch=2048`**，`SMOKE_SAMPLE dp=0 text='____\n我先来：\n杭州，湖'`。→ 自研 UB_MEM 数据面 EP 算子首次在真模型上以 `UB950_PROFILE=ubmem` 跑通 prefill + decode（eager），8 卡参与。
- 生成文本说明：`SamplingParams` 默认 `temperature=1.0` 且 `seq_seed` 随机（`deepinfer/sampling_params.py`），故 ubmem 与 PCIe r13（`'我在头条发了关于守城的5篇文章'`）文本不同属随机采样预期，不作为数值证据；真模型确定性等价另用贪心对照（`examples/ub950_greedy_check.py`，`run-ub950.sh greedy`：temperature=0、2 条固定 prompt、16 token，8 dp_rank 全打印 token id，`pcie` 与 `ubmem` 各跑一次逐条比对）。

**5 点指标（`UB950_PROFILE=ubmem bash run-ub950.sh metrics --seqs 1,4,8,16,32 --mode-label eager_ubmem --out_json /home/mch/dev/ub950-ubmem-5pt.json`）**：
- run1（`ub950-ubmem-metrics.log` → 归档 `ub950-ubmem-metrics-run1-realloc-hang.log` + `ub950-ubmem-5pt-run1-partial-N1.json`）：N=1 完成并写出部分行——**eager 口径 N=1：Prefill 237.6 tok/s/rank（graph PCIe 基线 1919.6）、decode step 139.69 ms（基线 13.61）、tok/s/GPU 7.16（基线 73.47）≈ 慢 10×**，符合“host-orchestrated、无 graph 捕获、每层两次 UB fence 主机同步 + 孪生 P2P”的 v1 预期（性能优化见 §5）。随后在 N=1→N=4 切换后冻结：stats 日志显示 N=1 结束后引擎空转 1000 步（`running 0 | pending 4`，各 dp 副本空闲步不对齐），约 22:45:00 起无输出，22:48:48 以 `combine → _p2p_rows → cnt_in.item()` 的 507001/EI0002（等待 peer 1 的 Notify 超时，HCCL_EXEC_TIMEOUT=200）爆出。根因：**`_ensure_sym` 按每次调用实时 T 计算容量并现场重分配**——空闲漂移后各板 rank 在 N=4 prefill 处于不同分块/步位（T 不等），跨容量边界的 rank 单独重分配（换对称缓冲地址、epoch 清零、flag 偏移改变），板内 `ub_wait` 永远等不到对端新 epoch → 挂起。修法：**构造 `UBMemEPBuffer` 时按 `num_max_tokens_per_rank × num_topk` 一次性固定容量**（真模型 2048×6 → cb=6719 → 对称缓冲 578,027,520 B/卡），运行期不再重分配，`cb`/flag 偏移/epoch 在所有 rank 恒定；不同 rank 的 T 暂时不等由动态计数 + 定长行处理。M1 复验仍 `UB_M1 verdict=PASS ok_ranks=8/8`。
- run2（`ub950-ubmem-metrics-run2-p2p-race-hang.log` + `ub950-ubmem-5pt-run2-partial.json`，22:54:45 启动、22:58:09 写出 N=1 行、约 22:59:3x 冻结、23:03:17 首发超时）：固定容量后仍在 N=1→N=4 阶段冻结，**证明重分配不是根因**（但固定容量仍是必要加固，保留）。N=1 行（eager 口径）：Prefill 262.14、decode step 142.43 ms、tok/s/GPU 7.02。逐 rank 首错表定位真因：**r7 于 23:03:17 首错在 `combine → _p2p_rows → cnt_in.item()`（孪生子组内等待 group 局部 rank 0 = 全局 r3）**；r3 于 23:04:32 才错在**下一层 dispatch**（`mlp.py:619`）的 P2P 点；其余 6 个 rank 于 23:05:44–45 同样错在 dispatch。即 r7 还停在 L 层 combine 的孪生交换，而 r3 已越过它进入 L+1 层 dispatch——**同一 2 卡孪生子组上每层 4 次“小计数消息 + 条件行载荷”的 `batch_isend_irecv` 微交换发生跨层错配**（`isend` wait 返回不代表对端已收完；8 B 计数与 `[rows, M]` 行载荷宽度不同，快的一侧把下一层的计数消息发给了慢的一侧仍挂着的载荷接收），运行数千次交换后命中成环等。M0b 当初只验证了单次 P2P 的正确性/时延，没覆盖长循环配对稳健性。
- **传输修正（已实施）**：孪生交换 `_twin_exchange` 改走**调用方 8 卡 EP 组上的两次全局有序 `all_to_all_single`**——① 计数：输入向量仅 `[twin]` 槽为 `cnt_mr`、其余 W−1 槽为 0，输出 `cnt_out[twin]` 即孪生将发来的行数；② 载荷：输入把全部 `cnt_mr` 行路由到 `[twin]` 槽（其余 0 行），按精确 `in_splits/out_splits` 收 `recv_cnt` 行。全组集合每层顺序一致，无按序配对竞态，与旧 `StaticPCIeEPBuffer` 依赖 8 卡 `all_to_all_single` 的成功模式同构；`__init__` 不再创建 4 个孪生子组（只建 2 个板内子组）。M1 复验 `UB_M1 verdict=PASS ok_ranks=8/8`（33.7 s）。
- run3 链路（`run_ubmem_chain.sh`）：smoke `SMOKE_RESULT verdict=PASS ranks=8`；5 点 metrics 完整产出 N=1/4/8/16 四行（`ub950-ubmem-5pt.json`）后在 N=32 prefill 因固定 per-dst 桶容量 `cb=6720` 溢出（路由相关偏斜，非独立 Binomial 假设），四行结果与根因分析并入 §4.9 的 v2 重写。

**副作用清单**：`lo` 上临时加的 4 个 IPv6 地址已删除（现仅 `::1/128`）；`elfutils-devel` 已装（可留，编译依赖）；现有 site-packages 里的旧 `deep_ep` 未动；950PR 驱动/固件/HDK 未动；新增文件仅在 `/home/mch/dev/ub-ep-dev/`。

### 4.9 v2 性能重写：探针数据、静态 decode 图捕获路径与实测（2026-12-09 23:3x–12-10 00:xx +08）

run3（`eager_ubmem`）取得 N=1/4/8/16 四行后在 N=32 prefill 因固定 per-dst 容量 `cb=6720` 溢出（`cnt_dst=[…,8124,…]`，32 条相同长 prompt 导致路由强相关，远超独立 Binomial 假设；证据 `ub950-ubmem-metrics.log` 23:22:31）。同时 v1 慢 ~10× 的根因逐项测量确认（表 G），据此做 v2 重写：

表 G：v2 设计探针（950PR 8 卡实跑；脚本与日志见 `$EV/epdev/ub_m0{e,h,i,j,k,3,m1,m2}*`）
| 探针 | 事实与判定行 | 对 v2 的决策 |
|---|---|---|
| M0E 8 卡稀疏 split a2a | C=3/6/64/154 字节级 PASS；C=154×5376 bf16（1.66 MB/向）时延 0.102 ms；**NPU graph 捕获+重放 PASS**；2 卡子组 a2a 在本机不可用（非零 split 校验失败/零 split 返回错数据） | 跨板孪生交换固定走 8 卡 EP 组的显式零 split `all_to_all_single`：静态 decode 单次集合、形状由 T 决定、可图捕获、全局有序无死锁 |
| M0H 远端窗口 DMA | `aclrtMemcpy(peer_ptr)` 返回成功但读回不符 | UB_MEM 远端窗口只能由 AIV 内核写；本地拉回可用异步 `aclrtMemcpyAsync` |
| M0I 段拷贝内核 | 原标量 `ub_scatter` 仅 2.2 GB/s（12288 行 61 ms）；新 MTE2/MTE3 双缓冲经 UB 段拷贝为 **59.8–90 GB/s（12288 行 2.2 ms，27×）**；SIMT 512 线程版 26–31 GB/s；无主机同步写→自动 epoch 栅栏→异步拉回 3 轮字节级 PASS；异步 D2D 与自动栅栏均可被 NPU graph 捕获 | 采用 MTE 段拷贝内核（`ub_copy.hpp`）+ 自动 epoch 栅栏（设备端 int64 计数器，单调 `>=` 比较）+ `aclrtMemcpyAsync`；v1 的 `==` 栅栏在流水 epoch 会错过中间值（M0E 首版即挂死），已改 |
| M0J 零行 a2a | 8 卡显式 split 支持 0 行输入/输出（tensor shape `(0,M)`） | 动态 prefill 孪生集合可按精确计数无条件参与 |
| M0K 动态计数可见性 | MTE 段拷贝读取**设备端动态行数**（bypass DCache）+ 自动栅栏 + 异步拉回，无主机同步 5 轮全 PASS | 段描述可整段留在设备侧，无需 host 回读 |
| M1 数值对拍 | 动态 prefill 路径（精确计数矩阵+动态块前缀）：默认 PASS（worst_maxabs 0.0073）；T=16/H=7168/K=8/E=256 PASS（0.0088） | 动态路径按精确 4×4 计数矩阵布局，`capA=8·n_max`、`capB=2·n_max` 为硬上界（不再有 per-dst 桶溢出） |
| M2 静态 decode | eager 3 轮 + **NPU graph 捕获后换路由重放 3 轮** 8/8 PASS（worst_err 0.032，BF16），overflow_report 0/0 | 静态路径全 device-only（无 `.item/.cpu/nonzero`），定长 per-(src,dst) 桶 + 掩码；修复两处初版缺陷：① pos_pad 为专家排序序而接收槽位为接收序，combine 元数据需经 perm/按来源排序对齐；② 未写槽会残留旧层数据，改为发送端每步用 64B 段拷贝发布 4×int64 计数、接收端行掩码过滤 |

v2 实现要点（`deep_ep/buffers/ub_ep.py`、`ub_copy.hpp`、`ub_scatter.hpp`）：① 构造时一次性分配对称缓冲：区域 A `capA=8·n_max` 行、区域 B `capB=2·n_max` 行、尾部 8 行 flags + 每源 64B 计数元数据（真模型 5120/2048/6 → 122888 行 ≈ 1.32 GB/卡）；② 栅栏改为 `ub_signal_auto/ub_wait_auto`，epoch 存设备内存，图内重放自增，单调比较；③ decode（`num_max_tokens_per_rank < 构造上限`）走静态路径：稀疏 8 卡 a2a 定长 n 行、板内 per-dst 桶容量 `stat_capacity(2n, 2S, 8σ, +32)`、组合元数据在 dispatch 期预对齐、fp8 路径跳过 bf16 `rx_pad` 直接对有效行 `per_token_cast` 散射进持久 fp8/SF 缓冲（padding 保持初始零）、异步拉回+无主机同步；④ prefill 走动态路径：精确 4×4 计数矩阵、动态块前缀偏移、MTE 段拷贝、异步拉回、combine 孪生回传复用 dispatch 已知计数（单次 a2a、无计数交换）、参数键排序改 float32（绕开 NPU int64 argsort AiCpu 慢路径）。

真模型结果：
- eager smoke（`ub950-ubmem-smoke-eager-v2.log`，00:16–00:18）：**PASS**，1.32 GB/卡注册成功，`SMOKE_RESULT verdict=PASS ranks=8 wall_s=17.762`。
- graph smoke（`ub950-ubmem-smoke-graph-v2.log`，00:20）：**PASS**，`All graph capturing finished in 1.9s`，`SMOKE_RESULT verdict=PASS ranks=8 wall_s=7.291`（17.762 → 7.291 s）。
- **贪心 token 对照判定为无效口径（首轮失败留证）**：`ub950-greedy-{pcie,ubmem}.log` 中两形态各 rank 的贪心序列均不一致。排查证据（`$EV/ub-greedy-diag*.log`）：① `SamplingParams(temperature=0.0)` 被归一为 `SAMPLING_EPS=1e-5`；单测 `fused_sample/process_sampling` 在 temp=1e-5 或 `top_k=1` 下候选 token 与逐位 argmax 完全一致且跨 seed 稳定（候选是 topk 空间下标，映射回词表后与 argmax 相同）；引擎侧钩子确认实际传给采样器的 `temperatures=1e-5`、`cand==am`。② 关闭 EPLB、同 rank 同一引擎连跑两次完全相同的 `top_k=1`/温度 0 请求，输出 token 序列仍不同（pcie 基线自身即非确定性）→ 非采样器单侧问题，该模型/NPU 前向对微小数值差异高度敏感，贪心轨迹会分叉。
- **教师强制 logprob 对照结果（FAIL/不可作严格等价门，首轮与复跑均留证）**：`run-ub950.sh parity`（`golden_token_ids` 固定 8 步轨迹、`temperature=1.0`、`sampler_force_topk=0` 取全词表真实 logprob）共跑 pcie 两次（run1/run2，eplb=0）与 ubmem 一次；`ub950_parity_compare.py` 聚合（16 sample×8 位）：
  - pcie run1 vs run2（基线自噪声）：mean|Δlogprob| **0.522**（max 5.313；top1 一致 99/128=77.3%；跨 rank top1 73.2%）；
  - pcie run1 vs ubmem：mean|Δlogprob| **1.524**（max 6.753；top1 68.0%）；pcie run2 vs ubmem：1.546 / 65.6%；ubmem 跨 rank top1 92.0%。
  - 结论：pcie 基线自身两次独立运行就有 ~0.5 nat 平均 logprob 抖动（模型含 mHC/Sinkhorn/fp8 量化对微小扰动放大），且两形态 combine 累加分组顺序不同（pcie 单次 a2a 源序累加；ubmem 板内 own 与孪生回传两段累加），跨 profile 差异大于基线自噪声、未通过严格等价门。**自研算子正确性以独立 torch 参考测试验收**：真实维度（E=416/H=5120/K=6/align=256）动态 bf16 `UB_M1`（maxabs 0.0073）、静态 eager+NPU graph `UB_M2`（T=4/T=2，err 0.023–0.028）、fp8 dispatch 反量化逐行对拍 `UB_M4`（动态/静态有效行全中、psum 一致），均 8/8 PASS；pcie 参照从未做过同级别参考验证。若 owner 要求模型级 bitwise 等价，需统两边 combine 累加精度/顺序（如 fp32 累加）后另立验收，不在本轮“优化耗时”范围内。
    - M2 T=2 首轮失败留证（`ub-m2-t2.log` 首轮 00:58）：测试脚本 `make_case` 对 T=2 仍写 `ti[2,:]` 触发 IndexError，先崩 rank 的异常导致其余 rank 在 HCCL 上等待超时（报 `HcclAlltoAllV`）；修脚本对 T<3 加保护后复跑 `UB_M2 verdict=PASS ok_ranks=8/8`（T=2，err 0.023），非算子缺陷。

- **v2 优化批次（v2.1，01:15 前后）**：在 v2 首版指标基础上实施三项低风险优化：① 静态/动态 combine 将 `x[pos_pad]` 与 `[order_back]` 两次大 gather 合并为一次（dispatch 期预算 `comb_idx`）；② 动态 prefill 改用 lean-cast（只对接收有效行 `per_token_cast` 后散射进零初始化的 fp8/SF 缓冲，跳过 bf16 `rx_pad` 整块分配/零/拷贝）；③ 动态 dispatch 用一次 `(rem_mask.sum, own_mask.sum)` 汇总同步 + argsort 截取替换两次 `torch.nonzero` 形状同步。同步修 M2 测试 T<3 边界。v2.1 复验：`UB_M1/UB_M2(T=2,T=4)/UB_M4` 全 8/8 PASS；最终 graph smoke `SMOKE_RESULT verdict=PASS ranks=8 wall_s=7.291`（`ub950-ubmem-smoke-graph-v2.1.log`）。

**5 点性能指标（表 H；`UB950_PROFILE=ubmem bash run-ub950.sh metrics --seqs 1,4,8,16,32 --mode-label graph_ubmem --out_json /home/mch/dev/ub950-ubmem-5pt-v2.json`，`METRICS_RESULT verdict=PASS mode=graph_ubmem rows=5`，JSON `$EV/ub950-ubmem-5pt-v2.json`，日志 `$EV/ub950-ubmem-metrics-v2.1.log`；01:12:09 启动 loadavg 9.95/13.13/10.78，nproc 256）**：

口径：ubmem 列 = `graph_ubmem`（decode NPU graph 捕获 + prefill 动态 eager，UB_MEM 两级 EP）；对比列 = `graph_real`（r13 PCIe 回退 `StaticPCIeEPBuffer` + NPU graph，19:44 启动 loadavg 3.25，nproc 256；`$EV/ub950-baseline-5pt.json`）。两表共用 batch 2048、max_model_len 32768、eplb=0、out_tokens=16、repeats=3；吞吐均为每 rank/每卡口径，TTFT_est 为扣 harness 固定开销的派生值。NPU util 本轮未独立采集（表中标 N/A）。

| N | Prefill tok/s/rank（ubmem，NPU util N/A） | Prefill PCIe 基线 | Prefill Δ | Decode step ms（ubmem） | Decode step PCIe 基线 | Decode Δ | tok/s/GPU（ubmem / PCIe） | TTFT_est ms（ubmem / PCIe） |
|---|---|---|---|---|---|---|---|---|
| 1 | **1396.2** | 1919.6 | −27.3% | **12.99** | 13.61 | −4.6% | **77.0 / 73.5** | 81.0 / 63.1 |
| 4 | **3221.6** | 2788.5 | **+15.5%** | **28.18** | 29.85 | −5.6% | **141.9 / 134.0** | **146.1 / 166.1** |
| 8 | 2071.4 | 2471.5 | −16.2% | **38.62** | 39.39 | −2.0% | **207.1 / 203.1** | 405.5 / 346.9 |
| 16 | 1725.1 | 2066.6 | −16.5% | 53.78 | 51.81 | +3.8% | 297.5 / 308.8 | 934.9 / 787.3 |
| 32 | 1495.9 | 1810.7 | −17.4% | 77.92 | 69.91 | +11.5% | 410.7 / 457.7 | 2110.2 / 1748.8 |

**表 H 口径更正（2026-12-10 10:2x，owner：「我关心的是整个节点的推理性能，不要按单卡计算」）**：本机 8 张 950PR 是**一个 EP8 实例**——8 rank 进程各占 1 卡、同一时刻只跑同一批 N 路请求（每个 rank 都冗余算同一批、仅 dp_rank 0 上报），不存在 8 个可各自接流的独立副本。因此：`prefill_tok_s_per_rank = (pt_long−pt_short)·N/Δt` 就是**整节点**对这 N 路的合计新 token 吞吐（例：N=4 时 4 路×95 个新 token ÷ 墙钟 = 3221.6 tok/s 整节点）；`decode_tok_s_per_gpu = N/decode_step` 就是**整节点** N 路合计吐字（N=1 时 77.0 tok/s 即整节点单路用户速度，N=4 时 141.9 tok/s 为 4 路合计/35.5 tok/s/用户）。脚本里的 `*_agg7 = EP ×` 字段（`ub950-ubmem-5pt-v2.json` 的 `prefill_tok_s_agg7`/`decode_tok_s_agg7`，以及旧页「7 rank 聚合」说法）是按"每 rank 独立 N 路 × 8 副本"外推的名义值，**不是本机实测、不可发布**；JSON 的 `config.npu_summary` 仍写「7x Ascend 950PR (PCIe, no UB)」也是旧脚本残留标签。对外一律用整节点口径（公开页表 2 于 module `2026-12-10.2` 改为「整节点 Prefill / 整节点 Decode / 单路用户」，不再出现"/卡"或"/GPU"）。下表列名沿用脚本原名，读数按上述整节点口径解读。

**表 H decode 列与 PCIe 对照列证伪（2026-12-10 14:xx +08，详见 §4.11）**：旧 `experiments_pcie_metrics.py` 用 margin 差分
`(median_wall(out=1+K)−median_wall(out=1))/K` 抽 decode 步长，两次墙钟都含调度占位步与 harness 固定开销，差分结果（N=1
12.99 ms≈77 tok/s、PCIe 13.61 ms 等）是**伪影**：同引擎日志 `engine_step:decode` 约 38–40 ms、公网 API 实测约 30–40 ms/token，
与逐步直接计时基线 38.11 ms 一致。表 H 仅保留作历史；v2.2 口径见 §4.11 表 L（逐步直接计时同表重跑，含 N=1 优化后与 PCIe 回退），v2.3 ROI-2 后的当前口径见 §4.12 表 O（同表重跑 ubmem + pcie）。

对比 v1（eager，旧 margin 口径，同样受伪影影响，仅作历史）：N=1 decode step 130.75→12.99 ms（**10.1×**），N=4 234.56→28.18（8.3×），N=8 263.08→38.62（6.8×），N=16 308.74→53.78（5.7×），N=32 由容量溢出失败→77.92 ms 完成；Prefill（整节点，脚本列名 tok/s/rank）N=1/4/8/16 由 236/284/272/262 → 1396/3222/2071/1725 tok/s（4.4–11.3×）。v2.1 相对优化前 v2：Prefill +18.0%/+23.4%/+7.6%/+3.9%/+2.9%，decode N=16 −2.7%，其余在负载噪声内（v2: 12.64/28.24/38.00/55.27/77.26 ms）。N=1 Prefill 仅 1396（基线 −27%）主因动态 prefill 每层仍有 ~4 次主机同步 + 双跳（孪生/板内）行拷贝；N≥16 decode 落后 4–11% 主因静态路径每层 3 次 MTE 拷贝（板内 60–90 GB/s）+ 计数元数据小内核与接收固定 C_bd 桶（T=32 时 m_recv=528 行）；见 §5 后续 ROI 项。

### 4.10 对外售卖 API（OpenRouter 供应商形态；2026-12-10 09:1x–09:5x +08，owner 指令「把950pr的demo做成可供OpenRouter售卖的模式，需要给出api」）

**结论**：950PR 的 UB_MEM v2.1 形态已从离线基准做成常驻 OpenAI 兼容服务并挂到现有公网域名子路由：Base URL `https://api.ai4everyone.top/ascend-950pr/v1`、Models URL `…/ascend-950pr/v1/models`、模型 `deepseek-v4.1-flash`、独立测试密钥 `/home/mch2/.passwd_openrouter_provider_key_950pr`（0600；服务端只存 sha256）。公网定稿验证 14/14 项全过（10 个极小模型请求，输出上限合计 496 token，17.5 s）。交付件 `ascend/deploy/serving/`（README 有部署/回滚/全部首轮失败），供应商接入单 `docs/openrouter-950pr-provider.md`，证据 `/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`。

表 I：售卖 API 里程碑与判定行（时刻 +08）

| 时刻 | 动作 | 判定行 / 结果 | 证据（`/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/` 除注明外） |
|---|---|---|---|
| 09:1x | 盘点 DeepInfer 能否常驻服务 | 找到两处关键事实：① `run-ub950.sh` 只跑离线批；② 空闲后每次 `generate` 先空转 ~70 个占位 decode step（默认 `DEEPINFER_PREFILL_ATTEMPT_INTERVAL=70`，11-03 旧机 probe 已记录 69–71 step / 2.7 s）。服务自建 step 循环并把两档尝试间隔设 1，且只在有待处理请求时才 `step()` | 旧机 `examples/experiments_engine_overhead_probe.py` 结果（远端 `/home/mch/dev/bench-noub/engine_overhead_probe.json`） |
| 09:18 | 首跑起服 | FAIL：`ImportError: UBMemEPBuffer`（运行时改 `PYTHONPATH` 不影响 `sys.path`）→ 修 `sys.path[0]` | 本仓 `ascend/deploy/serving/README.md` §8-1；`server-run1.log`（远端 evidence 目录） |
| 09:27–09:30 | 本机 smoke #1 | FAIL：rank 0 拿到空 `peer_conns` 假死 180 s → 先建 8 根管道再起进程；加 `PR_SET_PDEATHSIG` | README §8-2；`verify-local-smoke-1.json` |
| 09:33:59 | 本机 smoke #2（HTTP，3 个模型请求，144 token） | `UB950_PROVIDER_VERIFY verdict=PASS mode=smoke items=10 ok=10 failed=0 model_requests=3 max_tokens_sum=144 dur_s=5.4` | `verify-local-smoke-2.json` |
| 09:34 / 09:41 | 本机 full #1 / #2（4 路同批并发闸） | 两次触发设备 AIVEC 内核异常（`ScatterElementsV2_high_performance`，error 334；rank 4 与 rank 2 各一次，PTA 507011），整组重启；#1 为 13/14、#2 为 12/14（后者另含测试脚本 thinking 上限 64 截断答案的用例问题，已改 160） | README §8-3；`verify-local-full-1.json`、`verify-local-full-2.json`；远端 `/root/ascend/log/debug/plog/plog-892020_*.log`、`plog-896567_*.log` |
| 09:42–09:45 | 定稿执行形态 | 改**串行单路**：`max_num_seqs=1`（仅捕获 batch=1 decode 图；当时引用的 N=1 12.99 ms/step≈77 tok/s 系旧 margin 伪影，14:xx 已证伪，v2.2 生产等价真值 18.70 ms/step≈53.5 tok/s，见 §4.11）、`max_concurrent=4`（1 执行+3 排队）；launcher 退出路径改 `os._exit` 防停机挂死；服务加自签 TLS | README §3、§8-3/4/7；`UB950_API_READY 2026-12-10T09:45:43+0800 scheme=https … max_num_seqs=1 max_concurrent=4 … duty=0.5/300s` |
| 09:44–09:48 | 第二 frpc 隧道 + 两台 edge 子路由 | 中继端口 6095 被云防火墙过滤（frpc 显示 success 但外网不可达）→ 改 6028 可达；edge 首跑缩水闸因注释含 `reverse_proxy` 误报 → 改写后 `EDGE_UB950_APPLY verdict=PASS edges=2 action=apply stamp=20261210T094853`，r640-63/64 各 `UB950_EDGE_ROUTE verdict=PASS blocks=203->203 probes=docs=401,gitlab=200,dsh-alpha-mch=401,api=503 route_probes=api@950/healthz=200,api@950/v1/models=200` | `edge_apply_1.log`、`edge_apply_2.log`；README §8-5/6 |
| 09:49:30–09:49:48 | **公网定稿验证**（真实证书 TLS + 两 edge + frps 6028 + 自签回源 + 950PR；`--mode full`） | `UB950_PROVIDER_VERIFY verdict=PASS mode=full base=https://api.ai4everyone.top/ascend-950pr/v1 items=14 ok=14 failed=0 failed_items=- model_requests=10 max_tokens_sum=496 dur_s=17.5 ts=2026-12-10T09:49:48+0800`。含非流式/流式（TTFT 717 ms/20 token 1364 ms）、工具调用非流式+流式（`get_weather {"city":"杭州","days":2}`）、多轮工具回填、thinking 模式（reasoning 107 字符 + 「鸡 5 只，兔 3 只。」）、并发闸（6 并发送达→4×200 逐个跑完 + 2×429 `concurrency_cap`） | `verify-public-full-1.json`、`public-verify-server-tail.log` |
| 09:49:49 | 验证后服务状态 | `/healthz` → `batches=10 completion_tokens=278 busy=0`；实例未重启、无 507011/aivec | `public-verify-server-tail.log` |

**口径边界**：不改写 §4.9 的性能数字（仍以 `graph_ubmem` 五点表为准）；售卖单路时延是公网端到端实测的量级值，不是 SLA。串行单路是对 AIVEC 内核异常的规避而非根因修复（根因未定位，只标疑似），要开多路同批必须先定位并重跑 full（v2.3 更新：AIVEC 334 根因已定位并加三层修复/守护，见 §4.12 表 P；开批剩余门为服务多请求调度器 + 并发 full/功耗复核）。旧 `/v1`（h3c 线）2026-12-10 09:10–09:49 现读 `/healthz`、`/v1/models` 均 503（Caddy 无健康上游），不再作为主推售卖端点。

表 J：公开页三页压缩到 ≤2 页 A4 + 发布（2026-12-10 09:5x–10:1x +08；owner「该页及其子网页太冗长，必须压缩到 2 页 A4 以内」）

| 时刻 | 写集 / 提交 | 动作与判定行 | 证据（`/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`） |
|---|---|---|---|
| 09:5x | `mch/deepseek_infer` `site/`（提交 `43a512c`，前一笔 `acf2cf5` 为售卖 API） | 三页重写为打印优先版式；`SITE_GEN verdict=PASS pages=3 bytes=25217`（旧 flash 单页 26,783 B）；两次生成合并 sha256 `a49e66ce0d57c28c` MATCH；`PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0`（首跑因键名 `serving_note` 命中 `token:serving_` FAIL 1 → 改 `api_note` 后 PASS）；`SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2 per_page=llm:1,deepseek:1,flash:2 cluster_pdf_bytes=729007` | `a4-run1.json`（压缩首轮即 2 页）、`a4-final.json`、`a4-final/cluster.pdf`、`a4-final/cluster-page-{1,2}.png`（人工复核版式） |
| 10:01:47–10:02:07 | 生产者工作树 `/data/dev/.worktrees/infra-opensource-merge-20261105/ops/opensource-deploy` | `module_release.py` dry-run PASS → 真发 `MODULE_RELEASE verdict=PASS module=deepseek-flash pages=3 skipped=0 registry_sha256=a634708b28135bf5 registry_unchanged=0`（module `2026-12-10.1`；SSH key 用 `/home/mch2/.ssh/id_ed25519`，默认 `/home/infra/...` 对 mch2 不可读） | `module-release-2026-12-10.1.dryrun.json`、`module-release-2026-12-10.1.json`、`.log` |
| 10:02:19–10:02:45 | 同上 `publish_opensource.py compose-index` | check-only：`OPENSOURCE_INDEX_PV verdict=PASS version=v16 entries=16 core=8d18f134e8ce bumped=1 cards=30` / `changed=1 new=414ff1e8c02a0205`；`--i-confirm`：`OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 index_sha=414ff1e8c02a0205`（PUBLIC_READ ×3 同 sha）。**首轮残留**：发布成功后写本地 `data/index-page-versions.json` 报 `PermissionError`（infra 属主工作树 mch2 无写权）→ 工具 rc=2，但线上已发布、工作树零 diff；该本地台账仍停在 v15，线上首页版本标签由周期 `opensource-site` 流水维护（本次线上仍标 v16，与上一版同号不同内容；mch/web 镜像版本已按 live_changed 记 v17 区分） | `compose-check-2026-12-10.log`、`compose-run-2026-12-10.log` |
| 10:03:34–10:03:49 | 新 web worktree `/data/dev/wt-dsflash-web-950pr-20261210`（分支 `docs/deepseek-flash-950pr-compact-20261210`，基于 `origin/main 8368862bb`） | `sync_upstream_pages.py --check` → `CHECK_NEEDED changed=4`；`--write` → `OPENSOURCE_SYNC verdict=PASS upstream=77 checked=4 unchanged=0 changed=4 recorded=4 repaired=0 skipped_non_upstream=0 failed=0 mode=write deferred=0`：`index.html v16→v17`（上游原生 v16）、`llm/index.html v5→v6`、`llm/deepseek/index.html v8→v9`、`llm/deepseek/deepseek-flash/index.html v8→v9` | `sync-check-2026-12-10.log`、`sync-write-2026-12-10.log` |
| 10:05–10:07 | 同上 | 门：`LOCAL_PATH_ANNOTATION verdict=PASS pages=742 ok=742 applied=0`；`PAGE_VERSIONS verdict=PASS pages=103 ok=103 problems=0`；`PAGE_VERSION_INJECT verdict=PASS pages=26 ok=26 needs=0 bad=0`；`OPENSOURCE_PAGES verdict=PASS pages=103 registered=103 injected=26 upstream=77 blocks_ok=26 content_ok=103 drift=0 problems=0`；按路径提交 5 文件（+224/−254），钩子 `WEB_PRECOMMIT verdict=PASS checks=11 staged=5 advisory=0` → `14788d28b` | `mweb-commit-2026-12-10.log` |
| 10:08:08 | `mch/web` | `PUSH_BEFORE` ancestor PASS → `8368862bb..14788d28b HEAD -> main` → `PUSH_AFTER remote_main=14788d28b27bdc03b282de54934631b6f80fbbf5 match=PASS`（HTTPS `ls-remote` 独立回读） | `mweb-push-2026-12-10.log` |
| 10:08:24 | 官方发布腿预检 | `publish_opensource.py --paths-file <三页> --dry-run` → `OPENSOURCE_PUBLISH verdict=PASS pages=3 published=0 skipped=3 failed=0 ... mode=check`：三页均为 `managed_upstream`（经 module release 已上线，live 三 sha 与仓内生成物一致）→ 无需 `--i-confirm` 二次发布 | `publish-dryrun-2026-12-10.log` |
| 10:08:38–10:09:11 | 公网回读 + 生产读取面 | 匿名回读三页：`llm/index.html 20147451f8b1fb57`（4,874 B）、`llm/deepseek/index.html cce4002e0ec90855`（6,558 B）、`llm/deepseek/deepseek-flash/index.html 4b4e90415a507161`（13,785 B）均与 `site/out/` **逐字节一致**（match=PASS）；首页 `index.html sha=414ff1e8c02a0205`，卡片含「昇腾 950PR × 8：UB_MEM 图捕获，单路 77 tok/s/用户」「OpenRouter 售卖入口 /ascend-950pr/v1：公网验证 14/14」；线上字节复核 `PAGE_SANITIZED verdict=PASS files=3 findings=0`、`SITE_A4_BUDGET verdict=PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2`；旧口径 `EP7`/`174.8`/`v13.8` 在 flash 与 deepseek 页出现 0 次；`/data/dev/web` `pull --ff-only` 至 `14788d28b`（工作树仅剩他人未跟踪 `ops/notify/guide/`） | 会话判定行；`live-site/out/**`、`live-index.html`、`page-sanitized-live.json`、`a4-live.json`、`a4-live/cluster.pdf` |

可见字符（去标签、去样式）：flash 9,364 → 3,761；`llm/index.html` 408；`llm/deepseek/index.html` 920；三页合计 5,089，按 LLM部署 → deepseek → deepseek flash 连续打印恰为 2 页 A4（`cluster.pdf`，594.96×841.92 pt A4，729 KB），每页单独打印为 llm 1 / deepseek 1 / flash 2 页。

表 J2：表 2 改为整节点口径的修订与发布（2026-12-10 10:21–10:28 +08；owner：「《昇腾 950PR 五点性能》我关心的是整个节点的推理性能，不要按单卡计算」）

| 时刻 | 写集 / 提交 | 动作与判定行 | 证据（`/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`） |
|---|---|---|---|
| 10:21–10:22 | `mch/deepseek_infer@a74c1d7`（site + docs） | `page-data.json` module `2026-12-10.2`、captured_at `2026-12-10T10:25+08:00`；表 2 标题改「昇腾 950PR 整节点（8×950PR，一个 EP8 实例）五点推理性能」；列名改 `整节点 Prefill（tok/s）` / `decode 每步（ms）` / `整节点 Decode（tok/s）` / `单路用户（tok/s）` / `decode 相对 PCIe 基线`；表注写明整节点口径、不按单卡折算也不 ×8；数值不变。`SITE_GEN verdict=PASS pages=3 bytes=25692`（flash `68e4a1ee1aa54066` 14,251 B、deepseek `26679e24c1d84dc1` 6,567 B、llm 不变 `20147451f8b1fb57`）；两次生成 sha `5fa15ace559ea9e4` MATCH；`PAGE_SANITIZED verdict=PASS files=5 findings=0`；`SITE_A4_BUDGET verdict=PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2`（742,287 B） | `a4-node-v2.json`、`a4-node-final.json`、`a4-node-v2/p-2.png`（人工复核新表头版式） |
| 10:23:16–10:23:28 | 生产者工作树 `module_release.py` | dry-run PASS → `MODULE_RELEASE verdict=PASS module=deepseek-flash pages=3 skipped=0 registry_sha256=147a2d9b59cdf499 registry_unchanged=0` | `module-release-2026-12-10.2.{dryrun,}.json`、`.log` |
| 10:23:40–10:24:18 | 同上 `compose-index` | check-only：`version=v16 core=8d18f134e8ce bumped=1 changed=1 new=41c9687c4b78997c`；`--i-confirm`：`OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 layout=live-v1 index_sha=41c9687c4b78997c`（PUBLIC_READ ×3）；尾部本地台账 `PermissionError` 与 12-10.1 同（线上已发布、工作树零 diff，工具 rc=2） | `compose-check-2026-12-10.2.log`、`compose-run-2026-12-10.2.log` |
| 10:24:30–10:24:46 | web 工作树（分支 `docs/deepseek-flash-950pr-node-perf-20261210`，基于 `c5144b672`） | `sync --check`：`index.html v17→v18`（live 因周期 tick 再变 `31a783a48877`，native v16）、`llm/index.html skip unchanged`、`llm/deepseek v9→v10`、`flash v9→v10`；`--write`：`OPENSOURCE_SYNC verdict=PASS upstream=77 checked=4 unchanged=1 changed=3 recorded=3 repaired=0 skipped_non_upstream=0 failed=0 mode=write deferred=0` | `sync-check-2026-12-10.2.log`、`sync-write-2026-12-10.2.log` |
| 10:25–10:27 | 同上 → `mch/web@4254e79ad` | 门：`LOCAL_PATH_ANNOTATION PASS pages=742 ok=742 applied=0`；`PAGE_VERSIONS PASS pages=103 ok=103`；`PAGE_VERSION_INJECT PASS ok=26 needs=0 bad=0`；`OPENSOURCE_PAGES PASS pages=103 drift=0 problems=0`。提交 `661a53eb2`（4 文件 +33/−15，`WEB_PRECOMMIT PASS checks=11 staged=4`）→ **首推被祖先检查拦下**（远端 main 在 fetch 后前进到 `455ffa485`，`ancestor_check=FAIL`，未 push）→ `git rebase 455ffa485` 无冲突得 `4254e79ad`，重跑三门仍 PASS → push `455ffa485..4254e79ad`，`PUSH_AFTER remote_main=4254e79ad7748e6047ea006099cfa367887df1b6 match=PASS` | `mweb-commit-2026-12-10.2.log`、`mweb-push-2026-12-10.2.log` |
| 10:27–10:28 | 公网回读 + 生产读取面 | `publish_opensource --dry-run`：`OPENSOURCE_PUBLISH verdict=PASS pages=3 published=0 skipped=3 failed=0 mode=check`（三页 `managed_upstream`，live 三 sha 与仓内一致：llm `20147451f8b1fb57`、deepseek `26679e24c1d84dc1`、flash `68e4a1ee1aa54066`）；公网回读三页**逐字节 match=PASS**；flash 页断言：新表题 ×1、`整节点 Prefill（tok/s）` ×1、`整节点 Decode（tok/s）` ×1、`也不把整节点值乘以 8` ×1，`tok/s/卡` / `tok/s/GPU` / `Prefill tok/s/rank` 均 0 次；线上字节 `PAGE_SANITIZED verdict=PASS files=3 findings=[]`、`SITE_A4_BUDGET verdict=PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2`（742,271 B）；首页镜像 sha `41c9687c4b78997c`；`/data/dev/web` HEAD=`4254e79ad`（=origin/main） | `publish-dryrun-2026-12-10.2.log`、`live-site-2/out/**`、`live-index-2.html`、`page-sanitized-live-2.json`、`a4-live-2.json` |

### 4.11 v2.2：N=1 decode 单路吞吐专项优化（2026-12-10 11:1x–15:xx +08；owner：「优化并发 N=1 时的单路用户（tok/s）」）

**结论**：8×950PR 整节点（一个 EP8 实例）N=1 decode 在同 harness 逐步直接计时下从基线 **38.1136 ms（26.24 tok/s）** 压到 **18.7214 ms（53.41 tok/s）**（实验口径），生产组件回灌后复测 **18.6951 ms（53.49 tok/s，run2 18.8193）**，步长 −50.9%、吞吐 **2.04×**；五点同表口径（逐步直接计时、max_num_seqs=32、短 prompt、K=16、ZOS=1）N=1 = **19.5839 ms（51.06 tok/s）**，同口径 PCIe 回退 33.3136 ms，快 **41.2%**。旧发布 12.99 ms/77 tok/s 已证伪为 margin 差分伪影，公开页/provider doc/serving README/API 服务说明/本 PLAN 全部纠正。证据根目录 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`（过程与失败全账见 `$EV/WORKLOG.md`）。

**第一性原理与链路上限（参考 `SiriusNEO/deep-kernel-agent` 的 SOL 规范与 Ascend 950 wiki）**：每 token 每卡必读复制权重约 8.22 GB（attention 40L 5.15 GB fp8 + shared 1.42 GB fp8 + router/HC/norm ~0.33 GB + lm_head bf16 1.324 GB；routed 专家按激活 top6 仅 ~14–56 MB/卡/步），HBM 规格 1.6 TB/s 下界 **5.14 ms**，按实测 stream copy 1.45 TB/s 为 **5.67 ms**；基线 38.11 ms = SOL 6.7–7.4×，v2.2 18.7–19.6 ms = SOL 2.7–3.4×（SOL%≈27–30%）——decode M=1 始终是延迟/小消息链受限，不是 HBM 带宽打满。链路微基准（11:20:30–11:22:48，nproc=256，loadavg 1.41→4.83，`links.json`/`links.log`）：HBM bf16 copy 1440.9–1448.4 GB/s、fill 1562–1602 GB/s；torch bf16 GEMV（lm_head 129280×5120）0.778 ms = 1.70 TB/s；PCIe pinned 1 MB–256 MB 50–58 GB/s（4 KB single 23 µs）；板内 4 卡 UB a2a 8 MB 72.1 µs（116 GB/s）/64 MB 475 µs（141 GB/s）、≤256 KB ~50 µs；跨板 twin P2P 64 KB 62 µs、64 MB 15–18 GB/s；8 卡 sparse a2a C=6/64/154 为 0.059/0.17–0.24/0.121 ms；MTE 段拷贝 60–90 GB/s、自动 epoch 栅栏 0.007 ms/epoch、graph node ~0.5 µs/node。基线 trace：EP 胶水 21.4 ms（53%，dispatch 152.5 kernel/层 + combine 47.2/层）、align256 routed 6.3 ms（16%）、mHC/attn/dense/lm_head 8–9 ms、shared 1.3 ms、rank wait/gaps 4.7 ms（`trace_n1.phase.txt`）。

表 K：优化项 A/B（同 harness `run_profile_n1.sh` 直接 `engine.step()` 中位数，N=1，max_num_seqs=1、生产等价 env；逐行累计状态）

| 累计状态 | 中位步长 ms（run2） | tok/s | 相对上一行 | 证据（`$EV/`） |
|---|---|---|---|---|
| 基线 v2.1（align256，torch 胶水 EP） | 38.1136（37.8084） | 26.24 | — | `profile_n1.json`、`trace_n1.kernel_details.csv` |
| + fast T=1 EP 路径（dispatch+combine 设备端内核） | 26.4173（26.4113） | 37.85 | −11.70 ms | `profile_n1_fast2.json` |
| + DeepGEMM align64（block_n cap） | 23.2506（23.0288） | 43.01 | −3.17 ms | `profile_n1_align64.json` |
| + psum 有效行契约修正（aligned_start+valid_count） | 21.2702（21.2642） | 47.01 | −1.98 ms | `profile_n1_psumfix.json` |
| + hc_prenorm 有效行循环修复 | 20.7205（20.7904） | 48.26 | −0.55 ms | `profile_n1_hcsplit.json` |
| + combine 侧流与 shared expert 多流重叠 | 20.0101（19.8343） | 49.97 | −0.71 ms | `profile_n1_overlap.json` |
| + deterministic hc split=10 与 dispatch gather/scatter/push 融合 | 19.2904（19.3912） | 51.84 | −0.72 ms | `profile_n1_dispopt.json` |
| + 元数据 UB 打包单次 MTE3、scatter 跳过无效行 | 19.0160（18.9956） | 52.59 | −0.27 ms | `profile_n1_metapack.json` |
| + mHC T=1 三合一 SimdVF 融合核 | 18.7214（18.8099） | 53.41 | −0.29 ms | `profile_n1_mhcfuse.json` |
| **生产组件回灌后复测**（site-packages DeepGEMM + 生产 UB fork + DeepInfer） | **18.6951（18.8193）**；热机复跑 18.8557（18.9821） | **53.49** | 复现 | `prod_gates/prod_profile_n1.json`、`probe_profile_repeat/profile_repeat.json` |

表 K2：最终生产 trace 瓶颈分解（`prod_gates/prod_trace_n1.phase.txt`，纯 decode 窗口 prepare idx=3 span 19.442 ms，profiler 偏高 ~0.75 ms）

| 项（40 层合计，除非标注） | 耗时 | 口径/说明 |
|---|---|---|
| stream25 busy / gaps | 15.026 / 3.458 ms | 主流计算与暴露空泡 |
| stream23 HCCL busy / 与主流重叠 | 10.767 ms / 80.1% | 暴露跨 rank 通信 ~2.1 ms |
| dispatch / routed d1 / rsw / d2 | 2.71 / 1.70 / 0.27 / 1.03 ms | 67.8 / 42.5 / 6.7 / 25.8 µs/层（`ub_t1_recv_meta` 14.51 µs、`routed_d1` 含 dequant m-grouped） |
| shared d1 / ssw / d2 | 0.76 / 0.17 / 0.43 ms | HBM 读受限（MTE2 0.90–0.95） |
| combine_to_mhcpost | 2.61 ms | 侧流 pack/fence/twin a2a 与 shared 重叠后剩余等待；`ub_wait_auto` n=80 合计 1.637 ms |
| mHC / HC prenorm | mhc_reduce_split_sinkhorn_t1 4.47 µs×80；mhc_post 3.06 µs×80；pre_apply 2.75 µs×80；tf32_hc_prenorm 7.39 µs×80 | mHC T=1 融合核把三算子链合成单核 |
| 其他热点（每次调用均值） | sparse_attn 12.42 µs×38、per_token_cast 4.47 µs×120、swiglu 5.62 µs×80、ub_copy_segments 9.98 µs×40 | norm/rope/cast 与 28-AIC 未吃满的小 GEMM 为下一批 ROI |

**反证 / 已证伪（不采纳，判据留档）**：
- GEMM B 改 `NORMAL_FIRST_VICTIM` L2 hint（`DG_CFG_L2B=1`）：全模型 21.6430 ms（run2 21.9859），比不改的 20.7205 ms **慢 0.92 ms**；单形状 dense sweep 的 2.2× 提升是 20 次重复调用命中 128 MiB L2 的伪影（`$B/dg_dense_sweep.log`，`$B=/home/mch/dev/bench-noub/n1opt-20261210/`）。`block_k=512` 单改无效。
- mHC prenorm 拆 20 splits 只在非 deterministic 路径生效；DeepInfer 在 NPU 恒开 `use_deterministic_algorithms(True)`，生产改固定 splits=10（与 M 无关、batch-invariant；`hc_prenorm_probe4.py`：M=1 8.91/6.86/6.56/7.41/8.08 µs @splits 4/8/10/16/20，M=1 vs M=7 row0 逐位相等）；非 deterministic 路径保留最大约数规则。
- mHC 融合首版标量单线程版正确（d_comb=5.96e-8）但 ~10.2 µs/调用（AIV 标量访存 ~30 ns/次）→ SimdVF 寄存器版 2.60 µs（隔离探针 `mhc_fuse_timing_probe.py`）。
- `swiglu_probe` 首版把 host 发射等待计入设备时间（65–85 µs）；改 graph 内 20 次调用后 aligned_end 45.6 µs vs DeepGEMM reference valid-end 5.9 µs，才定位 psum 契约缺陷。
- mHC prenorm 首版探针误用 K=5120（真实 K=20480），结论「split-K 无收益」被推翻重测；贪心 token 逐位相等不能作判据（模型自身两次运行即不同）。
- 首轮 trace/profile 事故留证：`profile_n1-run1-fail-507035.log` 崩溃于 `main_empty`（空 `multi_modal_data` dict）用例——DP rank 异步 schedulable 导致同一步 prompt T 混合触发 engram host fetch 形状错配（见 表 M 行与 WORKLOG §12.1；先前“传 None 触发”的记录已按 traceback 更正）；trace case 单 rank 执行致 rank0 卡集合通信死锁（`profile_n1-run2.log`，改全 rank 共跑、仅 rank0 开 profiler）；早前 SIGKILL 遗留 Alarm 8C4BA00C 经逐卡 reset 恢复（见 WORKLOG §2）。

表 L：五点重测（v2.2 直接逐步计时，**同表同口径**；`METRICS_RESULT verdict=PASS mode=graph_ubmem_direct_zos1 rows=5` / `mode=graph_pcie_direct_zos1 rows=5`）

口径：直接驱动 `engine.step()`；prefill = `max_tokens=1` 运行中到最后一个产出步为止的全部 step 墙钟之和（覆盖长 prompt 分块预填；含 ~1.5 ms 调度起始占位步，短/长差分抵消；不含收尾/ flush）；decode = `max_tokens=1+K` 运行中全部 N 路输出 `num_output_tokens>=2` 的 step 墙钟中位数；显式 `ZOS=1`（与 NORMAL 引擎默认/售卖服务一致）、`PREFILL_ATTEMPT_INTERVAL=1`、`ANY=1`、nextn=0、eplb=0；batch 2048、len 32768、K=16、repeats=3、`max_num_seqs=32`（N=1…32 同引擎，捕获 7 个批图）；nproc=256；loadavg ubmem 起 `3.42/7.07/6.33` 止 `6.32/6.53/7.03`，pcie 起 `~6.32` 止 `6.02/7.77/7.54`；NPU 利用率未采。**首轮失败留证**：脚本首版误把 ZOS 默认设 0，得 N=1 20.3945 ms（pcie 34.4504），`--max-seqs 1` 复现 20.3891 ms、同 harness profile 18.70–18.86 ms（热机复跑 18.86）→ 定位 `EngineArgs.__post_init__` 对 NORMAL 默认 ZOS=1；同脚本 ZOS=0 vs 1 差 0.81–0.87 ms/步；`--max-seqs 1` ZOS=1 探针 19.515 ms 与五点 19.584 ms 一致；五点短 prompt K=16 与 profile（较长 prompt、K=33）剩余 ~0.7–0.85 ms 归因 harness/prompt/K（两口径原始逐步均保留，不篡改首轮 JSON）。旧 margin 表与旧 5pt JSON 保留为历史证据但**不可混比**。

| N | 整节点 Prefill tok/s | decode 每步 ms | 整节点 Decode tok/s | 单路用户 tok/s | PCIe 回退 decode ms（同口径） | decode 相对 PCIe | engine TTFT ms（长 prompt N 路） |
|---|---|---|---|---|---|---|---|
| 1 | 1218.1 | **19.5839** | 51.1 | 51.1 | 33.3136 | **快 41.2%** | 279.9 |
| 4 | 2850.8 | 45.1902 | 88.5 | 22.1 | 47.5379 | 快 4.9% | 413.1 |
| 8 | 1875.2 | 55.2494 | 144.8 | 18.1 | 57.7783 | 快 4.4% | 690.8 |
| 16 | 1575.2 | 66.9340 | 239.0 | 14.9 | 68.5132 | 快 2.3% | 1251.6 |
| 32 | 1379.6 | 87.6536 | 365.1 | 11.4 | 86.2678 | 慢 1.6% | 2493.6 |

证据：`$EV/final_5pt/metrics_ubmem_5pt.json`（sha256 前缀 c11cfaec1c6abf70）、`$EV/final_5pt/metrics_pcie_5pt.json`（28648f5491405797）、`$EV/final_5pt/{ubmem,pcie}.log`、`$EV/final_5pt/npusmi_{start,end}.txt`、首轮（ZOS=0）`$EV/metrics_ubmem_direct_5pt.json`、`$EV/final_5pt/…`；探针 `$EV/probe_n1_ms1.json`、`$EV/probe_n1_zos1_ms1.json`。

表 L2：售卖 API 流式端到端（生产组件回灌 + `ub950-api.service` 恢复后；2026-12-10 16:01 +08；公共 URL `https://api.ai4everyone.top/ascend-950pr/v1`，TLS+edge+frp）

| 项 | 判定行 / 实测 | 证据（`$EV/`） |
|---|---|---|
| 服务就绪（混-T 修复版启动） | 15:59:34 start → 16:01:06 `/healthz` `{"ok":true,"engine":"ready",...}`（~92 s）；`MainPID=1320466 NRestarts=0`，探针后 `busy=0 batches=22 completion_tokens=388`，journal 无 Traceback/507035 | `logs/boot_afterfix.log`、`logs/api_tail_afterfix.log`、`logs/api_journal_afterfix.log` |
| 公网 full（10 个模型请求，max_tokens 合计上限 496） | `UB950_PROVIDER_VERIFY verdict=PASS mode=full base=https://api.ai4everyone.top/ascend-950pr/v1 items=14 ok=14 failed=0 failed_items=- model_requests=10 max_tokens_sum=496 dur_s=14.8 ts=2026-12-10T16:01:24+0800`；chat_nonstream 1389 ms（12+22 tok）、chat_stream 914 ms / TTFT 598 ms / 19 chunks、tool_call 1519 ms / stream 2002 ms（TTFT 1352 ms，316+55 tok）、tool_multiturn 1701 ms（425+64）、reasoning 2246 ms（60+70）、`concurrency_cap` 4×200+2×429 1516 ms（prompt 形状 12/316/425/60 均已命中缓存，非冷编译口径） | `verify-public-full-n1opt.json`、`logs/provider-verify-full-afterengramfix.log`、`logs/api_journal_afterfix.log` |
| 公网 limits（8/8；修复后两次） | run2 `PASS items=8 ok=8 failed=0 model_requests=4 max_tokens_sum=32 dur_s=4.6 ts=2026-12-10T16:01:29+0800`、`concurrency_cap` 4×200+2×429 1320 ms；**run1 首轮 FAIL 留证**（7/8，`concurrency_cap codes=[200,200,200,200,200,429]`）：`EngineState.admit` 在 `cond` 锁内计数无超发，日志 `dur_ms` 反推前 4 请求 10.042–10.220 s 到达、10.266 s 第 5 路 429、首请求 11.193 s 完成后第 5 条公网连接 11.353 s 才到达（晚 ~1.3 s，疑并发建连/边缘转发抖动）→ 探针“6 路同时打满”假设未成立的假阴性，FAIL JSON 原样保留 | `verify-limits-n1opt-afterengramfix-run2.json`、`logs/verify-limits-n1opt-afterengramfix-run2.log`；首轮 `-run1.json`、`logs/verify-limits-n1opt-afterengramfix-run1.log`、`logs/limits-run1-timeline.log` |
| 公网流式延迟/吞吐（3×max_tokens=64，SSE，已热形状） | `API_LATENCY verdict=PASS runs=3 ok=3 ttft_median_ms=647.36 decode_ms_tok_median=19.203 decode_tok_s_median=52.08 e2e_tok_s_median=53.09 max_tokens=64 ts=2026-12-10T16:01:32+0800`；样本 TTFT 647.36/972.43/631.97 ms、decode 19.203/12.898/23.55 ms/tok、total 1099.44/1282.31/1173.96 ms；completion_tokens 24/25/24 但 content delta 仅 16/17/16 个，公网 SSE 分片突发导致单样本间隔抖动（中位 19.203 ms/tok 与引擎逐步直接计时 18.70–19.58 ms 一致；旧 12.99 ms/77 tok/s 为差分伪影，不得用单样本突发值替代） | `api-latency-n1opt.json`、`logs/api-latency-n1opt.log` |
| 修复专项门（同主机停服窗口执行） | `ENGRAM_MIXED_T verdict=PASS ranks=8 cases=6 calls=9 maxdiff=0`（含 9/1 混-T split、T=1..8、TMA/非 TMA SF、bf16、全 -1 rank、uniform T=1 graph-safe、T=16）；`ENGRAM_PARITY verdict=PASS ranks=8 failures=0 maxdiff=0`（7/7 用例） | `prod_gates/engram_mixed_t.json`、`logs/engram_mixed_t_afterfix_run6.log`、`prod_gates/engram_parity_afterfix_summary.json`、`logs/engram_parity_afterfix.log` |

表 M：v2.2 正确性门（全部 8 卡实测，明细与失败日志见 `ascend/deploy/patches/ub-mem-ep/README.md` 表 N2）

| 门 | 判定行 / 结果 | 证据（`$EV/`） |
|---|---|---|
| DeepGEMM 官方 m-grouped dequant/fp8/bf16 | 3/3 `OK (m=33664, n=4096, k=2048, layout=NN, bf16, acc=0, m-grouped, expected-m=4096)` rc=0（首轮 FAIL 因测试 alignment 硬编码 256，改运行时取值后 PASS，原日志/备份保留） | `final_dgtest_test_{fp8_dequant_gemm,fp8_gemm,bf16_gemm}_mgrouped.log`、`dgtest_test_fp8_dequant_gemm_mgrouped.log` |
| DeepGEMM hyperconnection（deterministic + batch-invariance） | rc=0，M=1/13/128/4096…32768 全 `OK`（10 次逐位重复 + 单行 vs 全批逐位断言） | `final_dgtest_hyperconnection.log` |
| UB M1/M2/M4/M5（生产 fork 回灌后） | M1 8/8 worst 0.00783；M2 T=4/T=2 align64 8/8（0.03809/0.04150）；M4 8/8 psum 精确；M5 align64/256 split overlap 8/8，psum_eq/stats_eq True，overflow 0/0，fp8 逐行全中 | `prod_gates/ub_m{1,2_t4,2_t2,4,5_a64,5_a256}.log`；首轮 M5 环境缺 MASTER/测试切片 bug 日志在 `$EV/ub_m5_*` |
| mHC T=1 融合核隔离对拍 | d_comb=5.96e-8；链 19.12→15.42 µs，融合核 2.60 µs | `mhc_fuse_probe2.log`、`mhc_fuse_timing_probe.py` |
| 生产冒烟 / 生产等价 profile / PCIe 回退 | `SMOKE_RESULT verdict=PASS ranks=8 wall_s=6.216`；`PROFILE_RESULT verdict=PASS n1_median_ms=18.6951 n1_tok_s=53.49`；PCIe `SMOKE_RESULT PASS wall_s=7.025` + `METRICS_RESULT PASS mode=graph_pcie_direct_zos1 rows=5` | `prod_gates/{smoke.log,prod_profile.log}`、`pcie_smoke.log`、`final_5pt/pcie.log` |
| Engram prefill host-fetch 既有混-T 缺陷修复（服务恢复时发现） | 根因：纯文本请求沿用上游注入空 `multi_modal_data` dict → `csrc/engine/pybind_sequence.cpp:35` `schedulable=False`，须等异步 multimodal worker 经 `step()` 的 `multi_modal_fetch()`（在 `schedule()` 之后）`set_schedulable()`；8 DP rank 独立调度 + NORMAL 引擎 ANY 投票（interval=1）使同一步部分 rank 做 T=9 真实 prefill、其余陪跑 T=1 空 prompt 占位（15:47 同毫秒 rank trace 实测 3×T=9 / 5×T=1），`fetch` 的 metadata all_gather 按局部 T 发起（432 vs 48 int32）形状错配污染 meta/counts，`max_served` 偏小 → weight/SF slot 越界（11:30 基线 `main_empty` 与 15:17 v2.2 同签名 `ScatterUpdate` aivec 341→507035）。初版 15:31 同步补丁误归因 HCCL 流同步、15:33 仍失败（HCCL 微基准 640/640 全对）。正修 `deepinfer-engram-fetch-mixedt-20261210.patch`（clean a0254a98 → 58524c99：组内 `T_max` 握手 + metadata `owner=-1` 补齐 + meta_all 单一 counts + owner/row/slots 断言）：混-T 门 `ENGRAM_MIXED_T verdict=PASS ranks=8 cases=6 calls=9 maxdiff=0`、host-vs-graph parity `ENGRAM_PARITY verdict=PASS ranks=8 failures=0 maxdiff=0`；服务复验见 表 L2 | `logs/engram_diag_full.log`、`logs/diag-trace2-limits.log`、`logs/diag_start.log`、`logs/engram_mixed_t_afterfix_run6.log`、`prod_gates/engram_mixed_t.json`、`logs/engram_parity_afterfix.log`、`prod_gates/engram_parity_afterfix_summary.json`、`pcie_engram.py.pre-engramfix`（sha a0254a98…）、`deepinfer-engram-fetch-mixedt-20261210.patch` |

**回灌、备份与回滚**：备份 `/home/mch/dev/backup/n1opt-20261210/`（`site-packages_deep_gemm_pre_n1opt.tar.gz`、`ub950_fork_pre_n1opt.tar.gz`、`deepinfer_pre_n1opt_FIXED.tar.gz`（sha256 98ce8379…，真 pre-n1opt mlp/hc 基线）、`deepinfer_pre_n1opt_extra.tar.gz`（同源 `.pre-n1opt-*`）、`pcie_engram.py.pre-engramfix`（clean a0254a98…）、`ub_m{1,4,5}*.pre-n1opt`、旧 `experiments_pcie_metrics.py`/`ub950_openai_server.py`/`ub950-api.service`）；首轮回灌复制 DeepGEMM 时变量误指 DeepEP fork 且 `| grep` 掩盖退出码导致步骤未停（已留证，`set -o pipefail` 后补拷并逐文件 `cmp`/sha256 校验）。**备份审计更正（16:15）**：原 `deepinfer_pre_n1opt.tar.gz` 实为打补丁后的当前 mlp/hc（sha 861699c6…/d359f70b…），不可用于回滚，已另建规范路径的 `deepinfer_pre_n1opt_FIXED.tar.gz` 并做解包→补丁 dry-run→打补丁 sha=部署 的 round-trip 验证；原包保留作审计证据。单项开关：`UB950_EP_FAST=0`、`UB950_EP_OVERLAP=0`、`DEEPINFER_N1_FUSE_MHC=0`；整体还原按上述真基线 tarball 覆盖后重建 UB fork 并重启服务；补丁归档对真基线 dry-run 均 PASS（`deepep-v11-ub950-fork-n1opt-20261210.patch`、`deepgemm-n1opt-20261210.patch`、`deepinfer-n1opt-20261210.patch`、`deepinfer-engram-fetch-mixedt-20261210.patch`）。

**发布记录（表 J3；module `2026-12-10.3`，网页只走 main 分支血统 + 官方 module release/compose/web sync 流程）**

表 J3：v2.2 回灌 + 混-T 修复后公开页更新与发布（2026-12-10 16:0x–16:12 +08；网页证据 `/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`，服务证据 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`）

| 时刻 | 写集 / 提交 | 动作与判定行 | 证据 |
|---|---|---|---|
| 16:0x | `mch/deepseek_infer@163015c9b599e196e0e953d33d72ca701504e9e0`（main；`832b66c..163015c`，30 文件 +5169/−310） | 代码/补丁/测试/serving/文档/公开页 module 一次提交；`PUSH_BEFORE local=163015c…`、`ANCESTOR_CHECK=PASS`、`PUSH_AFTER remote_main=163015c9b599e196e0e953d33d72ca701504e9e0 match=PASS`（infra SSH，单分支 refspec）。页面门：`SITE_GEN verdict=PASS pages=3 bytes=26237`（llm `20147451f8b1fb57`、deepseek `f3b6c9f8bacb4a47`、flash `2cbccbdf88461acc`）；两次生成 `SITE_DETERMINISM MATCH`；`PAGE_SANITIZED_SELFTEST verdict=PASS want=8 caught=8 missing=-`；`PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0`；`SITE_A4_BUDGET` **首轮 FAIL**（cluster_pages=3，留证）→ 文案去重后 `SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2 per_page=llm:1,deepseek:1,flash:2`（run2 浏览器 render_error 首败留证；run3 PASS） | `$EV/logs/site-gen-run2-{1,2}.log`、`site-hash-run2-{1,2}.txt`、`page-sanitized-run2.json`、`a4-2026-12-10.3-run1-FAIL.json`、`a4-2026-12-10.3-run3.json`、`logs/git-{fetch-main,push-deepseek-infer,lsremote-after}.log` |
| 16:09 | 生产者工作树 `/data/dev/.worktrees/infra-opensource-merge-20261105/ops/opensource-deploy` `module_release.py --module /data/dev/wt-dsi-openrouter-20261209/site/portal-module --hosts 192.168.1.183,192.168.1.184 --ssh-key /home/mch2/.ssh/id_ed25519` | dry-run → 真发：dry-run `MODULE_RELEASE verdict=PASS dry_run=1 module=deepseek-flash pages=3`；发布 `MODULE_RELEASE verdict=PASS module=deepseek-flash pages=3 skipped=0 registry_sha256=963e63aa9ea398fc registry_unchanged=0`（llm unchanged `20147451…`；deepseek `26679e24…→f3b6c9f8…`；flash `68e4a1ee…→2cbccbdf…`） | `module-release-2026-12-10.3.dryrun.log`、`module-release-2026-12-10.3.{log,json}` |
| 16:09:36–16:10:03 | 同上 `publish_opensource.py compose-index --project _shared` | `--check-only`：`OPENSOURCE_INDEX_PV verdict=PASS version=v16 date=2026-12-10 entries=16 core=74bd7eb24880 prev_core=80131c90f859 bumped=1 cards=30` / `OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 projects=30 active=41c9687c4b78997c new=0fcb58108dd25ebc`；`--i-confirm`：`OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 layout=live-v1 index_sha=0fcb58108dd25ebc`（PUBLIC_READ ×3 同 sha）。**已知残留**：成功后写本地 `data/index-page-versions.json` 报 `PermissionError`（infra 属主工作树，与 .1/.2 同）→ `OPENSOURCE_FILES_PUBLISH verdict=INVALID action=compose-index reason=unexpected detail=PermissionError`、工具 rc=2，线上已发布、工作树零 diff | `compose-check-2026-12-10.3.log`、`compose-run-2026-12-10.3.log`、`/hf3fs-jd/data/tmp/opensource-20261103/evidence/files-compose-index-20261210T161003.json` |
| 16:11:12–16:11:24 | web worktree `/data/dev/wt-dsflash-web-950pr-20261210`（分支 `docs/deepseek-flash-950pr-node-perf-20261210`；先 infra SSH fetch + rebase `4254e79ad→07823f2b7`） | 同步 4 页（`index.html` + 三页）：`--check` `OPENSOURCE_SYNC verdict=CHECK_NEEDED upstream=77 checked=4 unchanged=1 changed=3 ... mode=check deferred=0`；`--write` `OPENSOURCE_SYNC verdict=PASS upstream=77 checked=4 unchanged=1 changed=3 recorded=3 repaired=0 skipped_non_upstream=0 failed=0 mode=write deferred=0`（index `v18→v19` live `40f0d5ea0145` / native v16；llm/index unchanged；deepseek `v10→v11`；flash `v10→v11`）。门：`LOCAL_PATH_ANNOTATION verdict=PASS pages=744 ok=744 missing=0 malformed=0 wrong_path=0 duplicate=0 no_anchor=0 unsupported=0 exempt_missing=0 exceptions=5 roots=5`；`PAGE_VERSIONS verdict=PASS pages=103 ok=103 problems=0 mode=check site=opensource injected=26 upstream=77`；`PAGE_VERSION_INJECT verdict=PASS pages=103 ok=26 needs=0 bad=0 mode=check site=opensource upstream=77`；`OPENSOURCE_PAGES verdict=PASS pages=103 registered=103 injected=26 upstream=77 blocks_ok=26 content_ok=103 live_checked=0 drift=0 upstream_drift=0 problems=0 mode=check`（另打 `LOCALPATH_ANNOTATION ok=103 invalid=0`、`UPSTREAM_NATIVE n=2 pages=github-trending.html,index.html`）。提交 `affb9444921ce28d446f52852bd29d1ff7995cb6`（4 文件 +43/−25，`WEB_PRECOMMIT verdict=PASS checks=11 staged=4 advisory=0`）→ 推前 fetch 祖先检查 PASS → push `07823f2b7..affb94449 HEAD -> main` → `PUSH_AFTER remote_main=affb9444921ce28d446f52852bd29d1ff7995cb6 match=PASS` | `mweb-rebase-2026-12-10.3.log`、`sync-check-2026-12-10.3.log`、`sync-write-2026-12-10.3.log`、`mweb-gates-2026-12-10.3.log`、`mweb-commit-2026-12-10.3.log`、`mweb-{fetch,push,lsremote-after}-2026-12-10.3.log` |
| 16:12:49 | web `publish_opensource.py --paths-file publish-paths.txt --dry-run` + 公网回读与线上门 | `OPENSOURCE_PUBLISH verdict=PASS pages=3 published=0 skipped=3 failed=0 hosts=2 expect_mismatch=0 mode=check planned=0 unchanged=0 live_present=3 ... skipped_upstream=3 unregistered=0 helper_ok=2 helper_layout=live-v1`（三页均 `managed_upstream`，经 module release 已上线，无需二次发布）。公网三页匿名逐字节 MATCH：llm `20147451f8b1fb57`、deepseek `f3b6c9f8bacb4a47`、flash `2cbccbdf88461acc`；首页卡片回读快照 `0fcb58108dd25ebc` 含「昇腾 950PR × 8：UB_MEM v2.2 图捕获，单路 51.1 tok/s/用户（引擎逐步；公网流式中位 52.1 tok/s）」（index 为上游周期 tick 页，web 镜像按 16:11:24 sync 时 live `40f0d5ea0145` 登记 v19；正文哈希口径可解释 tick 差）。flash 页断言：新表题/`整节点 Prefill（tok/s）`/`整节点 Decode（tok/s）`/`单路用户（tok/s）` 各 ×1，`19.58` ×3、`19.20` ×1、`647 ms` ×1；`tok/s/卡`/`tok/s/GPU`/`Prefill tok/s/rank`/`EP7`/`174.8`/`v13.8` 均 0；旧 `12.99` 仅保留在证伪说明 ×1。线上字节 `PAGE_SANITIZED verdict=PASS files=3 findings=0 rules_fired=0`；`SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2 per_page=llm:1,deepseek:1,flash:2 cluster_pdf_bytes=755288` | `publish-dryrun-2026-12-10.3.log`、`live-site-4/out/**`、`live-index-4.html`、`page-sanitized-live-4.json`、`a4-live-4.json`、`a4-live-4/cluster.pdf` |

### 4.12 遗留 ROI 清零（v2.3，2026-12-10 16:2x–18:2x +08；owner：「把遗留 ROI 彻底完成」）

**结论**：四项遗留 ROI 全部收口（含明确未达标项与剩余门登记）：① 冷 prompt 新形状 17–21 s 编译时延根因（DeepGEMM 精确 M 模板）已用有界预编译缓存根消除，
服务 6 个新形状（37–2057 token）首 token 客户端 TTFT 0.17–1.39 s（远低于 10 s 门）、三处缓存零增长，且不损五点/profile
性能；② UB_MEM 通信优化后五点同表重测，prefill 相对 v2.2 提升 +9.6%–+23.8%（N=4/8 反超 PCIe），decode N=1–16 保持
领先 PCIe 1.0–41.0%、N=32 仍慢 2.7% 并登记边界；③ AIVEC error 334 实锤复现与根因链定位，由 UB EP 越界守卫 + 引擎
DP 图桶共识 + engram 固定形状守护三层修复/守护，8 卡门测全过，判定保留串行售卖（开批剩余门列明）；④ 鉴权只读
`/metrics`、满载功耗实测与 compose-index 台账权限修复全部交付。证据根 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`、
`$EVW=/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`。

表 N：ROI-1 冷形状 JIT 预热（根因、覆盖证明与服务新形状实测）

| 项 | 判定行 / 实测 | 证据 |
|---|---|---|
| 基线复现（旧缓存） | 77-token 新形状首 token 18.6 s（服务日志 ttft 16.9 s）；166-token 新形状客户端 20.6 s（服务 20.4 s）；该时段编译产物落入 `~/.dj`（bf16/fp8_gemm），TileLang 缓存 194 kernels / 1,358 files 未变 → 冷编译来自 DeepGEMM 精确 M 启发式选出的新模板（非 TileLang） | `$EV/logs/cold_baseline_probe*.log`、`logs/cold_baseline_cache_delta*.txt`、`roi_tools/deepgemm_calls_capture.json` |
| 预热根构建/验证（修正后） | `PREWARM_PLAN calls=30317 by_kind={'fp8_nt': 14336, 'bf16_nt': 10241, 'einsum': 2048, 'mgrouped': 3180, 'sparse_meta': 512} mg_max_m=101632`；`PREWARM_BUILD verdict=PASS total_entries=1284 total_bytes=27811097 wall_s=10.78`；`PREWARM_VERIFY verdict=PASS calls=30317 shards=8 missing_kernels=0`；MANIFEST sha256 前缀 `425fc96f4968` | `$EV/logs/prewarm_build_run5.log`、`logs/prewarm_build_kprojfix.log`、远端 `/home/mch/dev/jit-warmup-v1/deep_gemm/{cache,MANIFEST.json}` |
| 离线形状命中证明 | `PREWARM_SHAPE_PROOF verdict=PASS shapes=[37,134,397,844,1674,2048] old_root_misses=18 warmup_root_misses=0`（旧根 4/4/2/3/5/0 次新编、各 3.2–8.0 s；预热根 0 次、各 0.017 s） | `$EV/logs/prewarm_shape_proof_run3.log` |
| 服务启动零编译 | 18:10:33 start → 18:12:26 `/healthz` ready（113 s）；`MainPID=1531023 NRestarts=0`；启动前后 `~/.dj` 904→904、预热根 1,284→1,284、TileLang 194/1358→194/1358；mountinfo `/home/mch/dev/jit-warmup-v1/deep_gemm ro`（`ReadOnlyPaths` 生效）；`UB950_API_READY ... max_num_seqs=1` | `$EV/logs/boot_roi_v23_after_kprojfix.log` |
| **服务新形状首 token** | 首请求 13-token `COLD_SHAPE verdict=PASS prompt_tokens=13 ttft_ms=1418.73`（服务 ttft 1147 ms），缓存 0 增长；`NEW_SHAPE_PROBE verdict=PASS rows=6 max_ttft_s=1.391 ts=2026-12-10T18:12:54+0800`：实际 prompt_tokens **37/134/397/844/1674/2057** → 客户端 TTFT **0.241/0.240/0.173/1.260/0.331/1.391 s**（服务 ttft_ms 375/366/473/742/1360/1736）；探测前后三处缓存 **904/1284/194(1358)** 全部 0 增长；2057-token 覆盖分块预填（2048+9）上界 | `$EV/new_shape_probe_roi.json`、`logs/new_shape_probe_roi.log`、`logs/t13_probe_after_kprojfix.log`、`logs/t13_{pre,post}_after_kprojfix.log`、`logs/new_shape_cache_{pre,post}_run2.log` |
| 构建/证明首轮失败（留证） | 预热构建 run1 无 NPU context、run2 多线程 pybind 触发 double free、run3 sparse_meta T>512 触发 bisheng 15.0.5 ICE（登记边界，生产 chunk=512）、run4 NameError；离线形状证明 run1 FAIL（探针把 T=2600 当单步未建模 chunked prefill，修正后 run2 PASS）；**服务探测 run1 FAIL**：KProject (128,512) 首版 sweep 误按 M=floor(T/2)≤1024，1674-token 的 C1 层 M=1674 新编 `bf16_gemm.8f650c2c…`（约 1.3 s 藏于预填，TTFT 仍 <10 s 但 `~/.dj` 904→905）→ 查 capture 确认 C1 M=T 与 C2 M=T/2 并存，sweep 改 1..2048（29,293→30,317 调用）增量 build 命中同 hash、verify 0 缺；清除该条目回 904 后重启重测（上表） | `logs/prewarm_build_run{1..4}.log`、`logs/prewarm_shape_proof_run1_FAIL.log`、`logs/new_shape_probe_roi_run1_FAIL.log`、`logs/new_shape_cache_post.log`（失败轮）、`roi_tools/first_probe_miss_bf16_gemm_8f650c2c/` |

ROI-1 方案与边界：不改 DeepGEMM 热路径启发式；`ascend/deploy/serving/prewarm_deepgemm_jit.py` 用官方
`deep_gemm.testing.par_compile.dry_run()` + meta tensor 离线编译（不跑 kernel/不占 HBM），8 进程分片绑卡（单进程中
多线程调用触发过堆损坏，故每进程单线程）。服务配置 `jit_warmup_root=/home/mch/dev/jit-warmup-v1` →
`DG_JIT_CACHE_DIR=/home/mch/.dj:<root>/deep_gemm`（可写首根 + 只读预热根；未覆盖形状仍 fail-soft 落 `~/.dj`）、
`TILELANG_CACHE_DIR=<root>/tilelang`（TileLang 仅支持单根，故为自包含可写副本）；systemd unit 以 `ReadOnlyPaths`
挂预热根只读；删配置键即回滚默认缓存。覆盖边界：当前服务约束 `max_num_batched_tokens=2048`（长 prompt 分块，每步
T_step≤2048）/ `max_model_len=32768` / `max_num_seqs=1` / `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16777216`（sparse metadata
compute_chunk_size=512；T>512 的 schedule>1 模板在 bisheng 15.0.5 触发 ICE，不在覆盖范围，生产约束下不可达）；
升级 DeepGEMM/改头文件/换 bisheng/CANN、调大 `max_num_batched_tokens` 或开 `max_num_seqs>1` 必须重建预热根
（MANIFEST 记录版本与逐文件校验和）。

表 O：ROI-2 UB_MEM 通信优化（M0I 微基准）与 v2.3 五点同表重测

| N | Prefill ubmem tok/s | Prefill pcie tok/s | ubmem/pcie prefill | decode ubmem ms | decode pcie ms | 整节点 Decode tok/s | 单路用户 tok/s | decode 相对 pcie |
|---|---|---|---|---|---|---|---|---|
| 1 | 1140.4 | 1664.2 | −31.5% | 19.8218 | 33.5942 | 50.5 | 50.5 | 快 41.0% |
| 4 | 3530.2 | 2239.1 | +57.7% | 46.3002 | 47.5276 | 86.4 | 21.6 | 快 2.6% |
| 8 | 2154.9 | 1966.2 | +9.6% | 56.1864 | 58.2898 | 142.4 | 17.8 | 快 3.6% |
| 16 | 1754.6 | 1801.9 | −2.6% | 68.5324 | 69.1995 | 233.5 | 14.6 | 快 1.0% |
| 32 | 1511.9 | 1629.4 | −7.2% | 88.3489 | 85.9946 | 362.2 | 11.3 | 慢 2.7% |

- 口径：直接逐步计时 `ZOS=1`、`max_num_seqs=32`、batch 2048、len 32768、out 16、repeats 3、eplb=0、短/长 prompt 1/96 token；
  nproc=256；loadavg ubmem 起 `3.74/8.02/7.94` 止 `5.74/8.31/8.21`，pcie 起 `5.74/8.31/8.21` 止 `6.54/8.86/8.55`；
  NPU util 未采（5pt 引擎离线口径；生产服务无并发批量）。判定行 `METRICS_RESULT verdict=PASS mode=graph_ubmem_direct_zos1 rows=5` /
  `mode=graph_pcie_direct_zos1 rows=5`；JSON sha256 前缀 `69faf2ae12decf94` / `c4bc1ae4713f2490`
  （`$EV/roi_20261210_5pt_final/`，对比历史 `compare.txt`）。
- M0I 微基准（8 rank 板内对称缓冲、行宽 10752 B、exact=True）：R=12288 `2.1752 ms / 60.7 GB/s → 1.0503 ms / 125.8 GB/s
  （2.07×）`；R=4096 0.7087/62.1 → 0.3549/124.1；R=1024 0.1259/87.5 → 0.0934/117.8；R=64 0.0100/68.5 → 0.0102/67.2
  （噪声内）；2×64 KiB 试验无增益（125.7 GB/s）。`$EV/logs/m0i_exp_baseline.log`、`logs/m0i_prod_after_roi.log`。
- 相对 v2.2 表 L（同 max_num_seqs=32 口径）：prefill N=4/8/16/32 **+23.8%/+14.9%/+11.4%/+9.6%**，N=1 −6.4%；
  decode N=1/4/8/16/32 +0.24/+1.11/+0.94/+1.60/+0.70 ms（同轮 pcie N=1 也 +0.28 ms、N=32 −0.27 ms）。基准
  `max_num_seqs=32` 会启用 O1 DP 图桶共识与 engram `graph_shape_guard`，而生产 `max_num_seqs=1` 两者短路——生产等价
  profile 复测 `PROFILE_RESULT verdict=PASS n1_median_ms=18.8345 n1_tok_s=53.09 n1_run2_median_ms=18.8579`（v2.2
  18.6951/18.8557 热机复跑同量级，确认生产零额外开销）；批图口径 +0.2–1.6 ms **疑似**为共识/守护与热状态噪声（未单独
  消融定罪）。正确性门：M1 worst 0.00825 / M2 T=4/2（0.04614/0.02477，`bad_meta=0`）/ M4 / M5 align64+256 worst_err
  0.01758 overflow 0/0，全 8/8 PASS（`$EV/prod_gates_roi/ub_correctness_after_roi.log`）。
- **未达标边界（如实登记）**：ROI-2 目标「N=32 decode 相对 PCIe 转正」未达成（v2.2 慢 1.6% → v2.3 慢 2.7%）；M0I 实测
  R=1024 段拷贝 0.093 ms、R=64 0.010 ms，v2.2 trace 记录静态 T=32 接收约 528 行（板内 4 源，单段百行量级、单项远小于 1 ms），
  故大块段拷贝带宽（125.8 GB/s）已非静态 decode T=32 的主项；剩余差距**疑似**在静态路径小算子/计数元数据发布/固定容量桶
  无效行处理（本轮未在 v2.3 逐项消融，PLAN §5 下一批候选，不改容量口径）。
- 首轮失败留证：O2「固定最大几何填充」使 N=1 decode 退化到 22.166 ms（pcie 35.782 ms），归档
  `$EV/roi_20261210_5pt_run1_engramfixedmax_regressed/` 后回退，改采 O1 方案。

表 P：ROI-3 AIVEC 334 复现/根因/修复与 DP 图形状安全门测

| 项 | 判定行 / 实测 | 证据 |
|---|---|---|
| AIVEC 334 微测 | 合法 hist[5]/idx[48]（UB EP 静态 T=4 `_dispatch_static` 几何）eager 200 轮 + NPUGraph 重放 1000 轮 PASS；idx=19 越界静默写坏（hist sum 47）；idx=10^7 → aivec error **334** / PTA 507035，kernel `ScatterElementsV2_6aede0514f1e17ea8dca3dd41e1a0fb4_high_performance_1001109`、symbol `SimtComputeDim1<long long,long long,…>+0xd8`，与 09:34 历史 plog（`plog-892020_20261210093416958.log`，DFX args 0x30/0x5 = 48/5）吻合 | `$EV/logs/aivec_scatter_probe.log`、`aivec_scatter_far_oob.log`、`aivec334_plog_detail.log`、plog `plog-1452411_20261210172740181.log`、NPU health OK |
| 根因链 / 修复 | 旧 max_num_seqs=4 下 DP 各 rank 独立调度 → decode 图桶尺寸跨 rank 不一致 → engram `fetch_graph_safe` / UB EP 静态 slot metadata 形状错配污染 → `dst=lex//E_r` 越界未校验 → `hist.scatter_add_` OOB。修复三层：UB EP 设备端 `_bad_meta` 计数 + 静态/动态/combine 越界掩码；引擎 `worker.dp_graph_consensus_total_q` 图桶最大共识 + `graph_min_total_q` padding + driver 广播 `graph_size`（仅 `max_num_seqs>1`）；engram `graph_shape_guard` 固定 `[world]` token 数握手计数 `shape_mismatch`（仅 `max_num_seqs>1`） | 补丁 `deepinfer-engram-graph-shape-20261210.patch`、`deepinfer-dp-graph-consensus-20261210.patch`、`deepep-ub-copy-roi-20261210.patch`（含 ub_ep.py 守卫），对备份基线 dry-run/apply round-trip `MATCH=PASS`（`$EV/logs/patch-dryrun-roi-20261210.txt`） |
| 门测 | `DEEPINFER_DP_CONSENSUS_TEST verdict=PASS ranks=8/8 cases=4`；`ENGRAM_GRAPH_HETERO verdict=PASS ranks=8 mode=positive cases=2 maxdiff=0`（2 用例×10 replays）；负控 `ENGRAM_GRAPH_HETERO_NEG verdict=FAIL(reproduced) mode_reason=guard_detected`（`shape_mismatch_detected=2`/case；首轮负控以 maxdiff≈13094 静默损坏暴露，正控首轮缺 MASTER_PORT 失败均留证）；`ENGRAM_MIXED_T PASS ranks=8 cases=6 calls=9 maxdiff=0`；`ENGRAM_PARITY PASS ranks=8 failures=0 maxdiff=0`；同引擎五点 `max_num_seqs=32` N=1..32 零 AIVEC；服务全量验证 journal 零 Traceback/aivec/507035 | `$EV/logs/dp_graph_consensus_test.log`、`engram_final_tests.log`、`engram_hetero_negative_run1.log`、`logs/dbg_engram_hetero.log`、`prod_gates_roi/ub_correctness_after_roi.log`、`logs/api_journal_roi.log` |
| 开批判定 | **保留售卖服务串行单路**：根因已定位并守住、引擎批图路径在 8 卡门测与五点 max_num_seqs=32 通过；但售卖服务调度器按设计 `load_config` 强制 `max_num_seqs=1`、一次只出队 1 个请求，开批需新增多请求调度/流式多路复用代码并重跑并发 full 与功耗/占空比预算评估（剩余门）；生产单图桶零额外开销（profile 18.83 ms 复验） | 本行 + 表 O + `ascend/deploy/serving/README.md` §7 |

表 Q：ROI-4 `/metrics`、满载功耗与 compose-index 台账权限

| 项 | 判定行 / 实测 | 证据 |
|---|---|---|
| `/metrics` 离线自检 | `UB950_API_SELFTEST verdict=PASS cases=13`（新增 metrics 文本/鉴权/秘钥不泄漏与 warmup env 推导用例；本地与部署一致）；selftest 13 用例离线、不占 NPU | `$EV/logs/selftest_local_roi.log`、`logs/final_service_state_roi.log`；`ascend/deploy/serving/ub950_openai_server.py --selftest` |
| `/metrics` 本机+公网验证 | `METRICS_VERIFY verdict=PASS local_anon=401 local_wrong=401 public_anon=401 public_wrong=401 public_ok=200 metrics=18 req_delta=1.0 tokens_delta=2.0 failures=[] ts=2026-12-10T18:14:41+0800`；Prometheus 0.0.4 Content-Type、HELP/TYPE 语法、计数器随单次小请求 +1、响应不含 key/sha256/prompt sentinel；本机直连经 stdio SSH 桥（sshd `AllowTcpForwarding no`，见首轮失败） | `$EV/metrics_verify_roi.json`、`logs/metrics_verify_roi.log`、`roi_tools/local_stdio_forward.py`；目标服务器本机匿名/错 key 直连 401/401（`logs/metrics_verify_roi.log` 同轮远端 curl） |
| 功耗采样（带内 npu-smi，8 卡合计，非墙插） | 空闲（服务驻留，v2.3）：`POWER_SUMMARY phase=idle-service-after-roi samples=10 good=10 duration_s=20 node_sum_w median=1849.5 min=1847.9 max=1851.5`（每卡中位 220.1–249.1 W，load1 中位 2.6；ROI 前基线 1837.05 W 留档）；满载单路流式：`LOAD_DRIVER verdict=PASS requests=8 completion_tokens=1455 wall_s=39.2 failures=0 ts=2026-12-10T18:16:06+0800`（串行 1 在途，max_tokens=384，模型提前 EOS），采样 46 s/23 点中 busy=1 的 18 点：8 卡合计**中位 3622.3 W、峰值 3740.6 W**（每卡中位 437.9–466.5、峰值 488.6 W；load1 中位 2.31，nproc=256），较空闲 +1773 W（+95.9%）；观测前后 NPU 8/8 OK；占空比：300 s 滑窗实际执行 <150 s 上限（无 duty 429） | `$EV/logs/power_idle_after_roi.log`、`logs/power_load_after_roi.log`、`logs/power_load_driver_roi.log`、`logs/npusmi_roi_*.txt`、`ascend/deploy/scripts/npu_power_sampler.py`、`$EV/roi_tools/load_power_driver.py` |
| compose-index 台账权限修复 | 以 `sudo -n -u infra`（uid 1002）在生产者工作树运行：check-only rc=0，`OPENSOURCE_INDEX_PV verdict=PASS version=v16 date=2026-12-10 entries=16 core=fef65305209d prev_core=80131c90f859 bumped=1 cards=30`、`OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 projects=30 active=0fcb58108dd25ebc new=5e4c7bdc9e39e41e`；`--i-confirm` **rc=0**，`OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 layout=live-v1 index_sha=5e4c7bdc9e39e41e`（PUBLIC_READ ×3 同 sha）、`OPENSOURCE_FILES_EVIDENCE /hf3fs-jd/data/tmp/opensource-20261103/evidence/files-compose-index-20261210T182332.json`、`OPENSOURCE_INDEX_PV_SAVED ... version=v16 entries=16`；本地台账 `data/index-page-versions.json` mtime 由 2026-12-09T13:29 前进到 2026-12-10T18:23:32、owner uid 1002，version **v15→v16** entries 15→16（旧 mch2 uid 1001 运行时报 PermissionError rc=2 的缺陷消除；台账为生产者工作树未提交变更，diff 见证据） | `$EVW/compose-check-2026-12-10.4.log`、`$EVW/compose-run-2026-12-10.4.log`、`$EVW/compose-ledger-{before,after}-2026-12-10.4.json`、`$EVW/compose-ledger-diff-2026-12-10.4.txt`、`/hf3fs-jd/data/tmp/opensource-20261103/evidence/files-compose-index-20261210T182332.json` |

- 首轮失败留证：功耗采样首轮（16:54）8 卡 `npu-smi` 全部 `CalledProcessError`
  （`power_idle_before_roi20261210-run1-FAIL.log`），复跑成功。`/metrics` 验证首轮 `ssh -L` 被服务端
  `AllowTcpForwarding no` 拒绝，第二轮 stdio 桥未对远端命令加 shell 引用导致 TLS 握手超时，第三轮加
  `shlex.quote` 后 PASS（`logs/metrics_verify_roi_run1_FAIL_tunnel.log`、`logs/metrics_verify_roi_run2_FAIL_forwarder.log`、
  `logs/stdio_forward_debug.log`）。公网 full 首轮（18:16:41）`concurrency_cap FAIL codes=[200,200,200,200,200,429]`
  与 v2.2 limits run1 同型（公网并发建连错峰 1 路晚到，服务端日志 `prompt_tokens=9` 请求逐个到达：
  `logs/full-run1-concurrency-timeline.log`；FAIL JSON `verify-public-full-roi-run1-FAIL.json` 原样保留），重跑
  `UB950_PROVIDER_VERIFY verdict=PASS mode=full ... items=14 ok=14 failed=0 ... dur_s=11.8 ts=2026-12-10T18:17:12+0800`
  （chat_nonstream 934 ms、chat_stream 973 ms/TTFT 613 ms、tool_call 1697/1437 ms、multiturn 1696 ms、reasoning
  1786 ms、concurrency 4×200+2×429 1439 ms）；limits PASS 8/8（`dur_s=2.8 ts=18:16:53`，4×200+2×429 1437 ms）。
  公网流式延迟探针两次 3×64 token 均 PASS：run1 `ttft_median_ms=609.46 decode_ms_tok_median=14.672
  decode_tok_s_median=68.16 e2e_tok_s_median=71.04`（样本 21.797/13.796/14.672 ms·tok⁻¹，completion 24/40/24）；
  run2 `ttft_median_ms=711.56 decode_ms_tok_median=22.288 decode_tok_s_median=44.87 e2e_tok_s_median=46.79`
  （样本 22.829/22.288/15.324，completion 23/24/31）——单样本受短输出提前结束（EOS，未跑满 64 token）、公网
  SSE 正文分片合并（delta 事件 15–31 < completion 23–40）与公网路径抖动影响，差异大、非 SLA；**稳态口径以引擎
  逐步直接计时为准**（五点 19.82 ms ≈ 50.5 tok/s/用户；生产等价 profile 18.8345 ms ≈ 53.1 tok/s/用户）。
  compose-index 旧失败根因：此前以 mch2（uid 1001）运行导致写 infra 属主台账 `data/index-page-versions.json`
  PermissionError（线上已发布、本地台账停 v15）；修复 = 以 `sudo -n -u infra`（uid 1002）运行。

表 J4：v2.3 公开页更新与发布（module `2026-12-10.4`，2026-12-10 18:20–18:26 +08；网页证据 `$EVW=/hf3fs-jd/data/tmp/web-deepseek-flash-20261210/`，服务证据 `$EV=/hf3fs-jd/data/tmp/ascend-ub950-n1opt-20261210/`）

| 时刻 | 写集 / 提交 | 动作与判定行 | 证据 |
|---|---|---|---|
| 18:20–18:21 | `site/page-data.json` / `gen_pages.py` / `out` / `portal-module`（v2.3 五点、生产单图、冷形状预编译、K8s 现读 18:01 503；module `2026-12-10.4`） | `SITE_GEN verdict=PASS pages=3 bytes=26286`（llm `20147451f8b1fb57` 4,874 B、deepseek `2a0cb5015881b626` 6,574 B、flash `b878289e58c63c5b` 14,838 B）；两次生成 sha MATCH；`PAGE_SANITIZED_SELFTEST PASS want=8 caught=8`；`PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0`；**A4 首轮 FAIL 留证**（cluster_pages=3，`a4-2026-12-10.4-run1-FAIL.json`）→ 文案去重（仅公开文案，不动数字口径）后 `SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_per_page=2 per_page=llm:1,deepseek:1,flash:2 cluster_pdf_bytes=761612` | `$EVW/site-gen-2026-12-10.4-*.log`、`site-hash-2026-12-10.4-{1,2}.txt`、`page-sanitized-2026-12-10.4.{log,json}`、`a4-2026-12-10.4{,-run1-FAIL}.json` |
| 18:22:26–18:22:31 | `mch/deepseek_infer@ef28cb1f07c38c20f24718bec1033685016ff54f`（main；`db3bd5e..ef28cb1`，23 文件 +2336/−163；代码/补丁/测试/serving/provider 文档/公开页 module；PLAN/站点 README 回填随第二笔文档提交） | `PUSH_BEFORE local=ef28cb1…`、`origin_main=db3bd5e…`、`ANCESTOR_CHECK=PASS`、单分支 refspec push `HEAD:refs/heads/main` rc=0，`PUSH_AFTER remote_main=ef28cb1f07c38c20f24718bec1033685016ff54f match=PASS`（infra SSH） | `$EV/logs/git-fetch-main-4.log`、`logs/git-commit-roi-20261210.log`、`logs/git-push-roi-20261210.log` |
| 18:22:38–18:23:03 | 生产者工作树 `module_release.py --module …/site/portal-module --hosts 192.168.1.183,192.168.1.184 --ssh-key /home/mch2/.ssh/id_ed25519` | dry-run `MODULE_RELEASE verdict=PASS dry_run=1 module=deepseek-flash pages=3` rc=0；真发 run1 漏 `--i-confirm` 报 `INVALID reason=confirmation_required` rc=2（留证）；run2 `MODULE_RELEASE verdict=PASS module=deepseek-flash pages=3 skipped=0 registry_sha256=a9bad0f0f716d1dd registry_unchanged=0`（llm unchanged `20147451…`、deepseek `f3b6c9f8…→2a0cb501…`、flash `2cbccbdf…→b878289e…`） | `$EVW/module-release-2026-12-10.4.dryrun.log`、`module-release-2026-12-10.4{,-run1-FAIL}.log`、`module-release-2026-12-10.4.json` |
| 18:23:11–18:23:32 | 同上 `publish_opensource.py compose-index --project _shared`（**sudo -n -u infra**，uid 1002） | check-only rc=0：version=v16 / core `fef65305209d` / changed=1 / new `5e4c7bdc9e39e41e`；`--i-confirm` rc=0：`OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 layout=live-v1 index_sha=5e4c7bdc9e39e41e`（PUBLIC_READ ×3），`OPENSOURCE_INDEX_PV_SAVED ... version=v16 entries=16`；本地台账前进 v15→v16、mtime 18:23:32、owner uid 1002（PermissionError 残留清零） | `$EVW/compose-check-2026-12-10.4.log`、`compose-run-2026-12-10.4.log`、`compose-ledger-{before,after}-2026-12-10.4.json`、`compose-ledger-diff-2026-12-10.4.txt` |
| 18:23:54–18:25:22 | web worktree `/data/dev/wt-dsflash-web-950pr-20261210`（分支 `docs/deepseek-flash-950pr-node-perf-20261210`，HEAD 基于 `affb94449`=main） | `--check`：`OPENSOURCE_SYNC verdict=CHECK_NEEDED upstream=77 checked=4 unchanged=1 changed=3 ... mode=check deferred=0`；`--write`：`OPENSOURCE_SYNC verdict=PASS upstream=77 checked=4 unchanged=1 changed=3 recorded=3 repaired=0 skipped_non_upstream=0 failed=0 mode=write deferred=0`（index v19→v20 live `759792ecc37f` native v16、llm/index unchanged v6、deepseek v11→v12 live `2a0cb501…`、flash v11→v12 live `b878289e…`）。钩子 `WEB_HOOK_INSTALL verdict=PASS mode=check`；门：`LOCAL_PATH_ANNOTATION PASS pages=744 ok=744`、`PAGE_VERSIONS PASS pages=103 ok=103`、`PAGE_VERSION_INJECT PASS pages=103 ok=26 needs=0 bad=0`、`OPENSOURCE_PAGES PASS pages=103 registered=103 injected=26 upstream=77 blocks_ok=26 content_ok=103 drift=0 problems=0`（UPSTREAM_NATIVE n=2）。提交 `76912f9bc2f78a12e8e940a4f21d26bf9eeb120c`（4 文件 +44/−26，`WEB_PRECOMMIT verdict=PASS checks=11 staged=4 advisory=0`）→ fetch 祖先检查 PASS → push `affb94449..76912f9bc HEAD -> main` → `PUSH_AFTER remote_main=76912f9bc2f78a12e8e940a4f21d26bf9eeb120c match=PASS`（GitLab infra key） | `$EVW/sync-check-2026-12-10.4.log`、`sync-write-2026-12-10.4.log`、`mweb-gates-2026-12-10.4.log`、`mweb-commit-2026-12-10.4.log`、`mweb-fetch-2026-12-10.4.log`、`mweb-push-2026-12-10.4.log` |
| 18:25:32–18:26:21 | 官方发布腿预检 + 公网回读 + 线上门 + 生产读取面 | `publish_opensource.py --paths-file <三页> --dry-run`：run1 以 infra 运行时因默认证据目录属 mch2 不可写 `error=evidence_dir Permission denied`（留证）→ run2（只读预检、无账本写入）`OPENSOURCE_PUBLISH verdict=PASS pages=3 published=0 skipped=3 failed=0 hosts=2 mode=check skipped_upstream=3 ... live=f3…/2c…→2a0c…/b878…`（三页均为 managed_upstream，module release 已上线，无需二次发布）。公网三页匿名逐字节 MATCH：llm `20147451f8b1fb57`、deepseek `2a0cb5015881b626`、flash `b878289e58c63c5b`；根首页 sha `5e4c7bdc9e39e41e` 含 `UB_MEM v2.3` ×1、`50.5 tok/s/用户` ×1、`公网验证 14/14` ×1；flash 页断言 `整节点 Prefill（tok/s）` ×1、`19.82` ×3、`生产单图 18.83` ×1、`0.2–1.4 s` ×1，旧 `v2.2`/`19.58`/`51.1`/`17–21 s`/`tok/s/卡`/`tok/s/GPU` 均 0；线上字节 `PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0`、`SITE_A4_BUDGET verdict=PASS cluster_pages=2 max_pages=2 per_page=llm:1,deepseek:1,flash:2 cluster_pdf_bytes=761612`；`api…/ascend-950pr/{healthz,v1/models}`=200；`/data/dev/web` fast-forward 9932371c1→76912f9bc 且工作树干净 | `$EVW/publish-dryrun-2026-12-10.4{,-run1-FAIL}.log`、`live-site-2026-12-10.4/out/**`、`live-index-2026-12-10.4.html`、`live-verify-2026-12-10.4.log`、`page-sanitized-live-2026-12-10.4.{log,json}`、`a4-live-2026-12-10.4.{json,log}` |

**本表首轮失败留证**：A4 首轮 3 页（文案去重后 PASS）；module release 首轮漏 `--i-confirm` rc=2；publish dry-run 首轮以 infra 运行因默认证据目录权限 rc=2（改回只读预检的 mch2 运行，compose-index 台账写入已由 infra 身份解决）。`mch/deepseek_infer` 公开页发布记录与 WEB_PRECOMMIT/推送、公网三页逐字节与线上门全部 PASS；生产者工作树台账 `ops/opensource-deploy/data/index-page-versions.json` 已由 compose-index 以 infra 身份写入 v16（diff 留证，未提交 infra 仓）。

### 4.13 N=4 并发推理优化 C1：UB EP 静态 decode 设备端融合 fast_tn（v2.4 里程碑，2026-12-12）

> 目标：在 v2.3 基础上优化 N=4 并发推理且对 v2.3 形成 Pareto 更优解（N=1 与非目标 N 不退化）。
> 证据根（3FS 已于 2026-12-11 变动）：`EVN=/data/dev/tmp/ascend-ub950-n4opt-20261211/`；本轮台账 `EVN/PLAN_N4OPT.md`。
> 状态：C1 代码/补丁/测试已落仓并通过全部门与官方五点；C2（prefill/TTFT）与生产部署/公开页随 v2.4 收口执行。

**基线剖析（Window A，2026-12-12T00:00:48–00:09:50 +08，停服 NPU 独占，nproc=256，loadavg 1.03→6.03，服务恢复
00:09:50）**：官方五点 `METRICS_RESULT verdict=PASS mode=graph_ubmem_direct_zos1 rows=5`（JSON sha `64e46e6a…`）：
N=1/4/8/16/32 decode 19.6253/46.7640/56.2704/68.6506/88.5205 ms，prefill 1134.11/3378.78/2134.40/1758.39/1513.45 tok/s，
TTFT(engine) 285.96/393.81/645.37/1157.33/2307.44 ms（短/长 prompt 实测 1/96 token）。
N=4 decode rank0 `torch_npu.profiler` 稳态 trace（`EVN/baseline/trace_n4_baseline.kernel_details.csv`，sha `fffd254f…`，
`PROFILE_TRACE_OK`；窗口 44.67 ms，主 stream busy 40.44 ms）：**UB EP 静态路径 torch 胶水 ≈194 个 aclnn 小核/层**，
aclnn 合计 21.43 ms（EP 形状命中 20.16 ms；tiny ≤3 µs 核 7137 个/12.9 ms；Sort 160、ScatterElements 81、
MaskedFill 120、IndexAdd 120 等均 40×k），GEMM 13.3 ms，mHC 1.38 ms，attention 0.55 ms，EP 设备核（wait/copy_segments/
signal）3.30 ms，主 stream 空闲 2.6 ms——定罪 decode 最大单项为静态路径 torch 胶水。

**实现（C1，补丁 `ascend/deploy/patches/ub-mem-ep/deepep-v11-ub950-fork-n4opt-20261212.patch`）**：新增
`ub_ep_tn.hpp`（5 个 DeepJIT 核 dispatch_prep/dispatch_meta/recv_meta/combine_prep/combine_final；复用 T=1 既有通用核），
`ub_ep_probe.hpp` 5 launch + `ub_ep_prewarm_tn()`，`ub_ep.py` fast_tn 缓存/分派与 combine 侧流重叠；`ub_ep_t1.hpp`
零改动（include-hash 不变，T=1 JIT 缓存全部命中）；适用 `T>1, T<=64, T*K<=192, E_r<=128, S<=8, m_recv<=576,
m_recv%4==0, H%128==0, align%32==0`；开关 `UB950_EP_FAST_TN`（默认 1）、`UB950_EP_OVERLAP_TN`（默认 1）、
总管 `UB950_EP_FAST=0`。保持 slot 布局/稳定排序/psum valid-end 契约/`bad_meta`/64B 对齐/图捕获安全；bias 支持
None/`[1,H]`/`[T,H]`；combine fp32 累加 own→twin→bias 单次 RNE。构建候选 fork `DeepEP-Ascend-ub950-n4opt`
（`develop.sh` ~60 s；probe sha `2d13fda7…`、ub_ep `b88f7b41…`、tn.hpp `399f7b1a…`；部署主 fork 本轮未动）。
备份：远端 `/home/mch/dev/backup/n4opt-20261211/`（DeepInfer 9 / UB fork 6 / serving 4 / bench 4 + M1/M2/M4/M5
测试副本 + SHA256SUMS），本地镜像 `EVN/backup_src/`；补丁 round-trip `git apply --check`/`patch --dry-run` PASS。

表 R：C1 正确性与回归门（8 rank，停服 NPU 独占；服务每次窗口后恢复并等 healthz ready）

| 门 | 判定行 | 证据 |
|---|---|---|
| `ub_tn_smoke.py`（新增；T∈{2,4,8,16,32}×align{64,256}×bf16/fp8×eager/overlap×bias×NPUGraph×tp/static 对拍） | `UB_TN_SMOKE verdict=PASS ok_ranks=8/8 worst_err=0.26758 wall_s=54.1` | `EVN/windowB1_r5/tn_smoke_r1.log` |
| M2 T=2/T=4 真实维度 align64 | `UB_M2 verdict=PASS ok_ranks=8/8 worst_err=0.01562 / 0.01526` | `EVN/windowB1_r5/gate_m2_t{2,4}_realdim.log` |
| M2 T=16 默认（H1024/E128/align128）、T=32（H1024/E128/align128） | `UB_M2 verdict=PASS 8/8 worst_err=0.01563 / 0.01953` | `EVN/windowB1_r5/gate_m2_t{16_default12,32_h1024e128}.log` |
| M4（fp8 动态+静态 T=8 真实维度 align256，静态走 fast_tn） | `UB_M4 verdict=PASS ok_ranks=8/8 wall_s=35.2` | `EVN/windowB1_r5/gate_m4_fp8_t8_a256.log` |
| M5（T=1 fast + split overlap）、M1（动态 bf16） | `UB_M5 verdict=PASS 8/8 worst_err=0.01758`、`UB_M1 verdict=PASS 8/8 worst_maxabs=0.00730` | `EVN/windowB1_r5/gate_m{5_t1,1_dyn}.log` |
| 默认态复核（smoke/M2 T4/M4/模型 smoke/生产 profile_n1；`default_env_check=0`） | 全 PASS；`SMOKE_RESULT verdict=PASS ranks=8`；`PROFILE_RESULT verdict=PASS n1_median_ms=18.7373/18.7160，run2=18.8046/18.5273`（v2.3 18.8345/18.8579 不退化） | `EVN/windowB3a/` |
| JIT 缓存 | 首次 5 新核 `~/.dj/cache 944→949`（恰 +5；T=1 核未重编）；此后窗口 `949→949` | `EVN/windowB1.log`、`windowB3a.log` |

表 S：C1 性能 A/B（停服独占，同窗口 2026-12-12 20:55–21:02 +08）

| 项 | 基线 | fast_tn | 降幅 / 说明 |
|---|---|---|---|
| ub_bench_v2_n4 static T=4 disp+comb (ms) | 2.0815 | **0.3574** | −82.8% |
| static T=8 / T=16 / T=32 (ms) | 2.0088 / 2.9205 / 2.1066 | **0.4922 / 0.5449 / 0.9371** | −75.5% / −81.3% / −55.5%（T=2 新路径 0.3114） |
| profile_n4 N=4 decode16 (ms) | 46.6269 | 31.8728（OV=0）/ **31.0218（OV=1）** | **−31.6% / −33.5%** |
| profile_n4 N=4 decode33 (ms) | 48.0918 | 32.9298 / **32.1485** | −31.5% / −33.2% |
| 单路用户 tok/s（decode16） | 21.447 | 31.375 / **32.235** | +46.3% / **+50.3%** |

表 T：fast_tn decode trace 归因（N=4，OV=1，稳态步 ≈30 ms；核行 10418→2458/步）

| 项 | 基线 ms/step | fast_tn ms/step | 说明 |
|---|---|---|---|
| UB EP torch 胶水（aclnn） | 15.4 | **0.47** | −97% |
| DeepGEMM | 13.3 | 13.9 | 权重带宽主导，未动 |
| tn 设备核合计 | — | ≈2.6 | 最大 recv_meta 39.5 µs×40=1.58 ms |
| mHC / cast / swiglu / attention / norm | ~4.4 | ~4.7 | 未动（mHC T>1 融合为后续候选） |
| ub_wait_auto（主 stream） | 1.72 | 3.28 | 80 次×41 µs；含并发口径，combine fence 已被 overlap 隐藏 |

表 U：官方五点 v2.4-C1 vs v2.3（n4opt fork 默认态，2026-12-12 21:16:19–21:22:42 +08；ubmem loadavg 10.35→6.35，
pcie 6.35→6.60；JSON sha `e864f6be…`/`22e910f9…`；`METRICS_RESULT verdict=PASS`×2）

| N | Prefill ubmem tok/s（v2.4 / v2.3 / δ*） | decode ubmem ms（v2.4 / v2.3 / δ） | TTFT engine ms（v2.4 / 今日基线*） | 整节点 / 单路 tok/s | Prefill pcie | decode pcie ms |
|---|---|---|---|---|---|---|
| 1 | 1072.3 / 1140.4 / −6.0%* | 19.9009 / 19.8218 / +0.4%* | 285.70 / 285.96 | 50.2 / 50.25 | 1666.7 | 33.3158 |
| 4 | 3358.0 / 3530.2 / −4.9%* | **30.5295 / 46.3002 / −34.1%** | 395.20 / 393.81 | **131.0 / 32.76** | 2276.9 | 47.8369 |
| 8 | 2146.9 / 2154.9 / −0.4% | **40.8035 / 56.1864 / −27.4%** | 645.60 / 645.37 | 196.1 / 24.51 | 1952.3 | 58.2938 |
| 16 | 1759.0 / 1754.6 / +0.3% | **55.4825 / 68.5324 / −19.0%** | 1158.95 / 1157.33 | 288.4 / 18.02 | 1786.5 | 68.9174 |
| 32 | 1514.1 / 1511.9 / +0.1% | **81.1494 / 88.3489 / −8.1%** | 2308.64 / 2307.44 | 394.3 / 12.32 | 1584.2 | 85.5828 |

\* C1 未触碰动态 prefill 与 T=1 路径代码；今日早间同机基线（load 1.0→6.0）N=1/N=4 prefill 1134.1/3378.8、
TTFT 285.96/393.81、N=1 decode 19.6253，跨窗口差异属机器热/负载漂移（本轮多窗口负载 6–30），因此 prefill/TTFT 与
N=1 decode 的同窗口非回退判定在 v2.4 收口窗口用基线/候选交替五点与生产 profile 复核；C2 负责 prefill tok/s/TTFT 提升。
N=32 decode 81.15 ms 首次反超 pcie（85.58 ms），消除 v2.3 −2.7% 边界。

**首轮失败留证（均原样保留于 `EVN/`）**：
1. Window B1 r1：`ub_tn_smoke.py` 漏设 `MASTER_PORT` → `UB_TN_SMOKE verdict=FAIL ok_ranks=0/8`（15.1 s，JIT 未触发；
   修法 smoke 设默认端口 + 各门独立端口）。
2. Window B1 r2–r4：smoke `rw` 对拍判据三次收敛（先整张量逐位→误判 T=1 同构持久 `rw_pad` 尾部历史残留；再要求
   全缓冲非零计数→仍误判；再仅比 static 非零位置→误判 static `m_pad_max` 特殊行 index_copy 陈旧位）；DebugRW 诊断
   （`ub_tn_rw_debug.py`）同时确认 tn 连跑确定性（此前 hand/own 差异是 `torch.equal` 对 NaN slot 尾的误报），
   最终判据排除 `idx>=m_pad_max` + 强制 `pos_pad` 全等 + y 容差，复验全 PASS；内核未因此改动。
3. Window B2 r1：漏设 `UB950_UB_FORK`（`run_profile_n4.sh` 默认主 fork 并前置 PYTHONPATH）→ 两轮 profile 实际加载
   部署主 fork（`modules.deep_ep` 证据、trace `ub_tn_*`=0），ub_bench 两轮漏 `MASTER_PORT` FAIL；修环境后 r2 PASS。
4. C2（动态 prefill）与生产部署/服务验收/公开页随 §4.14 v2.4 收口执行。

### 4.14 v2.4 收口：C2 动态 prefill/TTFT 融合 fast_dyn、同窗口五点、生产部署与服务验收（2026-12-12）

> 证据根：`EVN=/data/dev/tmp/ascend-ub950-n4opt-20261211/`（3FS 自 2026-12-11 起不可用，本轮回滚/部署/服务验收/发布
> 证据统一落本地盘；Window C `EVN/windowC/`、Window D `EVN/windowD/`、部署 `EVN/deploywin/`、服务 `EVN/service_evidence/`）。
> 状态：C2 实现/门/A/B 完成；Window D 同窗口基线/候选/PCIe 官方五点 PASS；v2.4 已部署到生产主 fork 并完成服务验收
> （含服务端 TLS 接纳修复）。

**C2 实现（补丁 `ascend/deploy/patches/ub-mem-ep/deepep-ub950-fork-n4opt-c2-20261212.patch`，C1→C2 `ub_ep.py` diff，
round-trip PASS；`ub_ep.py` sha `cb178a70…`，纯 Python 改动）**：
1. `_dispatch_dynamic` S1+S2 合并：twin 计数向量设备端构造（`cnt_vec[twin]=rem_mask.sum()`），一次 `.cpu().tolist()` 同时读回
   rem/own/twin 计数（每层 host sync 2→1）；
2. 去 S4 host sync：删 `psum_aligned[-1].item()`，`m_pad=ceil((m_recv+E_r*(align-1))/align)*align`（数学上界，保 64 对齐预编译域，
   下游按 psum valid-end 不读 padding 区）；bf16 rx_pad 与 fp8/SF 分配 zeros→empty；
3. 两处 `scatter_add_+torch.ones` 改 broadcast-compare+sum（NPU 微基准 11–35×），ones/zeros/arange 改设备级持久缓存视图
   `_dyn_cache`（按需扩容、destroy 清空；动态路径 eager 专用）；
4. 动态 combine 侧流重叠：`combine_begin/end` 在侧流跑 pack/段拷贝/fence/d2d/own+twin 部分归约/twin a2a，主 stream 并发
   shared-expert GEMM，`combine_end` 等待后 rem 归约+bias（复用 256 对事件环）。
开关默认全开：`UB950_EP_DYN=0` 回退旧动态路径，`UB950_EP_OVERLAP_DYN=0` 关动态侧流（`UB950_EP_OVERLAP=0` 为侧流总管）；
新增门 `ub_dyn_smoke.py`（T∈{16,96,384} same-T + mixed-T 板 0 T=32/板 1 T=96 ×bf16/fp8×bias×DYN×OVERLAP_DYN 全组合交叉对拍）。

表 V：C2/部署正确性门（停服 NPU 独占；Window C 21:24–21:42 +08、Window D 21:44–22:05 +08、部署主 fork 22:08–22:22 +08）

| 门 | 判定行 | 证据 |
|---|---|---|
| `ub_dyn_smoke.py`（Window C 开关矩阵 / Window D 默认态 / 部署主 fork） | `UB_DYN_SMOKE verdict=PASS ok_ranks=8/8 worst_err=0.29602 worst_vs_base=0.06250`（wall 61–64 s） | `EVN/windowC/`、`EVN/windowD/gateD_dyn_smoke_default.log`、`EVN/deploywin/deploy_gate_dyn_smoke.log` |
| `ub_tn_smoke.py`（部署主 fork） | `UB_TN_SMOKE verdict=PASS ok_ranks=8/8 worst_err=0.26758` | `EVN/deploywin/deploy_gate_tn_smoke.log` |
| M1 动态 bf16（Window C DYN=0/1；Window D 默认；部署主 fork） | `UB_M1 verdict=PASS ok_ranks=8/8 worst_maxabs=0.00730`（DYN=1 Window C 0.00773） | `EVN/windowC/`、`EVN/windowD/gateD_m1_default.log`、`EVN/deploywin/deploy_gate_m1.log` |
| M2 T=4 真实维度 align64 + graph（部署主 fork） | `UB_M2 verdict=PASS ok_ranks=8/8 worst_err=0.01526` | `EVN/deploywin/deploy_gate_m2_t4.log` |
| M4 fp8（Window C DYN=0/1；Window D 默认；部署主 fork） | `UB_M4 verdict=PASS ok_ranks=8/8` | `EVN/windowD/gateD_m4_default.log`、`EVN/deploywin/deploy_gate_m4.log` |
| M5 T=1 fast 回归（Window D 默认；部署主 fork） | `UB_M5 verdict=PASS ok_ranks=8/8 worst_err=0.01758` | `EVN/windowD/gateD_m5_default.log`、`EVN/deploywin/deploy_gate_m5.log` |
| Engram 混-T（Window D） | `ENGRAM_MIXED_T verdict=PASS ranks=8 cases=6 calls=9 maxdiff=0`（+driver PASS） | `EVN/windowD/gateD_engram_mixedt_default.log` |
| 模型 smoke（Window C/D、部署主 fork 默认 env） | `SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8`（WindowD 6.249 s、部署主 fork 6.236 s） | `EVN/windowD/gateD_model_smoke.log`、`EVN/deploywin/deploy_model_smoke.log` |
| 生产等价 `profile_n1.py`×2（部署主 fork） | r1 `PROFILE_RESULT verdict=PASS n1_median_ms=18.7821 n1_tok_s=53.24 run2=18.8374`；r2 `18.7614 / 53.30 / run2 18.4198`（v2.3 主 fork 18.8345/18.8579 不退化） | `EVN/deploywin/deploy_profile_n1_r{1,2}.{log,json}` |
| 部署窗口 JIT 缓存 | 构建后全门 + 服务启动：`~/.dj/cache 969→969`、预热 DeepGEMM 1284→1284、TileLang 1358→1358 | `EVN/deploywin/windowDeploy.log` |

表 W：C2 profile_n4 A/B（Window C，停服独占，N=4，long prompt=109 token，max_num_seqs=32 图桶 4）

| 配置 | prefill short/long ms | TTFT ms | prefill tok/s（同脚本） | decode16 ms |
|---|---|---|---|---|
| C1 基线（n4opt 默认） | 249.54 / 449.92 | 449.92 | 2155.98 | 30.794 |
| C2 DYN=1 OVERLAP_DYN=0 | 248.14 / 370.58 | 370.58 | 3528.17（+63.6%） | 30.649 |
| C2 DYN=1 OVERLAP_DYN=1 | 247.53 / 338.22 | **338.22（−24.8%）** | **4763.63（+121%）** | 30.77 |

trace 相对量：主 stream busy 197.1→101.6 ms（ScatterAdd 82→4、OnesLike 80→0），侧流 stream56 busy 38.3 ms 与 shared
GEMM 并发；残留 dispatch twin a2a ~1.16 ms×40、步首 prepare ~2×14.7 ms、engram host fetch ~7.3 ms。

表 X：Window D 同窗口官方五点（2026-12-12 21:55:07–22:05:38 +08，停服 NPU 独占，nproc=256；base=部署主 fork v2.3、
cand=c2 fork 默认态、pcie=cand 同窗口回退；loadavg base 10.18→5.61、cand 5.61→8.43、pcie 8.43→7.43；
三次 `METRICS_RESULT verdict=PASS mode=graph_{ubmem,pcie}_direct_zos1 rows=5`；JSON sha base `5ecf6fae…`、
cand_ubmem `bf3ab9b7…`、cand_pcie `2579d771…`）

| N | prefill ub base→cand tok/s（δ） | TTFT base→cand ms（δ） | decode base→cand ms（δ） | 单路 base→cand tok/s | 整节点 base→cand tok/s | pcie prefill tok/s | pcie decode ms |
|---|---|---|---|---|---|---|---|
| 1 | 1172.4→**1214.3**（+3.6%） | 286.52→**272.48**（−4.9%） | 19.6488→19.6935（+0.2%） | 50.89→50.78 | 50.9→50.8 | 1718.2 | 33.3670 |
| 4 | 3478.3→**13260.3**（+281.2%） | 396.32→**319.12**（−19.5%） | 46.4420→**30.4244**（−34.5%） | 21.53→**32.87** | 86.1→**131.5** | 1783.3 | 47.5823 |
| 8 | 2137.8→**3407.5**（+59.4%） | 647.04→**514.08**（−20.5%） | 56.3425→**41.2075**（−26.9%） | 17.75→24.27 | 142.0→194.1 | 2019.1 | 57.9925 |
| 16 | 1762.4→**2409.0**（+36.7%） | 1158.60→**929.03**（−19.8%） | 68.2408→**55.8105**（−18.2%） | 14.65→17.92 | 234.5→286.7 | 1789.7 | 69.1091 |
| 32 | 1514.0→**1955.4**（+29.2%） | 2306.55→**1849.73**（−19.8%） | 88.4725→**80.9941**（−8.5%） | 11.30→12.35 | 361.7→395.1 | 1573.3 | 85.6947 |

口径：短/长 prompt=1/96 token；prefill_tok_s=边际 `(pt_long-pt_short)*N/(t_long-t_short)`；TTFT=engine 侧长 prompt 墙钟
（不含 HTTP，非 SLA）；decode=稳态 engine.step 中位；单路=1000/decode_ms；整节点=N*1000/decode_ms；ZOS=1、prefill
interval=1、nextn=0、eplb=0、out=16、repeats=3。结论：N=4 decode −34.5%、prefill 边际 +281.2%、TTFT −19.5%，单路/整节点
decode +52.7%；N=1 decode +0.2%（T=1 路径未改，噪声内），N=8/16/32 decode −26.9%/−18.2%/−8.5%、prefill +29–59%、
TTFT ≈−20%——Pareto 不回退。与同表 PCIe 比：decode 全 N 领先（41.0%/36.1%/28.9%/19.2%/5.5%），prefill N≥4 领先
（+24.3%～+644%），N=1 仍低（形态固定开销差异）。Window D 结束时服务恢复 `SERVICE_READY 22:07:22 MainPID=1731586`。

**生产部署（Deployment Window，22:08:21–22:22:45 +08）**：备份主 fork 三文件 + 旧 `_C.so` 到
`/home/mch/dev/backup/n4opt-20261211/pre-main-deploy-20261212/`；停服确认 `npu_ok=8`；下发 C1+C2 三文件
（ub_ep `cb178a70…`、probe `2d13fda7…`、tn.hpp `399f7b1a…`；t1.hpp 零改动）→ `develop.sh` rc=0/33 s，新 `_C.so`
`755caa8e…`；默认 env 全门 + 模型 smoke + profile_n1×2 全 PASS（表 V）；`--selftest PASS cases=13`、`--check-config PASS`；
起服 `UB950_API_READY 2026-12-12T22:22:38+08:00`，`MainPID=1756997 NRestarts=0 npu_ok=8`，三处缓存启动 0 增长，
`WINDOW_DEPLOY_VERDICT PASS`。

**服务验收与 serving TLS 接纳修复（判定行汇总见表 Y；证据 `EVN/service_evidence/`，详细首轮失败见 serving README §8 第 10 条）**：
- 首轮失败留证：r1 cold/metrics 因远端 `AllowTcpForwarding=no` 请求未到服务（缓存仍 0 增长）；r2a stdio 中继本地
  `read(65536)` 缓冲阻塞；r1/r2b/full run3/run4 公网 full `concurrency_cap` 差分（6×200 / 6×200 / 5+1 / 6×200）。
- 根因实锤：客户端 6 线程同时发出（spread 3.5–7 ms），但服务端把 TLS 握手放在监听 socket 的 accept 线程序列化
  （~250–300 ms/连接），单个 8-token 请求 ~230–270 ms，后续连接在前者释放槽位后才 `admit()` → 闸门探针假阴性。
- 修复：`ub950_openai_server.py` 改为每连接线程握手（15 s 超时；不改限电闸/`max_num_seqs`/探针判据）。离线
  `UB950_API_SELFTEST PASS cases=13`、`TLS_ACCEPT_TEST … verdict=PASS`；生产备份 `pre-tls-accept-fix-20261212/`。
- **修复后部署与验收（`TLSFIX_VERDICT PASS` + 服务门全 PASS）**：备份 serving 文件（sha `7e3dfc73…`，目录
  `pre-tls-accept-fix-20261212/`）→ 下发新文件 `efef4c8e…` → restart 22:30:31→`UB950_API_READY 22:32:20+08`（109 s），
  `active mainpid=1763493 nrestarts=0 npu_ok=8`，缓存 `969→969 / warm 1284 / tile 1358`，journal 0 错误；隔离证据：
  本地 stdio 中继直连服务 3/3 稳定 `4×200+2×429`，公网零模型请求 6×GET `/healthz`、6×POST 401 仍见单连接 0.65–1.39 s
  edge→frp 回源长尾（服务端 429 日志 `dur_ms=0`）。

表 Y：v2.4 服务验收（修复后；证据根 `EVN/service_evidence/`）

| 项 | 判定行 | 证据 |
|---|---|---|
| 新进程冷形状 + 缓存 0 增长 | cold37（26 token）客户端 1275.39 ms / 服务 1002 ms；cold397（208 token）696.99 ms / 410 ms，均 200；`COLD_SHAPE_CACHE verdict=PASS deltas={dj:0,warm:0,tile:0}` | `service_gate_20261212T223215.log` |
| `/metrics` 本机+公网 | `METRICS_VERIFY verdict=PASS local_anon=401 local_wrong=401 public_anon=401 public_wrong=401 public_ok=200 metrics=18 req_delta=1.0 tokens_delta=2.0 ts=2026-12-12T22:32:23+0800` | `metrics_verify_v24_20261212T223215.json` |
| 公网 full | 首轮 5+1 FAIL + retry1 6×200、retry2 5+1 均留证；**retry3 PASS** `UB950_PROVIDER_VERIFY verdict=PASS mode=full items=14 ok=14 failed=0 model_requests=10 max_tokens_sum=496 dur_s=17.9 ts=2026-12-12T22:34:46+0800`（concurrency 4×200+2×429） | `verify_public_full_v24_retry3_20261212T223428.json`、`verify_public_full_v24_20261212T223215.json`/`…retry1/2…json` |
| 公网 limits | `UB950_PROVIDER_VERIFY verdict=PASS mode=limits items=8 ok=8 failed=0 model_requests=4 max_tokens_sum=32 dur_s=4.2 ts=2026-12-12T22:35:03+0800`（4×200+2×429） | `verify_public_limits_v24_final_20261212T223459.json` |
| 公网流式延迟（3×64） | `API_LATENCY verdict=PASS runs=3 ok=3 ttft_median_ms=808.69 decode_ms_tok_median=20.347 decode_tok_s_median=49.15 e2e_tok_s_median=51.24 ts=2026-12-12T22:35:08+0800`（r1 566.37/22.333/44.78 另留证，非 SLA） | `api_latency_v24_final_20261212T223459.json` |
| 服务端闸与本地直连 | 本地 stdio 中继 3/3 `4×200+2×429`；公网探针 FAIL 留证（edge→frp 建连长尾 0.65–1.39 s，判据不改） | `local_conc_relay_postfix_v24.log`、`public_path_probe_postfix_v24.log`、`conc_timing_probe_postfix_v24.log` |
| 终态服务 | `active mainpid=1763493 nrestarts=0 npu_ok=8`；`/healthz` ready busy=0；缓存 969/1284/1358；四文件 sha 一致；`--selftest PASS cases=13`、`--check-config PASS`；启动以来 journal 0 Traceback/507035/aivec/ERROR；公网 healthz/models 200 | `final_service_state_v24.log`、`public_{healthz,models}_v24.txt` |

**公开页发布收口（module `2026-12-12.1`，2026-12-12T22:38–22:45 +08；证据 `EVN/site_evidence/`、`EVN/web_evidence/`）**：
`mch/deepseek_infer@2c61cc58a0c3047ca5c86fc6e322c245823468f5`（17 文件 +1068/−138，C2/serving/文档/站点）→ HTTPS
askpass 单分支非强制推送 `76d0284..2c61cc5 HEAD -> main`（推前祖先检查 + 推后 `ls-remote` 回读 `PUSH_VERIFY=PASS`；
C12 凭据扫描精确 key/token 命中 0，唯一 `sk-…` 命中为既有 selftest 固定字面量）→ 生成门 `SITE_GEN PASS pages=3
bytes=26099`（llm/deepseek/flash `e63c3fdc…`/`af024050…`/`5e807572…`）、两次生成 MATCH、脱敏
`PAGE_SANITIZED PASS files=5 findings=0`、A4 run1/run2 FAIL 留证后 run3 `SITE_A4_BUDGET PASS cluster_pages=2
per_page=llm:1,deepseek:1,flash:2` → `MODULE_RELEASE verdict=PASS module=deepseek-flash pages=3 skipped=0
registry_sha256=87827aa3…`（dry-run PASS）→ `OPENSOURCE_INDEX_COMPOSE verdict=PASS changed=1 layout=live-v1
index_sha=2021ab8d7c2d42e6`（`sudo -n -u infra` rc=0；`OPENSOURCE_WORK_ROOT` 指 EVN 规避 3FS 未挂载；台账 v16→v17，
前次未提交 v16 变更保留、仍不提交 infra 仓）→ mch/web fetch+ff `6ea61dcaa`、hooks check/install PASS、
`OPENSOURCE_SYNC verdict=PASS upstream=77 checked=4 unchanged=0 changed=4 recorded=4 … mode=write deferred=0`（index
v20→v21 镜像 live `96468487cf47` 上游原生 v17、llm/index v6→v7、deepseek v12→v13、flash v12→v13）、四门
`LOCAL_PATH_ANNOTATION PASS pages=745`/`PAGE_VERSIONS PASS pages=103`/`PAGE_VERSION_INJECT PASS ok=26`/
`OPENSOURCE_PAGES PASS live drift=0 problems=0`（upstream_drift=7 非本组单列）→ 提交 `mch/web@445b7773a7df8a8016bd6301c89c8307e9b144aa`
（`WEB_PRECOMMIT PASS checks=11 staged=5`）→ 推前 fetch 祖先检查 PASS → push `6ea61dcaa..445b7773a` `PUSH_VERIFY=PASS`
→ `/data/dev/web` ff 至 445b7773a 且干净 → `OPENSOURCE_PUBLISH --dry-run PASS pages=3 published=0 skipped=3
skipped_upstream=3 helper_ok=2 mode=check` → 公网三页匿名逐字节 MATCH、根首页 sha `2021ab8d7c2d42e6`（41,329 B）断言
`UB_MEM v2.4`/`N=4 decode 30.4 ms/步（−34.5%）`/`单路 50.8 tok/s/用户` 各 ×1 且旧值 0、flash 页正/负断言全过（首轮
断言字串笔误 FAIL 留证后 r2 PASS）、线上脱敏 `PAGE_SANITIZED PASS files=5 findings=0`、线上 A4
`SITE_A4_BUDGET PASS cluster_pages=2 per_page=llm:1,deepseek:1,flash:2`、`sop_gpu_dev_chain_check.py` →
`CHAIN_CHECK verdict=PASS`。首轮失败留证补充：web hook install cwd 误报 source_missing、发布 dry-run 首轮误用
infra 版 `--log-dir` 参数，均已改正复跑。

**首轮失败留证**：见 EVN 台账 `EVN/PLAN_N4OPT.md` §4（C1 见 §4.13：缺 MASTER_PORT、rw 判据收敛、UB950_UB_FORK 缺设；
C2 门零失败；服务验收 r1 ssh 转发拒绝、stdio 中继缓冲、concurrency_cap 多层根因与 full 首轮/retry1/2 FAIL→retry3 PASS；
公开页 A4 run1/run2、live_verify r1 断言字串笔误、web hook cwd、发布 dry-run 参数误用；全部原始 JSON/log 保留）。

### 4.15 v2.5 收口：动态 prefill P2+P1c/f 五开关与 mHC 1<T≤64 融合 C3（2026-12-13）

> 状态：补丁 round-trip 与 W1–W4b 候选筛选完成（首轮失败保留）；**生产部署 `DEPLOYV25_VERDICT=PASS t=2026-12-13T18:08:42+08:00`、服务验收 `SERVICE_GATE_V25_VERDICT=PASS t=2026-12-13T18:22:42+08:00`**；公开页发布 `[待 owner 决策 O4 / 待公网恢复 U4]`。筛选窗口数据不是生产验收；部署窗口 `mhc_probe=skipped`（owner 决定 M8，未执行，**不记为 PASS**）。证据根 `EVN=/data/dev/tmp/ascend-ub950-n4opt-20261211/`（3FS 自 2026-12-11 不可用）、远端 `$V=/home/mch/dev/bench-noub/n4opt-20261211/v25`；候选/补丁/审计在 `T2=EVN/resume_20261213/team2`。

**目标与方法**：在 v2.4 生产主 fork 基础上收口两项候选——EP 动态 prefill 五开关（P2 + P1c/P1d/P1e/P1f，代码默认全开；`UB950_EP_DEDUP_HAND` 默认 0 不启用），以及 mHC `1<T≤64` 融合核 C3（`DEEPINFER_FUSE_MHC_TN=1`、`MAX=64`；T=1 走既有 `_N1_FUSE_MHC`，T>64 走原基线链；`=0` 回退）。Pareto 主指标为横轴并发 N、纵轴整节点 Decode tok/s；边际 prefill 为透明辅助指标。限电闸/配置结构/接口/证书/通信布局不变。

**实施内容**：deploy 三文件 `ub_ep.py`（`51fadaa6…`，95,927 B）、`hc.py`（`2372e6f6…`，20,988 B）、新 `deepinfer/model_executor/layers/tilelang_ops/asc/mhc_fuse_tn.py`（201 行，8,019 B，`ab669896…`）；两份新增补丁 `deepep-ub950-fork-n4opt-v25-20261213.patch`（`f5b05d59…`，17,809 B，277 行/9 hunk，+158/−41）与 `deepinfer-mhc-fuse-tn-20261213.patch`（`4c12e4d2…`，11,070 B，246 行/3 hunk；hc +22/−1 + 新文件 201 行），apply+reverse 与 deploy 逐字节一致（`UBEP_APPLY_CHECK=PASS`、`MHC_APPLY_CHECK=PASS`、`UBEP_CMP=DEPLOY_EXACT`、`HC_CMP=DEPLOY_EXACT`、`MHC_NEW_CMP=DEPLOY_EXACT`，`T2/repo-release-prep/roundtrip.log`）。基线：ub_ep = 仓库 `ascend/deploy/patches/ub-mem-ep/ub_ep.py`（patch 基线=WT v2.4，`cb178a70…`，88,150 B；WT 现为 v2.5 `51fadaa6…`，重放需取 v2.4 版本；`EVN/backup_src/.../ub_ep.py`=`344f47ee…` 是 pre-n4opt 旧版、patch 不适用，不能当基线）；hc = 生产旧文件 `EVN/v25/read_src/hc.py`（`d359f70b…`，19,620 B；仓库无 `deepinfer/`/`hc.py` 源树，**不得**写成「仓库现有 hc.py 生成」）。纯 Python，**不重编 `_C.so`**（基线 `755caa8e…`，10,199,248 B；2026-12-13 部署窗口装前/装后/起服后三轮 sha 断言一致）。负结果：`UB950_EP_DEDUP_HAND=0` 默认不启用（W3b `p2p1a2d` vs `p2p1a2` short **+19.0%**、long **+7.6%** 回退（`EVN/v25/results/ab_cand_w3b.json`；W3c 未含 dedup 设置、未重测）；W3b DEDUP=1 三态门 8/8 PASS 仅证路径；代码保留为实验分支）；C3 `MAX=2048` 明示负结果（W3b T=436 长 prefill 慢约 **+55 ms**），默认 64。文档：`ascend/deploy/patches/ub-mem-ep/README.md` v2.5 节（表 N12/N13）、`ascend/deploy/serving/README.md` v2.5 段、本节、`site/README.md` 发布记录模板。

**默认开关与回退**：EP 五开关代码默认 1（deploy `ub_ep.py` L1134/1257/1300/1416/1417；仅动态 eager prefill 路径，静态 T=1/TN 路径不变；回退逐项 0/false/no/off）；`UB950_EP_DEDUP_HAND` 默认 0；C3 在 `hc.py` L39–40 默认 `TN=1`、`MAX=64`（仅 NPU、`hc_shifted`、`1<T≤64`、`n_splits=1`；回退 `DEEPINFER_FUSE_MHC_TN=0`）。环境变量变更/回退需重启服务（约 100–115 s）；代码默认即接受值，env 仅用于关闭（EVN/HANDOFF §3.1、`T2/repo-release-prep/runner_audit.md`）。服务 config 键无变化：白名单运行值 `max_output_tokens=1024`/`default_max_output_tokens=512`/`max_concurrent=4`/`max_num_seqs=1`/`max_model_len=32768`/`max_body_bytes=262144`/`duty_cycle_max=0.5`/`duty_window_seconds=300.0`/`retry_after_seconds=30`（运行值来自 config、非硬编码、非 SLA；与 server.py CONFIG_EXAMPLE 同值，详见 serving README §7 与 `T2/remote-state/state_limits_followup.md`；输出上限实际键为 `max_output_tokens`/`default_max_output_tokens`；部署窗口 config sha `bd7d3814…` 未变）。

表 Z1：v2.5 筛选窗口正确性门与首轮失败（W1–W4b；非生产验收，跨窗口非单次全门；W4 证据路径以 `EVN/v25/windows/W4/` 为准）

| 窗口 | 判定行 / 首轮失败（保留） | 证据（EVN / T2 相对） |
|---|---|---|
| W1 | P2 门 `SIDE_REM=1`（EVN/HANDOFF §4.1）：`UB_DYN_SMOKE verdict=PASS ok_ranks=8/8 worst_err=0.29602 worst_vs_base=0.06250`、`UB_M1 PASS ok_ranks=8/8 worst_maxabs=0.00673`、`UB_M4 PASS ok_ranks=8/8`。首轮 FAIL 保留：`MHC_TN_CHECK T=2/4/8/16/32/64 PASS`（d≤3.58e-7）但 `MHC_TN_PROBE verdict=FAIL`（旧断言误比 `prev_mix`；NPE 细节待远端原日志回填）；`COLL_BENCH verdict=FAIL ranks=8 errors=[6,2,7,0,3,5,1,4]`（EI0015，外部 board 组未交错预热）；profile 4 组 rc=2（runner 路径指向不存在的父目录 `profile_n4_v25.py`）。**首轮编译 21 文件**（user cache 1358→1379；3 组×7=21=14 probe baseline-ref + 7 probe C3_TN，`eps=1e-6/repeat=10`） | `v25/logs/windowW1_ssh.log` L110–191；`v25/remote_logs/{mhc_fuse_tn_probe,coll_bench,profile_*.log}`；`T2/cache-diff/cache_diff.md` §2；`T2/evidence-qa/evidence_qa_v25.md` §正确性门 |
| W1b | `MHC_TN_CHECK T=2..64 PASS`、`MHC_TN_GRAPH_REPLAY PASS`、`MHC_TN_PROBE verdict=PASS`（d_post ≤2.38e-7），`MHC_TN_TIME T=4 baseline 9.63→fused 7.24 µs/call`、`COLL_BENCH r1 PASS ranks=8 errors=[]`；user cache before/post **均 1379，W1b 增量 0**（「W1b 21」为归属误记）。窗口尾部 FAIL：`PROFILE_c3 rc=1`、`PROFILE_p2_c3 rc=1`（`ModuleNotFoundError: No module named 'deepinfer._C.engine'`，候选 DI 缺 `_so` 符号链接）→ `W1B_VERDICT FAIL 2026-12-13T00:06:22+08:00`；**非正确性门失败**，尾部 profile 失败在 W2b 修复；base/p2 样本被拆 2+2/3+1（placeholder settle 修复后作废留证） | `v25/results/{mhc_fuse_tn_probe_r2,coll_bench_r2}.*`；`v25/logs/windowW1b_ssh.log` L4/21/L49/L90/L99/L116/L128；`T2/evidence-qa/evidence_qa_v25.md`；`T2/cache-diff/cache_diff.md` §2 |
| W2 / W2b | W2 ALLFLAGS（SIDE_REM+ASYNC_HAND+AG_INTO）门 dyn_smoke/M1(`worst_maxabs=0.00772`)/M4 PASS 8/8；C3 大 T `MHC_TN_CHECK T=2,4,8,16,32,64,128,436` PASS + `MHC_TN_PROBE PASS`。首轮 4 组 profile rc=1：`profile_n4_v25.py` `if not outs:` 对 numpy 判空，改 `len(outs)==0` 后 W2b 4 组 rc=0；W2b 按启动顺序非交错、decode 组间单调变快/单 run 内漂移、short 组间 ±6–7%，**不作达标判据** | `v25/logs/windowW2_ssh.log` L9–142、`windowW2b_ssh.log`；`v25/remote_logs/{windowW2,gate_p1_*,gate_c3_largeT,profile_*}.log`；EVN/PLAN_V25.md §3 W2/W2b |
| W3 首轮 FAIL | off/nodedup gate PASS；dedup 三态：tail 用 2D mask 与 1D 广播混用，`RuntimeError: size of tensor a (6) must match tensor b (96)` → smoke/M1/M4 FAIL；AB FAIL：`engine.step()` 返回的 request-id `np.uint64` 被误当 `RequestOutput`（`AttributeError: 'numpy.uint64' object has no attribute 'num_output_tokens'`，8 rank 首 warmup 退出）；`HOME=/mch` 拼错 → TileLang 落新 `/mch/.tilelang`、530 次编译、capture 2.6 s→136 s，误建 `/mch` 13 MB（按 O6 未批准保留，未删）；`W3_VERDICT FAIL 00:55:26`；失败版归档 `v25/candidate_ubep/versions/remote_w3_fail_4c2ff020.py` | `v25/logs/windowW3_ssh.log` L9–271；`v25/remote_logs/{windowW3,gate_w3_*,ab_cand_w3}.log`；EVN/HANDOFF §4.1；`T2/evidence-qa/evidence_qa_v25.md` |
| W3b | 修复 dedup tail 形状（rem_m2/safe_m2/wts_m2 同形 `.contiguous().view(int32)`）、AB harness 用 `RequestOutput.clone(o)`、HOME=/home/mch；三态 smoke PASS 8/8（worst 0.29602 / vs_base 0.07812/0.06250/0.06250）、M1 `worst_maxabs=0.00772`、M4 PASS、`AB_rc=0`、`PROFILE_AB_RESULT verdict=PASS`、`W3B_VERDICT PASS 01:09:29`；dedup 负结果（short +19.0%/long +7.6%）；MAX=2048 T=436 long prefill +55 ms 负结果；发现 recapture 后 capture stream 未 drain 污染紧随 setting prefill +10–53 ms（方法缺陷留证） | `v25/logs/windowW3b_ssh.log`；`v25/remote_logs/gate_w3b_*`；`v25/results/ab_cand_w3b.json`；EVN/PLAN_V25.md §3 |
| W3c | harness 加 capture 后 `torch.cuda.synchronize()` + 丢弃 short/long settle + 0.5 s；4 rounds ×5 settings（base/p2/p2p1/p2p1a2/p2p1a2c3 MAX=64），8 次 recapture 全成功；`AB_rc=0`、`PROFILE_AB_RESULT verdict=PASS`、`W3C_VERDICT PASS 01:18:17`；相对 base 同轮中位：p2 +0.03%/+0.02%、p2p1 −0.68%/−0.77%、a2(五开关) −2.69%/−2.65%（4/4）、a2c3 −4.96%/−2.69%（4/4）；C3 相对 a2 short −2.34%（4/4）/long −0.14%、d16 −1.23%、d33 −0.60%（噪声附近）；TileLang 新增 0 | `v25/logs/windowW3c_ssh.log`；`v25/results/ab_cand_w3c.json`；EVN/PLAN_V25.md §3 表 |
| W4 | 候选默认态（无 env override、`ubep_or_fuse_env=0`、HOME=/home/mch）全门 PASS 8/8：dyn_smoke（worst 0.29602/vs_base 0.07812）、tn_smoke（0.26758）、M1（0.00752）、M2 T=4 realdim graph（0.01526）、M4、M5（0.01758）、ENGRAM_MIXED_T（maxdiff=0）+ driver；模型 smoke `SMOKE_RESULT verdict=PASS ranks=8 gen_tokens_total=8`。`profile_n1×2 rc=2 FAIL`（runner 尾部仍 exec 旧名 `profile_n1.py`，目录只有 `profile_n1_v25.py`；非 NPU/候选失败），`STOP_AFTER_PROFILE_N1_FAIL`；`W4_VERDICT FAIL 01:28:33`；服务恢复 ready | `v25/windows/W4/windowW4.log` L16–53；`windows/W4/{gateW4_*,cand_profile_n1_r{1,2}.log}`；`T2/repo-release-prep/runner_audit.md`；**旧记 `v25/logs/windowW4_ssh.log`/`remote_logs/cand_profile_n1_r*` 与 `$V/gateW4_*` 已废（见 evidence_qa DIFF）** |
| W4b | 修 runner（`profile_n1_v25.py`）后 r1 `PROFILE_RESULT verdict=PASS n1_median_ms=18.4522 n1_run2=18.6769 n1_tok_s=54.19`、r2 `18.8269/18.8049/53.12` ms；r1 `profiler.py SQLite Error: no such table: STRING_IDS` 为非阻断 trace 导出噪声；同窗五点 5 次 rc=0（`5pt_*_rc=0`），每 final 日志 8 rank = 8 条 `METRICS_RESULT verdict=PASS rows=5`，每臂 3 个文件共 15 条；`W4B_VERDICT PASS 2026-12-13T01:52:08+08:00`、`TILELANG_NEW 0`、`RESTORE_DONE ok=1 active=active mainpid=1975256 nrestarts=0 npu_ok=8`（16:04 现读与之一致）。**筛选窗口 PASS，非生产验收** | `EVN/v25/windows/W4/windowW4b.log` L16–57；`w4b_cand_profile_n1_r{1,2}.json`；`final_*.{json,log}`；`T2/evidence-qa/evidence_qa_v25.md` |

表 Z2：W4b 同窗口中位五点（base=v2.4 生产主 fork，cand=v2.5 候选默认态；**筛选窗口，非生产验收**；口径：8×950PR EP8 整节点单实例、N 路同批、短/长 prompt=1/96 token、batch 2048、len 32768、max_num_seqs=32、out=16、repeats=3、ZOS=1、interval=1、nextn=0、eplb=0、nproc=256；每臂 2 个独立进程 run，每 run 3 repeats×16 decode steps 池化墙钟中位，跨 run 取字段中位（per-run 2dp 字段再中位），**非严格时间中位**；run 顺序固定 base_r1→cand_r1→base_r2→cand_r2→pcie，**非 ABBA**；PCIe 仅 1 个进程 run、无独立重复，不混入中位。来源：`EVN/v25/windows/W4/final_*.json`、汇总 `EVN/v25/analysis/compare_5pt_v25.py`、独立复核 `T2/evidence-qa/evidence_qa_v25.md` 表 1/表 2/§PCIe；8×950PR **NPU 利用率未采集**（现有采集未覆盖）；N=32 长 prefill chunk=3、其余 N=2（跨 N 可读性注））

| N | 边际 Prefill base→cand tok/s（字段中位；相对） | TTFT base→cand ms（长 prompt 引擎墙钟） | decode 步 base→cand ms | 整节点 Decode base/cand tok/s（字段中位；相对） | 第 6 列（[待 owner 决策 O4]） |
|---:|---:|---:|---:|---:|---:|
| 1 | 1292.685→1323.940（+2.418%） | 276.97→268.35（−3.11%） | 19.806→19.584 | 50.490/51.060（+1.1289%；严格 +1.1354%；同路径噪声） | 41.6% |
| 4 | 11548.400→10825.880（−6.256%） | 320.16→309.68（−3.27%） | 30.595→30.507 | 130.745/131.115（+0.2830%；严格 +0.2891%） | 35.3% |
| 8 | 3390.520→3369.195（−0.629%） | 514.29→501.58（−2.47%） | 40.859→40.574 | 195.795/197.175（+0.7048%；严格 +0.7043%） | 29.9% |
| 16 | 2386.255→2392.300（+0.253%） | 929.74→912.61（−1.84%） | 55.645→55.346 | 287.540/289.090（+0.5391%；严格 +0.5401%） | 19.8% |
| 32 | 1952.790→1972.790（+1.024%） | 1850.73→1820.87（−1.61%） | 81.400→80.932 | 393.125/395.395（+0.5774%；严格 +0.5790%） | 6.1% |

- **整节点 Decode 双口径**：表 Z2 为字段中位（两 run 的 `decode_tok_s_whole_node` 字段再中位，相对 +1.1289/+0.2830/+0.7048/+0.5391/+0.5774%）；严格时间中位 `N*1000/median(decode_step)` 相对 +1.1354/+0.2891/+0.7043/+0.5401/+0.5790%；两口径差 ≤0.01 tok/s、≤0.01pp，引用二选一并注明。N=1 T=1 路径未改（+1.13% 属同路径噪声/顺序差异）；全部 N 的增益与 ±1% 进程间漂移带重叠，只称同窗口中位点集，**不宣称显著提升**；模型级逐位等价不作声明。
- **边际 prefill 双口径及负结果**：公式 `prefill_tok_s=(pt_long−pt_short)×N×1000/(t_long−t_short)=95N×1000/(t_long−t_short)`（t 为该 run 3 次重复墙钟中位）；字段口径即表 Z2 值，相对 +2.418/**−6.256**/−0.629/+0.253/+1.024%；严格时间中位（先对两 run 时间长中位再代入）相对 +2.419/**−6.194**/−0.628/+0.253/+1.025%。N=4 成因：short 降幅（base 287.231→cand 274.570 ms，−12.661 ms）大于 long TTFT 降幅（320.163→309.676 ms，−10.487 ms），使 Δwall 32.932→35.106 ms 变大而分子固定 380,000（95×4×1000），边际比值下降；原始时间中位 cand/base = 10824.21/11538.93。short prefill 相对降幅全 N 为 −3.38%/−4.41%/−4.87%/−5.30%/−4.79%（−3.38~−5.30%），长 TTFT 降幅 −3.11/−3.27/−2.47/−1.84/−1.61%（−1.61~−3.27%），**全部 N 绝对时延更快**。边际 prefill 与绝对 TTFT 不可互否；**不得混用 v2.4 旧窗口 prefill 13260.3**（旧窗口/旧口径）。字段口径与时间口径均为负，引用必须注明所采口径。
- **PCIe 单 run 对照与表 Z2 第 6 列口径（`[待 owner 决策 O4]`）**：源 `EVN/v25/windows/W4/final_cand_pcie.json`（`graph_pcie_direct_zos1`，`ub_ep=0 pcie_ep=1`，1 进程 run×3 repeats×16 steps、无重复）；N=1/4/8/16/32：decode 步 33.5470/47.1542/57.9077/68.9717/86.1816 ms、TTFT 247.25/420.04/639.49/1108.91/2175.95 ms、边际 prefill 1689.24/2173.25/1965.10/1783.67/1588.36 tok/s。公开表第 6 列/列布局待 **`[待 owner 决策 O4]`**（未拍板不指定列语义）；若选 PCIe 列，则其值为 `(pcie_decode_step−ubmem_decode_step)/pcie_decode_step` 的**每步耗时降幅（单 run）**：N=1 41.62% (= (33.547−19.5836)/33.547)、4 35.30%、8 29.93%、16 19.76%、32 6.09%（显示 41.6/35.3/29.9/19.8/6.1%），并注整节点吞吐提升另口径 +71.28/+54.56/+42.73/+24.62/+6.49%（非列默认定义）。PCIe 单 run 无重复统计量，不能与 ubmem 两 run 混作同一中位统计。N=1 ubmem TTFT 268.35 ms 比 PCIe 247.25 ms **慢 +8.5%**，不可写「N≥1 TTFT/prefill 全领先」（边际 prefill 口径不同：N=1 ubmem 1323.94 tok/s 低于 PCIe 1689.24，N≥4 高 +398%…+24% 但口径边缘不同；N=1 TTFT 慢 +8.5%、N≥4 领先约 −26.3%~−16.3%；PCIe 仅 1 run×3 repeats，非重复中位）。
- **数据完整性与 `partial=true`**：5 个 final JSON 均残留 `"partial": true`；根因 `ascend/deploy/scripts/experiments_pcie_metrics.py`（HEAD `c1a1f35…`，sha `5883a714…`）L154–166 `write_result(partial=False)` 不清旧键也不写 `false`，L218 每追加行先 `write_result(partial=True)`，`updated_at>generated_at`；**不得按该字段判不完整/判 PASS**。完整性判据：① 日志末尾最终 `METRICS_JSON`（非 `METRICS_JSON_PARTIAL`）与 `METRICS_RESULT verdict=PASS mode=graph_{ubmem,pcie}_direct_zos1 rows=5`；② 8 rank 全部产出判定行且同口径（每文件 8 条，窗口每臂 3 条共 15 条）；③ 父 runner `windowW4b.log` L26/32/38/44/50 `5pt_*_rc=0`；④ JSON `ladder` N=1..32 五行齐全、每行 samples 3 rep×16 decode steps（断言通过）；⑤ 窗口尾 `W4B_VERDICT PASS 2026-12-13T01:52:08+08:00` + `RESTORE_DONE ok=1 active=active mainpid=1975256 nrestarts=0 npu_ok=8`（L59–60）；⑥ 全局复核 `RECOMPUTE_RC=0`（`T2/evidence-qa/results/compare_recompute.out.txt`）；建议后续修脚本并披露。
- **口径归属与来源**：五点 N=1 单路用户 51.06 tok/s（字段中位口径；严格 51.0635→51.06）属**同窗五点实验**，不是服务 `profile_n1`；W4b 筛选 profile r1/r2 中位 18.4522/18.8269 ms（≈53.65 tok/s 按平均换算，仅内部证据；生产部署窗口 2026-12-13 `profile_n1×2` r1 `19.1961/18.913 ms`、r2 `18.8086/18.502 ms`，`steps_9=13`，`n1_tok_s=52.09/53.17`），三者不可混写。W1–W4 存在首轮失败（W1b/W2b/W3c 为修复复验，W4→W4b 为重跑且 W4b PASS）；跨窗口代码/开关不同，**不能合称“一次全门 8/8”**；W4b 全部日志/JSON 本地实际位于 `EVN/v25/windows/W4/`（`windowW4.log`、`windowW4b.log`、`final_*`、`w4b_cand_profile_n1_*`、`gateW4_*`、`cand_profile_n1_r*`），PLAN_V25.md 旧路径 `EVN/v25/logs/windowW4_ssh.log`、`EVN/v25/remote_logs/cand_profile_n1_r*.log`、`$V/gateW4_*` 已按 evidence_qa DIFF 修正（`logs/windowW4*` 与 `remote_logs/windowW4.log` 副本仍存在）。

**TileLang 缓存口径与 warm 基线**：只读普通文件集合差（`T2/cache-diff/cache_diff.md`）：`/home/mch/.tilelang/cache` 1393 vs warm `/home/mch/dev/jit-warmup-v1/tilelang` 1358 → common 1358、user-only **35**、warm-only 0；35 = 14 C3_TN + 14 probe baseline-ref + 7 `_fused_sample`。数字裁决：**20** = `EVN/v25/remote_logs/tilelang_new_entries.txt` 历史快照（W1 `find … -newermt … | head -20` 截断，非计数真值）；**21** = W1 首轮 probe FAIL 但已编译的增量（user 1358→1379：3 组×7=21=14 probe baseline-ref + 7 probe C3_TN，eps=1e-6/repeat=10）；**W1b before/post 均为 1379，增量 0**（「W1b 21」误记）；**35** = 现 user-only comm 真值 = W2 后 1393−1358。终选（`T2/cache-final-select/select.md`，`CACHE_FINAL_SELECT verdict=PASS ts=2026-12-13T16:14:00+08:00 register_files=7 warm_before=1358 warm_expected_after=1365`）：**只登记 C3 模型常量 7 文件**（kernel 目录 `621200f6…3580aa` 5 文件 + binary 目录 `3534387e…f1d39` 2 文件；rms_eps=1e-20、sinkhorn eps=1e-6、repeat=20；动态 T 维，覆盖生产 `1<T≤64`；W2 profile 编译；7 项 warm 均 ABSENT；清单 `cache_files.recommended.txt`（7 行、sha256 `ff3543cd3755175b05fc2fa2f24f97e3ffc770418aac30737e8f0a109f965831`、EXPECTED_LIST_SHA 同值））；**排除** probe C3_TN 7 文件（`9ecfb62c…`+`83ebc75b…`）、probe baseline-ref 14 文件（既有算子测试常量，warm 已有模型常量同核）、`_fused_sample` 7 文件（`cde12a39…` 为 candidate 路径 debug 串重复变体，生产路径命中 warm `d60329ee…`）。登记后 warm 预期 **1358+7=1365**；4 缓存基线 969/1284/1358/1393 在 16:04 现读未变（`T2/remote-state/state.md` 表 1）。**部署窗口实测**：`CACHE_REGISTERED added=7 warm_before=1358 warm_after=1365`、manifest `f7de00e5…`→`f426a701…`、模型 smoke 前后 manifest 同为 `f426a701…`、起服后 warm 1365 + `dj 969 / warmDG 1284 / userTL 1393` delta 0（userTL 仅记录不判），服务门三次快照四缓存相同（自算 manifest `fe5e4ce0…`）。C3 候选树→生产树 key 命中部署前仅静态判断（select.md UNKNOWN_1），由 hardened warm-cache 模型 smoke（`TILELANG_CACHE_DIR=/home/mch/dev/jit-warmup-v1/tilelang`，前后 manifest 内容零增长）与 `profile_n1×2` 实测放行/回滚；`_fused_sample` 其他组合未穷举（UNKNOWN_2），仍由原零增长门捕获；任何增长/新 key miss 即 FAIL 并自动回滚、保留原始证据，不放宽判据；窗口脚本旧假设（照抄 21/35 或登记 14）不得再用。

**生产现态（2026-12-13 16:04 只读现读，部署前快照）**：`PRODUCTION_STATE verdict=PASS v2.4_UNCHANGED`——ub_ep `cb178a70…`、hc `d359f70b…`、无 `mhc_fuse_tn.py`、`_C.so 755caa8e…`（10,199,248 B）；`ub950-api.service active`、MainPID=1975256、NRestarts=0、`/healthz engine=ready busy=0`、npu OK 8/8、缓存 969/1284/1358/1393、无模型/窗口残留进程、备份母目录在；匿名 `GET /v1/models=200` 为 v2.4 既有契约（服务源码 L750/840–842 无鉴权；v2.4 证据 `models_anon PASS 200`；chat/completions 与 `/metrics` 仍 Bearer 401；`T2/remote-state/state_followup.md` §2，非漏洞、非 v2.5 引入）；目标机时钟领先本机约 +16.33 s（3 次，RTT 415–436 ms）；systemd `Environment` 仅 `HOME=/home/mch`，`EnvironmentFiles`/`DropInPaths` 为空、无 EP/TN 覆盖（16:09 现读，`state_followup.md` §4）；服务 config 白名单运行值（config.json 经 `load_config` 覆盖 CONFIG_EXAMPLE 同值默认；运行值来自 config、非硬编码、非 SLA；`T2/remote-state/state_limits_followup.md` 表 1）：`max_output_tokens=1024`、`default_max_output_tokens=512`、`max_concurrent=4`、`max_num_seqs=1`、`max_model_len=32768`、`max_body_bytes=262144`（=256 KiB）、`duty_cycle_max=0.5`、`duty_window_seconds=300.0`、`retry_after_seconds=30`；强制：输出默认 512、最终 `min(请求 max_tokens/max_completion_tokens 或 512, max_output_tokens=1024, max_model_len−prompt_tokens)`（L565–586）、`max_num_seqs` 固定 1（L141–142）、并发≥4→429 `concurrency_cap`（L633–668）、duty 0.5/300 s→429 `duty_cycle_cap`、两种 429 `Retry-After: 30`（L906–913）、prompt≥32768→400、body>262144 B→413（L825–826）。风险/阻断（部署前）：`/` 根盘 69G/69G **100% 满**（`/home/mch` 9.1T free），17:25 fresh-state 复读 avail 0B ⇒ `DEPLOY_WINDOW=NO-GO`；17:31 处置后 `/` 23%、avail 50.11 GiB（归档 `/home/mch/dev/backup/n4opt-20261211/root-log-archive-20261213T1730/`，`T2/disk-fix/disk_fix.md`）；`/mch` 13 MB（W3 HOME=/mch 产物）按 O6 未批准保留、未删除；远端 `$V/probes/`、`$V/deploy/`、`$V/deploy_meta/`、`windowV25Deploy.sh` 部署前不存在，脚本/runner 位于 `$V` 顶层（`state_followup.md` §3；部署窗口已上传）。部署前必须重新现读目标机/服务状态，不把本快照当后续现态。

**生产部署（§6A，已执行 2026-12-13；证据 `EVN/deploywin_v25_20261213T{1738,1745,1749,1752,1756}/`、远端 `$V/redeploy_20261213T1756/gates`）**：17:54:20 入窗；**四次失败全留证**——17:33:44 `DEPLOYV25_VERDICT=FAIL`（args 缺 `DEPLOY_TS/GATE_DIR/BACKUP_ROOT`，mutated=0，evidence=unset）；17:37:01 FAIL（env 检查把 `compgen -e 'UB950_EP_'` 的无匹配 rc=1 当异常，mutated=0）；17:38:17 `PREFLIGHT_FAIL`（远端残留旧脚本 sha `48311946…`≠`6368b5d7…`，preflight 拒绝覆盖不同文件）；17:49:57 FAIL（`V25VAL output-check FAIL reason=profile_n1 … steps_9!=15`，实测 `steps_9=13`）→ 自动回滚 `ROLLBACK_DONE=PASS 17:51:47`（回 v2.4：ub_ep `cb178a70…`、hc `d359f70b…`、mhc 删除、`_C.so 755caa8e…`、config `bd7d3814…`、warm 1358/manifest `f7de00e5…`、`HEALTHZ_READY 17:51:46`）。判据修正（工具缺陷，非引擎 FAIL）：`steps_9` 硬等值 15 → 区间 **9..18** 且与主 JSON `n1_9.total_steps` 一致（engine step 数含 0/1/2 token/step；W4b 15、本窗 13 均合法），`deploy_validator.py` sha `bf8aa3bb…`（52,519 B）、`windowV25Deploy_hardened.sh` sha `6368b5d7…`（1,158 行，L1098 PASS/L1117 FAIL），selftest 增 steps=13 正例与 `steps_9` 负例。PASS 窗口：停服 inactive+npu 8/8+无残留 → 备份 `/home/mch/dev/backup/n4opt-20261211/pre-v25-deploy-20261213T1756/`（旧 ub_ep/hc、manifest、SHA256SUMS）→ 现场 comm 复验登记 warm 7 行（1358→1365）→ 装三文件 `py_compile` PASS、`_C.so`/config 不变 → 默认态全门（dyn_smoke `0.29602/0.06250`、tn_smoke `0.26758`、M1 `0.00772`、M2 T4 graph `0.01526`、M4、M5 `0.01758`、engram `maxdiff=0`）+ warm-cache 模型 smoke + profile_n1×2（r1 `19.1961/18.913`、r2 `18.8086/18.502 ms`，`steps_9=13`，JSON/sidecar/trace 断言）→ `--selftest PASS cases=13`/`--check-config PASS` → 18:06:39 起服、18:08:35 ready → `DEPLOYV25_VERDICT=PASS t=2026-12-13T18:08:42+08:00 service_touched=1 mutated=1 mhc_probe=skipped`，`MainPID=2052646`（旧 2022898）、`NRestarts=0`、`/healthz` ready busy=0、`npu_ok=8`、journal 0 阻断、四缓存 delta 0；`mhc_probe=skipped`（owner 决定 M8，未执行）不记为 PASS。

**服务验收（§6B，已执行 2026-12-13；证据 `EVN/service_evidence/v25_20261213T1830/run_20261213T182209_all/`：`summary.json`、`final_service_state.log`、`raw/`）**：`SERVICE_GATE_V25_VERDICT=PASS t=2026-12-13T18:22:42+08:00`，`phase=all partial=false failed_items=-`；工具预检（`verify_metrics.py 191d4209…`、`provider_verify.py 20eeebe0…`、`api_latency_probe.py 28a4ed11…` 的 `--help`+SHA-256）+ pre/cold/post_cold/metrics/limits/full/latency/final 全 PASS。冷形状：32/288 字符 prompt → usage `prompt_tokens` 26/208、`completion_tokens=4`、`finish=length`、200，缓存 delta 0；`/metrics` 本机+公网 anon/wrong 401、valid 200（`metrics=18`、`req_delta=1.0 tokens_delta=2.0`）；公网 limits `items=8 ok=8`（`4×200+2×429`）；公网 full `items=14 ok=14`（`model_requests=10 max_tokens_sum=496`，`dur_s=14.5`，`ts=2026-12-13T18:22:37+0800`）；流式 3×`max_tokens=64` PASS（样本 TTFT 599.81/645.93/730.20 ms、completion 24/24/36、decode 26.99–94.98 tok/s；样本差异大、非 SLA）；journal 0 阻断；终态 `active mainpid=2052646 nrestarts=0 npu_ok=8`、三文件 sha `51fadaa6…`/`2372e6f6…`/`ab669896…`、`_C.so 755caa8e…` 与 `--expected-so-sha` 一致、四缓存 pre=post_cold=final `969/1284/1365/1393`、服务门自算 manifest `fe5e4ce0…`（1,365 行）三次相同。公开根 `/healthz=503` 属 edge 默认回源（openrouter），门用 `/ascend-950pr` 前缀（`/ascend-950pr/v1` 200）；docs 匿名 401 为既有 Basic Auth。**验收工具修正（不改被测服务判据）**：服务门首轮 5 处自身缺陷（`curl -w` 以 `@` 开头被当文件、文件变量名含 `.py` 非法、`/metrics` 401 被当异常、全量项按集合比较未保序、SSH banner 误判 relay 错误）修正后 `service_gate_v25.py` sha `fbcbe18d…`（127,114 B）同窗口一次 PASS；部署门 `steps_9` 区间化见 §6A；两类修正均属验收工具、如实记录、不回写为引擎 PASS。探针覆盖边界照旧：现有探针（provider_verify/verify_metrics/api_latency）只覆盖 auth/models/并发/usage 等，**不覆盖** 413/超长 400/duty/Retry-After 数值断言，验收报告如实披露（`T2/remote-state/state_limits_followup.md` §探针对齐）。匿名 `/v1/models` 预期 200（既有契约）。失败分析根因或按备份回滚 v2.4，保留所有首轮失败。

**公开页发布（§6D，`[待 owner 决策 O4 / 待公网发布]`）**：本轮**不发布**。owner 未拍板 Prefill 展示形式与表 2 第 6 列/`perf_headers[5]` 方案（**O4**；未拍板不指定列语义；若选 PCIe 列则为每步耗时降幅（单 run）并注整节点吞吐口径另行定义；历史 41.6/35.3/29.9/19.8/6.1% 仅筛选对照、非吞吐提升）；公网 **U4** 未恢复（443/13002 refused、frps2 无监听、根因未定），发布硬前置未满足。`site/page-data.json`、`gen_pages.py`、`site/out` 本轮不改不发布（基线 `site/page-data.json 054bc3bf…`、module `2026-12-12.1`、`site/out/MANIFEST.json 71b494a9…`、三页 `e63c3fdc…`/`af024050…`/`5e807572…`）。待 O4/U4 后按 `site/README.md` 2026-12-13 模板回填：`captured_at`=服务验收完成时刻（2026-12-13T18:22:42+08:00 候选）、`edited_at`=发布日、`module_version`=现读 live/registry 未占用（候选 `2026-12-13.1`，跨日重定日期段）；性能 `perf_rows`/`perf_note` 真源仍为 W4b 同窗筛选五点（筛选≠生产验收；部署/验收不重跑 official 性能），披露 NPU 利用率未采集、N=32 长 prefill chunk=3 其余 N=2；`openrouter.ascend` 验收/能力/limits 用现读 config 白名单值（`max_output_tokens=1024`、`default_max_output_tokens=512`、`max_concurrent=4`、页面 `serial=true`↔`max_num_seqs=1`、`max_model_len=32768`、`duty_cycle_max=0.5`、`duty_window_seconds=300`、`retry_after_seconds=30`、页面 `max_body_kib=256`↔`max_body_bytes=262144`；运行值来自 config、非硬编码、非 SLA；现有探针不覆盖 413/context/duty/Retry-After 数值断言）；`k8s` 限电字段保持 12-10 现读、503 现读不变；公开页脱敏政策不写内部路径/开关名/判定码/长 hex；`site/out/**` 由 `gen_pages.py` 生成不手改。

### 4.3 一键资产与复现

- 远端：`/home/mch/dev/deploy/scripts/run-ub950.sh smoke|metrics|greedy|parity …`（本仓 `ascend/deploy/patches/ub-mem-ep/run-ub950.sh` 同步；`UB950_PROFILE=pcie|ubmem`，ubmem 默认 `DEEPINFER_ENFORCE_EAGER=0` 图捕获，`UB950_UBMEM_EAGER=1` 回退 eager；`metrics` 调本仓 `ascend/deploy/scripts/experiments_pcie_metrics.py`——v2.2 起为逐步直接计时，显式 ZOS=1/interval=1/整节点口径）；自研 UB_MEM EP 交付归档 `ascend/deploy/patches/ub-mem-ep/`（DeepEP-Ascend v1.1 fork 补丁 `deepep-v11-ub950-fork.patch` + v2.2 增量 `deepep-v11-ub950-fork-n1opt-20261210.patch` + v2.3 ROI-2 增量 `deepep-ub-copy-roi-20261210.patch` + `deepgemm-n1opt-20261210.patch` + `deepinfer-n1opt-20261210.patch` + 生产恢复修复 `deepinfer-engram-fetch-mixedt-20261210.patch` + v2.3 ROI-3 `deepinfer-engram-graph-shape-20261210.patch` / `deepinfer-dp-graph-consensus-20261210.patch` + v2.4 C1/C2
`deepep-v11-ub950-fork-n4opt-20261212.patch` / `deepep-ub950-fork-n4opt-c2-20261212.patch` + 探针/测试 `ub_m1..m5`/
`ub_tn_smoke.py`/`ub_dyn_smoke.py`/`ub_bench_v2_n4.py`/`ub_engram_fetch_mixed_t_test.py`/`ub_engram_graph_hetero_test.py`/
`deepinfer_dp_graph_consensus_test.py`/脚本/README）；售卖服务、`prewarm_deepgemm_jit.py`、`verify_metrics.py`、`api_latency_probe.py` 见 `ascend/deploy/serving/`，只读功率采样 `ascend/deploy/scripts/npu_power_sampler.py`；其余补丁与诊断件 `ascend/deploy/patches/ub950/`；环境包装 `ascend/deploy/env/deepinfer-env-ub950.sh`；权重并行校验 `ascend/deploy/scripts/verify_model_shards_parallel.py`。冷形状预热根构建/验证与回滚见 serving README §5/§7/§9（`jit_warmup_root` 删键即回滚）。 v2.5 追加：`deepep-ub950-fork-n4opt-v25-20261213.patch`（`f5b05d59…`，17,809 B）与 `deepinfer-mhc-fuse-tn-20261213.patch`（`4c12e4d2…`，11,070 B）同目录归档，回滚点见 `ascend/deploy/patches/ub-mem-ep/README.md` v2.5 节与 `ascend/deploy/serving/README.md` §9 第 8 条，证据根 EVN；本轮 Pareto 主指标已定为 N→整节点 Decode tok/s，不新开优化项（不改变既有 ROI 结论）。
- 复现顺序：旧卷挂载与 bind（§3 P1）→ 应用两补丁（或从 `.pre-ub950` + patch 重放）→ 放好 env 包装 → `bash run-ub950.sh smoke`（期望 `SMOKE_RESULT verdict=PASS ranks=8`）。

## 5. ROI 排序的下一步与耗时

0.1 **对外售卖 API 收口（DONE，2026-12-10，见 §4.10；v2.3 收口见 §4.12）**：950PR 线已可交付 OpenRouter（`https://api.ai4everyone.top/ascend-950pr/v1`，公网 full 14/14 PASS，串行单路）。**v2.3 后残留 / 下一步（按 ROI）**：
   - (a) ~~AIVEC 内核异常定位~~ **DONE（§4.12 表 P）**：AIVEC 334 实锤为 UB EP 静态路径 `hist.scatter_add_` 越界 index（DP 异构 decode 图桶 → slot metadata 污染）；已加 `_bad_meta` 守卫 + 引擎 DP 图桶共识 + engram 形状守护并过 8 卡门测；**开批剩余门**：服务调度器仍是单请求串行出队，需新增多请求调度/流式多路复用 + 并发 full + 功耗/占空比复核后才可调大 `max_num_seqs`。
   - (b) **OpenRouter 后台开通（owner 侧）**：按 `docs/openrouter-950pr-provider.md` 表 1 填两个 URL 与密钥文件路径，KYB/slug/定价由 owner 办理；首日用平台测试请求核对限电闸与拒识参数行为。
   - (c) ~~观测缺口~~ **DONE（§4.12 表 Q）**：鉴权只读 `GET /metrics`（Prometheus 0.0.4，selftest 13，本机+公网 401/200、计数增量、零泄漏验证 PASS）。
   - (d) ~~功耗实测~~ **DONE（§4.12 表 Q）**：带内 8 卡合计空闲中位 1849.5 W、单路流式满载（busy 采样）中位 3622.3 W / 峰值 3740.6 W（非墙插口径；+1773 W）。
   - (e) ~~公开页 v2.2 收口~~ **DONE（表 J/J2/J3）**；v2.3 修订 module `2026-12-10.4` 见 §4.12 表 J4；v2.4 修订 module `2026-12-12.1` 见 §4.14（2026-12-12T22:44 发布收口，index v17 `2021ab8d7c2d42e6`、web `445b7773a`、`CHAIN_CHECK verdict=PASS`；台账 v16→v17 变更按既有约定未提交 infra 仓）。~~compose-index 台账 PermissionError~~ **DONE（§4.12 表 Q，以 infra 身份运行）**。旧 7 卡版本页（`ascend-950pr-dsv41f.html`）不再是本组页面的子页/链接目标，其字节仍由原流水线管理，建议 owner 决定是否下线归档。
   - (f) **冷形状 JIT** ~~17–21 s~~ **DONE（§4.12 表 N）**：`prewarm_deepgemm_jit.py` 有界预编译根 + 只读回退（30,317 调用 / 1,284 条目）覆盖服务全部允许形状；新形状首 token 0.17–1.39 s、缓存零增长；边界（改引擎/编译器/约束需重建；sparse_meta T>512 ICE）已登记。
0. **v2.1 自研 UB_MEM EP 后续性能项（按 ROI 排序；v2.2 完成 N=1 专项与逐步直接计时口径纠正；v2.3 ROI-2 见 §4.12 表 O——剩余项如下）**：
   - ~~decode N≥16 落后 PCIe~~ **v2.3 状态**：decode N=4/8/16 已快 2.6%/3.6%/1.0%，N=32 仍慢 2.7%（未转正）；M0I 证明 MTE 段拷贝带宽已由 60.7 提到 125.8 GB/s（2.07×）不再是静态 T=32 瓶颈，下一步重点为：a) 静态路径小算子/计数元数据发布精简（如把计数写进 scatter 尾部或与 signal 合并）、b) 静态接收固定桶容量下调/按 expert 布局裁剪无效行、c) pack/where/scatter 链融合为单个 Ascend C 内核；先跑 `ub_bench_v2.py` 静态 T=16/32 分层计时确认主项再动。
   - ~~prefill 落后 PCIe 16–27%~~ **v2.3 状态**：ROI-2（段轮转交错 + 动态 dispatch/combine 4 段 d2d 合并）使 prefill 相对 v2.2 +9.6%–+23.8%，N=4/N=8 已反超 PCIe（+57.7% / +9.6%），N=16/N=32 差距收敛到 −2.6% / −7.2%；下一步候选：a) 动态 dispatch 剩余主机同步压缩（当前 sum 汇总 / 孪生计数 `.item()` / 4×4 矩阵 `.cpu().tolist()` / psum `.item()`）；b) 动态 dispatch 的 cat + 排序 index_select 两次整行拷贝合并为一趟内核；c) combine 回程 `_pack4` 与两段 write 合并。
   - **模型级等价口径**：若 owner 要求与 PCIe 基线逐位/紧容差一致，需要统一两条路径的 combine 累加顺序/精度（如 fp32 累加后再 cast bf16）并重测 parity；当前算子正确性以 M1/M2/M4（真实维度参考对拍）为准。
   - 回归门固定为：`UB_M1/UB_M2(real dims)/UB_M4/M5` + `run-ub950.sh smoke`（graph）+ `run-ub950.sh metrics --mode-label graph_ubmem_direct_zos1`，并检查 `check_capacity_overflow()` 为 0（含 `bad_meta=0`）。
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
