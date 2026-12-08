# h3c K8s · DeepSeek-V4.1-Flash-1017 受控部署 Runbook（2026-12-08）

本手册是 2026-12-08 这次部署的**实际执行路径**，命令零占位符、可直接复跑；重跑时只需给证据目录换新后缀（S1 工具拒绝覆盖已有输出）。任何一步失败：停、保留首轮证据、不自动重试。

## 0. 身份、变量与固定路径

```bash
# 本机（hadoop6）以 infra 身份执行仓内命令；coldlake01 / 节点上的 root 经 `sudo -n -u infra ssh … 'sudo -n …'`
W=/data/dev/infra/.claude/worktrees/k8s-repair-20261010-s1        # S1 评审工作树（执行器原件；本仓 k8s/serving 为逐字节副本，15/15 MATCH）
S=/hf3fs-jd/data/tmp/k8s-repair-20261010/s1                        # S1 独占证据根（serving_repair.py 硬编码 ROOT）
K="sudo -n -u infra env KUBECONFIG=/home/mch/.kube/h3c-gpu-admin.conf kubectl"   # 只读巡检用；S1 工具自带 /home/infra/.kube/h3c-gpu-admin.conf
CL="sudo -n -u infra ssh -o BatchMode=yes zfs"                     # zfs = coldlake01 (192.168.1.194)；infra 在该机有 sudo
```

| 对象 | 固定值 |
|---|---|
| 命名空间 / 工作负载 | `vllm-v41-serving` / LWS `v41f-flash-serving`（4 Pod × 6 GPU）+ Volcano PodGroup 同名 + immutable ConfigMap `v41f-repair-python-launcher` |
| 保留资产（不动） | Service `v41f-flash-openai`、ConfigMap `v41f-entrypoint`（3 键）、PV/PVC `v41f-weights-3fs`、PVC `v41f-weights`、ResourceQuota `v41f-capacity`（256 CPU / 320Gi / 24 GPU）、LimitRange |
| 权重热路径 | `/3fs/research3fs/data/deepseek-v41-flash-serving/weights`（= `/hf3fs-jd/data/deepseek-v41-flash-serving/weights`） |
| 冷备源（只读） | coldlake01 `/coldlake/backups/3fs-full-exact-20261014/full-exact-20261014T2158Z-v2/data`，快照 `@final-verified-20261019T0930Z`；挂载 `ro,noatime` |
| 镜像（固定 digest） | `m.daocloud.io/docker.io/lmsysorg/sglang@sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860`，节点已预置（`imagePullPolicy: Never`） |

## 1. 只读现状（部署前必读，不烧 GPU）

```bash
$CL 'curl -sS -m 15 "http://127.0.0.1:18081/status?path=data/deepseek-v41-flash-serving/weights"; echo; curl -sS -m 15 http://127.0.0.1:18081/healthz' | python3 -m json.tool | grep -E '"in_3fs"|"in_backup"|"ok"|"ready"|"used_pct"|"state"'
$K get nodes -o custom-columns='NODE:.metadata.name,KUBELET:.status.nodeInfo.kubeletVersion,GPU_ALLOC:.status.allocatable.nvidia\.com/gpu'
$K -n vllm-v41-serving get lws,podgroup,pods,svc,endpointslices,pvc
# 共享池占用（allocatable ≠ 空闲）：谁在占 GPU？每节点还剩多少 requests 余量？（S1 容量门按此判 budget_fits）
$K get pods -A --field-selector=status.phase=Running -o custom-columns='NS:.metadata.namespace,NAME:.metadata.name,START:.status.startTime,GPU:.spec.containers[*].resources.requests.nvidia\.com/gpu,NODE:.spec.nodeName' | awk 'NR==1 || $4!="<none>"'
$K describe node h3c0 | sed -n '/Allocated resources:/,/Events:/p'
sudo -n -u infra python3 -B /data/dev/deepseek_infer/k8s/tools/retire_stale_objects.py --check   # 判据：LEFTOVER_RETIRE_CHECK verdict=ACTIONABLE|CLEAN
```

## 2. 权重回迁（三选一；本次用 2B）

### 2A. hydrator `/fetch`（首选但 2026-12-08 对本数据集失败，留作记录）

- 21:46:50 入队 job `3b80bd39ab30`，21:47:22 失败：`failure_kind=plan_invalid`，`target path security failed: target/data/deepseek-v41-flash-serving/weights owner uid=1002 not root/service`。
- 原因：hydrator v3（coldlake01 `/opt/3fs-ops/hydrator.py`，2026-12-04 17:51 上线）`_safe_dir_fd()` 要求目标各级目录属主 ∈ {root, 服务 euid}；本数据集冷备源树属主为 uid 1002，`rsync -aHAX --numeric-ids` 保属主复制出的目录被拒，rsync rc=20，留下 2.7 GB 局部数据。`decide_guard()` 对容量 BLOCK 一律 reject；当时 3FS 用量 70.2% 曾被拒，21:46 起回到 40.479% OK（未改 guard）。
- **不要**为了过这条检查去改 hydrator 配置/代码或 chown 源树；这是工具策略与数据集属主的兼容性缺口，归存储属主处理。改走 2B。

### 2B. SOP 执行器 `restore-all.py`（本次采用；单 shard `--only`，原位续传）

冷备数据集是只读挂载，控制目录必须放在可写位置（本次 `/var/tmp/restore-single-v41f-20261208T1352Z`，root 0700）。

```bash
C=/var/tmp/restore-single-v41f-20261208T1352Z
B=/coldlake/backups/3fs-full-exact-20261014/full-exact-20261014T2158Z-v2/data
T=/3fs/research3fs
SHARD=data/deepseek-v41-flash-serving

# 2B-0 把 infra 仓 origin/master 的 SOP 执行器送上 coldlake01（sha256=ecebd39711409d38876c8062e441fc1da6d89976eda4a4948316a05139ba6397）
( cd /data/dev/infra && sudo -n -u infra git show origin/master:ops/3fs-storage/frozen-full-backup-20261014/restore-all.py ) \
  | $CL "sudo -n mkdir -p $C && sudo -n tee $C/restore-all.py >/dev/null && sudo -n chmod 700 $C/restore-all.py && sudo -n sha256sum $C/restore-all.py"

# 2B-1 preflight（判据：verdict=PASS, snapshot_present=true, target_is_hf3fs=true, write_probe=OK）
$CL "sudo -n python3 -B $C/restore-all.py preflight --control $C --backup-root $B --target $T --min-free-bytes 600000000000"
# 2B-2 plan（53 shards；本 shard exists=true, buckets=1, total_bytes=null 因未 --measure）
$CL "sudo -n python3 -B $C/restore-all.py plan --control $C --backup-root $B --target $T"
# 2B-3 dry-run（判据：{"shard": "...", "verdict": "PASS", "rc": 0, "dry_run": true}）
$CL "sudo -n python3 -B $C/restore-all.py restore --control $C --backup-root $B --target $T --only $SHARD --dry-run"
# 2B-4 正式恢复（systemd transient 单元，SSH 断开不影响；--ack 是 SOP 规定的确认串）
$CL "sudo -n systemd-run --unit=v41f-restore-single-20261208 --collect \
  --description 'v41f weights single-shard restore from read-only cold backup (SOP restore-all.py; owner deploy instruction 2026-12-08)' \
  --property=StandardOutput=append:$C/restore.out --property=StandardError=append:$C/restore.out \
  /usr/bin/python3 -B $C/restore-all.py restore --control $C --backup-root $B --target $T --only $SHARD --ack RESTORE_3FS_FROM_ZFS"
# 2B-5 观察（判据：is-active=active；结束后 state json verdict=PASS, rc=0；控制台 {"shards":1,"pass":1,"fail":0,"dry_run":false}）
$CL 'systemctl is-active v41f-restore-single-20261208; sudo -n cat /var/tmp/restore-single-v41f-20261208T1352Z/state/data__deepseek-v41-flash-serving.json; sudo -n cat /var/tmp/restore-single-v41f-20261208T1352Z/restore.out'
```

回滚/中止：同一条 `restore` 命令可重跑（幂等，`--partial`）；**不要删除已恢复数据**；源只读不动。SOP 原文要求「owner 批准后」才进阶段 D，本次批准依据是 owner 2026-12-08 的会话指令。

### 2C. ModelScope 重新下载（回退；本次 NOT_RUN）

仅当 2B 的冷备不可用时。C14 要求公网取件 <8 MB/s，且并发时限总量：

```bash
sudo -n -u infra systemd-run --unit=v41f-redownload-20261208 --collect --property=User=infra \
  --property=WorkingDirectory=/data/dev/deepseek_infer/k8s/h3c-serving \
  /usr/bin/python3 -B tools/orchestrate_v41f_download.py --direct \
  --dest /3fs/research3fs/data/deepseek-v41-flash-serving/weights --rate-mbps 60 --max-hours 48
# 判据（历史口径，需重新实测运行期 <8 MB/s）：V41F_DOWNLOAD PASS files=89/89 bad=[]
```

## 3. 权重校验

```bash
C=/var/tmp/restore-single-v41f-20261208T1352Z; B=/coldlake/backups/3fs-full-exact-20261014/full-exact-20261014T2158Z-v2/data; T=/3fs/research3fs
# 3-1 SOP verify：rsync dry-run --itemize 必须 0 行 + 抽样 SHA match
$CL "sudo -n python3 -B $C/restore-all.py verify --control $C --backup-root $B --target $T --only data/deepseek-v41-flash-serving --sample 20"
# 期望行：{"shard": "data/deepseek-v41-flash-serving", "verdict": "PASS", "diff_lines": 0, "allow_lines": 0, "sampled": 20, "mismatched": 0}

# 3-2 全量字节校验（约 510 GB 读，耗时按 3FS 读带宽；本次单独目录留证）
sudo -n -u infra python3 -B $W/ops/h3c-gpu-cluster/repair-20261010/serving/preflight_assets.py --out $S/assets-v41f-fullsha-20261208 --full-sha256
# 判据：assets.json → weights.current_full_sha256=PASS; weights.structure=PASS; weights.integrity=STRUCTURAL_CHECKSUM_CACHE_UNCHANGED; nodes 4/4 PASS; verdict=ASSETS_STRUCTURALLY_READY_NOT_STARTED
```

`--full-sha256` 逐分片 sha256 对照模型自带 `.verify-cache.json` 的历史 sha，并核 size/mtime_ns 未变、48 分片 safetensors 头/偏移/大小、config/tokenizer 哈希。

## 4. 遗留对象退役（S1 apply 的硬前置）

只退役两件 2026-10-10 未完成 apply 的残留：PodGroup `v41f-flash-serving`、immutable ConfigMap `v41f-repair-python-launcher`；工具内置期望校验（creationTimestamp、无 ownerReferences、launcher 字节 sha=`b7466c09…`），先 `--check` 后 `--i-confirm`，删前备份 live JSON、服务端 dry-run、按对象 UID+resourceVersion 前置删除、删后 GET 必须 NotFound。

```bash
sudo -n -u infra python3 -B /data/dev/deepseek_infer/k8s/tools/retire_stale_objects.py --check
# 判据：LEFTOVER_RETIRE_CHECK verdict=ACTIONABLE podgroup=present configmap=present uid_pg=… rv_pg=… uid_cm=… rv_cm=…
sudo -n -u infra python3 -B /data/dev/deepseek_infer/k8s/tools/retire_stale_objects.py --i-confirm
# 判据：LEFTOVER_RETIRE verdict=PASS retired=2 already_absent=0 evidence=/hf3fs-jd/data/tmp/k8s-repair-20261010/s1/leftovers-retire-<utcstamp>
```

## 5. S1：prepare → fresh assets → 审批 → apply（四步必须落在 ≤300 s 新鲜窗内）

```bash
W=/data/dev/infra/.claude/worktrees/k8s-repair-20261010-s1; S=/hf3fs-jd/data/tmp/k8s-repair-20261010/s1
P=$S/prepare-v41f-20261208-a; A=$S/assets-v41f-20261208-a; O=$S/owner-apply-v41f-20261208-a.json; AP=$S/apply-v41f-20261208-a

# 单元自检（CPU、假 API；不改集群）
cd $W && sudo -n -u infra env PYTHONDONTWRITEBYTECODE=1 python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/test_serving_repair.py 2>&1 | tail -3
# 5-1 prepare（只读采集 + 写 plan/report；判据：SERVING_REPAIR verdict=PREPARED_NOT_APPROVED … mode=prepare rc=0）
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/serving_repair.py prepare --out $P
# 5-2 fresh assets（结构校验，秒级；判据：SERVING_ASSETS verdict=ASSETS_STRUCTURALLY_READY_NOT_STARTED … production_changed=false）
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/preflight_assets.py --out $A
# 5-3 owner 审批文件（把 owner 2026-12-08 的明确指令如实落成审批；不声称有独立主席复核）
sudo -n -u infra python3 -B /data/dev/deepseek_infer/k8s/serving-support/make_owner_approval.py \
  --executor-dir $W/ops/h3c-gpu-cluster/repair-20261010/serving --plan $P/plan.json --report $P/report.json --assets $A/assets.json \
  --reference "owner 2026-12-08 会话指令原文：「之前…现在要在k8s上部署…」「目前3fs空间已经足够，应该直接部署deepseek flash 1017」；全量校验证据 $S/assets-v41f-fullsha-20261208/assets.json" \
  --out $O
# 5-4 apply（内部：fresh 重采 → verified_assets → apply_gate → 三个 create 的 server dry-run → 逐对象 create 并落 receipt；判据：SERVING_REPAIR verdict=CREATED_NOT_ACCEPTED … mode=apply rc=0）
sudo -n -u infra python3 -B ops/h3c-gpu-cluster/repair-20261010/serving/serving_repair.py apply --plan $P/plan.json --assets $A/assets.json --approval $O --out $AP
```

失败处置：`report.json.first_cause` + `journal` + `partial_mutation_possible`；`partial_mutation_possible=true` 时先按 `$AP/receipt.json` 的 inflight/created UID 对账，禁止按名字盲删。

## 6. 启动观察与验收（创建 ≠ 上线）

```bash
W=/data/dev/infra/.claude/worktrees/k8s-repair-20261010-s1; S=/hf3fs-jd/data/tmp/k8s-repair-20261010/s1; AP=$S/apply-v41f-20261208-a

# 6-1 启动观察（每 10 s 落 Pod 状态 / UID / 日志尾；任何重启或 600 s 预算耗尽即停）
sudo -n -u infra python3 -B $W/ops/h3c-gpu-cluster/repair-20261010/serving/observe_startup.py --receipt $AP/receipt.json --out $S/startup-v41f-20261208-a --watch
# 6-2 HTTP 首采（判据：四 Pod 各在不同节点 Running/Ready、零重启、endpoint UID=leader Pod UID、health/model/真实 completion（内容去空白后为 "4"、completion_tokens>0））
sudo -n -u infra python3 -B $W/ops/h3c-gpu-cluster/repair-20261010/serving/accept_serving.py --chair-released-http --receipt $AP/receipt.json --out $S/http-v41f-20261208-a
# 6-3 稳定二采：必须距首采 600–900 s 之后
sudo -n -u infra python3 -B $W/ops/h3c-gpu-cluster/repair-20261010/serving/accept_serving.py --chair-released-http --receipt $AP/receipt.json --previous $S/http-v41f-20261208-a/acceptance.json --out $S/http-v41f-20261208-b
# 6-4 运行期 cgroup/GPU 证据 + 汇总（可选但建议）
sudo -n -u infra python3 -B $W/ops/h3c-gpu-cluster/repair-20261010/serving/capture_runtime.py --receipt $AP/receipt.json --out $S/runtime-v41f-20261208-a
sudo -n -u infra python3 -B $W/ops/h3c-gpu-cluster/repair-20261010/serving/evidence_report.py --startup $S/startup-v41f-20261208-a --runtime $S/runtime-v41f-20261208-a --http $S/http-v41f-20261208-b --out $S/evidence-v41f-20261208-a
```

两次验收只证明两个时刻，不是连续监控；四节点单组不是高可用（见 `k8s/serving/README.md` “Independent HA Gap”）。

## 7. 回滚

- 立即停服（等价于 2026-09-15 D17 的停法，按整组删）：`kubectl -n vllm-v41-serving delete leaderworkerset v41f-flash-serving` → `delete podgroup v41f-flash-serving` → `delete configmap v41f-repair-python-launcher`。**不要删单个 Pod**（LWS 会整组重建）。
- 受控回滚（留回执）：`serving_repair.py revert --plan … --receipt … --approval <action=revert 的审批> --out <新目录>`，再 `verify-revert`；保留的 Service/CM/PVC/Quota/权重不变。
- 权重目录回滚（仅在 owner 明确要求撤销回迁时）：由 owner 批准后删除 `/3fs/research3fs/data/deepseek-v41-flash-serving/weights`；冷备源不动、可重新回迁。

## 8. 本次执行记录（2026-12-08，Asia/Shanghai）

| 时刻 | 步骤 | 结果 / 判定行 | 证据 |
|---|---|---|---|
| 21:35 | 只读盘点 | hydrator `CAPACITY_GUARD state=BLOCK … used_pct=70.202`；权重目录不存在 | `/hf3fs-jd/data/tmp/deepseek-infer-20261208/status-snapshot/`（21:46 版） |
| 21:46:12 | 复查 | `state=OK used_pct=40.479`；`/healthz ok=true ready=true` | 同上 `hydrator.txt` |
| 21:46:50 | 2A hydrator `/fetch` | job `3b80bd39ab30` 入队 | `hydrator-fetch-request.json` / `hydrator-fetch-response.json` |
| 21:47:22 | 2A 结果 | **failed** `plan_invalid`（uid 1002 属主目录被 strict 策略拒绝），留 2.7 GB 局部数据 | `job-3b80bd39ab30-latest.json` |
| 21:51:52 | 2B preflight | **PASS** `snapshot_present=true target_is_hf3fs=true write_probe=OK free_bytes=44630471081984` | `restore-preflight.json`、`restore-plan.out` |
| 21:52:0x | 2B dry-run | `{"shard":"data/deepseek-v41-flash-serving","verdict":"PASS","rc":0,"dry_run":true}`，待传 508,017,267,868 B | `restore-dryrun.out` |
| 21:52:05 | 2B 正式恢复 | `v41f-restore-single-20261208.service` active（MainPID 481315）；实测约 145 MB/s（`du -sb` 差分） | `restore-launch.txt` |
| 21:53:17 | S1 `check`（只读采集） | `SERVING_REPAIR verdict=FAIL … mode=check rc=1`（resident UNMET；precheck-20261208T2155），证明 capture 链路可用 | `$S/precheck-20261208T2155/report.json` |
| 21:53 | 遗留对象预检 | `LEFTOVER_RETIRE_CHECK verdict=ACTIONABLE podgroup=present configmap=present uid_pg=47871952-… rv_pg=34081615 uid_cm=d61a829d-… rv_cm=33045795` | 本任务 `retire-check-1.txt` |
| 22:08:22 | 归档执行器单元自检 | `SERVING_SELFTEST verdict=PASS … tests=50 failures=0 errors=0 skipped=0`（CPU + 假 API） | `$S/selftest-20261208T140821Z/unittest.log` |
| 22:08–22:09 | 节点三件套只读预检（四节点，命令同 `preflight_assets.node_check`） | 4/4：`ctr images check` 精确回显固定 digest；`/3fs/research3fs` = `fuse.hf3fs`；`rdma -j link show` → `ibp23s0`/`ibp168s0` 均 `ACTIVE`+`LINK_UP`；`ibs3`/`ibs4` operstate=up 并映射到两 HCA | 会话输出（本手册 §3 的 3-2 会官方复验） |
| 22:09–22:13 | **共享池占用现读** | `sfagg-g885…g896` 12 个 Running Pod（`app=sfagg-seat`，四节点各 3 个；各 1 GPU / 32 CPU / 21Gi；`bash -lc 'sleep 21600'`；startedAt 16:55:04–16:55:13）⇒ 约 **22:55:04–22:55:13 到期**；`describe node h3c0`：gpu requests=3、memory requests=81892Mi ⇒ 每节点余 GPU 5、内存约 23Gi < 需 6 / 80Gi ⇒ S1 `budget_fits=false`，窗口释放前 apply 会被 gate 拒绝（不抢占、不改配额） | `kubectl get pods -A`、`kubectl describe node h3c0`；22:15 已在公开页 v2 更正 21:46 首读的「无其他 GPU 负载占用」误述 |
| 22:10–22:12 | 公开页 v2 更正发布 + 三处镜像同步 | 见 `../docs/PLAN-…md` §5.2（module 2026-12-08.2；index v12 `f649e8c9df923165`；mch/web `90d9ecc1`） | — |
| （后续步骤完成后回填：2B 完成 → 3 → 4 → 5 → 6） | — | — | `$S/…` |

## 9. 已知边界

- 单组 4 节点 TP24：任一节点故障即停；集群 32 GPU 不够第二组热备（需 ≥48）。
- ResourceQuota 对 4×（32 CPU / 80Gi / 6 GPU）恰好零余量；namespace 内不能再起额外 Pod/探针。
- 入口脚本 `runtime_launcher.py` 为文件式评审版，取代 2026-09 的 shell 入口；其运行时行为在 apply 前为 NOT_RUN（工具要求显式 ack）。
- 性能、长上下文（131072）、并发/压测本轮**未做**，不作为上线承诺。
