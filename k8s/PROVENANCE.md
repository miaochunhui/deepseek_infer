# k8s/ 来源与逐字节对照（2026-12-08）

本目录不是从零重写的部署包，而是把散落在 infra 仓与一个未跟踪工作树里的 h3c 部署资产**原样收口**。下表给出每块的来源、时刻与可复算的对照；「MATCH」= 逐文件 sha256 前 16 位一致。

## 表 1：来源清单

| 本仓路径 | 来源 | 来源版本 / 时刻（+08） | 规模 | 对照 |
|---|---|---|---|---|
| `k8s/h3c-serving/**` | `infra` 仓（`ssh://git@gitlab.ai4everyone.top:13002/infra/infra.git`）`ops/deepseek-v41-flash-serving/` | `origin/master` @ `e627650e57079b832de68185f2fef053b6ebea11`（2026-12-05 15:03:39）；最后一次改动该目录的提交是 `cd0531b3d2`（2026-09-15，D17 停服记录）之后的 admission 修正 `2f1874ee96` | 77 文件 / 1,157,374 B（`git archive` 原样解包，路径前缀改为 `k8s/h3c-serving/`） | 关键文件与 infra 工作树逐字节一致：`manifests/03-serving-lws.yaml`=`4cd829a707f5…`、`manifests/04-entrypoint-cm.yaml`=`063dd7927822…`、`tools/deploy_v41f.sh`=`3734f5ceb8ee…`、`README.md`=`567dcf4c9c2a…`、`HANDOFF.md`=`cb663291d7fc…` |
| `k8s/serving/**`（15 文件） | infra 工作树 `/data/dev/infra/.claude/worktrees/k8s-repair-20261010-s1/ops/h3c-gpu-cluster/repair-20261010/serving/`（**未跟踪**：`git status` 为 `??`；工作树 HEAD `c7fe576e9d29…`，2026-10-10 14:36） | 文件 mtime 2026-10-10 15:16–15:46 | 15 文件 / 188 KB | 15/15 MATCH（见 表 2） |
| `k8s/h3c-repair-gates/**`（7 文件） | `infra` 仓 `ops/h3c-gpu-cluster/repair-20261010/{README.md,coordinator.py,release_cleanup.py,release_serving.py,test_*.py}` | `origin/master` @ `e627650e57…` | 7 文件 / 56 KB | 7/7 MATCH：README=`ef0bbcd6812d…`、coordinator=`dcde9975f783…`、release_cleanup=`d88d3022c978…`、release_serving=`cc1023b80b48…`、test_coordinator=`a1f1f1fe618b…`、test_release_cleanup=`7d99f0ae38e9…`、test_release_serving=`644416de2978…` |
| `k8s/tools/retire_stale_objects.py`、`k8s/serving-support/make_owner_approval.py`、`k8s/README.md`、`k8s/RUNBOOK-restore.md`、`k8s/status/**` | 本仓新写（2026-12-08），不在 infra 仓 | — | — | — |

### 表 2：`k8s/serving/` 逐文件 sha256 前 16 位（口径：`sha256sum <file> | cut -c1-16`）

| 文件 | sha256[:16] | 对照 |
|---|---|---|
| `accept_serving.py` | `39262578fcf26e2a` | MATCH |
| `audit_ha.py` | `cac8fa809af1b2b7` | MATCH |
| `build_delivery.py` | `aa9189d7edf3ba33` | MATCH |
| `capture_runtime.py` | `d81189f8b27fef6e` | MATCH |
| `check_patch_assembly.py` | `921e8160eaf6bf15` | MATCH |
| `evidence_report.py` | `d92e1329780fc3a3` | MATCH |
| `ha_assessment.py` | `6cd39eaf2060e140` | MATCH |
| `observe_startup.py` | `15848256bc9c4150` | MATCH |
| `preflight_assets.py` | `ea306c5113ce5b4b` | MATCH |
| `README.md` | `6674a5132c3ce420` | MATCH |
| `runtime_launcher.py` | `b7466c09a626f207` | MATCH |
| `serving_repair.py` | `afcbfe92b88f8cc8` | MATCH |
| `test_serving_repair.py` | `dca9c61fc4500767` | MATCH |
| `verify_sources.py` | `5600c397d51e7746` | MATCH |
| `watch_stability.py` | `f12c268375029093` | MATCH |

对照原始输出：`/hf3fs-jd/data/tmp/deepseek-infer-20261208/serving-sha-vs-reviewed.txt`。

## 表 3：这些工具依赖的外部位置（不改写、不搬迁）

| 依赖 | 位置 | 说明 |
|---|---|---|
| manifest 03（LWS 候选） | `--repo /data/dev/infra` + `ops/deepseek-v41-flash-serving/manifests/03-serving-lws.yaml` | `serving_repair.py` / `preflight_assets.py` 的缺省 `--repo` 是 `/data/dev/infra`；本仓 `k8s/h3c-serving` 是同一文件的逐字节副本（`4cd829a707f5…`）。工具为评审过的原件，未改路径常量 |
| kubeconfig | `/home/infra/.kube/h3c-gpu-admin.conf` | S1 工具内置 `CONFIG`；`/home/mch/.kube/h3c-gpu-admin.conf` 是同一集群的另一份受限副本 |
| S1 证据根 | `/hf3fs-jd/data/tmp/k8s-repair-20261010/s1/`（工具硬编码 `ROOT`；输出目录必须在其下且不存在） | coordinator / release 证据根为 `/hf3fs-jd/data/tmp/k8s-repair-20261010/coordinator/` |
| 权重热路径 | `/hf3fs-jd/data/deepseek-v41-flash-serving/weights`（= `/3fs/research3fs/data/deepseek-v41-flash-serving/weights`） | 生产 3FS；S1 工具与入口脚本都硬编码此路径 |
| 冷备源（只读） | coldlake01：`/coldlake/backups/3fs-full-exact-20261014/full-exact-20261014T2158Z-v2/data`，快照 `@final-verified-20261019T0930Z` | 已只读挂载（`ro,noatime`）；恢复 SOP 见 infra `ops/3fs-storage/frozen-full-backup-20261014/SOP-ZFS-TO-3FS-RESTORE.md` |
| 页面发布工具 | infra 工作树 `/data/dev/.worktrees/infra-opensource-merge-20261105/ops/opensource-deploy/`（`module_release.py`、`publish_opensource.py compose-index`）与 `mch/web` 的 `ops/opensource-store/publish_opensource.py` | 见 `site/README.md` |

## 未收口（治理）

- `k8s/serving/**` 在 infra 侧仍是未跟踪文件（memorandum 里的 G7）。本仓已原样收口并给出 15/15 SHA256 对照；infra 侧是否落库/下线由 infra 属主决定，本仓不擅自改 infra。
- `k8s/h3c-serving/**` 保留了 2026-09 的路径表述（例如「本仓 manifests/…」指的是现在的 `k8s/h3c-serving/manifests/…`）；历史正文不改写，阅读时按本表换算。
