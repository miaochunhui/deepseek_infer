# patches/ub950/ — 8×950PR 4P+4P（Atlas A5 HDK，驱动 25.7.0）起服补丁与诊断件

来源与完整判定行：`docs/PLAN-20261209-ascend-950pr-ub-deploy.md` §4.2。全部在旧检出（v13.8 状态，`DeepInfer@BASE_COMMIT` + 原 5 件 PCIe 回退补丁）之上追加，原文件留 `.pre-ub950` 备份。

| 文件 | 落点（旧检出相对路径） | 作用 | 证据 |
|---|---|---|---|
| `ub950-interleaved-warmup.patch` | `deepinfer/model_executor/parallel_utils/parallel_state.py` | `_split_group()` 创建组后立刻 `_warm_created_group()`（建一个预热一个） | 复现 A/B/C/D：预建 10 组再预热 → `hcclGetRootInfo error 1` 立即失败；交错 → world 2.03 s / big2 0.16 s / single 0.11 s，`REPRO verdict=PASS` |
| `ub950-hccl-port-range.patch` | `deepinfer/platform.py` | `HCCL_HOST_SOCKET_PORT_RANGE=auto` / `HCCL_NPU_SOCKET_PORT_RANGE=auto` 改为仅 `DEEPINFER_HCCL_AUTO_PORT_RANGE=1` 才设置 | 复现 D 的环境 A/B：两变量 `=auto` → 首个 8 卡预热永久卡死；仅 `HCCL_BUFFSIZE=16` → 通过 |
| `repro_groups.py`（诊断件） | 任意目录（远端放在 `/home/mch/dev/deploy/scripts/`） | 8/7 卡 HCCL 建组模式复现器：`PHASES=A,B,C,D`、`WORLD=8|7`、`REPRO_CONNECT_TIMEOUT` | 见上两行；`WORLD=7` 1 秒失败证明本机不支持 7 卡 HCCL 组 |

配套（同仓其它目录）：`deploy/env/deepinfer-env-ub950.sh`（环境包装：前置 `/home/mch/dev/cann-x86/bin` 使 deep_jit 用 GCC14 bisheng 包装器，并 unset 两个 PORT_RANGE 变量）；`deploy/scripts/run-ub950.sh`（一键 `smoke` / `metrics`，形态 = 8 卡 PCIe 回退 `--ep 8`）。

应用方式：两件补丁为针对各自 `.pre-ub950` 备份文件的标准 unified diff（`patch -p1`/`git apply` 均可，路径以 `a/deepinfer/...` 记）。
