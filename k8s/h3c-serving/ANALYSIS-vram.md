# DeepSeek-V4.1-Flash 显存下限实测分析

> 定稿时间：2026-09-13 | 口径：一切数字都是实测或逐张量统计，来源逐条可复算
> 结论一句话：**8×32GB（256GiB）单节点部署 V4.1-Flash 是不可能的**；权重本身就 475.24 GiB。

## 1. 用户前提与实测的差

| 项 | 用户记忆 | 实测 | 差 |
|---|---|---|---|
| 上一代 V4-Flash 部署形态 | 1 台 8 卡 × 32GB（256GB） | ✅ 属实：weight 148.7 GiB FP8 + drafter 10.1 GiB（`docs/internal/h800-speedtest-vllm-dspark-plan.md:23`） | 一致 |
| V4.1-Flash 参数量 | "一共 280GB 参数" | ⚠️ 见 §2：**HBM 内常驻部分 ≈286 GiB 对得上**，但 checkpoint 总量 475.24 GiB | 用户说的是"HBM 驻留量"，不是"参数量" |
| 部署节点数 | 估计 2 个节点 | ~~2 节点**有条件**可行（§4）；3 节点是无条件稳妥解~~ 【已作废 · 2026-09-13 晚，见 §9 更正块 #2】 约束 C（attention `wq_b` = 64×512 = 32768 = 2^15 ⇒ TP 只能是 2 的幂）把 TP 压回 **{1,2,4,8}**，本节以下与 §4 的全部形状结论都随之作废；本集群仍然跑不了。**【再次更正 · 2026-09-14，见 §9 ★ 更正块 #3】**：约束 C 绑的是 `attn_tp = tp_size / dp_size`、**不是世界 `tp_size`**，所以 `tp_size=24` / `dp_size=3`（`attn_tp=8`）同时满足 A、B、C；该形状（4 pod × 6 卡 + engram 进宿主内存）已实测跑到 `Load weight begin`。**「本集群仍然跑不了」随之作废；「能服务」仍未证明。** 原文保留。 | 需加约束 |

用户口径其实是对的：V4.1-Flash 的 **Engram 条件记忆表可以放到宿主内存**，HBM 里只需放剩下的部分。
286 GiB 落在 2 节点 × 256 GiB = 512 GiB 里是宽裕的。这个判断成立与否，全看 §3 那个开关。

## 2. 权重逐张量实测

方法：对 48 个 shard 各发 HTTP Range 请求只取 safetensors 头（前 8 字节 = header 长度，再取 header JSON），
得到全部 96085 个张量的 dtype+shape，按名字分桶求和。脚本 `tools/` 同级的分析记录见 `weight-breakdown.txt`。

```
总计 510,286,023,000 字节 = 475.24 GiB = 510.29 GB   （与 HF/ModelScope 的 total_size 字段逐字节一致）

routed MoE experts          268.95 GiB  56.6%   [I8=253.1GiB, F8_E8M0=15.8GiB]   <- FP4 专家（两两打包进 int8）
engram (conditional memory) 189.13 GiB  39.8%   [F8_E4M3=183.4GiB, F8_E8M0=5.7GiB]
mtp / DSpark draft            7.39 GiB   1.6%
attention                     4.87 GiB   1.0%
embed / head                  2.47 GiB   0.5%
shared expert                 1.32 GiB   0.3%
vision encoder + aligner      0.77 GiB   0.2%
other / dense                 0.28 GiB   0.1%
mHC residual mixing           0.07 GiB   0.0%
```

关键：**engram 占 39.8%，是 checkpoint 里最大的单块权重**（SGLang cookbook 原文也这么说）。
`475.24 − 189.13 = 286.11 GiB` —— 这就是用户口中"280GB"的来源。

架构事实（`config.json` / model card）：552B backbone MoE，40 层 CED（20 encoder + 20 decoder），
384 路由专家 top-6 + 1 共享专家，dense 走 FP8、专家走 **FP4**（`expert_dtype: fp4`），
KV cache **890 bytes/token**（FP4 主 KV），1M 上下文，DSpark 内置投机，MIT 许可。

## 3. Engram 放宿主内存：开关的真实语义（本次最关键的发现）

SGLang cookbook 只说 `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` 把表放到"一份共享的宿主内存副本"。
**读源码后发现这句话漏掉了决定性的约束**（分支 `dsv4.1`，sha `ac1a56987c5c552f9f4284f5a98db5d65541fafa`，
文件 `python/sglang/srt/layers/engram.py`；main 分支没有实现，只有文档）：

| layout | 物理副本数 | 跨节点？ | 每节点宿主 RAM |
|---|---|---|---|
| `shared` | TP 组**一份** memfd，rank0 建、其余 rank 通过 `/proc/<rank0_pid>/fd/<fd>` 映射 | ❌ **不行** —— `/proc/<pid>/fd` 要求同一 PID namespace，代码原文报错 `the TP ranks must share a PID namespace` | 全表 188.83 GiB，且必须**集中在单节点** |
| `private` | 每 rank 一份匿名映射，只装自己那 1/tp_size 的行 | ✅ 可以 | 188.83 × (本节点 rank 数 / tp_size) |

`choose_layout()`（engram.py:604-611）的 auto 判定：THP `shmem_enabled ∈ {advise,always,within_size,force}` → `shared`；
否则 `enabled ∈ {madvise,always}` → `private`；再否则 → `shared`。
**即默认很可能判成 `shared`，而 `shared` 在跨节点部署上会启动即崩。** 2 节点部署必须显式写 `LAYOUT=private`。

engram 精确尺寸可独立复算并与官方 PR 逐字节吻合：
行宽 = 256 FP8 字节 + 8 scale 字节 = **264 B**（FP8_BLOCK_SIZE=32），
两张表 `(384006168 + 384016682) × 264 = 202,758,032,400 B = 188.83 GiB`。
（我逐张量量到 189.13 GiB，差 0.3 GiB 是 gate/scale 等附带张量，不影响结论。）

另有一个性能硬前提：engram 表若拿不到大页，源码会打
`No huge pages: expect ~10x slower lookups (one TLB miss per row)`（engram.py:661-679）。
即 2 节点方案不只是"RAM 够不够"，还要求宿主内存能用 THP/huge page 兜住。

## 4. 显存账（集群实卡 32623 MiB = 31.86 GiB/卡）

| 方案 | 每卡权重 | 每卡剩余 | 判定 |
|---|---|---|---|
| 1 节点 × 8 卡，engram 留 HBM | 59.41 GiB | **−27.55** | ❌ 权重比整卡还大，加载即 OOM |
| 2 节点 × 16 卡，engram 留 HBM | 29.70 GiB | 2.16 GiB | ❌ SGLang 自身预留就要 ~5.5 GiB，KV 池为负 —— 且 【已作废 · 2026-09-13 晚，见 §9 更正块 #2】 TP=16 先死在约束 B（2304/16 = 144，144 % 32 ≠ 0）|
| ~~**3 节点 × 24 卡，engram 留 HBM**~~ | ~~19.80 GiB~~ | ~~12.06 GiB~~ | ❌ 【已作废 · 2026-09-13 晚，见 §9 更正块 #2】 TP=24 连 attention 层都建不起来（`32768 is not divisible by 24`），不是内存问题 |
| 2 节点 × 16 卡，engram→宿主 `shared` | 17.90 GiB | 13.96 GiB | ❌ 宿主内存要 188.83 GiB > 节点 125.50 GiB，且跨节点 memfd 传不过去 |
| ~~**2 节点 × 16 卡，engram→宿主 `private`**~~ | ~~17.90 GiB~~ | ~~13.96 GiB~~ | ❌ 【已作废 · 2026-09-13 晚，见 §9 更正块 #2】 同样死在约束 C（TP=16 是 2 的幂但先被约束 B 否掉）；「2 节点唯一可行解」不再成立 |

所以对用户问题"v4.1f 至少需要多少显存"的直接回答：

- **HBM 总量下限 ≈ 286 GiB（engram 移出后）或 ≈ 476 GiB（全留 HBM）+ KV/激活/图开销。**
- **单节点最低配置是 8×80GB（640 GiB）这一档**——不是 8×32GB。8×32GB 差 1.86 倍，无论怎么调都放不下。
- ~~在**本集群**（只有 8×32GB 节点）上：**3 节点无条件跑得起来；2 节点必须走 engram `private` 宿主表 + 大页**。~~ 【已作废 · 2026-09-13 晚，见 §9 更正块 #2】 事实上约束 C 把 TP 上限压到 8，8 卡装 59.41 GiB/卡 ⇒ **本集群跑不了**（原判正确，理由换成了 C）。
  **【再次更正 · 2026-09-14，见 §9 ★ 更正块 #3】**：上面这句作废 —— 约束 C 绑的是 `attn_tp = tp_size / dp_size`、
  不是世界 `tp_size`，所以 `tp_size = 24` / `dp_size = 3`（`attn_tp = 8`）同时满足 A、B、C；
  该形状（4 pod × 6 卡 + engram 进宿主内存）已实测跑到 `Load weight begin`。
  本节表里那行「3 节点 × 24 卡、engram **留 HBM**」**仍然是 ❌**，而且原因就是内存：
  实测 engram 留 HBM 会在 engram 分片自己上 OOM（见 ★ 更正块 #3）；选定形状走的是 engram→宿主内存那一支。
  上面这张表里的显存账（59.41 / 35.76 GiB 每卡）是**纯 TP 切分**下的账，全部保留。
  **「能服务」仍未证明**；§1 / §4 的历史作废标记一律保留作审计痕迹。

## 5. 未验证项（诚实边界）

- 节点 THP 实际取值没读到（ssh 到 h3c 节点被拒权限），`auto` 会判成哪个 layout 是推断。
- `lmsysorg/sglang:dev-dsv41` 镜像是否就是 `dsv4.1@ac1a569` 那个 sha 构建的，未验证。
- 每卡权重按张量均分估算；小张量复制与 DSpark 层切分口径未逐张量核对，±几百 MiB 未排除。
- SGLang cookbook 的"已验证"硬件是 H200/B200/B300/GB300/MI350X，**不含本集群的 SM120
  （RTX PRO 4500 Blackwell，compute 12.0）**，且 vLLM/SGLang 对 DSV4.1 都还挂着 SM120 相关的 open bug。
  "显存够"不等于"跑得起来"，更不等于"跑得好"。
- engram 走宿主内存时 GPU 是跨 PCIe/ATS 去取表，实际 decode 性能未实测。

## 6. 复算入口

```bash
# 权重总量与分桶（逐张量，走 astrill）
python3 /var/tmp/v41_shapes.py          # 脚本随本轮交付，见 tools/
# 分支与实现锚
#   sgl-project/sglang  branch dsv4.1  sha ac1a56987c5c552f9f4284f5a98db5d65541fafa
#   python/sglang/srt/layers/engram.py:549-560(_HostTable) 604-611(choose_layout) 613-628(memfd) 661-679(大页告警)
```

---

## 7. 附带发现：本集群 NFSv3 挂载会挂死（与本任务无关但阻塞部署）

建 PV 时给 mountOptions 写了 `nfsvers=3`，pod 卡在 `ContainerCreating` 且**零事件**。
逐层定位：

| 检查 | 结果 |
|---|---|
| pod 状态 | `Pending` / ContainerCreating，`kubectl describe` 无任何 Event |
| kubelet 日志 | 停在 `VerifyControllerAttachedVolume started for volume "v41f-weights-nfs"` |
| 从 h3c0 手工 mount NFSv3 `/data`、`/data/k8s/dsv4pro-runner`、`/data/k8s/v41f-weights` | **三条全部 rc=124（timeout）** |
| **在 hadoop6 自己身上 loopback 挂 NFSv3** | **同样失败** → 不是网络问题，是服务端 NFSv3 路径本身 |
| `showmount -e 192.168.2.189` | 正常返回 `/data 192.168.1.0/24,192.168.2.0/24` |
| `rpcinfo -t/-u ... nfs`/`mountd` | 正常 ready |
| `vers=4.2` 挂 `/data/k8s/v41f-weights` | **成功**，24 个条目、config.json 可读 |

结论：**服务端 `mountd` 的 MOUNT 过程（NFSv3）挂死，但 EXPORT 过程与 NFSv4 路径正常。**
影响面：任何显式写 `nfsvers=3` 的 PV/PVC 都会永久卡在 ContainerCreating 且没有事件可查
——这是"无声失败"，排查时极容易误判成调度或镜像问题。
既有生产 PV `dsv4pro-runner-nfs` 没写 mountOptions，走内核默认（NFSv4.2），所以不受影响。
修法：PV 的 mountOptions 用 `vers=4.2`，不要写 `nfsvers=3`。

---

## 8. 数据落点改为 3FS（2026-09-13 起）

用户要求「数据统一放 3FS，不要放本地硬盘」，所以权重与镜像 tar 都迁到了
`/3fs/research3fs/data/deepseek-v41-flash-serving/`（infra:infra 0775）：

| 内容 | 路径 | 体积 |
|---|---|---|
| 权重（48 分片 + 小文件） | `.../deepseek-v41-flash-serving/weights` | 475.24 GiB |
| 镜像 tar（分发中转） | `.../deepseek-v41-flash-serving/image-staging` | 13.84 GiB |
| 下载日志 | `.../deepseek-v41-flash-serving/logs` | 小 |

**第 7 节的 NFS 段落现在只是历史**：权重卷已从 NFS 换成 `hostPath: /3fs` 的 3FS PV
（`manifests/02b-weights-pv-3fs.yaml`），NFS 那个单点（服务端就是 hadoop6 本地盘）随之消失。

搬迁实测（迁移时本地存量 29.69 GiB）：

- `rsync` 本地盘 → 3FS：**3 分 02 秒 / 31,879,768,162 B ≈ 175 MB/s**
- 完整性用两根独立尺子：逐文件 size 全等 + **6 个已完成分片 sha256 两侧逐字节相同**
- 迁移后验证「新字节落 3FS」：75 秒内 3FS `+1512 MiB`、**本地盘 `+0 MiB`**

3FS 性能实测（hadoop6，dd 4 GiB）：

| 项 | 单流 | 并发 |
|---|---|---|
| 写 | 232 MiB/s | 4 路 865 MiB/s |
| 读 | 700 MiB/s（O_DIRECT） | 4 路 2456 MiB/s |
| **三节点同时读** | 各 814–847 MB/s | **聚合 2218 MiB/s** |

最后一行是关键：三个 Pod 冷启动各自要吞约 158 GiB 权重，实测证明 3FS 扛得住三节点并发读。

两个必须记住的坑：

1. **`/hf3fs-jd` 是 `/3fs/research3fs` 的软链，但集群节点上没有 `/hf3fs-jd`。**
   清单里写它，在节点上要么被 `type: Directory` 拒（安全），要么在 `type` 缺省时静默挂成空目录（危险）。
2. **`hostPath` 的 `type` 必须是 `Directory`，绝不能 `DirectoryOrCreate`。**
   3FS 掉线时挂载点会退化成节点系统盘上的普通目录（2026-08-23 h3c0 有过
   `hf3fs_fuse_main` 崩掉后照写不报错的事故），`DirectoryOrCreate` 会让 kubelet 亲手造出这个空目录，
   把「存储故障」伪装成「Pod 正常启动但读不到权重」。

`hostPath` 用 `/3fs` 还是子目录，本轮用实测判过（`manifests/10-hostpath-probe.yaml`）：
**三种形态都能在容器里看到真的 `fuse.hf3fs`**，所以选择不由「谁能看到 3FS」决定；
取 `/3fs` 是为了在 FUSE 重挂后不需要重建整个 3 节点 TP 组（重建一次要重载 475 GiB）。

---

## 9. TP 几何约束 —— ★ 原判「本集群跑不了」已被补丁推翻（2026-09-13 更正）

> 📌 **最新状态指针（2026-09-14）**：本节结论**第三次移动** —— 见下方 **★ 更正块 #3**。
> 一句话：**约束 C 绑的是 `attn_tp = tp_size / dp_size`，不是世界 `tp_size`**，所以
> **world tp=24 / dp=3 / ep=24** 同时满足 A、B、C，并已实测跑到 `Load weight begin`。
> **但「能服务」仍未证明** —— 没到过 KV cache、CUDA graph、HTTP、一个 token。
> 本节全部旧块（原文 / 更正块 #1 / #2）一字未删，继续保留作审计痕迹。

> ⚠️ **本标题里的「已被补丁推翻」已被 ★ 更正块 #2 作废（2026-09-13 晚）**：原判「本集群跑不了」**是对的**。
> 标题与下面两个更正块全部保留 —— 结论怎么移动的，比结论好看重要。
> **（2026-09-14 追记：这句「原判是对的」又被 ★ 更正块 #3 推翻，见上；原文保留。）**

> **★ 更正块 #3（2026-09-14，最新）——【更正块 #2 的最终结论「本集群跑不了」被推翻；
> #2 对约束 C 的实测（`32768 is not divisible by 24`）仍然成立，错的是把它读成「世界 `tp_size` 必须是 2 的幂」】**
>
> **更正块 #2 把约束 C 作用的对象搞错了。** C 绑的是 **`attn_tp = tp_size / dp_size`**，不是世界 `tp_size`：
> `wq_b` 是 **attention** 层的切分，开了 DP attention 之后它按 `attn_tp` 切。
> 把「到底什么绑什么」记全（全部实测；此前两版分析各错一次，错的就是这张表）：
>
> | 约束 | 实测绑谁 | 实测结论 |
> |---|---|---|
> | **A** 词表整除 `129280` | 任何可行 TP 都满足 | **不 binding**；entrypoint 的 padding 补丁（`manifests/04-entrypoint-cm.yaml`）使它彻底 moot（补丁正确，但在这里不承重） |
> | **B** FP8 `block_n = 32` | **世界 `tp_size`**：`output_partition_size = moe_inter_dim / tp_size = 2304 / tp_size` 必须被 32 整除 | ⇒ **`tp_size` 必须整除 72** ⇒ {1,2,3,4,6,8,9,12,18,24,36,72} |
> | **C** attention `wq_b` = `num_attention_heads` 64 × `head_dim` 512 = `32768` = 2^15 | **`attn_tp = tp_size / dp_size`** | ⇒ **`attn_tp` 必须是 2 的幂**；`attn_tp = 24` 的实测失败原文：`AssertionError: 32768 is not divisible by 24` |
> | **engram 分片** | **世界 `tp_size`**（不是 `attn_tp`、也不是 `ep`） | `189.13 GiB / 24 = 7.88 GiB/卡`（宿主内存） |
> | **rank → device** | `gpu_id = tp_rank % tp_size_per_node`，`tp_size_per_node = tp_size // nnodes` | `engine.py:875-879`；DP controller 同一公式 `data_parallel_controller.py:674` |
>
> **选定形状（已写进 `manifests/03-serving-lws.yaml`）**：**world `tp_size` = 24 / `dp_size` = 3 / `ep_size` = 24**
> ⇒ `attn_tp = 24 / 3 = 8`（`32768 % 8 == 0` ✅ 满足 C），且 `2304 / 24 = 96`（`96 % 32 == 0` ✅ 满足 B）。
> 也就是说：**「C 绑的是 `attn_tp` 而不是 `tp_size`」这一点，把 TP=24 从「死在 C」变成「可行」** ——
> 本节下面「仍然开放的问题」里那个混合并行设想（attention 走 TP=8、专家走 EP=24、engram 进宿主 RAM）
> **不再是一个问号，它现在就是选定的部署形状**。
>
> **几何上是 4 个 pod × 6 卡（24 ranks），不是 3 个 pod × 8 卡。** 两者切分完全一样，
> 但每节点只要 **6 张空闲 GPU**，不是 8 张 —— 在共享集群上这是决定性的（h3c1 上有外来 worker 占 1 张卡，
> h3c2 上有轮转的 smoke pod 占 1 张卡）。**实测：4-pod gang 第一次提交就调度上；3-pod 形状反复停在 `Pending`。**
> 代价是 entrypoint 的 rank 契约必须从硬编码的 `0|1|2` 泛化到 `0..LWS_GROUP_SIZE-1`（4-pod 组）。
>
> **engram 必须放宿主内存**（`ENGRAM_HOST_TABLE=1`，layout 强制 `private` —— `shared` 布局要求全部 TP rank
> 在同一个 PID namespace，跨 pod 做不到，见 §3）：**实测** engram 留在 HBM 时，run 在 **engram 分片自己**上 OOM ——
> `Tried to allocate 7.63 GiB, 24.78 GiB already in use, 6.59 GiB free`（31.37 GiB 的卡）。
> 换成 host table 后：6 ranks × 7.88 GiB = **47.3 GiB/pod**，被既有的 **64Gi pod limit** 兜住
> （实测 pod 用量 ~60 GiB、无 cgroup OOM；节点宿主内存涨到 ~81 GiB，仍余 ~44 GiB 可用）。
>
> **其余落定参数**：`chunked_prefill_size` 必须是 `dp_size × page_size` 的倍数，而 DSV4 的模型 override
> 强制 `page_size = 256` ⇒ 取 **6144**（每 rank 摊成 2048）；实测日志：
> `DP attention is enabled. chunked prefill size is adjusted from 6144 to 2048`。
> `mem_fraction_static` = **0.80**。
>
> **已实测（可以说的）**：
> 1. config 校验通过，日志 `Use dsv4 attention backend ... setting page_size to 256`；
> 2. 模型构造通过：用 `attn_tp = 8` 的那次 run 里，**任何地方都没有** `not divisible by 24`；
> 3. run 在**所有 rank** 上走到 `Load weight begin. avail mem=30.75 GB`，engram host table 已建起来
>    （节点宿主内存涨到 ~81 GiB，仍余 ~44 GiB 可用）；
> 4. 4-pod gang 调度成功；rank 契约已泛化（见上）；
> 5. engram 留 HBM、24 ranks 时 OOM（数字见上）。
>
> **未实测（必须一直写清楚，不许软化也不许放大）**：
> - 这次 run **从未到过 KV-cache 分配、CUDA graph capture、HTTP server、一个 token** ——
>   dummy 权重没有，真实权重也没有。
> - **权重还没全部落到 3FS**（写作时 **37/48 分片**）。那次走到 `Load weight begin` 的 rehearsal 随后就不动了：
>   因为 **engram host table 即使 `LOAD_FORMAT=dummy` 也是拿真 checkpoint 建的**，
>   而两个 engram 分片（`model-00047`/`model-00048`）正好排在下载队列最后。
> - 用户手册里的性能表**保持空白**：latency 与 throughput 一个都没测过。
> - 所以这里的说法**只能是**：「**找到了一个满足全部实测约束的形状，并把它推到了权重加载起点**」。
>   **不能说这个服务跑得起来。**
>
> **另一句仍然成立**：这 475 GiB 权重**不白下** —— 8×80GB 的机器按 TP=8 跑也同样需要它。

> **★ 更正块 #2（2026-09-13 晚，最新）——【更正块 #1 已被实测推翻，作废】**
>
> ⚠️ **2026-09-14 追记：本块标题里的「最新」已由 ★ 更正块 #3 接替；本块的最终结论「本集群跑不了」
> 已被 #3 推翻。本块对约束 C 的实测（TP=24 建不起 attention 层、`32768 is not divisible by 24`）
> 与它的取证仍然成立 —— 错的是把 C 读成「世界 `tp_size` 必须是 2 的幂」。原文一字未改。**
>
> 更正块 #1 的结论是「补丁打开约束 A 之后 TP=24 重新可行，并已成为选定的部署形状」。**这个结论是错的。**
> 推翻它的不是论证，是一份**存下来的失败日志**：
>
> `manifests/14-dummy-rehearsal-lws.yaml`（真实 3 节点 × 8 卡形状，`LOAD_FORMAT=dummy` ——
> 不读 checkpoint、只按真实张量形状造未初始化权重）在 **2026-09-13 21:36–21:47** 每次尝试
> 都在**构造 attention 层时**断言失败：每个 rank 都失败、确定性复现、约 2 分钟一次，
> 容器 crash-loop（`restartCount` 1 → 5；`restartPolicy: None`，所以组没有被重建）。**它从未到过 HTTP。**
>
> ```
>   File ".../srt/models/deepseek_v4.py", line 865, in __init__
>     self.wq_b = ColumnParallelLinear(
>   File ".../srt/layers/linear.py", line 365, in __init__
>     self.output_size_per_partition = divide(self.output_size, tp_size)
>   AssertionError: 32768 is not divisible by 24
> ```
>
> 证据：`results/dummy-rehearsal-20260913/leader-failure.log`（leader pod，逐字）；
> 复盘：`results/dummy-rehearsal-20260913/README.md`。
> `LOAD_FORMAT=dummy` 与这条失败**无关**：断言发生在**构造** attention 层时、任何权重被读之前，
> 所以真实 run 撞的是同一堵墙 —— 这也意味着**不需要 475 GiB 权重，约 2 分钟即可复现**。
>
> **更正块 #1 里「TP=24 实测通过」那句为什么不可信（取证）**：`manifests/13-vocab-pad-probe.yaml`
> 把日志写在 pod 内的 `/tmp/probe.log`，pod 已不存在、日志从未拷到任何地方
> ⇒ 全仓 `grep -rl VOCAB_ASSERT` 只能找到那个 manifest 自己，**该断言没有留下任何持久证据**。
> 它引用的两行（`Auto-detected DSV4 routed-expert layout…`、`Hybrid SWA model detected…`）
> 都打印在 transformer 层被构造**之前**，看到它们**不等于**构造通过；同一探针自带的
> `--- other errors ---` 一节本来会显示这条断言。最可能的读法：探针在 600 秒预算内被 kill 在
> attention 层建起来之前，「暂时没搜到」被当成了「拦路的没了」。
> **这条结论缺的正是那个探针唯一没留下的东西：一份日志。**
>
> 更正块 #1 原文照旧保留在下方、一字未改 —— 它的每一句现在都按本块来读。

> **★ 更正块 #1（本节原文保留，只在原地加更正 —— 审计痕迹比好看重要）
> 【已作废 · 2026-09-13 晚被上面的 ★ 更正块 #2 的实测推翻；以下原文一字未改】**
> 本节最初写下的结论是：「约束 A ∩ 约束 B ⇒ 可用 TP 只剩 1/2/4/8 ⇒ 其中最大的 TP=8 在这套卡上装不下
> ⇒ 本集群无论加多少节点都跑不了」。**这个结论已被推翻**，错在把**约束 A（词表整除）当成了模型的属性**：
> 它不是模型的性质，而是 **SGLang GPU 路径上的一个缺口** ——
> `sglang/srt/layers/vocab_parallel_embedding.py:265-271` 里**本来就存在**为「词表不被 TP 整除」补齐的分支，
> 只是被 `_is_cpu` 门控挡住，GPU 永远走不到它。部署补丁把这个门控打开
>（固化在 `manifests/04-entrypoint-cm.yaml`，`V41F_VOCAB_PAD_PATCH=1`；找不到预期源码串就 `exit`，拒绝盲打），
> **TP=24 因此重新可行**，而且就是当前选定的部署形状（3 节点 × 8 卡）。
> **实测（2026-09-13，`manifests/13-vocab-pad-probe.yaml`）**：TP=24 下
> `grep -c 'is not divisible by' /tmp/probe.log` = **0**，模型构造通过并走到
> `Auto-detected DSV4 routed-expert layout: is_fp4_experts=True` 与
> `Hybrid SWA model detected. architectures=['DeepseekV4ForCausalLM']`。
> 显存账也对得上：475.24 GiB / 24 = **19.80 GiB/卡**，对每卡 31.86 GiB。
> ⚠️ **仍未验证（不要软化，也不要放大）**：补丁只证到「**模型构造通过**」。
> **没有任何一次运行完成过权重加载、起过 HTTP 服务、出过一个 token** —— 因为权重尚未全部落到 3FS（**19/48 分片**）。
> 「补丁之后能不能真正服务」仍是**未验证的最后一环**。

**【已作废】** ~~第 3~4 节的结论（3 节点 TP24 可行）**已被实测推翻**。~~ 被推翻的是这句话本身：
当时真提交任务后拿到两条硬约束，但同时把它们都当硬约束是错的 —— 只有 B 是硬约束（见下），
A 是 SGLang 的实现缺口、补丁可以关掉。第 3~4 节的结论（3 节点 TP24 可行）在补丁生效后
**重新成立，并已成为选定形状**。

> **【二次更正 · 2026-09-13 晚 —— 本块也作废（原文保留）】** 本块当时只知道 A、B 两条约束，
> 漏了**约束 C**（attention `wq_b` = 32768 = 2^15），所以：
> 「只有 B 是硬约束」**不成立**（**B 与 C 都是硬约束**）；
> 最后一句「TP=24 重新成立、并已成为选定形状」**被 ★ 更正块 #2 的实测推翻**。
> 本块里「A 是 SGLang 的实现缺口、补丁可以关掉」这半句仍然成立，
> 但它在**可行性**上无关紧要 —— 见下方「补丁的无关性（corollary）」。

### 约束 A：GPU 路径上 TP 必须整除 padded vocab（★ 该门控已被补丁打开）

```
sglang/srt/layers/vocab_parallel_embedding.py:73
  per_partition_vocab_size = divide(global_vocab_size, world_size)
AssertionError: 129280 is not divisible by 24
```
`129280 = 2^8 × 5 × 101`（`config.json` 的 `vocab_size`）⇒ **不打补丁时** GPU 路径上 TP ∈ {1,2,4,5,8,10,16,20,32,40,64,80,101,128,…}。
**【已作废】** ~~**TP=24 在这里就死了，与显存一点关系都没有** —— 这也解释了为什么「3 节点 × 8 卡」这个形状
从一开始就不可能。~~
**更正**：TP=24 在这里撞上的是**一个可以打开的门控**，不是一条模型的硬边界。`vocab_parallel_embedding.py:265-271`
那段代码自己的注释就写着 `# Support the case where the vocab size is not divisible by the TP size.`，
补丁（`V41F_VOCAB_PAD_PATCH=1`）把它从 `_is_cpu` 放行到 GPU 之后，上面那条断言在 TP=24 下不再出现，
「3 节点 × 8 卡」这个形状**因此重新可行**（实测见文首更正块）。
**【上面这句「因此重新可行」已作废 · 2026-09-13 晚】**：TP 的天花板是**约束 C**（`wq_b` = 2^15），
补丁管不着它，所以 A 被打开也救不了 TP=24 —— 见 ★ 更正块 #2。
不打补丁时 GPU 路径确实不补齐 —— 这条坑是真的，写在这里的价值就是让人知道它存在。

> ⚠️ **2026-09-13 晚补一句（不改上面原文）**：约束 A 在**任何可行的 TP 上都不 binding** ——
> 见下方「补丁的无关性（corollary）」。补丁本身是对的，但它对**可行性**是 no-op。

### 约束 B：FP8 分块的 `block_n=32` 必须整除 TP 切完之后的维度

```
deepseek_v2.py:285  self.gate_up_proj = MergedColumnParallelLinear(hidden_size, [intermediate_size] * 2, ...)
fp8.py:552          validate_block_quant_shapes(...)
ValueError: Weight output_partition_size = 144 is not divisible by weight quantization block_n = 32.
```
报错的 144 × 16 = **2304 = `moe_inter_dim`**。要求 `2304 / TP` 能被 32 整除 ⇒ **TP 必须整除 72** ⇒ TP ∈ {1,2,3,4,6,8,9,12,18,24,36,72}。
**TP=16 死在这里**；顺带推出 **TP=32 也不行**（2304/32 = 72，72 % 32 = 8 ≠ 0）。
约束 B **不受补丁影响**（补丁只打开 A 那个门控）：TP=24 之所以成立，是因为它本来就满足 B
（2304/24 = 96，96 % 32 = 0）。

### 约束 C：attention `wq_b` 输出 32768 = 2^15 必须被 TP 整除（2026-09-13 晚新增，此前所有分析都漏了它）

```
deepseek_v4.py:865   self.wq_b = ColumnParallelLinear(
linear.py:365        self.output_size_per_partition = divide(self.output_size, tp_size)
AssertionError: 32768 is not divisible by 24
```

`32768` 的来源是 checkpoint 自己的 `config.json`：

| key | value |
|---|---|
| `num_attention_heads` | 64 |
| `head_dim` | 512 |

`wq_b` 输出 = `num_attention_heads × head_dim` = 64 × 512 = **32768 = 2^15**
⇒ **TP 必须整除 32768**，也就是 **TP 必须是 2 的幂** ⇒ TP ∈ {1, 2, 4, 8, 16, 32, 64, 128, …}。

**C 是硬的**：断言发生在 `ColumnParallelLinear.__init__` 里，即**构造** attention 层时、任何权重被读之前
—— `LOAD_FORMAT=dummy` 一样撞（实测见 `results/dummy-rehearsal-20260913/leader-failure.log`，
复盘 `results/dummy-rehearsal-20260913/README.md`），所以真实 run 撞的是同一堵墙。
**C 不受补丁影响**：`V41F_VOCAB_PAD_PATCH` 打的是约束 A 那个（词表）门控，与 attention 层的
`ColumnParallelLinear` 无关。

### 交集与后果（2026-09-13 晚 live 版；旧版本与旧更正全部保留在下方）

| | |
|---|---|
| 约束 A：词表整除 129280 = 2^8 × 5 × 101（**可打补丁**，但见下条） | 2 的幂到 256，外加 5·2^k、101·… 等 |
| 约束 B：FP8 `block_n=32` 整除 `moe_inter_dim` 2304 / TP（**不受补丁影响**） | 1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 72 |
| **约束 C：attention `wq_b` = 32768 = 2^15 必须被 TP 整除（2026-09-13 晚新增）** | **1, 2, 4, 8, 16, 32, 64, 128** |
| **B ∩ C** | **1, 2, 4, 8** ⇒ **max TP = 8** |
| A 在 B ∩ C 上 | **恒真、永不 binding**（129280 % TP == 0 对 1/2/4/8 全成立，实际对所有 2 的幂都成立） |

⇒ **475.24 GiB / 8 = 59.41 GiB/卡**，对每卡 **31.86 GiB**（RTX PRO 4500，8 卡/节点）。
⇒ **本集群无法服务这个模型。原判是对的。**
这不是论证出来的：断言写在 `leader-failure.log` 里，用 `manifests/14-dummy-rehearsal-lws.yaml` 约 2 分钟可复现。

> ⚠️ **2026-09-14（★ 更正块 #3）：上表与上面这一段只对「纯 TP 切分」成立。** 开了 DP attention 后，
> 约束 C 绑的是 `attn_tp = tp_size / dp_size`、**不是世界 `tp_size`**，所以 **B ∩ C 不再推出 `max TP = 8`**：
> `tp_size = 24` / `dp_size = 3`（`attn_tp = 8`）同时满足 A、B、C。
> **「本集群无法服务这个模型」这句随之作废**；`TP=8 ⇒ 59.41 GiB/卡` 这个算术本身没错，
> 它只是**不再是唯一出路**（engram 走宿主内存后，HBM 里也不用放那 189.13 GiB）。
> 新的说法见 ★ 更正块 #3：**形状找到了、推到了权重加载起点；「能服务」仍未证明。**
> `leader-failure.log` 与 `14-dummy-rehearsal-lws.yaml` 的证据力不变 —— 它们证明的是
> 「**`attn_tp = 24` 不行**」（那次没有开 DP attention，`attn_tp` 就等于世界 `tp_size`）。

要说准的是**哪条约束杀掉哪个 TP**：**TP=24 挂在 C 上**（满足 B：2304/24 = 96，96 % 32 = 0；不满足 C：32768 / 24 除不尽）；
**TP=16 和 TP=32 挂在 B 上**（C 允许它们：32768/16、32768/32 都整除；B 不允许：
2304/16 = 144，144 % 32 = 16 ≠ 0；2304/32 = 72，72 % 32 = 8 ≠ 0）。

### 补丁的无关性（corollary，2026-09-13 晚）

约束 C 允许的每一个 TP（2 的幂，一直到 256）都满足 `129280 % TP == 0`
（129280 = 2^8 × 5 × 101；实测 TP = 1, 2, 4, 8, 16, 32, 64, 128, 256 全为真）。
所以**约束 A 在任何可行的 TP 上都不 binding**，而 vocab-pad 补丁（`V41F_VOCAB_PAD_PATCH=1`）
lifts 的正是 A ⇒ **这个补丁对本模型的可行性是一个 no-op**。
它是一个**正确的补丁**，只是在这里**不承重**（not load-bearing）。

### 「至少多少显存」（2026-09-13 晚：这一段重新是 **live 结论**，不是历史）

> ⚠️ **2026-09-14（★ 更正块 #3）：标题里这句「重新是 live 结论」又被推翻一次 —— 追记见下面第 3 条。**
> 前两条下限（单节点 8 卡 ≥ 59.41 GiB、engram 移出后 ≥ 35.76 GiB/卡）**不变**，它们说的是单节点那一路。

- **单节点 8 卡，每卡 ≥ 59.41 GiB**（engram 留在 HBM）⇒ 实际只有 **8×80GB** 这一档够；
- 或把 engram 放宿主内存，每卡 ≥ **35.76 GiB** ⇒ 8×48GB 勉强、8×64GB 宽松；
- **本集群的 8×32GB（RTX PRO 4500）无论用几个节点都跑不了**，缺的不是总量而是每卡容量。
  这一条**重新成为 live 结论**：封顶 TP 的是约束 C（不是可打补丁的 A），**TP ≤ 8**，
  TP=8 时 475.24 / 8 = 59.41 GiB/卡 > 31.86 GiB/卡。
  > ⚠️ **2026-09-14（★ 更正块 #3）：这一条作废。** 封顶的不是世界 `tp_size`，而是 `attn_tp = tp_size / dp_size`：
  > `tp_size = 24` / `dp_size = 3` ⇒ `attn_tp = 8`（满足 C），`2304 / 24 = 96`（满足 B）。
  > 所以「**无论用几个节点都跑不了**」不再成立 —— 选定形状已经在 4 pod × 6 卡上跑到 `Load weight begin`。
  > **但这句只到「权重加载起点」为止**：那次 run 没到过 KV-cache 分配 / CUDA graph / HTTP / 一个 token，
  > 所以「**本集群能服务**」仍然是未证明，不是已证明。
- **这份 475.24 GiB 权重的下载不白做**：对 **8×80GB、TP=8** 的机器（59.41 GiB/卡）依然是正确的形状，
  对将来任何混合形状也有用。**不要因为本集群跑不了就说下载没用。**

### 仍然开放的问题（仅一条，且**未验证** —— 是问号，不是方案）

> ⚠️ **2026-09-14（★ 更正块 #3）：这一节已经不是问号了 —— 这个设想就是选定的部署形状，
> 而且已实测跑到 `Load weight begin`。** 落定参数（world `tp_size=24` / `dp_size=3` / `ep_size=24`、
> 4 pod × 6 卡、`ENGRAM_HOST_TABLE=1` + layout `private`、`chunked_prefill_size=6144`、
> `mem_fraction_static=0.80`）全部见上。**仍然未验证的只剩最后一步：它能不能真的服务。**
> 标题与原文保留 —— 问号变成形状的过程本身就是审计痕迹。

对**本集群**唯一还站得住的设想是**混合并行**：attention 走 TP=8（满足 C），专家走 EP=24，
engram 表放宿主内存 —— engram 进宿主 RAM 后每卡 HBM 约 **13 GiB**。
但它**没有被尝试过**，而且仓库里已经记着：`shared` 宿主表布局要求**同一个 PID namespace**，
3 节点组没有这个条件。**这是开放的问号，不是能跑通的计划** ——
在有人真跑出日志之前，本节结论就是「**本集群无法服务这个模型**」。
**【追记 · 2026-09-14，见 ★ 更正块 #3】**：「没有被尝试过」与最后这句**都已被推翻** ——
它被尝试了，日志也有了（4 pod × 6 卡、world tp=24 / dp=3 / ep=24，跑到 `Load weight begin`）；
`shared` 那条限制也照旧成立，所以选定形状用的是 layout `private`。**但「能服务」仍未证明**，见上。

---

**【以下为旧版原文与旧更正，全部保留作审计痕迹 —— 本节 live 内容已全部在上方】**

> 📌 **2026-09-14 读法提示**：以下全部是 ★ 更正块 #3 之前的历史。其中任何一句
> 「本集群跑不了 / 无法服务 / 几何没算通」**都已作废** —— 现状见文首 ★ 更正块 #3
> （形状找到了、跑到 `Load weight begin`；**「能服务」仍未证明**）。原文一字未改。

### 交集与后果（不打补丁的那一版；★ 其后果已被补丁推翻）【已作废 · 见上方 live 版】

| | |
|---|---|
| 约束 A 允许（**不打补丁**时） | 1, 2, 4, 5, 8, 10, 16, 20, 32, 40, 64, 80, 101, 128 |
| 约束 B 允许（**不受补丁影响**） | 1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 72 |
| **同时满足（不打补丁）** | **1, 2, 4, 8** ⇒ 本节原判从这里推出「本集群跑不了」（**已作废**） |
| ~~**补丁后实测通过的 TP（当前选定）**~~【已作废】 | ~~**24**（3 节点 × 8 卡；只证到模型构造通过，其余仍未验证）~~ ⇒ **被 ★ 更正块 #2 推翻：TP=24 建不起 attention 层（约束 C，`32768 is not divisible by 24`）** |

于是 475.24 GiB 摊到每张卡：

| TP | 全量在 HBM | engram 移出后 |
|---|---|---|
| 8（**不打补丁时的**最大值；也是 **A∩B∩C 的最大值**） | **59.41 GiB/卡** | **35.76 GiB/卡** |
| 4 | 118.81 GiB/卡 | 71.53 GiB/卡 |
| ~~**24（补丁后选定的形状）**~~【已作废，见下】 | ~~**19.80 GiB/卡**~~ | — |

> **【二次更正 · 2026-09-13 晚 —— 下面两条「已作废 / 更正」全部作废（原文一字未删）】**
> 它们的前提是「TP 只受 A、B 约束」。加入约束 C 后逐条重述（数字一个不改）：
> ① 「TP=8 两种都超 31.86 GiB/卡」**重新成立**，就是本节现在的结论（59.41 / 35.76 GiB/卡）；
> ② 「加节点有用、3 节点 × 8 卡 = TP24」**不成立** —— 封顶 TP 的是 **C**（`wq_b` = 2^15，补丁管不着），不是 A；
>    **在纯 TP 切分下加节点没用**；
> ③ TP=32 不行的原因仍是 B（2304/32 = 72，72 % 32 = 8 ≠ 0）—— 注意 **C 是允许 32 的**；
>    同理 C 允许 16、被 B 杀掉（2304/16 = 144，144 % 32 = 16 ≠ 0）。**B ∩ C = {1,2,4,8}。**

**【已作废】** ~~**两种都超过本集群每卡 31.86 GiB。**~~ 数字本身没错、必须保留：TP=8 时全量在 HBM 要
59.41 GiB/卡、engram 移出后仍要 35.76 GiB/卡，两种都超过本集群每卡 31.86 GiB；错的是把它当成唯一的出路。
**【已作废】** ~~关键点在于：**加节点没用** —— TP 不能超过 8，所以 4 节点 × 8 卡 ≠ TP32，权重只能摊到 8 张卡上。~~
**更正**：加节点**有用** —— 补丁后 TP 不再被约束 A 封顶，3 节点 × 8 卡 = **TP24**，权重摊成 **19.80 GiB/卡**，
低于每卡 31.86 GiB。TP=32 依然不行，但原因只剩约束 B（2304/32 = 72，72 % 32 = 8 ≠ 0），不是「TP 不能超过 8」。
**【本段的「更正」已作废 · 2026-09-13 晚，见上方二次更正块】**

### 【旧】修正后的「至少多少显存」（原文保留；live 版已移到上方）

**【已作废】** ~~**本集群的 8×32GB（RTX PRO 4500）无论用几个节点都跑不了**，缺的不是总量而是每卡容量。~~
**更正**：这句只在「TP 被封顶到 8」时成立 —— 那正是补丁打开约束 A 之前的情形。补丁后
**3 节点 × 8 卡 = TP24** 把这个形状重新变成可行解：19.80 GiB/卡 对 31.86 GiB/卡。
但上面两条下限本身**不变**（它们说的是**单节点 8 卡**那条路：每卡 ≥ 59.41 GiB，或 engram 移出后 ≥ 35.76 GiB/卡），
单节点 8×32GB 依然装不下。**能不能真正服务仍未验证**（见文首更正块）。
**【上面这段「更正」已作废 · 2026-09-13 晚】**：封顶 TP 的**不是约束 A**（补丁管不着约束 C），
所以「TP ≤ 8」不是补丁前的旧情形，而是**永久几何**。「本集群跑不了」原判由此**重新成立**；
当时那句「能不能真正服务仍未验证」也不再需要 —— **服务路径根本走不到 HTTP**（见 ★ 更正块 #2）。

**【已作废】** ~~这正好回到 SGLang cookbook 的 `supportedHardware`（H200 / B200 / B300 / GB300 / MI350X）——
它在「已验证硬件」里不写 SM120 不是保守，是这套几何约束在 32GB 消费级卡上真的过不去。~~
**更正**：这里的因果说不过去 —— 约束 A 与卡型无关（它是 SGLang GPU 路径的缺口，补丁后 TP=24 在本集群已能构造模型），
所以它解释不了 cookbook 为什么不列 SM120；**cookbook 排除 SM120 的真实原因本轮没有验证**。
能确定的只有 §5 最后一条仍然成立：`supportedHardware` 不含本集群的 SM120，
且 SM120 相关的 open bug 还在 —— **「TP 几何算得通」不等于「SM120 上跑得起来、跑得好」，这一条没有被补丁解决**。

**【二次更正 · 2026-09-13 晚】** 上面这段「更正」的**方向仍成立，但有一句引用的前提没了**：
它说「补丁后 TP=24 在本集群已能构造模型」—— **这句已被 ★ 更正块 #2 推翻**（约束 C 下 TP=24 连 attention 层都建不起来）。
修正后：约束 A 与 C 都与卡型无关（A 是 SGLang GPU 路径上可补的缺口，C 是模型的 `wq_b` = 2^15），
所以它们都解释不了 cookbook 为什么不列 SM120；**cookbook 排除 SM120 的真实原因本轮仍然没有验证**。
能确定的还是 §5 最后一条：`supportedHardware` 不含本集群的 SM120，且 SM120 相关的 open bug 还在 ——
**「几何算得通」不等于「SM120 上跑得起来、跑得好」；何况现在几何也没算通。**
