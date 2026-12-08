# HANDOFF — DeepSeek-V4.1-Flash 部署（2026-09-13 暂停时落盘；21:47 头条修正）

## ★★ 第五 session 接手记录（2026-09-14 18:4x）—— 权重下完；起服链撞上 64Gi 内存墙

> **先读这一节。** 第四 session 的三选一决策**已定为路径①（hadoop6 直连）并已执行完毕**。

### A. 一句话现状
* **权重 89/89 全部就位**（48/48 分片 + 41 个支撑文件），判据行 `V41F_DOWNLOAD PASS files=89/89 bad=[]`，
  unit `Result=success ExecMainStatus=0`；`model-00048` 的整文件 sha256 由**独立第三方重算**并与 hub manifest
  逐字一致（`976330f4…4520ed`）。**下载任务已结束，不要再下。**
* **起服链卡在 engram 宿主表**：两次 4 pod × 6 卡彩排都到不了 `ALL_READY`，根因是
  **pod 内存上限 64Gi 装不下 47.3 GiB/pod 的宿主表**（实测 `OOMKilled exit=137`）。
  证据与复盘：`results/dummy-rehearsal-20260914T184025/README.md`。

### B. 本 session 做完的事（都有证据）
1. **新写 `--direct` 模式**（`tools/orchestrate_v41f_download.py`）：本地取清单（**显式忽略代理**——
   「hadoop6 够不到 ModelScope」这条前提本身是错的）+ 线程池 Range + `.direct-resume` 续传标记
   + 共享限速器（**先计费再读取**）+ 整文件 sha256 通过才 rename；`tools/orchestrator_supervisor.sh`
   加 `DIRECT=1` 接线。
2. **真实剩余载荷是 40,615,303,055 B = 37.83 GiB，不是第四 session 写的「≈29.1 GiB」**
   （29.1 是减掉了 astrill 已暂存的 8.75 GiB 之后的数；而直连模式下那部分要靠 LAN 回收）。
3. **astrill 已暂存前缀回收**：从 `seg4.part` 的**无洞前缀**经 LAN 取回 **8,388,608,000 B（7.8125 GiB）**。
   ⚠ journal 是完成**集合**不是顺序：seg4 有 140 chunk = 8.75 GiB，但连续前缀只有 **125 chunk**。
4. **实测**：直连段 8.50 MB/s = **68.0 Mbps**（限速器全程是约束，外网线 ≤80 Mbps 口径满足），
   全程 **1.05 h**（第四 session 预估 1.3–1.6 h）。剩余 19 个小文件走了直连路径并逐个 sha256 通过。
5. **离线自测 `tools/selftest_direct_v41f.py`（T1..T7，30 条断言全绿）**：用 127.0.0.1 的假 hub
   （manifest + Range 对象，形状同 ModelScope）跑真实代码，覆盖 正常/续传/SIGKILL 中途/坏字节/
   越界尾部/超尺寸 `.incoming`/零字节 blob，**不花外网预算**。真缺陷见 C。
6. `preflight_v41f.sh` **PASS（0 blocking）**：48/48 分片、四台各 ≥6 空卡、节点本地盘 0 权重
   （阳性对照 `48 shards visible`）、GPU quota 24 全空、3FS 四台可读、live CM == 仓。

### C. 本 session 修掉的真缺陷（对抗性审查 + 自测抓出来的）
1. **零字节 manifest 条目会让 `--direct` 崩溃并进入永久重启环**（`direct_publish` 失败分支 open 一个
   从未创建的路径；supervisor 对 rc≠0 无限重启）。staged 路径本来就有这个守卫。已修 + 加 T7 回归。
2. **超尺寸 `.incoming` 的处理顺序错**：`reuse_astrill_prefix` 在 `direct_fetch` 之前跑，所以
   「larger than the manifest size; discarding」在生产调用序上**永不可达**；而真触发时（`--no-reuse-astrill`）
   会把 marker 担保的前缀一起删掉（00048 上就是 60.9 GB）。已集中进 `direct_resume_point`。
3. **`.direct-resume` 标记从未被删除**（`dest_path + "/.direct-resume"` 拼成了子路径，`os.remove` 恒 ENOENT）。
4. 文档精度：无洞前缀是 125 chunk = **7.8125 GiB**，原文误写 8.0 GiB。

### D. ★ 现在卡在哪、需要什么决策
彩排日志逐字：`shard precondition ok: 48/48 present` → 宿主表 47.3 GiB/pod 开始建 → 停住。
* **`PIN=1`（镜像默认）**：`cudaHostRegister` 锁住 7.88 GiB/rank，cgroup 顶到 64Gi 时内核在直接回收里
  **静默卡死**——实测：`read_bytes` 36 MB（25 分钟）、0 个 checkpoint fd、102 线程全在
  `futex_do_wait`/`ep_poll`、约 0.2 core、无报错无重启、leader 与 worker 停在**不同阶段**
  （leader 在宿主表，worker 连 `Load weight begin` 都没到）。
* **`PIN=0`（本 session 的判别实验）**：同样压力变成**响亮的 OOMKill**（`exit=137`，四台 pod 都中），
  这才把根因定下来。
* **本 session 已按用户决定（①+②）动了生产形状**：`manifests/03-serving-lws.yaml` 与
  `manifests/17-dummy-rehearsal-4x6.yaml` 的 pod 内存 **64Gi → 70Gi**、memory-backed `dshm`
  **32Gi → 16Gi**。
* ★ **硬约束（本 session 新查到的）**：namespace 有 **ResourceQuota `v41f-capacity` = 280Gi memory
  / 256 CPU / 24 GPU**，所以 4 个 pod 的**内存上限天花板就是 70Gi/个**。我先试 96Gi 时 pod 根本
  创建不出来（`exceeded quota ... limited: limits.memory=280Gi`），只有 2/4 个 pod 起来、整组 Pending。
  **想超过 70Gi 就必须先抬这个 quota**——那是集群层面的事，不是本仓能改的。
* **70Gi + `PIN=1` 的实测结果**：整组能排上、**不再 OOMKilled**（restarts=0），但又回到**静默卡住**
  （leader 停在 tokenizer 之后、worker 1/1，几分钟无输出）。所以「抬内存」单独不够。
* ★ **下个 session 的第一步（本 session 没来得及做，理由见下）**：跑 **70Gi + `SGLANG_DSV41_ENGRAM_HOST_TABLE_PIN=0`**
  的组合——这是两次判别实验的唯一交集（64Gi+PIN=0 会 OOM，70Gi+PIN=1 会卡）。做法：
  用 `/tmp/v41f-edit/pin_inject.py on` 给 manifest 17 注入 PIN=0 → 启动彩排 →
  **必须轮询等 `/tmp/v41f-rehearsal.*.yaml` 渲染出来并确认里面有 `ENGRAM_HOST_TABLE_PIN`** 再 `off` 还原
  （本 session 有一次踩坑：上一次的 gang 还在 Terminating，`pick_nodes` 等了 45 s 以上，
  渲染发生在我还原**之后** ⇒ 那一次跑的还是 PIN=1，白跑）。
  ⚠️ manifest 17 渲染出来的正常大小是 **8342 B**；带 PIN 注入是 **8494 B** —— 用大小就能立刻判断。
* 顺带：`manifests/14`、`15` 两个历史彩排清单仍是 64Gi/32Gi，**故意没改**（它们不是当前形状）。
### D2. ★★ 内存上限不是可调参数：四个数据点落在一条直线上（2026-09-14 20:05–20:14 实测）

> **【已作废 · 2026-09-14 20:3x 见 D3】** 本节把「每 rank 用量≈上限/6×0.97」读成了
> 「分配按 cgroup 上限自适应」——**这个机制是错的**，D3 里有实测反证。本节保留作审计痕迹，
> 但**不要再据此认为「抬内存永远没用」**：结论要按 D3 读。

按用户决定 ①+② 抬高内存后，我又做了四次递增实验，结论**推翻了「抬内存就能过」**：

| pod 内存上限 | 结果 | 每 rank anon-rss（内核 cgroup OOM 报告） |
|---|---|---|
| 64Gi | OOMKilled exit=137 | 11.8 GiB × 6 |
| 70Gi | OOMKilled exit=137 | 11.2 GiB × 6 |
| 88Gi | OOMKilled exit=137 | 14.25 GiB × 6 |
| 100Gi（接近节点上限） | OOMKilled exit=137 | 16.2 GiB × 6 |

每 rank 用量都≈ **上限/6 × 0.97**，**线性**；而且每次都死在**同一个启动阶段**
（`multimem all-gather disabled` / `server_args` 一带），**没有任何 python 层报错**，是纯 cgroup OOM
（`constraint=CONSTRAINT_MEMCG`）。

⇒ engram 宿主表那条路径的宿主内存分配**是按 cgroup 上限自适应的**，不是固定需求：抬到多少就用掉
多少的 ~97%，然后照样被杀。**「抬 pod 内存上限」是移动靶，走不通。** 物理上也快到头了：每节点
allocatable 只有 **117.5 GiB**，而 `manifests/00-namespace.yaml` 的注释里早就写着 host RAM 那条路
「pins 94.42 GiB per node out of 117.50 GiB allocatable -- too tight to be a baseline」。

**订正我上一轮写的两件事**（都已作废）：
* quota **不是**「集群层面不能改」——`v41f-capacity` 就定义在**本仓** `manifests/00-namespace.yaml:58-74`，
  且其注释仍是按**旧的 3 节点 × 8 卡形状**写的，形状改成 4×6 后从没重算过。验证过程中我确实把它
  抬到过 360Gi/420Gi 并 apply 成功（随后已还原到 280Gi）。
* 「70Gi + PIN=1 不再 OOMKilled」是**错的**：那次只是卡住、还没走到分配高峰。
* `SGLANG_DSV41_ENGRAM_HOST_TABLE_PIN=0` 只是把 PIN=1 的**静默卡死**变成**响亮的 OOM**，不解决根因。

**所以下个 session 的方向不是调内存**，而是二选一：
1. **上游修**：让宿主表按模型真实行数（`num_embeddings` / `self.rows`）算大小，而不是跟着 cgroup
   上限走——这是镜像里 `sglang/srt/layers/engram.py` 的行为，要问 SGLang 侧或改镜像；
2. **换形状**：engram 回 HBM（24 rank 下实测 OOM：`Tried to allocate 7.63 GiB`、只剩 6.59 GiB），
   或改并行度让每 pod 的宿主要求变小。注意 `private` 与 `shared` 两种 layout 的**总量相同**
   （private 是每 rank 存自己那份、shared 是整表一份），**换 layout 不省内存**。

### D3. ★★ 订正 D2：不是「自适应」，是「RSS 在 OOM 时刻恒等于上限」这个同义反复（2026-09-14 20:3x）

D2 我写了「宿主表用量随 cgroup 上限线性走 ⇒ 抬内存是移动靶」。**这个机制站不住**，反证来自镜像源码本身：

* 我把镜像里的 `sglang/srt/layers/engram.py`（本地副本 `/tmp/dsv41-img/srt/layers/engram.py`）逐条查过：
  `grep -n "MemAvailable\|virtual_memory\|psutil\|mem_get_info\|available\|sysconf\|SC_PHYS\|/proc/meminfo"`
  **零命中**。宿主表尺寸是 `n = num_embeddings if shared else self.rows`（按**模型行数**算），
  `w_bytes + s_bytes`——**是个固定值 7.88 GiB/rank**，与可用内存无关。
* 那「线性」从哪来？**是个同义反复**：被 cgroup OOM 杀掉的那一刻，进程 RSS 必然≈上限
  （它就是因为把 cgroup 撑满才被杀的）。我用「OOM 时刻的 RSS」当需求量，等于用结果反推结果——
  上限是多少它就读出多少，**无论真实需求是多少**。四个点当然成一条直线。
* 真正的证据方向相反：**上限越高，它走得越远**。70Gi 那几次的 tail 停在
  `multimem all-gather disabled`；88Gi/100Gi 的 tail 已经到 `server_args={...}` 与
  `No chat template found, defaulting to 'string' content format`（更晚的阶段）。所以
  **抬上限是有用的，只是没抬够**。

**正确的结论**（这才是下个 session 该据以决策的）：

1. pod 的**真实宿主需求 > 100 GiB**（试过的最大上限就是 100Gi，仍然 OOM），而其中宿主表只占
   47.3 GiB/pod ⇒ **非 engram 的宿主开销约 53 GiB/pod**（6 个 rank，约 8.8 GiB/rank）。
   这个开销**不在 engram.py 里**，是 SGLang/torch/CUDA context 的正常 host footprint，需要另外定位。
2. 每节点 **allocatable 只有 117.5 GiB** ⇒ 100Gi 之上只剩 ~17 GiB 可试。
   **形状已经贴在节点容量边缘**——这正是 `manifests/00-namespace.yaml` 注释里早就写下的那句
   「host RAM ... pins 94.42 GiB per node out of 117.50 GiB allocatable -- too tight to be a baseline」。
3. 所以路径不是「去上游找自适应 bug」（**不存在**，别去找），而是二选一：
   * **砍宿主开销**：定位那 ~53 GiB/pod 是什么（per-rank 的 CUDA context / 权重 staging / torch
     CPU 分配器），能砍就有救——这需要 profiling，本 session 没做；
   * **改形状**：让每 pod 的宿主要求降到 100 GiB 以下（减少每 pod 的 rank 数、或换节点内存更大的机器）。
     注意 `private` 与 `shared` 两种 layout 总量相同，**换 layout 不省内存**。

### D4. ★★ 结论（2026-09-14 20:2x 实测）：这个形状装不进这些节点

> **【已作废 · 见 D5】** 本节结论「装不进这些节点」是**错的**：它建立在用 `LOAD_FORMAT=dummy` 跑的彩排上，而 dummy 装载路径本身有一个**彩排独有的**宿主内存膨胀。
> 保留作审计痕迹，但**不要据此认为形状不成立**。

D2/D3 之后我又试了**节点还能排上的最大上限 104Gi**（每节点 allocatable 只有 117.5 GiB，
再高就排不下），**仍然 `OOMKilled exit=137`**。

到此为止试过的**全部**上限：**64 / 70 / 88 / 100 / 104 GiB —— 无一例外 OOMKilled**，
而且**每一次都死在宿主表填充完成之前**：`finish_load` 那句会打印实测占用与巨页比例的日志
（`engram host table <label>: layout=..., X MiB resident, Y MiB in huge pages (Z%)`）
在**所有**运行里**一次都没出现过**（`grep -h "engram host table" results/ /tmp/v41f-rehearse-*.log`
只剩 "dropped the page cache" 那一句）。

⇒ **这个形状下 24 个 rank 的宿主内存需求 > 104 GiB/pod**，而每节点只有 117.5 GiB allocatable。
4 个 pod 就是 4 个节点，集群一共只有 32 张卡（4 节点 × 8），**没有更多节点可加**。

**这回到了第一个 session 的结论：本集群服务不了这个模型。** dp-attention 当年打开了算力侧的
约束 C，但**宿主内存这条墙没有被打开**：engram 回 HBM 在 24 rank 下实测 OOM
（`Tried to allocate 7.63 GiB`、只剩 6.59 GiB），放宿主又要 >104 GiB/pod。

**本 session 顺手否掉的两个错误假设**（省得下个 session 再走一遍）：
1. ✗「宿主表分配按 cgroup 上限自适应」——镜像源码里没有任何 available-memory 取用
   （`grep MemAvailable|virtual_memory|psutil|mem_get_info|sysconf|/proc/meminfo` 零命中），
   表尺寸按模型行数是固定值；「四个点成直线」是「OOM 时刻 RSS 恒等于上限」的同义反复（见 D3）。
2. ✗「MADV_COLLAPSE 折叠巨页造成瞬时 2×」——`_collapse()` 只在 `finish_load` 里调用，
   而 finish_load 的日志一次都没打出来 ⇒ **它根本没跑到**；THP 策略也查过：四台都是
   `enabled=[madvise] shmem_enabled=[never] defrag=[madvise]`，与设计预期一致，不是配置问题。

**还剩的方向**（都不是本 session 能收口的）：
* 砍掉那 >56 GiB/pod 的非 engram 宿主开销（需要真做 memory profiling）；
* 或承认形状不成立，回到 §6 早就写下的退路：**8×80GB / TP=8 那台机器**（59.41 GiB/卡，475 GiB 权重直接可用）。

### D5. ★★★ 订正 D2/D3/D4：卡点**不是**容量墙，是彩排自己的 `LOAD_FORMAT=dummy`（2026-09-14 21:5x 实测+源码核实）

用户转述负责 v4.1f 推理的专家的话：「v41f 一共 280GB，3 台 h3c 内存一共 384GB 肯定够了，为什么装不下？」
**专家是对的，我错了。** 我按用户要求做了真 profiling，根因如下。

**1. cgroup 实测（这是决定了方向的数据）**：对彩排 pod 的 cgroup 每 2 秒采 `memory.stat`：
* `file`（页缓存）全程只有 **0.2–2.6 GiB** ⇒ **不是页缓存**；
* `anon` 是主体，其中 `anon_thp = 47.2 GiB`，**与设计值 47.3 GiB/pod 差 0.011%** ⇒ 宿主表本身
  完全按设计分配、且确实拿到了巨页；
* 尖峰：`anon` 在 **<20 秒内从 7.1 GiB 跳到 71.3 GiB**，随后容器立刻重启；
* 逐映射归因：每个 rank 在那两张巨页表 VMA 之外，**多出一个 7.630 GiB 的非巨页 anon VMA**
  （正好等于一个 16000257×256 张量按 fp16 算的大小），四台节点同步出现。

**2. 源码坐实（我亲自看过）**：`srt/model_loader/weight_utils.py:1675-1680`
```python
if torch.finfo(param.dtype).bits < 16:
    # uniform_ doesn't support < 16-bit datatypes (FP8)
    dtype = param.data.dtype
    tmp_param = param.data.to(torch.float16)      # ← 每个 fp8 参数一份 fp16 临时量
    tmp_param = tmp_param.uniform_(low, high, generator=generator).to(dtype)
    param.data.copy_(tmp_param)
```
而 `initialize_dummy_weights` **只被 dummy 路径调用**（`srt/model_loader/loader.py:1604`）。

**3. 关键事实**：`manifests/03-serving-lws.yaml`（**生产**清单）**根本没有 `LOAD_FORMAT` 这个 env**
（`grep -n LOAD_FORMAT` 零命中）⇒ 走 entrypoint 默认的**真装载**，**不会有这些 fp16 临时量**。
而 `manifests/17-dummy-rehearsal-4x6.yaml` 显式写了 `LOAD_FORMAT: dummy`。

⇒ **那个把 pod 撑过 104 GiB 的 ~46 GiB/pod（6 rank × 7.63 GiB）是彩排独有的**，生产路径没有。
**D2/D3/D4 那条「形状装不进这些节点」的结论因此作废。**

**4. 与专家口径的对账**：表共 188.8 GiB / 24 rank（每节点 47.2 GiB）；扣掉 dummy 独有的临时量后，
实测平台期约 **57 GiB/pod**（47.2 表 + ~9.5 其它）⇒ 全集群约 **228 GiB**，与专家说的 280GB 同量级，
**装得进 384GB**。真正的约束是**单节点/单 pod**，不是聚合值——专家没算错，只是没算到「表要落宿主」这一项。

**5. 下一步（下个 session 从这里做）**：彩排用 dummy 是因为当时权重还没下完；**现在权重已经 89/89 齐了**，
所以 dummy 这条预检路径既不再必要、又不可信（它的内存画像比生产高）。
* 要么把彩排改成真装载跑一次；
* 要么直接走 `deploy_v41f.sh --go`（生产本来就是真装载）。注意 gate 2.5 要求「新鲜的 ALL_READY 裁决」，
  而 dummy 彩排已经证不出 ALL_READY 了 ⇒ 用文档里既有的逃生阀 `ALLOW_STALE_REHEARSAL=1`，
  理由写清：**dummy 彩排的内存画像不代表生产**。
* pod 内存保持已提交的 **70Gi**（4×70=280=整个 `v41f-capacity` quota，正好用满）；
  按实测 ~57 GiB/pod 有 ~13 GiB 余量。
* **尚未实测的风险**：真实装载路径没跑过。`weight_utils.py:1235` 提到 `enable_multithread_load`
  时峰值 CPU RAM ≈ (max_workers+2) × 分片大小，这条要在真装载时盯。

### D6. ★★★ 真装载跑到了最后一步：卡点是**镜像里 SGLang ↔ deep_gemm 的 API 不匹配**（2026-09-14 22:4x 实测）

D5 之后照做真装载，`deploy_v41f.sh --go` 成功（`DEPLOY_APPLIED service=v41f-flash-openai`），
并且**走到了此前从未到过的地方**：权重 64 秒装完
（`Load weight end. elapsed=64.10 s, type=DeepseekV4ForCausalLM, quant=fp8, avail mem=14.45 GB`，
48 分片多线程 1.19 it/s）→ fp8 dequant 流式转换 → kernel autotune（`AutoTuner: Tuning
trtllm::fused_moe::gemm1 10/10`）。**内存不再是问题**：pod 在 70Gi/80Gi 下都稳定跑。

**但整组每 ~4 分钟被拆一次。** 关键证据不是 leader，而是这条事件：
```
Normal RecreateGroup leaderworkerset/v41f-flash-serving
       Worker pod v41f-flash-serving-0-1 failed,
       deleted leader pod v41f-flash-serving-0 to recreate group 0
```
⇒ **失败的是 worker `-0-1`**，`RecreateGroupOnPodRestart` 于是把整个组（包括完全健康的 leader）
删掉重建。**leader 日志一路漂亮是因为它真的没事**——前几轮我盯错了 pod。

worker 的死因（`kubectl logs v41f-flash-serving-0-1`）是一次**真实前向**里的 TypeError：
```
deepseek_v4.py:1604 _forward_prepare
 → deepseek_v4_backend.py:2772 forward_low_ratio_sources
 → deepseek_v4_backend.py:3107 _low_ratio_index_topk
 → deepseek_v4_backend.py:3394 _low_ratio_index_topk_decode
 → deepseek_v4_backend.py:239  _fp4_paged_mqa_logits
 → deep_gemm/__init__.py:216 fp8_fp4_paged_mqa_logits(...)
TypeError: Mismatched type on argument #6 when calling:
  fp8_fp4_paged_mqa_logits(0: DLTensor*, 1: Optional<DLTensor*>, ...)
```
实参表是 `(q, q_sf, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len,
clean_logits, logits_dtype_str, indices)`，**#6 = `schedule_meta`**。

⇒ **这不是资源问题，是镜像里 SGLang 的 dsv4 backend 与 bundled `deep_gemm` 之间的签名/版本不匹配。**

**顺带记两条环境事实**（影响以后所有判断）：
* 这些节点**是共享的**：h3c0/h3c1/h3c2 上跑着 `threefs-smoke` 的 gpu-fe-worker/scaler/gateway，
  以及 volcano 自身；22:27 那次内核 cgroup OOM 杀的是 **UID 1002 的 `cc1plus`/`cudafe++`**（别人在编 CUDA），
  **不是我们**。
* leader 只有 `readinessProbe`（failureThreshold 6 / period 10s），**没有 liveness、没有 startupProbe**
  ⇒ 探针不会杀容器，这条已排除。

**现场处置（2026-09-14 22:46）**：这个循环每 ~4 分钟跑一轮（`RecreateGroup` 事件已累计 4 次），
**不可能自愈**（故障在镜像里），却一直占着 24 张卡，而这些节点是**共享的** ⇒ 我已
`delete leaderworkerset v41f-flash-serving` + `delete podgroup` 把组停掉、释放 GPU。
恢复只需 `sudo -n -u infra env ALLOW_STALE_REHEARSAL=1 bash tools/deploy_v41f.sh --go`
（清单已是 80Gi；实测装载只要 64 秒，重建很便宜）。

⚠️ **一个取证坑**：那个 `Mismatched type` 的**完整签名我没抓到**——组被重建时旧 pod 的日志一起没了，
`--tail` 也追不回来。错误文本本身会打印 `fp8_fp4_paged_mqa_logits(0: DLTensor*, 1: Optional<DLTensor*>, ...)`
的**全部参数类型**（这才是判断 #6 该是什么类型的关键）。下个 session 用这两招之一拿：
1. 组在跑时**高频轮询**（每 5-10 秒一次）`kubectl logs <worker> --tail=400 | grep -A4 "Mismatched type"`，
   不要只看一次；
2. 或者更稳：在 leader pod 里直接 `import deep_gemm` 并**用与 `deepseek_v4_backend.py:239` 相同的实参**
   调一次，让它在你的终端里抛出完整错误（不依赖抢日志）。
   已知事实：`deep_gemm` 版本 **0.1.7**，`_C` 是 `tvm_ffi` 的 `ffi.Module`，
   `_C.fp8_fp4_paged_mqa_logits` 是 `ffi.Function`（**没有 `.schema` 属性**，所以拿不到注册签名，
   只能靠错误文本或读 C++ 源码）。

**下个 session 的第一步**（按顺序）：
1. 读镜像里 `deep_gemm` 的 `fp8_fp4_paged_mqa_logits` 真实签名，与
   `deepseek_v4_backend.py:239` 的调用逐参对齐，确认 `schedule_meta` 该是什么类型/怎么构造；
2. 看有没有旋钮绕开这条路径（`_low_ratio_index_topk_decode` 是不是某个 attention backend / flag 才走）；
3. 都不行就报上游（SGLang dsv4 backend ↔ deep_gemm 版本配套问题）。

### D7. 旋钮生效了（TypeError 已消失），但组仍在被重建——这次是**静默**的（2026-09-14 23:3x 实测）

**好消息（已实测确认）**：钉上 `SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=0` 后，
worker/leader 日志里 `Mismatched type` **0 次**，且整组存活时间从 ~4 分钟拉长到 ~5 分钟。
D6 那个"首个前向必崩"的问题**解决了**。

**但仍未 Ready**：`/health` 一直 connection refused，leader `0/1`，组仍被周期性重建。
最新事件：
```
Normal RecreateGroup ... Worker pod v41f-flash-serving-0-2 failed,
                          deleted leader pod v41f-flash-serving-0 to recreate group 0
```
注意**失败的 worker 换了**（之前是 `-0-1`，这次是 `-0-2`）。

**这次的难点：失败是静默的。** leader 与 worker 的日志里**没有任何 error/traceback/assert**
（`grep -icE "error|traceback|assert"` 命中的全是 NCCL 的 deprecated 警告）。
⇒ 日志层面看不到死因。

**取证坑（下个 session 一定要先解决这个，否则会一直抓不到）**：
`RecreateGroup` 会**删掉 pod**，日志随之消失，所以事后 `kubectl logs` / `--previous` 都拿不到。
推荐做法（按代价排序）：
1. **高频轮询**（每 5-10 秒）同时抓三样：`kubectl get pod -o jsonpath` 的
   `lastState.terminated.{reason,exitCode}`、`kubectl get events`、以及节点
   `dmesg -T | grep "Memory cgroup out of memory"`。三者任一都能定死死因；
2. 或者**先让组不要被自动重建**（例如把 LWS 的 restartPolicy 临时改掉 / 直接用一个裸 Pod 复现），
   这样 pod 不会被删、日志能留住；
3. 怀疑方向：**宿主内存**（pod 上限 80Gi，而真装载实测已到 ~70Gi）——如果是 cgroup OOM，
   第 1 条的 dmesg 会直接给出 `anon-rss` 与 `constraint=CONSTRAINT_MEMCG`。

**现场处置**：这个循环不可能自愈，却占着 24 张卡（共享节点）⇒ 我又把组停了、释放 GPU。
恢复：`sudo -n -u infra env ALLOW_STALE_REHEARSAL=1 bash tools/deploy_v41f.sh --go`（清单已是 80Gi + TORCH=0）。

**还没试的旋钮**：`SGLANG_OPT_USE_TILELANG_INDEXER`（hook 与 TORCH 一起设的那一对里的另一个）、
`--enable-deepseek-v4-fp4-indexer`。含上游修复的提交（sglang#38970，dsv4.1 tip `5d42bf1f`）是 P1。

### D8. ★★★ 抓到真死因了（2026-09-14 23:5x）：不是内存，是 **sm120 sparse-MLA prefill kernel 不支持这个配置**

**先说取证方法（前面几轮一直抓不到，就卡在这里）**：`RecreateGroup` 会删 pod、日志随之消失，
所以事后 `logs` / `--previous` 全无效。本轮用**每 2 秒轮询 `kubectl logs --tail=150` 并保留最后一份非空输出**
才拿到 traceback（100 次循环里第 87 次命中）。**以后照这个办法做。**

**两个先前判断都被推翻**：
* **不是内存**：四个容器的 `lastState` 全是 **`Error/1`**（不是 `OOMKilled`/137），
  且节点 cgroup-OOM 计数全程不变（194/202/224/180，基线就是这些）。
* 所以 D7 里"静默失败、怀疑宿主内存"的猜测**不成立**——它有异常，只是被 pod 删除吞掉了。

**真死因**（worker，`init_all_cuda_graphs` 阶段的 dummy prefill）：
```
RuntimeError: Check failed: (ok) is false: Unsupported sparse-MLA prefill configuration:
  model=DSV4 num_heads=8 topk=128 page_block_size=64 topk_extra=512 extra_page_block_size=128
  at /workspace/csrc/sparse_mla_sm120.cu:271
     flashinfer::sparse_mla_sm120::SparseMlaSm120PagedAttention(...)
  via __tvm_ffi_sparse_mla_sm120_paged_attention
```
调用链：`scheduler.py:5680 → :562 → :1094 init_model_worker → :1077 init_all_cuda_graphs
→ tp_worker.py:443 → model_runner.py:1083`。

⇒ **这个 dev 镜像里编译好的 sm120 sparse-MLA prefill kernel 不接受本模型的这组参数**
（num_heads=8 / topk=128 / page_block_size=64 / topk_extra=512 / extra_page_block_size=128）。
这是 **kernel 级限制**，不是配置或内存问题。（`/workspace/csrc/sparse_mla_sm120.cu` **不在容器里**，
只有编译进去的路径字符串，所以读不到它的 `ok` 判据。）

**同时确认 D7 的修复是有效的**：`TORCH=0` 之后 `Mismatched type` 再没出现过——
所以现在是**换了一道墙**，不是回退。

**下一步（按顺序）**：
1. 查这五个参数里哪一个不被支持、以及**哪个是可配的**。`page_block_size=64` 值得先追：
   entrypoint 设的是 page_size=256，64 是从哪来的？`topk=128` / `topk_extra=512` 来自模型 config 还是 flag？
2. 试 `--disable-cuda-graph`：如果只是 graph capture 用的 dummy prefill 触发，关掉它能把失败推迟到真实 prefill，
   那也不能算解决，但能确认触发点与真实 prefill 是否同一组参数。
3. 另一个 hook 旋钮 `SGLANG_OPT_USE_TILELANG_INDEXER`（与 TORCH 成对的那个）还没试。
4. 都不行就是镜像对新模型/新卡支持不全 ⇒ 报上游或换含修复的更新提交（P1 仍是 sglang#38970 那条线）。

**现场**：又停组释放了 24 卡（循环不可能自愈）。恢复：`ALLOW_STALE_REHEARSAL=1 bash tools/deploy_v41f.sh --go`。

### D9. ★★★ 结论：这个 kernel 限制**没有配置出路**（2026-09-14 23:5x 源码追证）

D8 那个 `Unsupported sparse-MLA prefill configuration` 到底能不能用配置绕开？**不能。** 逐条追证：

**调用方与参数来源**（本模型 `attention_backend=dsv4`，`model_overrides/deepseek_v4.py:29`）：
真调用点是 `srt/layers/attention/deepseek_v4_backend.py:3807 flash_mla_with_kvcache_sm120`
（`:3790` 的 `is_sm120` 分支；`:3762` 把 sparse prefill 明确排除在 sm120 之外）。
* `num_heads=8` = `layer.tp_q_head_num` = 64 / attn_tp 8（`:3800`）
* `topk=128` = **硬编码** `SWA_WINDOW`（`:130`）
* `topk_extra=512` = hf config 的 `index_topk` / `C4_TOPK`（`:131`、`:1137-1138`）
* `extra_page_block_size=128` = `compress_kv_pool.page_size` = `page_size // ratio` = 256//2（`:3714` + `deepseek_v4_memory_pool.py:1223,1402-1405`）
* `page_block_size=64` **未确认**——包装函数在缺失的 `sglang/kernels` 包里（全仓 0 命中）。
  它与 `--page-size`（256，且被 override 强制，`model_overrides/deepseek_v4.py:48,58`）**不是同一个量**；
  候选来源 3 个（`memory_pool.py:278` 的 `DSV41_INDEX_PAGE_SIZE=64`、`:1242` 的 `page_size//4`、
  `deepseek_v4_backend.py:132` 的 `PAGE_INDEX_ALIGNED_SIZE=64`），但不能断言是哪个。

**这四个参数没有任何 flag/env**：`topk_extra` / `extra_page_block_size` / `page_block_size` 在 server_args 与
environ 里各 0 命中，`server_args.py` 里没有 `--topk*`。可配的只有**后端选择**，
而 `--dsa-prefill/decode-backend`（`server_args.py:1775-1821`，choices 里有 `flashinfer_sparse_mla`）
本模型**够不着**（V4 不在 DSA 白名单里，`model_config.py:122-137`；`dsa_backend.py:317` 有 `assert use_dsa`），
`--dsv4-prefill-backend`（`:1793-1804`）的 choices 里也没有它。

**`--disable-cuda-graph` 是白关**：DSV4 的 prefill graph **早就被自动关闭**
（`cuda_graph_hook.py:286-289`，日志逐字有「Breakable CUDA graph is incompatible with DeepSeek-V4 ...
disabling prefill CUDA graph.」）。失败发生在**无条件构造**的 `EagerRunner`
（`cuda_graph_setup.py:178`）的 warmup → flashinfer autotune dummy（`base_runner.py:256-262`、`eager_runner.py:155`），
而那个 dummy **真的跑模型**（`base_runner.py:646,665`）。sm120 上 extend/decode 都走 `:3790→:3807`，
替代路径在 `:3762` 被排除 ⇒ **真实 prefill 必然打同一个 kernel、同一组参数**，关 graph 只是把失败换个地方发生。

**支持矩阵查不到**：镜像里没有 `sparse_mla_sm120` 的源码/.pyi/支持表（本机无 sglang/flashinfer 产物、
`docker images` 也没有），所以**只能确认"当前组合不被接受"**，查不到"kernel 支持什么"。
旁证：cookbook 的 `supportedHardware` **不含 sm120**。

⇒ **这是镜像/上游对 sm120 的支持缺口，本仓无解**（不是配置问题，也不是内存问题）。

**还没试、且唯一像旋钮的东西**：env `SGLANG_SM120_FLASHMLA_BACKEND`，默认 `"flashinfer"`
（`environ.py:996`）——但仓内**只有定义、没有任何使用者**（读取点很可能就在缺失的 `sglang/kernels` 包里）。
值得进容器 `grep -rn SGLANG_SM120_FLASHMLA_BACKEND /sgl-workspace/sglang/python/` 确认它有没有别的取值。

**分叉路口（下个 session 需要人拍板）**：
1. **vLLM plan B**——但注意：本 session 查过，vLLM 的 DSV4 支持在 main/dev 有代码
   （`vllm/models/deepseek_v41/`），**release 与 supported-models 表里没有**，且 sm120 有未关 blocker
   （#56461/#56702/#56837），只有一条 #56700 声称 PRO 6000 跑通、与之冲突 ⇒ **本集群未确证**；
   要试就先**单机单卡验 sm120**，别直接上 24 卡。
2. 找/构建一个 sm120 sparse-MLA prefill 支持该配置的 SGLang 镜像，或报上游。
3. 换机器（§6 的 8×80GB 那台，非 sm120）。

### D10. ★★★ `SGLANG_SM120_FLASHMLA_BACKEND=triton` 有效：sparse-MLA 那个报错消失了（2026-09-15 00:1x–00:2x 实测）

**先记一个我自己犯的错**：上一轮我说"测试在跑"，其实 deploy 被 preflight 挡下了——
因为我把 deploy 输出用 `| tail -3` 截断，**唯一的 FAIL 行被我自己丢掉**；
而挡住它的原因是我删掉的源码探针 pod 当时还在 Terminating，污染了 gate 0 §3「namespace 干净」。
**教训两条**：① deploy 输出必须完整落盘，不要 tail；② 删探针 pod 后要等它真正消失再 deploy。

**结果（这次真跑了）**：
* 旋钮确实到位：pod env 实测有 `SGLANG_SM120_FLASHMLA_BACKEND=triton` 与 `SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=0`；
* 10 分钟捕获窗口的判据是 **`no unsupported-config error`**；
* 我另跑了一次独立的**每 2 秒 × 75 次**紧轮询（`--tail=200` 找 Traceback/RuntimeError），**也是 0 命中**；
* ⇒ D8/D9 那道 `Unsupported sparse-MLA prefill configuration` **墙已经过去**。
  （同时说明：该 env 的 triton 分支**确实覆盖了 prefill**，我上一轮"prefill 可能无回退"的保留意见被证伪。）

**但仍未 Ready**：`/health` 一直 connection refused，`ready=0`。
当前状态（00:23:30）：4 个 pod 同一批、已稳定 **4m30s 未被重建**（00:19:00 建的，此后没再变），
日志在实时推进（`Using default W8A8 Block FP8 kernel config`，即权重装载/模型初始化阶段），
**捕获里没有任何 error/traceback**。⇒ **现在的卡点我还没定出来**：
既可能是启动本来就慢，也可能是又一个"静默"失败，本轮没抓到。

**下个 session 从这里做**：
1. **别再动 sparse-MLA / deep_gemm 那两条线了**（都已解决），盯**当前这个阶段**：
   它是稳定推进还是又被重建？判据是看 pod AGE 是否单调增长（我这轮就是靠 AGE 从 57s→4m30s 同一批，
   才确认"没有在被重建"）。若是重建，按 D8 的紧轮询办法抓；
2. 顺带注意：**h3c1 只剩 6/8 空卡**（之前 7–8，别的租户在占），恰好卡在"每台 ≥6"的门槛上、**零余量**——
   只要再被占一张，整组就排不上，deploy 会在 gate 0 §2 挂掉。这是随时可能复发的排队风险。
3. 若确认是慢：`Load weight end` 那一步实测只要 64 秒，所以**超过 ~5 分钟还停在装载期就反常**，要查。

### D11. 又推进一道墙：现在死在 **decode CUDA graph capture**（2026-09-15 00:2x 实测）

`triton` 旋钮之后的实测轨迹（leader 日志逐字）：
```
FlashInfer autotune completed.
Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' ...
Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, bs=[8,16,24,32,40,48,56,64]
Candidate indexer graph limits: [('candidate_all', 512), ('candidate_c2_all', 1024), ('candidate_unfiltered', 16384)]
```
⇒ **autotune 那次真的过了**（这正是 D8 每次必死的地方），一路走到 **decode 图捕获**。
但随后组**又被重建**（pod AGE 从 5m9s 归到 4m2s），并回到权重装载阶段 ⇒ **新的卡点在 decode CUDA graph capture 这一段或其之后**。

**这一段我还没抓到错误文本**（我的捕获窗口这次是空的），所以**不能说它是什么**。
怀疑方向（未证）：图捕获的显存/宿主内存压力——`cuda_graph_hook.py:286-289` 当初就是
因为「heavy capture-pool memory pressure」把 **prefill** 图关掉的，而 decode 图仍在按 bs 8→64 捕获。

**下个 session 从这里做**：
1. 用 D8 那套**紧轮询**（每 2 秒、`--tail=200`、保留最后一份非空）盯 `Capture target decode CUDA graph` 之后，
   把这次的错误文本拿到手——**不要再猜**；
2. 若怀疑显存：确认 `memfrac=0.80` 下的 capture pool 与 bs 上限；可试 `--cuda-graph-max-bs` 调小、
   或直接 `--disable-cuda-graph`（但注意 D9 已证 prefill 图本来就没开，关掉只影响 decode 图）；
3. 节点排队风险仍在：h3c1 曾一度只剩 6/8 空卡，恰好卡在门槛、零余量。

**现场**：又停组释放 24 卡。恢复：`ALLOW_STALE_REHEARSAL=1 bash tools/deploy_v41f.sh --go`（清单已含 TORCH=0 + triton）。

### D12. ★★★ 订正 D11 + 抓到真错误：**decode 图捕获是成功的**，死在第一次真实 prefill 的 `repeat_interleave`（2026-09-15 00:3x）

**★ 先说一个从此改变取证方式的发现**：pod 日志被 LWS 删掉后，**仍然可以在 Loki 里查到**——
promtail 把它们送到了 `http://192.168.1.30:3100`。D8 那套"每 2 秒紧轮询"不再是唯一手段，
**已删除的 pod 日志可以直接从 Loki 取**。以后抓现场先查 Loki。

**订正 D11**：我上一轮说"死在 decode CUDA graph capture"是**错的**，依据是过期的 tail。
真相是 24 个 rank 都打了 **`Capture target decode CUDA graph end. elapsed=70.9 s`** ⇒ **图捕获成功**，
4 秒之后才崩。

**真错误**（24 rank 全中，逐字）：
```
[CUDA_KERNEL_ASSERT] aten/src/ATen/native/cuda/Repeat.cu:20: compute_cuda_kernel:
  Assertion failed: `result_size == cumsum_ptr[size - 1]`:
  Invalid input! In `repeat_interleave`, the `output_size` argument (200)
  must be the same as the sum of the elements in the `repeats` tensor (193).
```
```
scheduler.py:5542 dispatch_event_loop -> :1937 event_loop_overlap -> :4181 run_batch
 -> tp_worker.py:636 forward_batch_generation -> model_runner.py:1645/1832
 -> eager_runner.py:227 _execute_extend -> deepseek_v4.py:1977 forward -> :1841 _forward_prepare
 -> deepseek_v4_backend.py:2770 forward_low_ratio_sources
 -> :2829 _low_ratio_compress -> :2996 _low_ratio_compress_torch -> :3037 _low_ratio_pair_partners
torch.AcceleratorError: CUDA error: device-side assert triggered
```
随后 `Fatal Python error: Aborted` + `Process group watchdog ... CUDA error`。

⇒ **卡点已经推进到"第一次真实 prefill/extend 前向"**，在这个 low-ratio 压缩路径里
`repeat_interleave` 的 `output_size=200` 与 `repeats` 之和 `193` **差 7**。
这是**形状/长度不一致**的真 bug，不是环境、不是内存、不是 kernel 不支持。

**已排除**：不是 OOM——4 个节点 dmesg 在 23:00 之后**零条** cgroup OOM，events 里无 `OOMKilling`；
形态是应用层 `Aborted`（SIGABRT 类）。`lastState` 的 exitCode 没观测到（pod 已删），**不要编**。

**下个 session 从这里做**：
1. **不要**去调 `--cuda-graph-max-bs` / `--disable-cuda-graph`——依据：capture 24 rank 全部
   `end elapsed≈70.9s`，崩在捕获**之后**的真实 prefill；
2. 加 **`CUDA_LAUNCH_BLOCKING=1`** 重跑定位——CUDA 错误文本自己就要求它，且当前 traceback 停在
   `:3037` 一个比较行，是**异步上报点**，真实出错位置要它才能坐实；
3. 同时读 `deepseek_v4_backend.py:3037 _low_ratio_pair_partners` 与 `:2996 _low_ratio_compress_torch`，
   搞清楚 `200` 与 `193`（差 7）这两个数各由什么决定——**差 7 很像某个 padding/topk 边界算错**；
4. ⚠️ **排队风险已实际发生**：本次 deploy 虽然 `DEPLOY_APPLIED`，但整组**全程 Pending**——
   根因是 **h3c2 被别人占了 4/8 卡**。**复现前务必先确认四台各有 ≥6 空卡**，否则白跑一轮。

**现场**：组已停、namespace 已空（本次已明确核实）。

### D13. ★★★ `repeat_interleave` 那个 200 vs 193 的根因：**padding 了 positions 却没同步 extend_seq_lens，而 eager 路径漏了一刀切片**（2026-09-15 00:4x 源码追证）

**先订正 D12 的读法**：`:3037 _low_ratio_pair_partners` **不是出错点**——该函数体里**根本没有 `repeat_interleave`**，
它只是 traceback 里最内层的**异步上报帧**（纯 elementwise + 切片赋值、无 host 同步）。

**真发起点**：`sglang/kernels/.../dsv41_sparse.py:75-77` 的 `token_req_indices`，
由 `deepseek_v4_backend.py:2752` 以 `num_tokens=positions.shape[0]` 调用。于是：
* **`200` = `positions.shape[0]`（padding 之后的 token 数）**
* **`193` = `forward_batch.extend_seq_lens` 之和（真实 token 数）**
* 按设计二者必须相等（`dsv41_sparse.py:64` 的 docstring 就写着 "req_pool_indices repeated once per token of the batch"）。

**两个数是怎么岔开的**（这是根因）：
* 193 是真实 token 数，在 padding **之前**记录（`forward_batch_info.py:862-869`）；
* 200 是 padding **之后**的 `num_tokens`——由 prefill CUDA graph 的 `MAX_LEN` 强制（`:1352-1359`）
  → `max_num_tokens`（`:1367-1368`）→ `num_tokens`（`:1374`），或由 `ceil_align(·, attn_tp_size)`（`:1318`）；
* `_pad_inputs_to_size` 把 **`positions` pad 到 200**（`:1550`），却**只把 `extend_seq_lens` pad 到 `bs` 且填 0**
  （`:1574-1585`）——**和仍然是 193**；而切回真实长度只发生在前向**之后**（`:1666-1667`）。

**★ 差 7 对上了**：`ceil_align(193, 8) = 200`，而 **attn_tp_size 正好是 8**（我们的形状 attn_tp = 24/3 = 8）。
所以这个 bug **由我们的并行度直接触发**：token 数不是 8 的倍数时，`positions` 被补齐而 `extend_seq_lens` 没有。

**这是遗漏而不是设计**：同一条链上**别处都做了这一刀**——
* `deepseek_v4.py:728-732`（BCG 包装）切了 `positions[:real_num_tokens]`；
* **但 eager 调用点 `:1841-1847` 没切**；
* 同类不一致在别处也被显式处理并写了注释：`kimi_k3.py:2525-2539`（逐字说 "pads extend batches to a multiple
  of attn_tp_size ... but the attention metadata covers only the real tokens"）、
  `flashattention_backend.py:1008-1025`（直接算 `pad_delta`）。
⇒ **必要条件**：eager + MAX_LEN/对齐 > 1 + `spec_info is None`。而**我们被迫走 eager**
（DSV4 的 prefill CUDA graph 本来就被自动关掉了，D9 已证）。

**没有旋钮**：`server_args.py` 里没有任何 `low_ratio`/`index_topk`/`C4` 项；相关的只有
`--dsv4-prefill-backend`(:1787)、`--cuda-graph-bs-prefill`(:1906)、`--cuda-graph-max-bs-prefill`(:1890)、
`--disable-prefill-cuda-graph`(:1916)。`SGLANG_DSV41_TORCH_PREFILL_INDEXER`(:1405) 只管 indexer、
**够不到 compressor 的 `:2752`**，所以不是解。

**下个 session 从这里做**：
1. 加 **`CUDA_LAUNCH_BLOCKING=1`** 复现一次确认：上报点应与发起点重合、最内层前移到
   **`dsv41_sparse.py:75`**，且 `_low_ratio_pair_partners` 帧消失。**这是对本分析的廉价阳性对照。**
2. 同时记录**每个 rank 的 `193` 与 `200`**，验证 `200 == ceil_align(193, 8)` 是否逐 rank 成立
   （若 24/24 数值完全相同，反而更支持"是 attn_tp_size=8 的对齐"而不是"某 rank token 最多"）。
3. 真正的修法是**在 eager 调用点补那一刀切片**（照 `deepseek_v4.py:728-732` 的样子），
   但它在镜像里 ⇒ 要么报上游、要么自己打个镜像。
4. ⚠️ 复现前必须先确认**四台各有 ≥6 空卡**（上一次就是全程 Pending、白跑一轮）。

### D14. ⏸ 复现被**节点占用**挡住：h3c2 只剩 5 张空卡，实验未执行（2026-09-15 00:5x）

D13 那个阳性对照（加 `CUDA_LAUNCH_BLOCKING=1` 复现、看最内层帧是否前移到 `dsv41_sparse.py:75`）
**这次没跑成**，而且**正确地没跑**——先决条件检查就挡住了：

| 节点 | 被占 GPU | 空闲 | 判定 |
|---|---|---|---|
| h3c0 | 1 | 7 | ✓ |
| h3c1 | 2 | 6 | ✓（恰好卡门槛） |
| **h3c2** | **3** | **5** | **✗ 不满足 ≥6** |
| h3c3 | 1 | 7 | ✓ |

占用 h3c2 的是**别的租户**在跑的实在活（物理交叉验证过：GPU0=11462MiB、GPU5=3258MiB，
`gpu_sample_dist.py` 已跑 13–17 分钟）：`devtest/hfai-r48-…`、`threefs-smoke/fe-pass17-engine-…`、
`fe-prod-base-…`。⇒ **6 卡 pod 必 Pending、整组 Pending**，与 D12 那次同型。
**不要擅自删别人的 pod**（那是他人特征服务）。

**★ 数空卡时的一个坑（本轮实测）**：只能累加**非终态** pod 的 `nvidia.com/gpu` 请求。
当时另有 **15 个 Succeeded pod**，若一并计入会得出「占用 18 → 空闲 -10」这种**假数**。

**所以 R20 的实验是"万事俱备、只欠节点"**：命令、env 注入位置、Loki/紧轮询抓取法、收尾还原步骤
都在 D13 与本轮记录里，**只等四台各有 ≥6 空卡**（h3c2 那三个任务结束后即可）。**不要重跑先决条件之外的步骤。**

⚠️ 另记一个反复出现的现象：这套形状要**四台同时**有 ≥6 空卡，而这些节点是共享的、
别人随时会占——**这是本方案的结构性排队风险**，不是偶发。§2.10 选 4×6 本是为了降低
"要三台各有 8 空卡"的门槛，但门槛仍在，只是从 8 降到了 6。

### D15. ★★★★ 阳性对照**通过**：D13 的分析从"假设"变成"**已验证**"（2026-09-15 01:0x 实测）

节点刚好空出来（跑前实测 7/6/7/7 空卡、namespace 空），R20 实验**这次跑成了**。

**（a）最内层帧前移，旧帧消失——逐字**：
```
File ".../deepseek_v4_backend.py", line 2752, in forward_low_ratio_sources
  req = token_req_indices(forward_batch, num_tokens=positions.shape[0])
File ".../dsv4/dsv41_sparse.py", line 75, in token_req_indices
  return torch.repeat_interleave(
```
`_low_ratio_pair_partners` **整个 run 里 0 行命中**（D12 记的 `:3037` 确实是异步上报点，不是出错点）。

**（b）支持"attn_tp_size=8 对齐"假说**：36,547 行 assert **只有一种** `200 / 193` 取值（没有第二个值）；
且 `Scheduler hit an exception` **恰好命中 DP0 TP0–TP7 这 8 个 rank**——正合 `attn_tp_size = 8`。

**（c）没有新根因**：只多了 `cudaErrorAssert` / `device-side assert triggered`（异步→同步前移，**预期效果**），
以及 scheduler 死后的二级症状 `AttributeError: 'NoneType' … server_args`。**无 OOM、无 NCCL 错、无非法访存。**

**⇒ 结论（已验证，不再是推断）**：卡点是一个**真实的形状 bug**——
`positions` 被补齐到 `attn_tp_size = 8` 的倍数（193 → 200），而 `extend_seq_lens` 没同步补齐（和仍 193）；
**eager** 调用点 `deepseek_v4_backend.py:1841-1847` 没有像 BCG 包装 `deepseek_v4.py:728-732` 那样
切一刀 `positions[:real_num_tokens]`，于是 `token_req_indices` 在 `dsv41_sparse.py:75` 用
`num_tokens = positions.shape[0] = 200` 去 `repeat_interleave` 一个和为 193 的 `repeats`，断言即炸。

**收尾已核实**：manifest 已还原（该目录 `git status`/`git diff` 均为空）、组已停（lws + podgroup 均已删）、
namespace 已空、复测空卡 **7/7/7/7 = 28**。

**下个 session 从这里做（只剩两条，都在镜像层）**：
1. **报上游**：把 D13 + D15 的证据（文件名:行号 + 断言文本 + 阳性对照结果 + `ceil_align(193,8)=200` 的推导）
   整理成 issue；这是最有价值的产出，因为**修法就在镜像里**；
2. 或**自建一个打了补丁的镜像**：在 eager 调用点照 `deepseek_v4.py:728-732` 补 `positions[:real_num_tokens]`
   （一行量级），其余不动；
3. 提醒：**排队风险仍在**——这次是运气好赶上 h3c2 空出来。下次要跑先查四台 ≥6 空卡（只数非终态 pod）。

### D16. ★★ 找到**不重建镜像**的修法：运行时 monkey-patch（设计已入库，未实施）（2026-09-15 01:1x）

因为不能重建镜像，改走**运行时注入**。设计见同目录 **`RUNTIME-PATCH-dsv4-eager-slice.md`**（完整代码 + 注入差量 + 自检 + 风险）。
要点与**对我 D13/D15 措辞的一处订正**：

* **订正**：没切片的那处 eager 调用点在 **`srt/models/deepseek_v4.py:1841-1847`**，
  **不是** `deepseek_v4_backend.py:1841-1847`（D13/D15 里我把文件名写错了；崩溃点 `:2752` 与
  发起点 `dsv41_sparse.py:75` 那两处没错）。要切到的真值是 **`num_token_non_padded_cpu`**。
* **补丁**：包一层 `forward_low_ratio_sources`，入口把 `x` / `q_lora` / `positions` **一起**切到真实长度；
  `:3193` 还有同源的第二处；其余路径透传、幂等、异常即抛（**绝不能静默跑未打补丁的版本**）。
* **注入**：`sitecustomize.py` 可行，但 **Ubuntu 自带同名文件**（所以"没设 PYTHONPATH 也能 import 成功"，
  不能拿"import 成功"当补丁生效的判据）⇒ 门必须比对一个自定义 `_TAG`。
  更稳的做法：复用**已经挂载**的 `/opt/v41f` ConfigMap，加两个 key + 一行 `PYTHONPATH` + 一个门，
  **不动 LWS**；spawn 出的 24 个 rank 都会加载。
* **自检做到**：YAML 往返解析、Python 编译、行号对齐；**真实 prefill 必须上卡才能验**。

**下一步**：把这套注入落到 `manifests/04-entrypoint-cm.yaml`（或那个 `/opt/v41f` 的 CM），
然后按 D15 的前提（四台各 ≥6 空卡）deploy 一次，判据是**不再出现 `repeat_interleave` 断言且 24 rank 走过首次 prefill**。
⚠️ 记住：`deploy` 输出完整落盘、别 `tail`；失败先查 **Loki**（`http://192.168.1.30:3100`）再谈紧轮询。

### D17. ⏹ **服务已按用户要求主动停掉**（2026-09-15 07:12）—— 让出 GPU 给别的服务

**这是一次有意的停服，不是故障。** 用户要求关闭 v41f 让出 k8s 资源。

* **停之前的状态**：4/4 Pod Ready、`restarts 0`、**已稳定运行 5小时46分**——
  也就是说 D16 那个运行时补丁**连续扛了近 6 小时**，不是"起来一下就崩"。
* **停法**（遵守既有规矩）：`delete leaderworkerset v41f-flash-serving` + `delete podgroup`
  —— **删整个组，不删单个 pod**（删 pod 会触发 RecreateGroup 整组重载）。
* **已核实资源让出**：停后 h3c0…h3c3 **每台 7 张空卡**（共 28）——我们每台占的 6 张已归还；
  服务运行期间每台只剩 1 张（那 1 张是别的租户的）。
* **特意保留、便于快速恢复**：namespace、ConfigMap `v41f-entrypoint`（**里面就是那两个补丁 key**）、
  PV/PVC `v41f-weights-3fs`、Service `v41f-flash-openai`。这些都**不占 GPU**。
* **权重没动**：3FS 上 48/48 分片原样保留。

**恢复服务只需一条命令**（前提：四台各有 ≥6 空卡）：
```
sudo -n -u infra env ALLOW_STALE_REHEARSAL=1 bash tools/deploy_v41f.sh --go
```

⚠️ **一件仍未结的事（与停服无关，别忘了）**：用户实测 `https://docs.ai4everyone.top/projects/infra`
的**索引列表里没有这两页**，而我给的开发文档 URL 返回 **404**——**那个 URL 是我自己从本地路径拼的，不可信**。
本机匿名访问该站是 **401**（连 index 都 401），所以**我无法自行核验线上**。
仓里记录过的公开地址是 **`:13001`** 主机端口，而用户走 **443**——"发布链投递到别处"是个**假设**，未验证。
**下一步需要用户给一个"已知可达"的样本 URL**（比如索引里某个已存在条目的真实地址），
据此反推真实映射规则，再判断这两页到底在不在；进而追 `publish-all.sh` 各门之后的**投递环节**。

### E. 不要重复做的
* **不要重下权重、不要重跑 `--direct`**（已 89/89 且整文件 sha256 过）。
* **不要重跑那两次彩排**（结论已定：64Gi 装不下宿主表）；证据在
  `results/dummy-rehearsal-20260914T174802/`（静默卡死那次）与
  `results/dummy-rehearsal-20260914T184025/`（PIN=0 判别实验）。
* 第四 session 的 E 段 7 条仍然有效。
* `results/dummy-rehearsal-20260914T184025/` 的 `leader.log` 只有 471 B（我掐掉崩溃循环时被截断）——
  **崩溃证据看同目录 `oom-evidence.txt`**，不要以为没证据。

---

## ★★ 第四 session 从这里开始（2026-09-14 15:5x 按「暂停全部工作」落盘）

> **先读这一节。** 下面 §0/§0.6/§0.7/§0.8 是前两个 session 的交接，凡与本节的数字冲突，以本节为准；
> 但 §0.3 / §0.7 / §0.8 的「不要重复做」清单**依然有效**，本节 E 段再补本 session 的。

### A. 一句话现状
* **权重 47/48 分片成品**（`model-00047` 这一片 94.56 GiB 本 session 已完成拼装并通过整文件 sha256）；
  **只剩 `model-00048` 的第 4、5 片 + 19 个嵌套小文件 ≈ 29.1 GiB 载荷**（puller 自报
  `already verified: 69 files (380.70 GiB); todo: 20 (94.56 GiB)`，那 20 项 = 00048 一项 + 19 个小文件）。
* **服务仍未起服**；但起服链的清单/工具/文档已就绪，且本 session 修掉了 **2 个真阻塞 + 5 处假绿门禁**（见 C/E）。
* **本 session 最重要的新事实：这个下载不必经 astrill** —— 见 B，这是下个 session 的**第一个决策**。

### B. ★★ 下载路径：源是国内源，astrill 是绕道国外（本 session 实测）

`tools/orchestrate_v41f_download.py` 的注释写着「hadoop6 cannot reach ModelScope (the shell egress
policy proxy 403s it)」——**这条已经不成立**。本 session 在 hadoop6 上直接实测（全部无代理）：

| 测的东西 | 结果 |
|---|---|
| `https://www.modelscope.cn/` | **302**，`remote_ip=47.92.141.220`，**0.23 s** |
| 清单接口 `…/repo/files?Revision=master&Recursive=true`（stager 用它取文件表） | **http=200**，38,925 B，**89 个文件**（与 astrill 取到的同一份） |
| 真分片 Range 请求（00048，`-r 0-67108863`） | **http=206**，重定向到 **国内 CDN `cdn-lfs-cn-1.modelscope.cn`**，64 MiB / 13.47 s = **4.98 MB/s（39.8 Mbps）**，单连接 |
| **8 并发 × 16 MiB（共 128 MiB）** | **20.1 s ⇒ 6.69 MB/s = 53.5 Mbps** |

⚠️ 还有一次 **16 并发**测试，在用户要求暂停时**被中断、没有结果**，不要引用、也不必重跑（8 并发那条够了）。

而**现在这条 astrill 路径是绕道国外的**：astrill 的路由被 `0.0.0.0/1` + `128.0.0.0/1 via tun0`
（Astrill VPN，远端 `204.188.233.69`）覆盖，隧道基线 RTT **217 ms**，实测有效速率只有
**12–30 Mbps**（且「先冲后限」）。也就是说：**国内源的文件被拉到国外再拉回来**。

**下个 session 第一件事：在三条路里选一条**（B 段是决策，不是可选建议）：

1. **hadoop6 直连（推荐）**：给 `orchestrate_v41f_download.py` 加一个 `--direct` 模式——
   本地取清单（上面已验证 200）+ 线程池 Range 直取 + **复用现有的 `.incoming` 装配与整文件 sha256 校验**，
   从 **60,922,755,984 B** 处续写。预期 **1.3–1.6 h**（按 53.5–68 Mbps），比现状快数倍，且彻底不占 astrill。
   注意：直连同样受「外网线 ≤80 Mbps」约束，仍需限速器（可复用现有 `Limiter`，把 `--rate-mbps` 默认 68）。
2. **不改代码：在 astrill 上给 ModelScope 加直连路由**——`ip route add <modelscope/CDN IP> via 192.168.1.1 dev ens33`，
   让 stager 走本地出口而不是 VPN。**先验证** ens33 那条 `default via 192.168.1.1 dev ens33` 真能出网
   （它存在但被两条 /1 路由覆盖，本 session 没测过这一点）。infra 在 astrill 上有 sudo。
3. **保持现状**（最慢但已被验证）：直接按 D 段恢复。

**限速口径不变**：外网线 ≤80 Mbps（100 Mbps 线）；内网搬运腿**不限速**（用户口径）。
当前 `RATE=68`（载荷）≈ 线上 77.5 Mbps，理由是载荷 ×1.14 才是网卡字节，且 stager 已改成
**先计费再读取**（§0.8 有完整实测与两个根因）。

### C. 暂停时刻的精确状态（**这些都是续传件，别删**）

| 位置 | 状态 |
|---|---|
| 3FS `/3fs/research3fs/data/deepseek-v41-flash-serving/weights` | **47 个成品分片** + `model-00048-….incoming` = **60,922,755,984 B（= 3/5 片）**；`.verify-cache.json` **69 条**（重启秒级，不重 hash） |
| astrill `/var/tmp/v41f-stage` | `00048…seg4.part` + `.seg4.chunks`：**piece 4 已取 8.750 / 18.91 GiB**；`00048…seg3.part/.chunks`（**6.562 GiB 的残留，piece 3 早已 drained，会被自动跳过，别当成进度**）；`00048….drained` = **3**；盘 59 G free |
| 3FS `logs/` | 两边日志齐全（`orchestrator.log` / `orchestrator-supervisor.log` / astrill `stage.log`） |
| systemd | `v41f-download` = **inactive**（本 session 主动停的，不是崩的）；astrill stager **0 进程**；无 drain 在飞 |
| 集群 | namespace **空**；GPU quota **0/24**；live CM 与 `manifests/04-entrypoint-cm.yaml` **逐字一致**（本 session apply 过并验证） |
| git | 本目录工作树干净；本 session 的提交：`4fff17d63`（彩排两个阻塞 + 假绿门禁）、`45d4aaba0`（第二轮收紧）、`8f2e3e0c0`（文档事实性更正）、`3fc5bfc78`（外网严格限速） |

### D. 恢复下载（按选定路径）

**路径 3（保持 astrill，最快恢复）**——与 §0.2 同一条命令，只有 `RATE` 变成 68：

```bash
sudo systemctl reset-failed v41f-download 2>/dev/null
sudo systemd-run --unit=v41f-download --collect --property=User=infra \
  --property=WorkingDirectory=/data/dev/infra/ops/deepseek-v41-flash-serving \
  --property=Restart=on-failure --property=RestartSec=30 \
  --setenv=DEST=/3fs/research3fs/data/deepseek-v41-flash-serving/weights \
  --setenv=LOGDIR=/3fs/research3fs/data/deepseek-v41-flash-serving/logs \
  --setenv=LOG=/3fs/research3fs/data/deepseek-v41-flash-serving/logs/orchestrator-supervisor.log \
  --setenv=PARALLEL=16 --setenv=RATE=68 \
  /bin/bash -c 'exec bash tools/orchestrator_supervisor.sh'
systemctl is-active v41f-download     # 判据：active
```
判据行 `V41F_DOWNLOAD PASS files=89/89 bad=[]`。恢复后它会自己把 stager 拉起来并从 seg4 的
8.750 GiB 续取（seg3 的残留会被跳过）；`already verified: 69 files` 会几乎立刻打印。

**路径 1/2**：见 B 段；`--direct` 模式要新写（工作量：一个 fetch 循环 + 复用装配/校验，约 100 行），
写完先用 `--only 'model-0004[78]'` 之类小范围试一次再全速。

### E. ★ 本 session 已经做过、**不要重复**（每条都有证据或已入库）

1. **两轮 workflow 并行审计**（`v41f-handoff-audit` 30 agent、`v41f-chain-risk-hunt` 18 agent）——
   结论已全部落进 §0.7 与上面几个提交。另有两次 workflow **被中断、无产出**（补丁回归审查、上线前并行清理），
   不要以为它们跑过。
2. **限速实测**（不要重测）：载荷 80 → 外网线 `ens33 rx` 89.4/89.1/96.2 Mbps；停下载后基线 **0.00 Mbps**；
   两个根因（载荷×1.14、读完才计费导致 1 GiB 超前预取）；改后峰值 70.4/72.1/71.0 Mbps。
3. **ModelScope 直连的四项实测**（B 段表格）——数字直接用，不要重测；16 并发那次**无结果**。
4. **彩排工具端到端实测**（13:24，46/48 片时 20 s 内 `FATAL: 2/48 weight shards missing` 并正确 cleanup）——
   证据 `results/dummy-rehearsal-20260914T132410/`（已入库）。
5. **preflight 现状**：唯一 FAIL 是 `2/48 shards missing`（预期）；§2b 阳性对照打印
   `control: 46 shards visible`；§3 只数非终态 pod；§8 报 live CM 与仓一致。四台 GPU 余量、镜像、3FS 挂载全绿。
6. **00047 已彻底完成**（整文件 sha256 通过、已在 verify-cache 里）——**不要重下、不要重验**。
7. 已测过的工具路径：`deploy_v41f.sh --check-only`（停在 gate 0）、`smoke_v41f.sh` 失败路径
   （空 namespace → `no_pods`，40 s 退出）、`perf_table.py` 拒绝旧 `bench.json` 顶替（exit 2）。

### F. 权重齐了之后的固定动作（§0.4，已按本 session 的修正更新过）

`preflight_v41f.sh` → `rehearse_v41f_dummy.sh`（**别传 `--wait-min 0`**，默认 30 min；这次能读到真 engram
分片，要看到 `REHEARSAL_ALL_READY`）→ `deploy_v41f.sh --go`（**gate 2.5 会拒绝没有新鲜 ALL_READY 裁决的
`--go`**；要硬上得显式 `ALLOW_STALE_REHEARSAL=1`）→ `smoke_v41f.sh` → `perf_table.py --check` →
回填《用户手册》⑤ 性能表 + 把「未上线」改成「已上线」→ 重建两页 → 提交发版。

### G. 需要用户先定的
* **下载走哪条路（B 段三选一）** —— 这个不定，下个 session 只能按最慢的路径 3 走。
* 其余三项前一个 session 已定（删 30 GB 回滚锚、保持 `RecreateGroupOnPodRestart`、压测用默认口径）。

---

> **★ 头条修正（2026-09-13 21:47，先读这条）**：卡点**不是「等权重」** —— **本集群服务不了这个模型**。
> 一条**无权重彩排**（`LOAD_FORMAT=dummy`，真 3 节点 × 8 卡形状，不读 checkpoint）在 24 个 rank 上
> 必然撞上约束 C：attention `wq_b` = 64 × 512 = 32768，`32768 % 24 ≠ 0`，在**模型构造**阶段即
> `AssertionError: 32768 is not divisible by 24`，早于任何权重被读 —— 权重齐了也一样撞。
> 证据与复现见 §2.7（日志 `results/dummy-rehearsal-20260913/leader-failure.log`，
> 复盘 `results/dummy-rehearsal-20260913/README.md`）。§2.2 / §2.3 / §3.2 / §4.3 / §6 已据此改写；
> 被推翻的旧结论一律以【已作废】块原样保留，**不要删**。

> 写给下一个 session。**先读第 2 节「已经做完的验证」——那些结论都有实测证据，不要重跑。**
> 当前卡在哪、下一步做什么，见第 3 节。

---

## 0. ★ 下一个 session 从这里开始（2026-09-14 11:45，按「暂停全部工作」落盘）

### 0.1 一句话现状
权重 **68/89 个文件已按大小就位（≈286 GiB）**，缺的正好是**两个 engram 巨片 `model-00047/00048`**
（189.13 GiB，各 94.56 GiB）+ **19 个嵌套小文件**（合计数 MB，排在 worklist 末尾）。
**服务尚未起服**；但形状已定、清单/工具/文档全部就绪，且已实测推进到 `Load weight begin`（§2.9/§2.10）。
**第一件事：恢复下载（§0.2），其它什么都别动。**

### 0.2 恢复下载（唯一需要动手的事）
暂停时保留的续传状态（**别删**）：
* 3FS `.../weights`：46 个分片 + 两个半成品 `.incoming`
  —— `model-00047-...incoming` = **1/5 片**（20,307,030,188 B）、`model-00048-...incoming` = **2/5 片**（40,615,170,656 B）；
* astrill `/var/tmp/v41f-stage`：`model-00048-...seg3.part`（20,307,585,328 B，预分配）+ `.seg3.chunks`（6812 B 台账，
  第 3 片取到一半）+ 两个巨片的 `.drained`（00047=1、00048=2）⇒ 续传从第 2 / 第 3 片继续，**不会重下已拼好的片**；
* astrill stager 已停（0 进程）；supervisor 会自己把它拉起来，**不需要手动碰 astrill**。

```bash
# 必须用 systemd，不要用 setsid nohup（§2.11：setsid 不换 cgroup，会话回收会连带杀掉）
sudo systemctl reset-failed v41f-download 2>/dev/null
sudo systemd-run --unit=v41f-download --collect --property=User=infra \
  --property=WorkingDirectory=/data/dev/infra/ops/deepseek-v41-flash-serving \
  --property=Restart=on-failure --property=RestartSec=30 \
  --setenv=DEST=/3fs/research3fs/data/deepseek-v41-flash-serving/weights \
  --setenv=LOGDIR=/3fs/research3fs/data/deepseek-v41-flash-serving/logs \
  --setenv=LOG=/3fs/research3fs/data/deepseek-v41-flash-serving/logs/orchestrator-supervisor.log \
  --setenv=PARALLEL=16 --setenv=RATE=68 \   # 载荷上限；×1.14 才是外网占用，见 §0.8
  /bin/bash -c 'exec bash tools/orchestrator_supervisor.sh'
systemctl is-active v41f-download          # 判据：active（会话内后台 job 不算数）
```
* 本次启动会打印 `already verified: 68 files` 并**写出 `<dest>/.verify-cache.json`**；此前的重启都要把
  475 GiB 重 hash 一遍（实测 46 片 ≈ 15 min），**从此不再重 hash**（§2.11）。
* 判定行 `V41F_DOWNLOAD PASS files=89/89 bad=[]`；剩余 ≈189 GiB ⇒ 按实测 76 Mbps 约 **5.5 h**。
* 进度观测：`ls .../weights/*.safetensors | wc -l`（46→48）、两个 `.incoming` 的字节数（每片 ≈18.9 GiB）、
  astrill 侧 `grep -v "waiting for puller" /var/tmp/v41f-stage/stage.log | tail -1`。

### 0.3 ★ 已经做过、**不要重复做**的（重跑就是浪费时间；每条都有证据位置）
| 已完成的验证 | 证据 |
|---|---|
| 权重账：475.24 GiB / 逐张量分解（engram 189.13 = 39.8%） | §2.1、`weight-breakdown.txt`、`ANALYSIS-vram.md` |
| 24-rank NCCL allreduce 通（world=24 ok=True，ibs3） | §2.5、`manifests/11-nccl-smoke.yaml` |
| SGLang 认模型（dsv4 backend / flashinfer_mxfp4 / KV fp8_e4m3 / is_fp4_experts） | §2.4 |
| vocab-pad 补丁有效（补丁体在 `04-entrypoint-cm.yaml`，找不到原串就 exit） | §2.3 |
| **普通 TP=24 必然失败**：`32768 is not divisible by 24`（约束 C） | `results/dummy-rehearsal-20260913/leader-failure.log` |
| **约束 B 绑 `tp_size`**（2304/tp 要能被 32 整除）、**C 绑 `attn_tp = tp/dp`**、engram 按 world tp 切、rank→device = `tp % (tp//nnodes)` | §2.8/§2.9 表 |
| **dp-attention 路径（world tp=24 / dp=3 / ep=24）配置校验通过 + 构造不再触发 32768 断言** | `results/4x6-rehearsal-20260914/leader-progress.log` |
| **4 pod × 6 卡（24 rank）能排上**（每台只需 6 张空卡；rank 契约已泛化到 `0..size-1`） | 同上 + `manifests/17-…4x6.yaml` |
| **engram 留 HBM 在 24 rank 必 OOM**（Tried 7.63 GiB / 已用 24.78 / 剩 6.59） | `results/dummy-4x6-20260914/leader-oom-engram-in-hbm.log` |
| **engram 宿主表（private）能建起来**：47.3 GiB/pod，节点 used ~81 GiB，无报错 | `results/4x6-rehearsal-20260914/` |
| **宿主表即便 `LOAD_FORMAT=dummy` 也读真 checkpoint** ⇒ 分片门必须照跑（已修） | 同上 `leader-stuck-after-load-begin.log` + §2.9 |
| page_size 被模型覆盖**强制 256**；`chunked_prefill_size` 先除 `dp_size` ⇒ 必须 768 的倍数（用 6144） | §2.9、集群日志逐字 |
| **2 节点（16 卡）形状不可能**（B 要求 tp\|72；tp=12 内存不够；宿主表 94.6 GiB/pod 超节点） | §2.10 前的块 |
| 80 Mbps 限速**实测成立**（按 chunk 台账 76.7 Mbps；别用网卡 rx 核对） | §3.1 提示块 |
| 分段下载协议（正常/断点续传/损坏重取）三条路径 | `tools/segtest_v41f_download.sh`（scratch 目录） |
| 起服前 `preflight_v41f.sh` 可用（含「四台各 ≥6 空卡」与「节点本地盘无权重」两条新判据） | 实测四台全绿 |
| `deploy_v41f.sh` 四道门（含读回 live CM 断言补丁/契约/dp-attention） | `--check-only` 实测停在 gate 0 |
| `smoke_v41f.sh` 失败路径（`NO_POD_TIMEOUT`，实测 40 s 退出） | 空 namespace 实测 |
| `perf_table.py` 渲染 + `--check` | 合成 bench.json 实测（fail/pass 两路） |
| 两个对外文档已按实测更正并发上线（**第三次更正**） | `发布 PASS tag=20260914-commit-090328`，线上 chip = `形状已定 · 实测到权重加载开始` |
| 数据路径不变式（astrill 只 staging；成品与 `.incoming` 都在 3FS；节点本地盘 0 权重） | preflight 2b 段实测四台全 0、`3304d9ecd` |

### 0.4 权重齐了之后的固定动作（顺序别换）
```bash
cd /data/dev/infra/ops/deepseek-v41-flash-serving
sudo -n -u infra bash tools/preflight_v41f.sh            # 期望 PASS：89/89 文件 + 四台各 ≥6 空卡 + 本地盘无权重（带阳性对照）
sudo -n -u infra bash tools/rehearse_v41f_dummy.sh       # ★ 别传 --wait-min 0（默认 30 min 找节点）；
#   ↑ 4 pod x 6 卡的无权重彩排（宿主表这次能读到真 engram 分片），必须看到 REHEARSAL_ALL_READY；
#     它验证的是「宿主表 + KV + CUDA graph + HTTP + token」这条此前从未走通的链
sudo -n -u infra bash tools/deploy_v41f.sh --go          # gate0 预检 → gate1 CM → gate2 dry-run(逐 pod) → gate2.5 彩排裁决 → gate3 真 LWS(24 卡)
#   ⚠ gate2.5 会拒绝没有「新鲜 ALL_READY 裁决」的 --go（硬上要显式 ALLOW_STALE_REHEARSAL=1）
#   盯 restarts：**别删 pod**（restartPolicy=RecreateGroupOnPodRestart，删 pod = 整组重载 475 GiB），
#   要掐循环就删整个组：kubectl -n vllm-v41-serving delete leaderworkerset v41f-flash-serving
bash tools/smoke_v41f.sh                                  # 等 Ready → /health → /v1/models → 一次真 completion → 压测
python3 tools/perf_table.py --check                       # 渲染手册表格 + 压测门
# 回填《用户手册》⑤ 性能表 + 把「未上线」改成「已上线」，重建两个页面 → 提交 → 发版（§2.6）
```

### 0.5 未决 / 需要你决定的
1. `/data/k8s/v41f-weights`（hadoop6 本地 30 GB 冻结回滚锚）留不留 —— 它不违反「数据不落 K8s 本机」的不变式（hadoop6 是开发机），但确实是第二份权重。
2. 上线后 `restartPolicy` 是否保持 `RecreateGroupOnPodRestart`（当前生产值：失败会整组重载 475 GiB）。
3. 性能表口径：`smoke_v41f.sh` 默认并发 1,2,4,8 / 每档 8×并发 请求 / 重复 3 轮；若要别的口径先说。

### 0.6 第三 session 接手记录（2026-09-14 11:5x–12:3x）—— 三个未决项已决

接手后逐项核实了 §0 的暂停状态，与文档一致（unit inactive / 0 stager / namespace 空 /
GPUs 0/24 / 46 分片 + 两个 `.incoming` / `drained`=1、2），随后按 §0.2 原样恢复：

* `systemd-run --unit=v41f-download` 于 **11:52:09** 启动，`systemctl is-active` = **active**；
* **12:33 实测**：`.verify-cache.json` 共 **68 条**（`already verified: 68 files` 生效，
  本次之后重启不再重 hash 475 GiB），puller 新 attempt 已进入拉取循环，
  stager 被自动拉起并回到 **`[1/21] model-00047-of-00048.safetensors`**
  （21 = 两个巨片 + 19 个嵌套小文件，与 §0.1 的缺口账一致）；
* `preflight_v41f.sh` 现在**只剩一条 FAIL**：`2/48 shards missing`（就是那两个巨片）。
  四台节点 GPU 余量、3FS 只读挂载、镜像、live CM 三 rank 契约、quota 0/24 全绿。

**§0.5 的三项决定（用户已定，照此执行）**：

1. `/data/k8s/v41f-weights`（hadoop6 本地 30 GB 冻结回滚锚）—— **已删**（`rm -rf`，删前
   实测 6 个分片 + tokenizer 三件套，无进程占用、非挂载点；`/data` 3.9T→4.0T free）。
   §3.2 第 2 步「保留不动」作废，起服链不依赖它。
2. 上线后 `restartPolicy` **保持 `RecreateGroupOnPodRestart`**（24 rank 必须同步重建；
   首轮仍按 §3.2 第 4 步盯 `restarts`，涨了就 `kubectl delete leaderworkerset` 掐循环）。
3. 压测口径 **用 `smoke_v41f.sh` 默认值**（并发 1/2/4/8、每档 8×并发 请求、重复 3 轮取中位），
   `perf_table.py --check` 直接消费该格式。

看护：会话内不再挂长轮询；判据是 `systemctl is-active v41f-download` + 下载日志里的
`V41F_DOWNLOAD PASS files=89/89 bad=[]`。

### 0.8 ★ 限速口径修正：80 Mbps 是**外网线**的上限，不是载荷（2026-09-14 15:0x 实测后改）

用户口径（2026-09-14 明确）：**外网总带宽 100 Mbps，下载严格 ≤80 Mbps；内网（astrill→hadoop6→3FS）
不限速**。按这个口径复查，当时的配置**不合格**——实测证据：

| 项 | 实测 |
|---|---|
| 配置 | puller/stager 均为 `--rate-mbps 80`（限速器是**单实例**，16 并发共享配额，非每连接） |
| 外网线占用 | astrill `ens33 rx` = **89.4 / 89.1 / 96.2 Mbps**（三次采样），`tun0 rx` = 82.9–89.1 |
| 归因 | **停掉下载后 ens33 = 0.00 Mbps**（60 s 采样）⇒ 那 89–96 Mbps 全是我们自己的 |
| 结论 | 外网线被推到 100 Mbps 的 89–96%，只剩 4–11 Mbps 给别的东西 ⇒ 这正是「下载一开全网卡顿」 |

两个原因，都已修：

1. **限速器计的是载荷**：`acquire(len(payload))`，而线上还要加 ≈5.5%（隧道内 TCP/TLS：MSS 1253→1322）
   与 ≈8%（VPN 封装，实测 `ens33/tun0 = 1.079`）⇒ 载荷 × **1.14** 才是外网网卡上的字节。
2. **★ 计费在读取之后**（`astrill_stage.py:_chunk`）：先 `urlopen().read()` 再 `acquire()`。
   限速器只能约束**调用者**，于是 16 个 worker 可以各自先抱一个 64 MiB 整块回来
   （默认 `parallel × chunk = 16 × 64 MiB = 1 GiB`）⇒ 每个空闲期（等 drain、分片边界）之后
   都能以**线速 ~96 Mbps 冲 ~90 s**，`--rate-mbps` 写多少都拦不住。已改成**先计费再读取**
   （`want = e-s+1; limiter.acquire(want); 然后才 urlopen`），补丁已推送到 astrill 并核对 md5。

改后取值：**`RATE=68`**（68 × 1.14 ≈ 77.5 Mbps 外网占用）。验证：重启后 6 分钟 × 30 s 采样，
`ens33` 峰值 **70.4 Mbps**（≤80 ✓，且再没出现 96 的突发；后半段衰减是 00048 第 3 片尾部
并行度自然下降，不是限速器过冲）。内网搬运腿**故意不限速**（用户口径）。

附带：本次重启期间 `model-00047` 完成拼装并通过整文件 sha256，**47/48 分片就位**。

### 0.7 ★ 接手期间发现并修掉的上线前阻塞（2026-09-14 13:2x，全部有实测）

用 workflow 动态 fan-out 做了一次审计（30 个 agent：survey 抽出 14 条断言 → 每条「独立验证 + 对抗性反驳」
两阶段 → 汇总）。§0.3 的结论绝大多数被复核为可用，但揪出**两个真阻塞 + 两处假绿门禁**，已全部修掉：

1. ★ **彩排工具本来会白跑 50 分钟并留下一个 24 卡 LWS**（`tools/rehearse_v41f_dummy.sh`）。
   `6e0d86c0d` 把渲染源换成 `manifests/17-dummy-rehearsal-4x6.yaml`（组名 **`v41f-flash-dummy4`**）
   却漏改脚本里硬编码的 `LWS=v41f-flash-dummy` ⇒ watch（`logs $LWS-0`）与 cleanup
   （`delete leaderworkerset $LWS`）**都打在空对象上**：今天 11:22 那次留下的
   `results/dummy-rehearsal-20260914T112203/leader.log` **只有 1 字节**，就是实证。
   已改成**从渲染出的清单里读 LWS 名**，不再可能与清单漂移。
   实测（13:24）：`rendered ... (lws=v41f-flash-dummy4)` → 4 个 pod 一次排上 → 20 s 出判 →
   cleanup 后 namespace 复核为空。
2. ★ **彩排读的是 live CM，而 live CM 当时是旧的**：清单 17 只按名字挂 `v41f-entrypoint`、
   **自己既不定义也不 apply 它**，而 live 副本比仓里少一条「engram 走宿主时也必须查分片」的门
   （live 270 行 vs 仓 274 行，唯一差异就是 `if [ "$LOAD_FORMAT" = "auto" ]` vs
   多一个 `|| [ "${ENGRAM_HOST_TABLE:-0}" = "1" ]`）⇒ 46/48 片时它会**跳过**分片门、径直去建宿主表，
   正好复现 §2.9 记的那个「`Load weight begin` 之后静默 28 分钟、无报错无日志」。
   已改成：先 apply `04-entrypoint-cm.yaml` → 断言 live 内容**逐字等于**仓里清单 → 再 apply 彩排清单；
   并把 `FATAL` 加进判据（不再空转到 150×20 s）。实测（13:24，46/48 片）：
   `FATAL: 2/48 weight shards missing ... -- finish the download before serving`，20 s 内 `HIT: FATAL` 退出。
   顺带把 live CM 刷新成仓里那份（幂等；deploy gate 1 本来也会做）。
3. **两处「假绿」门禁**：`deploy_v41f.sh:54` 与 `preflight_v41f.sh:195` 都拿 `'0|1|2'` 当 rank 契约判据，
   而该串如今只活在 `04-entrypoint-cm.yaml:38` 的**注释**里（旧 live 副本里同样有）⇒ 判据恒真、新旧都放行。
   已改成 **live 内容 == 仓里清单** 的内容比对（deploy gate 1 直接 `die`；preflight §8 仍是 warn 但不再假绿）。
   ⚠️ 因此 §0.6 里记的「live CM 三 rank 契约 全绿」是**假绿**：真相是 live 当时缺的是 engram 分片门。

审计顺带留下的**文档级**待办（不阻塞起服，随最后一次文档重建一起改）：

* `HANDOFF.md:62` 与 `docs-src/user-guide-body.html.frag:74` 把 engram 留 HBM 的 OOM 数字引到
  `results/dummy-4x6-20260914/leader-oom-engram-in-hbm.log` —— 该文件只有 **4 行启动头、不含任何 OOM 文本**
  （全仓唯一 `*oom*` 文件就是它）；真数字在 `results/4x6-rehearsal-20260914/README.md:15-16,58`。
* 「约束 A 不是承重件 / 补丁是 no-op」在 `docs-src` 两页、`ANALYSIS-vram.md` 与 §2.2/§2.3 里仍是**活说法**，
  但在 **world tp=24** 上 A 是承重的（`129280 % 24 = 16`）：`manifests/03-serving-lws.yaml:8-9` 与
  `04-entrypoint-cm.yaml:56-59` 自己就写着补丁「would otherwise also bind」。可行集 `{1,2,4,8}` 是
  **A∩B 在无补丁时**的交集，不是「A 不生效」。
* `manifests/09-dryrun-lws.yaml` 仍是 3 pod + 固定三元（`h3c0/h3c1/h3c3`）、`V41F_GROUP_SIZE=3`：
  契约已泛化到 `0..size-1`，所以它仍是**有效**的 GPU-free 门，但它验的是 3-pod 契约而非生产的 4-pod。
* 本目录 `README.md` 的「3 节点 × 8 卡」段落（:6/:50-51/:61/:65/:99-101）与 `preflight_v41f.sh`
  头注释仍是旧形状（判据代码已是四台各 ≥6 卡）。

**第二轮 fan-out（「起服链风险排查」，18 agent：8 个产物 × 猎缺陷 + 对抗性过滤）** 又抓出 5 处
「会炸/会假绿」的缺陷，已全部修掉并实测；同时把上面 4 条文档级待办里的 README 那条一并改了：

4. **彩排默认 `--wait-min 0` 等于默认跳过**：四台不齐时首次采样就 `REHEARSAL_SKIPPED` 退出（exit 3），
   而且**全链没有任何东西消费彩排结果** ⇒ 第 2 步可能没跑、第 3 步照走。已把默认等待改成 30 min，
   并在 `deploy_v41f.sh` 加 **gate 2.5**：`--go` 之前必须有新鲜且 `ALL_READY` 的
   `results/dummy-rehearsal-*/verdict.txt`（且比 `manifests/03-serving-lws.yaml` 新），
   否则 `die`；硬上必须显式 `ALLOW_STALE_REHEARSAL=1`。
5. **smoke 没钉 KUBECONFIG**：另外三个工具都钉了，只有它没有 ⇒ 在默认 context 下
   `kubectl` 根本连不上（本机默认是 localhost:8080），真连上也是个只能 get/list/watch 的观察者身份、
   `port-forward` 会被 RBAC 拒 —— 对一个**健康**的服务报 `endpoint_unreachable` 是最贵的假阴性
   （会诱使人去动一个已经起来的 24 卡组）。已钉上同一个 kubeconfig 并实测失败路径（空 namespace → exit 1）。
6. **gate 2（GPU-free dry-run）只要**任一** pod 打出 `DRY_RUN_OK` 就 `break`** ⇒ leader 先绿就永不看
   rank≥1，而这类缺陷恰恰只在后面的 rank 爆。已改成**逐 pod 断言**（3 个 pod 全绿才算过）。
7. **smoke 第 4 步「真的出 token」只判 HTTP 200**：100–135 行的 python 只打印不退出 ⇒
   content 与 reasoning_content 双空（空壳 200）也一路带到压测。已让 python 在双空时 `sys.exit(1)`，
   并把该码并入脚本退出判据（`SMOKE FAIL reason=completion_http_*_body_rc_*`）。
8. **`perf_table.py --check` 会拿上一轮的 PASS 顶替**：它按字典序取**最新存在的** `bench.json`，
   本轮没跑到压测时就消费更早那次的文件 ⇒ 假绿。已改成只看**最新那次 smoke 目录**，
   里面没有 `bench.json` 就 exit 2（要读旧的必须显式 `--bench`）。已用「旧轮 PASS + 新轮无数据」实测：exit 2。
9. **preflight §2b「本地盘无权重」是假绿**：`find` 以 unprivileged `infra` 跑、
   `/var/lib/containerd` 是 root 0700、stderr 又被 `2>/dev/null` 吞掉 ⇒「找不到」与「看不到」同形，
   恒打印 ok。已改成 `sudo find` + 区分 `Permission denied` + **阳性对照**（同一次扫描必须能看见
   /3fs 上那 46 个分片），实测四台：`no checkpoint files outside /3fs (control: 46 shards visible)`。
10. **preflight §3 把 Succeeded pod 也算「没清干净」**：README 让必跑的 `05-mount-probe` 是裸 Pod，
    跑完留一个 Succeeded 终态 pod（不占配额）⇒ 之后 preflight 恒 FAIL、deploy 在 gate 0 就被挡。
    已改成只数非终态 pod。

**仍然留着、不阻塞起服**（记录在案，随最后一次文档重建处理）：
`07-flagcheck` 覆盖面小于自称（漏 `--enable-dp-attention`/`--dp-size`/`--chunked-prefill-size`/`--load-format`）；
`04-entrypoint-cm.yaml` 里 `CHUNKED_PREFILL` 注释仍推荐实测必挂的 8192；`ENGRAM_HOST_TABLE` 包装名与
对外文档写的原生名 `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` 不一致（照文档填会被静默吃成 0）；
`bench_v41f.py` 在 `--repeats 1` 时重复性门整体消失；README 的 perf_table 用法已在本轮改对。

---

## 1. 目标与当前状态

**目标（用户原话要点）**：在 k8s 上把 DeepSeek-V4.1-Flash（v4.1f）服务部署起来；确认最低显存需求；
实测吞吐与延迟；权重下载走国内源并限速 80 Mbps；最终在 infra 主页新增《开发文档》和《用户手册》。

| 子目标 | 状态（2026-09-14 11:45 暂停时的口径，最新见 §0） |
|---|---|
| 确认最低显存需求 | ✅ **已完成**，结论经四轮修正（§2.1 / §2.2 / §2.7 / §2.9；最终：world TP=24 + dp-attention + engram 走宿主 + 4 pod × 6 卡） |
| 主页新增两份文档 | ✅ **已完成并上线**，且已按实测更正三次（§4.3） |
| 权重下载（国内源 / 80 Mbps） | ⚠️ **68/89 文件就位（≈286 GiB）**，只缺两个 engram 巨片（189.13 GiB）+ 19 个小文件；**已按「暂停全部工作」停下**，恢复见 §0.2 |
| 服务实际部署起来 | ⚠️ **形状已定并经实测推进到 `Load weight begin`**：普通 TP=24 必死（约束 C），但 world tp=24 / dp=3 / ep=24 + 4 pod × 6 卡 + engram 走宿主 已过配置校验与构造（§2.8–§2.10）；**尚未走到 KV / 图 / HTTP / token** |
| 吞吐 / 延迟实测 | ❌ **未开始**（等权重齐 + 起服；工具与口径已就绪：`smoke_v41f.sh` / `bench_v41f.py` / `perf_table.py`） |

**【已被 §2.9/§2.10 取代的中间结论，保留作审计痕迹】** 下面这段写于 2026-09-13 21:47：它当时判断「本集群跑不了」，
理由是约束 C 把 TP 压到 ≤8。**该判断随后被 dp-attention 打开**（C 绑的是 `attn_tp = tp/dp`，不是 `tp`）：
world TP=24 / dp=3 让 attn_tp=8，`32768 % 8 == 0` —— 构造确实过了。**以 §2.9/§2.10 与 §0 为准。**

**一句话总结（2026-09-13 21:47 二次修正）**：卡点不是「等权重」，而是**本集群跑不了** —— 结论绕了一圈回到最初。
21:36–21:47 的 `LOAD_FORMAT=dummy` 无权重彩排（真 3 节点 × 8 卡，不读 checkpoint，只按真形状建模型）
在所有 rank 上必撞**第三条几何约束 C**：attention `wq_b` = `num_attention_heads × head_dim` = 64 × 512
= 32768 = 2^15 ⇒ `32768 % 24 ≠ 0` ⇒ `AssertionError: 32768 is not divisible by 24`（§2.7）。
断言发生在**建 attention 层**、任何权重被读之前 ⇒ **权重下完了也起不来**。
可行集被压到 **B ∩ C = {1,2,4,8}**，最大 TP=8 ⇒ 每卡 475.24 / 8 = **59.41 GiB**，而本机每卡 **31.86 GiB**
⇒ **本集群无法服务本模型**（原始裁决是对的）。§2.3 的 vocab-pad 补丁**本身正确，但不是承重件**：
C 允许的每个 2 的幂 TP 都整除 129280（实测 TP=1…256 全成立）⇒ 约束 A 在任何可行 TP 上都不生效。
**475 GiB 权重仍值得下完**：对 **8×80GB / TP=8**（59.41 GiB/卡）那台机器直接可用（§6）。

### 1.1 第二 session 补记 —— HANDOFF 落盘之后查到的事（2026-09-13）

> 上面这张表是**落盘时刻**的快照。恢复工作后又查到下面几件事；凡与本小节冲突的旧句，
> 以本小节为准。

- **astrill 的 staging 卷装不下两个 engram 分片，旧 stager 会永久卡死**：实测卷 **98 GB total、
  最好情况 ~79 GB free**，而 `model-00047` / `model-00048` **每个 94.6 GiB（101.5 GB）**
  —— 单个文件比整个卷还大。旧版 stager 对它们调 `wait_space(size)` ⇒ **永远阻塞在
  `wait_space()`，不报错也不失败**（要跑几个小时才看得出来）。现协议：放不下的文件按
  **≤ 20 GiB 的 piece** 逐段下载、逐段 drain，每片写 `<path>.seg<i>of<k>.ready` 标记
  （放得下的文件 k == 1，与分段文件走同一段代码）；puller 把片追加进
  `<dest>/<path>.incoming`，用 `<path>.drained` 计数器记进度（stager 重启从该计数器续传，
  **不会重下 94 GiB**）；最后一片到齐后按**整文件 size + sha256** 校验才 rename 就位，
  成功写 `<path>.done`，失败写 `<path>.failed`。`tools/segtest_v41f_download.sh` 在 scratch 目录
  （`/var/tmp/v41f-segtest` + `.../segtest`，**不碰生产路径**）用 1 MB piece 实测了三条路径：
  正常、中途杀 stager 后续传、字节损坏 ⇒ `.failed` ⇒ 重取 ⇒ 校验通过。
- **`manifests/04-entrypoint-cm.yaml` 里有一个真 blocker（已修）**：rank 契约只接受
  `LWS_WORKER_INDEX` 为 `0|1`，而 serving LWS（`03-serving-lws.yaml:67`）是 `size: 3`
  ⇒ **pod index 2 一启动就 exit 64**。与集群事件对得上：2026-09-13 11:23
  `Back-off restarting failed container sglang in pod v41f-flash-serving-0-2`。
  已改成 `0|1|2`，group-size 默认值同时抬到 3（`${V41F_GROUP_SIZE:-3}`）。
  **这条不修，权重齐了也起不来。**
- **恢复时刻的集群状态**：namespace `vllm-v41-serving` **没有 workload** ——
  Service `v41f-flash-openai` 存在但**无 endpoints**，ConfigMap / ResourceQuota / LimitRange 都在；
  h3c0 **只有 7 张空卡**（一个瞬时 `threefs-smoke` pod 占着 GPU0）⇒ 3×8 的 gang 在它活着期间
  放不下；ResourceQuota `v41f-capacity` 把 `nvidia.com/gpu` 卡在**恰好 24**
  ⇒ **没有任何 overlap / pod churn 的余量**。
- **恢复时下载是「故意没跑」的**（遵暂停指令；astrill 侧 stager 也停着）。现已用上面修好的
  分段 pipeline 重新拉起，进度以 §3.1 为准。

---

## 2. ★ 已经做完的验证 —— 不要重复做

每一条都附了当时的实测输出或命令，可直接引用。

### 2.1 显存账（逐张量实测，不是估算）

- 权重总量 **475.24 GiB**，从 `model.safetensors.index.json` 的 96,085 个张量逐个累加，
  与 HF 的 `total_size = 510,286,023,000 B` 对得上。
- 分项：routed experts 268.95 GiB（56.6%）、**engram 189.13 GiB（39.8%）**、mtp/DSpark 7.39、
  attention 4.87、embed/head 2.47、shared expert 1.32、vision 0.77、other 0.35、mHC 0.07。
- 明细文件：`ops/deepseek-v41-flash-serving/weight-breakdown.txt`，分析：`ANALYSIS-vram.md`。
- 集群每卡 **32623 MiB = 31.86 GiB**（RTX PRO 4500 Blackwell，SM120 / compute 12.0，**无 NVLink**）。
- **最小配置结论**：单节点 8 卡、**每卡 ≥ 59.41 GiB**（即 8×80GB 那一档）；
  若把 engram 挪到宿主内存则每卡 ≥ 35.76 GiB（8×48GB 勉强）。

### 2.2 ★ 三条硬几何约束 —— 这是整个任务最关键的知识

约束 A 可以被 §2.3 的补丁绕开（补丁本身正确，但**对本模型不是承重件**，见 §2.3 / §2.7）；
**约束 C 绕不开**，它才是给本集群定案的那条。

**约束 A（词表整除）** — 实测报错：
```
sglang/srt/layers/vocab_parallel_embedding.py:73
AssertionError: 129280 is not divisible by 24
```
padded vocab = `129280 = 2^8 × 5 × 101`。GPU 路径上 SGLang **不会**为 TP 补齐词表 ⇒ TP 必须整除它。

**约束 B（FP8 分块）** — 实测报错：
```
sglang/srt/layers/quantization/fp8.py:552 validate_block_quant_shapes
ValueError: Weight output_partition_size = 144 is not divisible by weight quantization block_n = 32.
```
`144 × 16 = 2304 = moe_inter_dim`（来自 `deepseek_v2.py:285` 的
`gate_up_proj = MergedColumnParallelLinear(hidden_size, [intermediate_size]*2, ...)`）。
⇒ **TP 必须整除 72**。

**约束 C（attention `wq_b` 整除，2026-09-13 21:47 定案）** — 实测报错（`LOAD_FORMAT=dummy` 彩排，
**与权重无关**，见 §2.7）：
```
File "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py", line 865, in __init__
  self.wq_b = ColumnParallelLinear(
File "/sgl-workspace/sglang/python/sglang/srt/layers/linear.py", line 365, in __init__
  self.output_size_per_partition = divide(self.output_size, tp_size)
AssertionError: 32768 is not divisible by 24
```
checkpoint `config.json`：`num_attention_heads = 64`、`head_dim = 512` ⇒ `wq_b` 输出
= 64 × 512 = **32768 = 2^15** ⇒ **TP 必须整除 32768（即 TP 必须是 2 的幂）**。
断言在**建 attention 层**时抛出，早于任何权重读取 ⇒ `LOAD_FORMAT=dummy` 无关，真实权重跑法一样撞。

| | 允许的 TP |
|---|---|
| A 单独 | 1,2,4,5,8,10,16,20,32,40,64,80,101,128 |
| B 单独 | 1,2,3,4,6,8,9,12,18,24,36,72 |
| **C 单独** | **1,2,4,8,16,32,64,128** |
| A∩B（不打补丁） | 1, 2, 4, 8 |
| **B ∩ C（真正可行集）** | **1, 2, 4, 8** ⇒ 最大 TP=**8** ⇒ 每卡 475.24 / 8 = **59.41 GiB**，对本机 31.86 GiB ⇒ **本集群跑不了** |

**关键推论（原文，已作废 —— 理由见下方【已作废】块）**：「`TP=24` **满足约束 B**（2304/24 = 96，
96 % 32 = 0），唯一挡住它的是约束 A。」—— 这句漏了约束 C：`32768 % 24 = 8 ≠ 0`，
TP=24 在建 `wq_b` 时就死了。另：**TP=32 也不行**（B 不允许：2304/32 = 72，72 % 32 = 8 ≠ 0）。

> **【已作废 2026-09-13 21:47 — 见 §2.7】下面是「更正 #1」原文，保留供审计；它本身已被无权重彩排推翻：**
>
> **更正（第二 session，2026-09-13）**：上表第三行「本集群跑不了」**只在补丁缺席时成立** ——
> 那时 A∩B 只剩 {1,2,4,8}。§2.3 的补丁解除 A 之后，TP=24 是 3 节点 × 8 卡**选定**的形状
> （权重 475.24 / 24 = 19.80 GiB 每卡，对 31.86 GiB）。
> ⚠️ **仍未验证**：补丁只证到「模型构造通过」，**权重加载完成 / 起 HTTP / 出第一个 token
> 都没跑过**（3FS 上权重 19/48）—— 「本集群能服务」目前**不是**已知结论，见 §6.2。
>
> **作废理由**：这条更正只算了 A 和 B，**约束 C 当刻还没被发现**；补丁解除的也只有 A。
> 2026-09-13 21:36–21:47 的无权重彩排实测 TP=24 在 `wq_b` 上抛
> `AssertionError: 32768 is not divisible by 24`（复现用件 `manifests/14-dummy-rehearsal-lws.yaml`，
> 日志 `results/dummy-rehearsal-20260913/leader-failure.log`）⇒ **原始裁决「本集群跑不了」是对的**，
> 不需要、也不可能靠 vocab-pad 补丁翻案。

### 2.3 【已作废 · 2026-09-13 21:47】补丁：解除 `_is_cpu` 门控 —— 补丁本身正确，但「TP=24 重新可行」不成立

> **【已作废，见 §2.7】** 下面这段的**机制描述与补丁本身仍然正确**（它确实解除了约束 A，
> 也确实固化进了入口脚本），但它的**结论「TP=24 重新可行 / 模型构造通过」已被无权重彩排推翻**：
> 补丁解除的只是 A，真正拦住 TP=24 的是当时还没被发现的**约束 C**（`wq_b` = 32768，§2.2）。
> 保留原文供审计，**不要**再引用它作为「本集群可行」的依据。

`vocab_parallel_embedding.py:265-271` 里**本来就有**为「词表不被 TP 整除」补齐的代码，
只是被 `_is_cpu` 挡住，GPU 永远走不到：

```python
# Support the case where the vocab size is not divisible by the TP size.
if (
    _is_cpu                                        # <-- GPU 走不到这里
    and pad_vocab_size(self.org_vocab_size, padding_size) % self.tp_size != 0
):
    padding_size *= self.tp_size
```

**当时的实测结论（2026-09-13，`manifests/13-vocab-pad-probe.yaml`）—— 已作废**：把该 `_is_cpu`
换成立即 `True` 之后，TP=24 下 `grep -c 'is not divisible by' /tmp/probe.log` = **0**，
模型构造通过并走到：
```
Auto-detected DSV4 routed-expert layout: is_fp4_experts=True
Hybrid SWA model detected. architectures=['DeepseekV4ForCausalLM']
```

**为什么这条结论不可信（探针取证，2026-09-13 复核）**：
- 那个探针把日志写在 **pod 内 `/tmp/probe.log`**，pod 早已不存在，日志**从未拷出** ⇒ 这条断言
  **没有任何可持久证据**（在本次复盘文字落盘之前，全仓 `grep -rl VOCAB_ASSERT` 只命中 manifest
  自己——现在这条命令会多命中几份复盘文档，那些命中都是事后叙述，不是探针日志）；
- 它的判定就是**一条 grep**（`'is not divisible by'`）；引用的那两行
  （`Auto-detected DSV4 routed-expert layout…`、`Hybrid SWA model detected…`）打印在
  **transformer 层被构造之前**，看到它们**不等于**构造完成；
- 探针自身会打印 `--- other errors ---` 区段，那条 `32768 is not divisible by 24` 本该出现在那里；
- 最可能的读法：探针在 `timeout 600` 预算内**还没建到 attention 层就被杀**，grep 什么也没找到，
  于是「暂时没找到」被当成了「blocker 没了」。

**补丁仍然有效，只是不承重（关键推论）**：约束 C 允许的每个 TP 都是 2 的幂，而
`129280 = 2^8 × 5 × 101` ⇒ **任何 2 的幂 TP 都整除 129280**（实测 TP = 1,2,4,8,16,32,64,128,256
全成立）⇒ **约束 A 在任何可行 TP 上都不生效**，这个补丁对**本模型的可行性是 no-op**。
它没有被删掉：补丁仍固化在入口脚本里（`manifests/04-entrypoint-cm.yaml`，`V41F_VOCAB_PAD_PATCH=1`
控制，找不到原串就 `exit` 拒绝盲打），因为它对**别的**词表/TP 组合依然是对的修复。

> 为什么这不是 hack：vLLM 的 `VocabParallelEmbedding` 在 GPU 上**默认就补齐**
> （`pad_vocab_size` / `num_embeddings_padded`，vLLM `vocab_parallel_embedding.py:281-291`），
> 补齐是标准做法。SGLang 这份代码是从 vLLM 派生来的，只是把 GPU 分支漏了。

### 2.4 模型 / 引擎侧（都已实测，不用重跑）

| 事项 | 实测结论 |
|---|---|
| SGLang 认不认这个模型 | 认：`Use dsv4 attention backend for DeepseekV4ForCausalLM`、`flashinfer_mxfp4` 作 MoE runner、KV dtype 自动 `fp8_e4m3`、`is_fp4_experts=True` |
| 启动参数成组能否通过 | 能，8 个 TP rank 全部 `Init torch distributed begin`，`sglang is using nccl==2.30.7` |
| `auto` 解析器 | 实测解析出值：`reasoning_parser='deepseek-v41'`、`tool_call_parser='deepseekv41'` |
| chat template | 模型**不带** Jinja 模板（`tokenizer_config.json` 无 `chat_template` 键，模型卡明说不提供）。SGLang 自带 `srt/entrypoints/openai/encoding_dsv41.py`（DeepSeek 参考实现的移植），`serving_chat.py` 会调它 ⇒ 日志里 `No HuggingFace chat template found` 是**预期且无害**，别去补模板 |
| 启动耗时 | 有很长的 kernel autotune/JIT 阶段（8 卡 100% 利用率而显存只占 ~630 MiB），探针跑满 900 s 仍在该阶段 ⇒ Pod **不要**配会在启动期杀的 livenessProbe |
| tokenizer 文件 | 缺失时报错不是「文件不存在」，而是 transformers 深处 `Couldn't instantiate the backend tokenizer ... need sentencepiece or tiktoken`（像缺依赖，其实是缺文件）。已单独取回并核对字节数：`tokenizer.json` 6367257 B、`tokenizer_config.json` 801 B，已在 3FS |

### 2.5 集群 / k8s 侧（都已实测）

| 事项 | 实测结论 |
|---|---|
| 24-rank NCCL | **通过**：`NCCL_SMOKE world=24 expect=300.0 got=300.0 ok=True`，全部 `allreduce_ok=True`，网口 `ibs3`。用件 `manifests/11-nccl-smoke.yaml` |
| HCA 名 | 三台**不同**：h3c0/h3c1 = `ibp23s0`，h3c3 = `ibp24s0`。写死一个会让其中一台起不来 |
| 节点可用性 | **h3c2 只有 7 张空卡**（`threefs-smoke/gpu-fe-worker` 长期占 1 张）⇒ 服务节点取 **h3c0 / h3c1 / h3c3**（各 8/8） |
| 镜像 | `m.daocloud.io/docker.io/lmsysorg/sglang@sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860`，**四个节点都已就位** |
| 3FS 挂载 | `hostPath: /3fs` + `mountPropagation: HostToContainer`，`type: Directory` 必填；三种变体实测都能看到 FUSE |
| LWS 机制 | 环境注入、rank 契约、leader DNS 解析（worker 能解析到 leader Pod IP）全部验证过 |
| entrypoint 在真集群里跑通到哪一步 | **第二 session 实测（2026-09-13 21:07，GPU-free dry-run）**：`kubectl apply -f manifests/04-entrypoint-cm.yaml` 后 apply `09-dryrun-lws.yaml`，3 个 pod 落在 h3c0/h3c1/h3c3；**pod index 2（rank 2，就是旧契约会拒掉的那个）**日志为：`vocab-pad patch applied (TP=?)` → `FATAL: 25/48 weight shards missing under …/weights (first: model-00024…)` → `FATAL: unsafe or unverified rank contract: weight shards incomplete …`，容器 `exitCode=64`。⇒ 三件事同时被证：①`0|1|2` 契约在集群里真的放行 rank 2；②补丁在**真镜像**里打得进去；③新加的分片完整性门按预期在**读得到 3FS** 的情况下拦住半份权重（这正是「加载几分钟后死在半路 + 整组重载」的那个坑）。权重齐了之后再跑一次同一份 dry-run，应当打到 `DRY_RUN_OK`（⚠️ 但 dry-run **不建模型**，它通过**不代表**模型构造得起来，见 §2.7） |
| **无权重彩排（真的建模型，决定性）** | **失败，且与权重无关**：2026-09-13 21:36–21:47，`manifests/14-dummy-rehearsal-lws.yaml`（真 3 节点 × 8 卡形状，`LOAD_FORMAT=dummy`）；**每个 rank** 都在模型构造约 2 分钟后抛 `AssertionError: 32768 is not divisible by 24`（约束 C），日志 `results/dummy-rehearsal-20260913/leader-failure.log`；容器 crash-loop，`restartCount` 1→5，该 manifest `restartPolicy: None` ⇒ 组不被重建。复盘见 `results/dummy-rehearsal-20260913/README.md` 与 §2.7 |
| kubelet GPU 记账滞后 | 占满 8 卡的 Pod 退出后紧接着再提同形状 Pod 会撞 `UnexpectedAdmissionError ... Requested: 8, Available: 7`，而此时节点实际占用为 0。**再删一次 Pod 即恢复**，不用动 device plugin |
| Volcano gang | `minMember` 不满足时 Pod 一直 Pending。别的线的**瞬时任务**（如 `threefs-smoke/fe-*`）占到 1 张卡就会让整个 gang 卡住 —— 排查时先看「每个节点的**实际空闲卡数**」，不是 `allocatable` |

### 2.6 发布链（踩过的坑，不用再踩）

- 走 `sudo -n -u mch env PUBLISH_ONLY_SLUGS=infra bash scripts/publish-all.sh <tag> 1`。
- **这个仓 `git commit` 就是发布**（`.git/hooks/post-commit` 异步调发布链）；
  我全程用 `POST_COMMIT_DRYRUN=1 git commit` 把提交与上线分开。
- **发布环约每分钟一发**（别的线在持续提交），锁 `/tmp/docs-site-publish-all.lock` 常被占；
  撞上就等 20 s 重试，**不要抢锁、不要排队**。
  但注意：**自动发布是从 HEAD 发的** ⇒ 自己的 commit 通常会被下一轮自动带上线，不必手动发。
- 三道门都真实拦过我，且都拦得对：
  1. **死链门** → 构建片段 `docs-src/*.html` 与 vendored `upstream/model-card.md` 被当站点页扫。
     已改名 `.html.frag` / `.md.upstream`（扫描面 `EXTS=(.md,.html,.htm)`）。**不要改回 `.md`**。
  2. **凭据扫描门** `contains-sensitive-assignment` → 正则
     `(password|passwd|api[_-]?key|access[_-]?token|secret)\s*[:=]\s*\S{4,}`，
     **fail-closed 且无逃生阀**。手册里不要写 `KEY=值` 形态（连 `&lt;...&gt;` 也不行，HTML 转义后 `&` 不匹配 `<`）。
  3. **sources.tsv 指纹锁步门** → 改了 `docs/external/index.html` 必须跑
     `python3 scripts/publish-docs.py refresh sources.tsv`，并与改动放**同一笔**提交。
- 发布链内部的构建会**脱敏改写**产物 ⇒ **闭包清单里的 sha256 ≠ 源文件 sha256**，
  拿两者比对会得出错误结论。要比就比**产物内容**。

### 2.7 ★★ 决定性实测：无权重彩排证明 TP=24 在本集群必死（2026-09-13 21:36–21:47）

**这一条推翻了 §2.2 的「更正 #1」的结论和 §2.3 的可行性结论，也是「本集群跑不了」的最终证据。**

- **用件**：`manifests/14-dummy-rehearsal-lws.yaml` —— 真 3 节点 × 8 卡服务形状，但
  `LOAD_FORMAT=dummy`（SGLang 用**未初始化权重**建模型，不读 checkpoint）。目的正是把
  「24-rank dist init、真张量形状的显存占用、CUDA graph、HTTP、token loop」这条路在**不需要
  475 GiB 权重**的情况下走一遍。
- **结果**：**根本没走到 HTTP**。**每个 rank** 都在模型构造阶段、每次尝试约 **2 分钟**处
  **确定性失败**；容器 crash-loop（`restartCount` 1→5），该 manifest `restartPolicy: None`
  ⇒ 组没有被重建。
- **断言（逐字）**：
  ```
  File ".../srt/models/deepseek_v4.py", line 865, in __init__
    self.wq_b = ColumnParallelLinear(
  File ".../srt/layers/linear.py", line 365, in __init__
    self.output_size_per_partition = divide(self.output_size, tp_size)
  AssertionError: 32768 is not divisible by 24
  ```
- **证据路径（durable，已入库）**：
  `results/dummy-rehearsal-20260913/leader-failure.log`（leader pod 原始日志）与
  `results/dummy-rehearsal-20260913/README.md`（复盘：约束 C 推导、可行 TP 集、
  以及 §2.3 那条「构造通过」是怎么从探针里被误读出来的）。
- **为什么 `LOAD_FORMAT=dummy` 不是借口**：断言在**建 attention 层**（`MQALayer.__init__` →
  `wq_b`）时抛出，**早于任何权重被读**。真实权重跑法会在同一行、同一阶段撞同一堵墙。
- **可复现**：~2 分钟，重跑 `manifests/14-dummy-rehearsal-lws.yaml` 即可 ——
  这不是论证出来的结论，是断言打出来的。
- **推论**：可行集 **B ∩ C = {1,2,4,8}**（§2.2），最大 TP=8 ⇒ 每卡 59.41 GiB 对本机 31.86 GiB
  ⇒ **本集群（3 节点 × 8 × RTX PRO 4500）无法服务该模型**。

---

## 2.9 ★★ TP=24 的几何墙不是墙：dp-attention 让它通过了（2026-09-13 深夜实测）

上一条目（§2.7/§2.8 的更正 #2）说「约束 C ⇒ TP ≤ 8 ⇒ 本集群跑不了」。**它对了一半**：
约束 C 约束的是**注意力并行度**，而注意力并行度 = `tp_size / dp_size`，不是 `tp_size`。

`--enable-dp-attention --dp-size 3`（`--tp-size 24` 是 **world** 大小）⇒ `attn_tp_size = 8`，
而 `wq_b` 是按 `attn_tp_size` 切的（`runtime_context.py:143-144` + `deepseek_v4.py:871-872`）
⇒ `32768 % 8 == 0`，**构造期那条断言按理不再触发**。

⚠️ **但这条「构造通过」目前只是源码推断，没有实测**——写在这里是为了不让下一个人重复我的过度解读：
加 dp-attention 的那一轮**死在更早的** `check_server_args`（`chunked_prefill_size must be divisible by
page_size`），而 `check_server_args` 在 `entrypoints/engine.py:1076 _launch_subprocesses` 里、
**构造之前**跑 ⇒ 那一轮**根本没走到构造**。我一开始把「日志里没有 not divisible by 24」当成了
「构造通过」，那是错的（没走到当然没有）。真正实测过的只有：**不加** dp-attention 时构造期死在
`32768 % 24`（取证 `results/dummy-rehearsal-20260913/leader-failure.log`）。
⇒ 欠一次「钉了 `--chunked-prefill-size 6144` 之后能过 `check_server_args` 并走进构造」的彩排，
到上次失败点约 2 分钟，很便宜。取证目录：`results/dummy-rehearsal-dpattention-20260913/`。

紧接着撞的是另一个**可调**断言：`chunked_prefill_size must be divisible by page_size`
（`arg_groups/validation_hook.py:105`）。从钉住的镜像里读出两条决定性事实：
1. **page_size 对本模型被强制为 256**：`arg_groups/model_overrides/deepseek_v4.py:48,58` 为
   `DeepseekV4ForCausalLM` 声明 `{attention_backend: dsv4, page_size: 256}`，且**声明优先于命令行**
   ⇒ 传 `--page-size` 是死输入。
2. **`chunked_prefill_size` 在验证前会除以 `dp_size`** ⇒ 命令行给的值必须是
   `dp_size × page_size = 3 × 256 = 768` 的倍数。这解释了为什么 `--chunked-prefill-size 8192`
   仍然失败（8192/3 = 2730，2730 % 256 = 170）；**正确值 6144**（→2048/rank），或 12288/24576。
   不钉时的默认值同样非法（<35 GiB 档的 2048 → 682）。

⚠️ **仍未验证**：这条路径**从未走到** KV 分配 / CUDA graph / HTTP / 出 token（dummy 或真实权重都没有）。
「构造通过」不等于「服务得起来」。HBM 预算很紧：engram 留 HBM 时 24 卡约 19.8 GiB/卡权重，
对 `mem-fraction-static 0.80` 的 ≈25.5 GiB/卡静态预算 ⇒ 只剩 ≈5.7 GiB/卡给 KV；把 engram 挪到宿主
（`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` + 布局必须钉 `private`，`shared` 跨 3 节点不可用）
可腾出 ≈7.9 GiB/卡，但要 ≈63 GiB/节点钉住内存、且 pod 的 64Gi 上限要抬。

**如果彩排显示 KV 不够（engram 挪宿主的退路，数字先算好）**：engram 189.13 GiB / 3 节点 =
**每节点 ≈63.0 GiB 钉住内存**（8 个 rank 各 7.88 GiB），而节点 allocatable ≈117.5 GiB ⇒
pod 的 `memory` 请求/上限要从现在的 **64Gi 抬到 ≈96Gi**（64Gi 连表本身都装不下，再加 CUDA context
与运行时开销必 OOM）；布局必须钉 `private`（`shared` 跨 3 pod 不可用）。开关已就绪：
`ENGRAM_HOST_TABLE=1`（entrypoint 默认 0，行为不变；置 1 时自动 export
`SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=private`）。

**文档第三次更正要写什么（等彩排判定后再动）**：现在线上那两页写的是「部署形状不可行（TP 上限 8）」——
它比第一版（「TP=24 可行」）保守，但也不准：真正的结论是「**普通 TP=24 不可行（约束 C 实测），
而 dp-attention 路径（world TP=24 / attn_tp=8 / EP=24）在配置校验层已实测通过，构造与起服仍未验证**」。
彩排一旦给出 `ALL_READY` 或明确的失败断言，就按下面之一改：
* 若构造通过并起得来：把状态段从「不可行」改成「已用 dp-attention 起服（附实测 TTFT/吞吐）」，
  性能表按 `tools/perf_table.py` 回填；
* 若构造本身仍失败：把失败断言原文（`AssertionError: ...`）写进开发文档 ③，并说明 dp-attention
  只解决了配置层的 `page_size`/`chunked_prefill` 两条，没有解决构造；
* 两种情况都要保留「约束 B 绑 tp_size、约束 C 绑 attn_tp = tp/dp」这张表，它是这轮最硬的产出。

**「能不能退成两台节点」——不能，三个独立理由（2026-09-14 算过一遍，别再试）**：
2 节点 = 16 张卡 ⇒ world ≤ 16，而约束 B 要求 `tp_size | 72` ⇒ tp ∈ {1,2,3,4,6,8,9,12}。
① 取 tp=12（最大合法值）：专家按 ep=12 切 ⇒ 268.95/12 = **22.4 GiB/卡**，engram 留 HBM 再 +15.8
   ⇒ 38.2 GiB/卡 > 31.86 ⇒ OOM；
② 把 engram 挪宿主：每个 pod 的宿主表 = 189.13 × (6/12) = **94.6 GiB/pod**，而节点 allocatable
   123 GiB、当时已用 ~20 GiB（available 105–109 GiB）⇒ 表本身就把 pod 撑爆，且 pod 还要留运行时内存；
③ tp=18/24 都要 ≥18 个 rank，而 LWS 的 anti-affinity 是一 pod 一节点、每 pod 8 卡 ⇒ 仍然要 3 台节点。
⇒ **3 台各 8 张空卡是硬需求**，不是保守估计。等窗口/协调那张卡的意义就在这里。

⚠️ **重试被排程挡住（不是配置问题）**：`threefs-smoke/gpu-fe-worker-56c7b897d9-77rn6`（别线的
1 副本 Deployment）当时占着 **h3c1** 的一张卡 ⇒ 只剩 7 张 ⇒ `minMember: 3` 的 gang 一直 Pending。
要跑这条路径（以及最终起服），**h3c0/h3c1/h3c3 必须同时各有 8 张空卡**。
`tools/preflight_v41f.sh` 报的就是这个。

---

## 2.10 ★ 起服形状定为 4 pod × 6 卡（2026-09-14 起），不再是 3 节点 × 8 卡

理由与实测都写在 §2.8/§2.9 与 `results/4x6-rehearsal-20260914/README.md`；一句话版本：
* **3×8 在这台共享集群上常态排不上**（需要三台各 8 张空卡，而 h3c1 有别线长期占 1 张、h3c2 有轮换瞬时 pod）；
* **4×6 每台只要 6 张空卡**，四台当前全部满足 ⇒ 4 个 pod 一次就排上（已实测）；
* 几何完全等价：world tp=24、`tp_size_per_node = 24//4 = 6`（每 pod 用本地 device 0..5）、
  `attn_tp = 24/3 = 8`、`2304/24 = 96`、engram 7.88 GiB/卡；
* **engram 必须走宿主**（`ENGRAM_HOST_TABLE=1`）：实测在 24 rank 下留 HBM 会 OOM
  （`Tried to allocate 7.63 GiB`，卡上已用 24.78、只剩 6.59）；4×6 时宿主表 6×7.88 = 47.3 GiB/pod，
  现有 64Gi 上限够用。

已改：`manifests/03-serving-lws.yaml`（size 4 / minMember 4 / 每 pod 6 卡 / `V41F_GROUP_SIZE=4` /
`ENGRAM_HOST_TABLE=1` / 四节点亲和，`--dry-run=server` 通过）、`tools/preflight_v41f.sh`
（判据改成「四台里至少四台各 ≥6 张空卡」，实测四台全绿）。3×8 的清单仍可用（几何等价），但在这台
集群上不要再用它当默认。

---

## 2.11 ⚠️ 下载器是怎么静默死掉的，以及现在怎么跑（2026-09-14 事故）

**事故**：下载在 **2026-09-14 00:59:59** 停了，直到 09:34 我复查才发现 —— 静默 8.5 小时。
拉取器（orchestrator）与它的 supervisor **同时消失**，两边的日志都停在那一刻，没有 `ORCH_END`、
没有 OOM、主机没重启（uptime 18 天）。astrill 侧 stager 还活着，卡在
`[space] free=12.40 GiB need=18.91 GiB, waiting for puller`（它已经把 00038–00042 五片摆好，
34 GiB 占着 astrill 的盘，而 3FS 这侧没人拉了）。

**根因**：当初是用 `setsid nohup ... &` 拉起的，以为能扛住会话结束。**不能**：`setsid` 只换
进程会话（session），**不换 cgroup**；进程仍属于调用者的 user@.scope，会话/作业被回收时
systemd 会连它一起杀。这也解释了上一轮 session「supervisor 被静默带走」的那次。

**现在怎么跑（已改）**：用 systemd transient unit，跑在系统管理器里，与任何登录会话无关，
并且 `Restart=on-failure` 自动重启：

```bash
sudo systemd-run --unit=v41f-download --collect --property=User=infra \
  --property=WorkingDirectory=/data/dev/infra/ops/deepseek-v41-flash-serving \
  --property=Restart=on-failure --property=RestartSec=30 \
  --setenv=DEST=/3fs/research3fs/data/deepseek-v41-flash-serving/weights \
  --setenv=LOGDIR=/3fs/research3fs/data/deepseek-v41-flash-serving/logs \
  --setenv=LOG=/3fs/research3fs/data/deepseek-v41-flash-serving/logs/orchestrator-supervisor.log \
  --setenv=PARALLEL=16 --setenv=RATE=68 \   # 载荷上限；×1.14 才是外网占用，见 §0.8
  /bin/bash -c 'exec bash tools/orchestrator_supervisor.sh'
systemctl is-active v41f-download     # active 才算在跑
```
重启代价：orchestrator 会把已就位的分片**重新 hash 一遍**，然后从 chunk 台账继续；
stager 侧的 `.part/.chunks` 与 `.drained` 都还在，不会重下。
⚠️ 2026-09-14 09:5x 起这条代价基本消失了：orchestrator 新增**持久化校验缓存**
`<dest>/.verify-cache.json`（键 = 清单路径，值 = size + mtime_ns + 校验过的 sha + 当次清单 sha）。
命中条件四者全等才跳过 hashing，因此「同尺寸换内容」「mtime 变了」「尺寸变了」都仍会被抓出来
（已用 5 条用例实测：冷启 hash 一次、同进程/新进程热启不再 hash、mtime 变动重新 hash、
尺寸变动判 size、同尺寸换内容判 sha）。本次事故后的那次重启（37 片 ≈ 38 min）仍按老代码付了代价，
**下一次重启就是秒级**。

**看护也要跟着改**：会话内的 job 会随会话消失，所以「下载还在不在跑」的**权威判据是
`systemctl is-active v41f-download`**，不是某个后台 job 还在不在。

---

## 3. 下一步该做什么（按顺序）

### 3.1 权重下载 —— 已恢复并正在跑（2026-09-13 20:42 起）

> 下面「暂停时」那段状态**已过期**，保留只为对照。现在的实际状态见本小节末尾。

**恢复后的现状（2026-09-13 20:42+）**：

- 入口：`tools/orchestrator_supervisor.sh`，以 **infra** 身份跑，参数
  `DEST=/3fs/research3fs/data/deepseek-v41-flash-serving/weights`、
  `LOGDIR=/3fs/research3fs/data/deepseek-v41-flash-serving/logs`、
  `LOG=$LOGDIR/orchestrator-supervisor.log`、`PARALLEL=16 RATE=68`（2026-09-14 15:0x 由 80 改为 68，理由见 §0.8）。
  两边日志都在 3FS 的 `logs/` 下（`orchestrator.log` = 拉取侧，astrill 上
  `/var/tmp/v41f-stage/stage.log` = 取件侧）。
- 启动时已核对：**41/89 个文件已校验就位（119.20 GiB），待取 48 个（356.07 GiB）**；
  跑满 80 Mbps 上限约需 **12 小时**（两个 engram 分片 94.6 GiB ×2 占了大头）。
- 提示：**80 Mbps 上限是实测成立的**：2026-09-13 21:2x 在 astrill 上按 chunk 台账点算，
  180 s 完成 27 个 64 MB chunk = **76.7 Mbps payload**（限速器按每 6.4 s 一个 chunk 排程，
  与 80 Mbps 一致；略低是 chunk 量化）。注意别拿节点网卡 `rx_bytes` 去核对这个数——
  拉走 staging 的 LAN 流量、ssh 会话、VPN 封装都算在同一张卡上，会把仪表读高。
  已知偏差：读网络发生在计费之前 ⇒ 起跑时最多 `--parallel × --chunk-mb`（默认 1 GiB）的超前预取，
  持续速率不受影响（见 review 记录）。
- 判定行：`V41F_DOWNLOAD PASS files=89/89 bad=[]`。
- **进度快照（2026-09-13 21:27，可按此判断是否在轨）**：89 个文件里 **46 个**已按大小就位，
  缺 **43 个 = 321.65 GiB** —— 其中 **24 个分片**（两个 94.6 GiB engram 大分片 + 22 个 ~6.9 GiB
  中等分片），另有 **19 个非分片小文件**（`inference/*`、`encoding/*`、`evaluation/README.md`、
  `README.md`… 全是**嵌套路径**，排在 worklist 末尾，加起来不到 1 MB）。
  按实测 76.7 Mbps 加 LAN 空转估算 ≈ **10.3 h**，ETA 次日早 8 点前后。
  核对是否卡住：`ls /3fs/.../weights/*.safetensors | wc -l` 应从 24 单调涨到 48；
  取件侧看 `stage.log` 的 `progress ok=N/48`。
- 自愈能力（都已实测过）：stager 死掉 → puller 自己重算 worklist 并重启它；
  stager 中途被杀 → 从 `<path>.drained` 续传，不重下整文件；单实例由两个 flock 保证
  （`/var/tmp/v41f-stage/.astrill_stage.lock` 与 `/tmp/v41f-orchestrate-<dest哈希>.lock`）——
  **重复拉起 supervisor 不会再产生第二个 puller/stager**。
- ⚠️ 两个 94.6 GiB 的 engram 分片必须走**分段**路径（`--segment-bytes`，默认 20 GiB）：
  astrill 卷只有 98 GB，**装不下**整文件；老版本会在这里 `wait_space()` 无声卡死。
  先把它们的账算清楚，免得把「正常的长静默」当成卡死（2026-09-13 算过一遍）：
  `k=5`、每片 **18.912 GiB**（末片短 4 B / 13.7 KB），单片取件 **~177 min**（按实测 76.7 Mbps），
  加上拉回 LAN 的 14 min ⇒ **一个大分片约 3.2 h，两个合计约 5.9 h**（占剩余时间的大头）。
  超时余量都够：puller 的 `cat` 超时 3600 s vs 实测传输 173 s；stager 的 drain 超时 1800 s vs
  261 s（含 20 GB 在 3FS 上 fsync 的时间）；整文件 sha256 约 3.4 min vs `--assemble-timeout` 1800 s。
  每片要 `18.91 GiB + 3 GiB` 余量，而流水线是「取一片 → 被拉走 → 再取下一片」，所以 astrill 的空闲
  始终够（实测同期 ~65 GiB）。**因此：大分片进行中 40 分钟没有新日志行是正常的** ——
  判停滞要看「piece 计数 / 本地分片数」有没有变，不要看日志时间戳。

<details><summary>暂停时刻的旧状态（仅供对照，已过期）</summary>

**当前状态：集群侧拉取进程已经死了，astrill 侧还在跑。**

> **暂停时已把 astrill 侧 stager 也停掉**（honor「暂停全部工作」）。它是可续传的，
> 所以重启代价很小：`model-00023` 留着 `.part` + `.chunks`（7.4 GB），从断点继续，不会从零重来。

- astrill 侧 stager **已停**（原 pid 1254672，跑满 5 h）。原来的启动方式：
  `cd /var/tmp/v41f-stage && setsid nohup python3 astrill_stage.py --worklist worklist.json \
   --dest /var/tmp/v41f-stage --parallel 16 --rate-mbps 80`
  停之前进度：`ok=20/68 staged_bytes=132.75 GiB rate=65.0 Mbps`，卡在 `model-00023`。
  ⚠️ 注意它当初是用 `setsid` 拉起的 ⇒ 杀父进程没用，要 `pgrep -f "[a]strill_stage.py"` 按 PID 杀。
  ⚠️ 断点续传靠 `*.chunks`（分块台账）；**别删 `.part` 和 `.chunks`**，删了就真从零开始。
- 集群侧 orchestrator **已死**：`logs/orchestrator.log` 最后一行停在
  `pulled=13 (89.5 GiB/475.3 GiB) ... [18/68] model-00020`，mtime `18:29`。
  `logs/orchestrator-supervisor.log` 只有 15:38 的启动两行 —— supervisor 被静默带走（很可能父会话结束）。
- **3FS 上现有 19/48 分片、120 GB**。

**恢复办法**：重新拉起 supervisor（脚本在 `tools/orchestrator_supervisor.sh`），
它会在 astrill 侧恢复 `astrill_stage.py`（若已死）并在集群侧恢复拉取。
⚠️ 拉取必须是 **infra 账户**、日志目录用参数传（`LOGDIR`）；3FS 目标目录属主是 `infra:infra 0775`。
⚠️ astrill 侧那个 stager **已经在下**，重启 supervisor 前先确认它没被重复拉起（会双份占带宽）。
判定用件：`tools/orchestrate_v41f_download.py`（含 `_VERIFIED` 缓存，避免每轮重算 475 GiB 的 sha256）。

</details>

### 3.2 「权重齐了之后的顺序」—— 只对形状成立的那台机器有效

> ⚠️ **在本集群（3 节点 × 8 卡，TP=24）上，这一节跑不通：第 3 步的后半段
> （`kubectl apply -f manifests/03-serving-lws.yaml`）就是必死点。**
> 2026-09-13 21:36–21:47 的无权重彩排实测（§2.7）表明：TP=24 的 `wq_b` 断言
> `32768 is not divisible by 24` 在**任何权重被读之前**就抛出，权重齐不齐都不影响 ——
> 即 `kubectl apply -f manifests/03-serving-lws.yaml` 之后约 2 分钟、**每个 rank 同时**失败，
> 容器重启（`03-serving-lws.yaml:68` 是 `RecreateGroupOnPodRestart`）⇒ 组反复重建、白烧 24 张卡。
> 在这台机器上，下面**只有第 0–2 步和第 3 步的前半段（apply CM + dry-run 门）**有意义，
> 而且 dry-run 门是 GPU-free、**不建模型**的 ⇒ 它打出 `DRY_RUN_OK` **不代表**模型构造得起来，
> 别把它当成可行性门。下面 0–7 步对 **8×80GB / TP=8** 那台机器依然是正确顺序（§6）。

0. **先确认三台目标节点各有 8 张空卡**（`kubectl describe node` 的 Allocated 表 + 节点上
   `nvidia-smi`，**别只看 allocatable**）：h3c0 历史上被瞬时任务占过 GPU0，gang 的
   `minMember: 3` 会让整个组一直 Pending。ResourceQuota `v41f-capacity` 把 GPU 卡在
   **恰好 24**，没有任何 overlap 余量。
1. 校验 **48/48 分片 + sha256** 与 manifest 一致（判定行 `V41F_DOWNLOAD PASS files=89/89`）；
2. `sudo -n -u infra` 把 `/data/k8s/v41f-weights`（本地冻结回滚锚，30 GB）保留不动；
3. `kubectl apply -f manifests/04-entrypoint-cm.yaml`（**必须**：vocab-pad 补丁 +
   rank 契约 0|1|2 + 分片完整性前置检查都在里面）→ **先跑 GPU-free 的 dry-run 门**：
   `kubectl apply -f manifests/09-dryrun-lws.yaml`，等 3 个 pod 打出 `DRY_RUN_OK`
   （它会真读 3FS、真打补丁、真走 rank 契约，但不占卡），然后
   `kubectl delete leaderworkerset v41f-flash-dryrun`。
   再 `kubectl apply -f manifests/03-serving-lws.yaml`（PodGroup + Service + LWS，3 节点 TP24）。
   ⚠️ **本集群的必死点就在这后面**（见本节顶部与 §2.7）：TP=24 建 attention 层时 `wq_b` 断言失败，
   与权重是否齐无关；这条命令只应在 B ∩ C 允许的形状（TP ≤ 8）上跑。
   ⚠️ 这一步顺序不能省：dry-run 只用 1 CPU/1 GiB × 3，却能挡住「补丁打不进去 / rank 契约不对 /
   权重不全」这三类要烧 24 张卡几十分钟才暴露的问题。
   ⚠️ 集群里那份 **live ConfigMap 可能还是旧的**（rank 契约 `0|1`，会让 pod index 2 exit 64）
   —— apply 之后确认一遍容器里那份脚本已经是 `0|1|2`；
4. 等 Rank 全部 `Init torch distributed begin` → `Load weight begin` → 起 HTTP。
   ⚠️ **本集群上等不到这一步**：会先在模型构造期抛 `AssertionError: 32768 is not divisible by 24`
   （§2.7），日志形状与 `results/dummy-rehearsal-20260913/leader-failure.log` 一致。
   leader 现在带 `readinessProbe: /health`（**故意没有 livenessProbe**：启动期 autotune 会被杀），
   所以 `kubectl get pod` 的 Ready 就是「引擎真的在答」，可以据此判断。
   ⚠️ **第一次起服要盯着 `restarts` 看**：LWS 是 `restartPolicy: RecreateGroupOnPodRestart`
   （`03-serving-lws.yaml:68`，生产该有的行为），一旦容器在**权重加载期**退一次，整组会重来一遍
   475 GiB 的加载。所以第一轮不要盲等冒烟脚本：`smoke_v41f.sh` 第 1 步会打印各 pod 的
   `restarts=[…]`，**只要 restart 数在涨就先 `kubectl delete leaderworkerset v41f-flash-serving`
   把循环掐掉**（pod 与日志会保留一会儿），读完 leader 日志再决定是改参数重来还是继续等。
5. 冒烟：`tools/smoke_v41f.sh`（会等 Ready，`STARTUP_TIMEOUT` 默认 3600 s；
   /health、/v1/models、一次 completion、然后自动接压测）；
6. 压测：`tools/bench_v41f.py`（延迟 + 吞吐）；
7. **把实测数据回填进《用户手册》的性能表**（该表现在**故意留空**，不要填估算值），
   再走 §2.6 的发布流程发一版。**别手抄**：`python3 tools/perf_table.py` 读
   `results/smoke-<stamp>/bench.json`，直接打印要粘贴的那 4 行 HTML
   （重复轮取中位、缺档会 WARN、`--check` 在压测门没过时 exit 1），
   字段对应关系（表在 `docs-src/user-guide-body.html.frag:120-129`，列是并发档 c1/c2/c4/c8）：
   `output tok/s` ← `output_throughput`；`TTFT 中位 / P99` ← `ttft_median_ms` / `ttft_p99_ms`；
   `TPOT 中位` ← `tpot_median_ms`；`完成 / 失败` ← `completed` / `failed`。
   ⚠️ 同一页 `:25` 的「当前状态：未上线。」和 `:121` 的「待回填。」也要一起改，
   否则页面会自相矛盾；改完必须重跑 `tools/build_doc.py`（见 README「两份对外文档」）
   再提交，**只改 frag 不重建 = 线上还是旧页**。

### 3.3 工作树状态（2026-09-13 第二 session 之后）

已全部提交，工作树对这个目录是干净的：commit `e8ba56a5f`（分段下载 pipeline + rank 契约修复 +
清单加固 + 文档更正），发布链当轮 `发布 PASS tag=20260913-commit-203849`（更正已上线）。
本目录之外的工作树改动属于别的线，**不要顺手提交**。

> **补记（2026-09-13 无权重彩排之后的修正）**：按 §2.7 的证据，同一轮里改了**四个文件**并
> **都未提交**（本仓 `git commit` 会触发自动发布，按规则没提交）：本文件
> （§1/§2.2/§2.3/§2.5/§2.7/§3.2/§4.3/§4.4/§6）、`ANALYSIS-vram.md` §9（+§1/§4 的存留结论）、
> `docs-src/dev-doc-body.html.frag`（③ 更正 #2）、`docs-src/user-guide-body.html.frag`（状态与形状）；
> 另有 `manifests/04-entrypoint-cm.yaml`（新增 `LOAD_FORMAT` 钩子）与新增的
> `manifests/14-dummy-rehearsal-lws.yaml`、`results/dummy-rehearsal-20260913/`。
> 本文件最近一次提交是 `88645c074`。**接手第一步先 `git status` / `git diff --stat -- ops/deepseek-v41-flash-serving/`，
> 不要凭这段文字判断哪些文件改过。** 已发布的 `docs/external/*.html` 仍是旧版（仍写着
> 「TP24 可行 / 本集群跑不了已被推翻」），所以真正的待办只剩：**重建两个页面 + 提交 + 发布**。

---

## 4. 现场清单（暂停时刻）

### 4.1 数据

| 位置 | 内容 |
|---|---|
| `/3fs/research3fs/data/deepseek-v41-flash-serving/weights` | **19/48 分片，120 GB** + config/index/tokenizer（属主 `infra:infra`） |
| `/3fs/research3fs/data/deepseek-v41-flash-serving/logs` | `orchestrator.log`、`orchestrator-supervisor.log` |
| `/data/k8s/v41f-weights` | 本地冻结回滚锚，30 GB，**别动** |
| astrill `/var/tmp/v41f-stage` | **已停止下载**（遵暂停指令）；26 GB 已 staging、3 个 `.safetensors` 就绪；`model-00023` 留 `.part`+`.chunks` 可续传，**别删** |

### 4.2 集群

- 命名空间 `vllm-v41-serving` **已清空**（暂停时删掉了 LWS 与 PodGroup）。
  ⚠️ 这是**暂停时刻**的快照：2026-09-13 21:36–21:47 又在这个命名空间里起过
  `manifests/14-dummy-rehearsal-lws.yaml`（crash-loop，`restartPolicy: None`）——
  本次修正没有集群访问权，**未核对它是否已被删**，下次接手先 `kubectl -n vllm-v41-serving get pods`。
- h3c0 / h3c1 / h3c3 各 8 卡；h3c2 只有 7 张可用。
- 3FS 实测：写 232 MiB/s、单流读 700 MiB/s、**三节点并发读 2218 MiB/s**；空闲约 18.86 TB。

### 4.3 文档（**已上线，不要重发除非你改了内容**）

- 《开发文档》`docs/external/subsystems/deepseek-v41-flash.html`（8 节 + 7 条坑）
- 《用户手册》`docs/external/deepseek-v41-flash-agent-guide-20260913.html`（性能表**留空待回填**）
- 主页索引行已加：`docs/external/index.html`
- 发布白名单已 `--force` 放行，`ops/docs-site/sources.tsv` 指纹已刷新
- ⚠️ **文档里关于 TP 的结论写着「本集群硬件跑不了」——这句话是（又一次）对的，不要去推翻它。**
  §2.3 的补丁**没有**能力推翻它（约束 C，见 §2.2 / §2.7）。真正的待办是反过来：把发布物里
  **后加的那条「已被补丁推翻」修正块改回去** —— 源文件（`docs-src/dev-doc-body.html.frag` ③、
  `docs-src/user-guide-body.html.frag`、`ANALYSIS-vram.md` §9）在本轮已改好，
  **但 `docs/external/` 下的发布物还是旧页**，所以还差「重建 + 提交 + 发布」这三步（见 §3.3 补记）。

### 4.4 代码位置

```
ops/deepseek-v41-flash-serving/
├── ANALYSIS-vram.md              # 显存账 + §9 的 TP 约束推导（其「补丁后可行」结论已作废，见 §2.7）
├── README.md                     # 三段式说明 + 所有探针的用途
├── manifests/
│   ├── 03-serving-lws.yaml       # 生产形状：3 节点 TP24（本集群必死，见 §2.7；只对 TP≤8 的机器成立）
│   ├── 04-entrypoint-cm.yaml     # 补丁在这里（V41F_VOCAB_PAD_PATCH）—— 正确但非承重，见 §2.3
│   ├── 11-nccl-smoke.yaml        # 24-rank NCCL 预飞（已通过）
│   ├── 12-arch-probe.yaml        # 早启探针（部分权重跑 launch_server）
│   ├── 13-vocab-pad-probe.yaml   # 旧探针：其「TP=24 构造通过」结论无持久证据、已作废（§2.3）
│   └── 14-dummy-rehearsal-lws.yaml # ★ 无权重彩排：2 分钟复现约束 C 的必死断言（§2.7）
├── results/
│   └── dummy-rehearsal-20260913/ # ★ 决定性证据：leader-failure.log + README.md（§2.7）
├── tools/                        # astrill_stage / orchestrate_v41f_download /
│                                 # orchestrator_supervisor / bench_v41f / smoke_v41f / build_doc
├── docs-src/*.html.frag          # 两份文档的正文源（build_doc.py 组装）
└── upstream/                     # vendored 参考件（含 sglang-encoding-dsv41.py）
```

---

## 5. 环境要点（照抄即可）

```bash
# k8s
source ~/.kube/dsh-lan-env.sh          # 或 KUBECONFIG=/home/mch/.kube/h3c-gpu-admin.conf
kubectl -n vllm-v41-serving get pods

# 到集群节点（infra 账户）
sudo -n -u infra ssh -o BatchMode=yes -o StrictHostKeyChecking=no infra@192.168.1.190   # h3c0
#                                                                    ...191 h3c1 ...192 h3c2 ...193 h3c3

# 到 astrill（唯一的外网出口；本机 shell 走策略代理，只放通 127.0.0.1/内网）
sudo -n -u infra ssh -o BatchMode=yes -o StrictHostKeyChecking=no infra@astrill

# 发布（必须以 mch 跑）
cd /data/dev/infra/ops/docs-site && sudo -n -u mch env PUBLISH_ONLY_SLUGS=infra \
  bash scripts/publish-all.sh "<tag>" 1
```

- 本机 shell 出网被策略代理拦（RFC1918 也拦）⇒ 需要
  `NO_PROXY=127.0.0.1,localhost,192.168.0.0/16`；外网一律经 astrill。
- 重装 YAML 里的内嵌脚本时：**heredoc 的正文顶格会破坏 YAML 块标量**（我踩了三次）。
  用单行 `python3 -c "..."`。
- `pkill -f <pattern>` 会匹配到自己的 `bash -c` 行并自杀 —— 用 `[x]` 括号模式或按 PID 杀。

---

## 6. 待用户决策 / 已知取舍

> **2026-09-13 21:47 换表**：下面旧第 1/2 条建立在「补丁让 TP=24 可行」这个前提上，而该前提已被
> §2.7 的无权重彩排推翻（TP=24 在 `wq_b` 上必死）。旧文**原样保留**供审计，**现在的真实选项**
> 在折叠块之后。

<details><summary>旧第 1–3 条（前提已作废，保留供审计）</summary>

1. **权重还要不要下完**：**要 —— 就是给本集群（3 节点 × 8 卡，TP=24）下的**。
   > **【已作废 2026-09-13 21:47 —— 见 §2.7】下面这条「更正」本身是错的（只算了 A 和 B，漏了约束 C）：**
   > **更正（第二 session，2026-09-13）**：原文「在 8×32GB 上仍跑不了（§2.2 的 B 约束把 TP 压到 ≤8）」
   > **是错的**：把 TP 压到 ≤8 的是**约束 A**（词表整除），不是 B —— ≤8 是 A∩B 在无补丁时的交集；
   > §2.3 的补丁解除 A 之后，TP=24 满足 B（2304/24 = 96，96 % 32 = 0）。
   > 所以权重的用途是**本集群的生产形状**（入口脚本默认 `TP_SIZE=24`），8×80GB 那条路降为备选。
   > ⚠️ **仍未验证**：补丁只证到「模型构造通过」，**权重加载完成 / 起 HTTP / 出第一个 token
   > 都没跑过**（当前 19/48）—— 见本节第 2 条。
2. **本集群能否真正服务**：§2.3 的补丁让 TP=24 的**模型构造**通过，但
   **还没有走到「权重加载完成 + 起 HTTP + 出第一个 token」**（因为权重没齐）。
   所以「补丁之后能不能真正服务」仍是**未验证**的最后一环 —— 别把它当成已知结论。
3. 若要走 8×80GB 那条路，本仓库的 manifests 与入口脚本基本可复用，
   去掉补丁即可（TP=8 时补丁是 no-op）。

**作废理由**：第 2 条的问法「补丁之后能不能服务」本身已被跳过 —— 彩排实测 TP=24 **连模型构造都过不去**
（`AssertionError: 32768 is not divisible by 24`，§2.7），所以「最后一环」不是权重加载，而是几何约束 C。
第 3 条的内容仍然成立，直接继承为下面的选项 2。

</details>

**现在的三个真实选项**（前提：本集群 3 节点 × 8 卡 × 31.86 GiB/卡，可行 TP ≤ 8）：

1. **【本集群唯一剩下的想法 —— 未验证，且有已知障碍】混合并行**：attention 走 **TP=8**、
   experts 走 **EP=24**，并把 **engram 表 offload 到宿主内存**
   （`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE`；engram 进宿主 RAM 后每卡 HBM 约 **13 GiB**）。
   **一次都没试过。** 而且仓库里已记录：`shared` host-table 布局需要**单一 PID namespace**，
   3 节点 LWS group 不满足这一点 ⇒ 这是**开放问题，不是一份能照做的计划**。
2. **【换硬件】8×80 GB、TP=8**（59.41 GiB 权重/卡）：现有 manifests 与入口脚本基本可复用，
   去掉补丁即可（TP=8 时补丁是 no-op）。**475 GiB 的下载对这条路仍然有用** ⇒ 下载不必停；
   本集群的 24 张卡对这条路没有帮助。
3. **【停止】** 接受本集群服务不了该模型，停止烧 24 张卡，把已下到的权重、探针、
   `results/dummy-rehearsal-20260913/` 与两份文档留档。

> **关于下载**：它服务的是**选项 2**（以及将来任何混合形状，用的是同一份 475 GiB），
> 不服务本集群（本集群 TP 上限 8 ⇒ 每卡需 59.41 GiB，而只有 31.86 GiB）。
> 「还要不要下完」= 「打不打算上 8×80GB 的机器」，与「本集群能不能跑」
> 已经解耦。**下载本身不是白费**，但也别再用它当作「本集群快能跑了」的理由。
