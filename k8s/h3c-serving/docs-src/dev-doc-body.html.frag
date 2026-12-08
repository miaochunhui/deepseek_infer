<a href="https://docs.ai4everyone.top/projects/infra/" style="position:fixed;top:14px;right:16px;z-index:99999;font-family:system-ui,-apple-system,Segoe UI,Roboto,Helvetica Neue,Arial,PingFang SC,Microsoft YaHei,sans-serif;font-size:14px;line-height:1.4;padding:6px 12px;background:#2a5db0;color:#ffffff;text-decoration:none;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,0.25);">← 回到 infra 主页</a>
<div class="wrap">
<header class="top">
<h1>DeepSeek-V4.1-Flash 推理服务</h1>
<p class="sub">维护者配置档案：DeepSeek-V4.1-Flash（552B MoE / CED）在 h3c GPU 集群上的显存账、供应链、清单与已知坑——部署形状已定：world TP=24 / attn_tp=8 / dp_size=3 / EP=24，4 Pod × 6 卡，engram 表落宿主内存（见 ③ 更正 #3）；<b>服务已上线</b>（2026-09-15 <code>SMOKE PASS</code> / <code>BENCH PASS gates=16</code>，见 ③ 更正 #4）。</p>
<div class="meta">
<span class="chip ">已上线（4 Pod × 6 卡 / dp-attention / engram 宿主表）；SMOKE PASS · BENCH PASS gates=16/16（见 ③ 更正 #4）</span>
<span class="chip ">552B MoE / 40 层 CED</span>
<span class="chip ">权重 475.24 GiB</span>
<span class="chip ">4 Pod × 6 卡 = 24 rank</span>
<span class="chip ">SGLang dev-dsv41</span>
<span class="chip ">更新 2026-09-15</span>
</div>
</header>
<nav class="toc"><ol>
<li><a href="#s1">① 是什么</a></li>
<li><a href="#s2">② 模型形态（实测）</a></li>
<li><a href="#s3">③ 显存账：为什么不是 1 个节点</a></li>
<li><a href="#s4">④ 部署形态与清单</a></li>
<li><a href="#s5">⑤ 供应链：镜像 / 权重 / 存储</a></li>
<li><a href="#s6">⑥ 部署与回滚</a></li>
<li><a href="#s7">⑦ 已知坑与排查</a></li>
<li><a href="#s8">⑧ 权威源与复算</a></li>
</ol></nav>

<section id="s1">
<h2>① 是什么</h2>
<p class="lead">一句话：<strong>把 DeepSeek-V4.1-Flash（552B MoE，MIT 许可，2026-09-10 发布）作为 OpenAI 兼容推理服务跑在 h3c GPU 集群上</strong>——单实例、单 endpoint、跨 4 个节点 24 个 rank 做 world TP24。<b>形状已定</b>（③ 更正 #3）：<code>--tp-size 24 --dp-size 3 --ep-size 24</code>（<code>attn_tp = 8</code>）+ 4 Pod × 6 卡 + engram 表落宿主内存。<b>✅ 服务已上线</b>（2026-09-15 实测）：4/4 Pod Ready、restarts 0，已走到 KV 分配 / CUDA graph / HTTP 并出 token；冒烟 <code>SMOKE PASS</code>、压测 <code>BENCH PASS gates=16 failed=0</code>（见 ③ 更正 #4）。</p>
<p>服务形态：<code>LeaderWorkerSet</code>（4 Pod，每 Pod 6 卡、一 Pod 一节点）→ 只有 leader 监听 HTTP → <code>ClusterIP</code> Service <code>vllm-v41-serving/v41f-flash-openai:8082</code> → 使用者经 <code>kubectl port-forward</code> 访问。命名空间 <code>vllm-v41-serving</code>。</p>
<p>为什么值得单独建档：这是本集群第一次跑<b>权重超过单节点显存</b>的模型。V4-Flash 时代 148.7 GiB 塞进 8×32GB 就行；V4.1-Flash 是 475.24 GiB，<b>同一个 8×32GB 节点无论如何都放不下</b>——节点数、并行度、engram 表放哪，都是被这个数逼出来的。</p>
</section>

<section id="s2">
<h2>② 模型形态（实测）</h2>
<p>权重体积不是估算：对 HuggingFace/ModelScope 上 48 个 shard 逐个发 HTTP Range 只取 safetensors 头，拿到全部 <b>96,085 个张量</b>的 dtype+shape 后按名字分桶求和。</p>
<div class="tw"><table>
<thead><tr><th>组成</th><th>体积</th><th>占比</th><th>精度</th></tr></thead>
<tbody>
<tr><td>routed MoE experts</td><td>268.95 GiB</td><td>56.6%</td><td>FP4（两两打包进 int8）</td></tr>
<tr><td><b>engram 条件记忆</b></td><td><b>189.13 GiB</b></td><td><b>39.8%</b></td><td>FP8 + ue8m0 scale</td></tr>
<tr><td>mtp / DSpark draft</td><td>7.39 GiB</td><td>1.6%</td><td>混合</td></tr>
<tr><td>attention</td><td>4.87 GiB</td><td>1.0%</td><td>FP8</td></tr>
<tr><td>embed / head</td><td>2.47 GiB</td><td>0.5%</td><td>BF16</td></tr>
<tr><td>shared expert</td><td>1.32 GiB</td><td>0.3%</td><td>FP8</td></tr>
<tr><td>vision encoder + aligner</td><td>0.77 GiB</td><td>0.2%</td><td>BF16</td></tr>
<tr><td>other dense / mHC</td><td>0.35 GiB</td><td>0.1%</td><td>BF16 / FP32</td></tr>
<tr><td><b>合计</b></td><td><b>475.24 GiB</b></td><td>100%</td><td>= 510,286,023,000 B</td></tr>
</tbody></table></div>
<p>与官方 <code>model.safetensors.index.json</code> 的 <code>total_size</code> 字段逐字节一致。架构要点：552B backbone、40 层 Causal Encoder–Decoder（20 encoder + 20 decoder）、384 路由专家 top-6 + 1 共享专家、<b>KV cache 890 bytes/token</b>（FP4 主 KV，约 V4-Flash 的 1/4）、1M 上下文、DSpark 内置投机解码、原生视觉。</p>
<p class="warn">关键推论：<b>engram 一张表就占 39.8%</b>。它是否必须待在显存里，直接决定要几个节点（见 ④）。</p>
</section>

<section id="s3">
<h2>③ 显存账：为什么不是 1 个节点</h2>
<p class="warn"><b>★ 本块结论已五次修正（2026-09-13 → 2026-09-15）。当前生效的是更正 #4：更正 #3 的形状已上线服务，冒烟与压测都过了。</b>
<b>更正 #4（2026-09-15 实测）：</b>4 个 serving Pod 全部 <code>Running</code>、<code>Ready 4/4</code>、<code>restarts 0</code>（4 节点 24 rank）；<code>/health</code> 与 <code>/v1/models</code> 返回 200，一次真实 completion 返回 200（<code>pong</code>）；<code>SMOKE PASS</code>、压测 <code>BENCH PASS gates=16 failed=0</code>（c1/c2/c4/c8 四档 × 每档 8×并发 请求 × 3 轮，结果见 <code>results/smoke-20260915T013831+0800/bench.json</code>）。<b>不许拔高的边界</b>：单副本（LWS <code>replicas=1</code>）、单 endpoint，无多副本 / 滚动升级；只在 <code>max_model_len=131072</code> 下测过，更长上下文<b>未测</b>，持续负载与 SLA<b>未测</b>。
更正 #3（2026-09-14 实测，结论仍成立，已被 #4 推进到上线）：一个满足全部实测约束的形状已被找到，并在真集群上一路跑到 <code>Load weight begin. avail mem=30.75 GB</code>——
<b>world <code>tp_size = 24</code>、<code>dp_size = 3</code>（⇒ <code>attn_tp = 8</code>）、<code>ep_size = 24</code>，排成 4 Pod × 6 卡，engram 表落宿主内存</b>
（<code>ENGRAM_HOST_TABLE=1</code>，布局钉 <code>private</code>）。更正 #2 的「本集群跑不了」<b>已被推翻</b>。
⚠️ 2026-09-14 当刻范围要说死的是：<b>这条路径从未走到 KV-cache 分配、CUDA-graph capture、HTTP 服务或一个 token</b>——这一条已被 2026-09-15 的更正 #4 取代（现在全走到了）；下面「实测 / 未实测」两栏是那时的留痕。</p>
<h3>更正 #3（2026-09-14）：四条约束各自绑什么</h3>
<p>四条约束全部实测过。注意 A 与其余三条性质不同：B/C/D 是形状<b>必须满足</b>的约束，A（词表整除）是被 vocab-pad 补丁<b>解除</b>的约束——而因为 world TP=24 本身并不整除 129280，这个补丁是<b>承重件</b>，不是空操作。此前两版文档在这里错了两次：一次把 A 当成不可解除的承重墙，一次把 C 绑到了 world <code>tp_size</code> 上。</p>
<div class="tw"><table>
<thead><tr><th>约束</th><th>绑的是谁</th><th>实测依据</th><th>推出的要求</th></tr></thead>
<tbody>
<tr><td>A 词表整除 <code>129280</code></td><td><b>world <code>tp_size</code></b>（由补丁解除）</td><td><code>AssertionError: 129280 is not divisible by 24</code>（不打补丁时，<code>vocab_parallel_embedding.py:73</code>）；<code>129280 = 2^8 × 5 × 101</code>，<code>129280 % 24 = 16</code>；补丁体在 <code>04-entrypoint-cm.yaml:102-105</code></td><td>不打补丁：<code>tp_size</code> 必须整除 129280（⇒ 排除 24）。打了补丁：词表被补齐，A 不再拦 24 ⇒ <b>补丁是本形状的承重件</b>。「A 不承重」是更正 #2 的读法，那时 C 把 world TP 压到 2 的幂（都整除 129280），所以看不出差别</td></tr>
<tr><td>B FP8 <code>block_n = 32</code></td><td><b>world <code>tp_size</code></b></td><td><code>ValueError: output_partition_size = 144 is not divisible by block_n = 32</code>（<code>fp8.py:552</code>；144 × 16 = 2304 = <code>moe_inter_dim</code>）</td><td><code>output_partition_size = moe_inter_dim / tp_size = 2304 / tp_size</code> 必须整除 32 ⇒ <b><code>tp_size</code> 必须整除 72</b>（24 | 72 成立：2304/24 = 96，96 % 32 == 0）</td></tr>
<tr><td>C attention <code>wq_b</code></td><td><b><code>attn_tp = tp_size / dp_size</code></b>（不是 world <code>tp_size</code>）</td><td><code>AssertionError: 32768 is not divisible by 24</code>（<code>deepseek_v4.py:865</code> 的 <code>self.wq_b = ColumnParallelLinear(</code> → <code>linear.py:365</code> 的 <code>divide()</code>）；dummy 排练实测，日志 <code>results/dummy-rehearsal-20260913/leader-failure.log</code></td><td><code>wq_b</code> 输出 = <code>num_attention_heads × head_dim</code> = 64 × 512 = <b>32768 = 2^15</b> ⇒ <b><code>attn_tp</code> 必须是 2 的幂</b>（<code>attn_tp=24</code> 即实测失败）</td></tr>
<tr><td>D engram 分片</td><td><b>world <code>tp_size</code></b>（不是 <code>attn_tp</code>、不是 <code>ep</code>）</td><td>表按 world tp_size 分片：<code>189.13 GiB / 24 = 7.88 GiB/卡</code></td><td>表摊在全部 <b>24</b> 个 rank 上——这正是它必须落宿主内存的原因（24 卡 × 7.88 GiB 在 HBM 里放不下，实测 OOM 见下）</td></tr>
</tbody></table></div>
<p>另有一条实测的 rank → 设备映射（决定每个 Pod 用本地哪几张卡）：<code>gpu_id = tp_rank % tp_size_per_node</code>，
其中 <code>tp_size_per_node = tp_size // nnodes</code>（<code>engine.py:875-879</code>；DP 控制器用同一公式，<code>data_parallel_controller.py:674</code>）。
4 Pod × 6 卡时 <code>tp_size_per_node = 24 // 4 = 6</code> ⇒ 每个 Pod 用本地 device 0..5。</p>
<h3>更正 #3 选定的形状</h3>
<div class="tw"><table>
<thead><tr><th>项</th><th>取值</th><th>为什么</th></tr></thead>
<tbody>
<tr><td>world / attn / expert 并行度</td><td><code>--tp-size 24 --dp-size 3 --ep-size 24</code>（<code>--enable-dp-attention</code>）</td><td><code>attn_tp = 24 / 3 = 8</code>（32768 % 8 == 0，过 C）；<code>2304 / 24 = 96</code>（96 % 32 == 0，过 B）</td></tr>
<tr><td>Pod 形状</td><td><b>4 Pod × 6 卡</b>（24 rank），不是 3 Pod × 8 卡</td><td>几何完全等价（同一个 world tp=24），但<b>每台只要 6 张空卡而不是 8 张</b>：这台共享集群上别线的 worker 占着 h3c1 一张卡、h3c2 上有轮换的冒烟 Pod。实测：4-Pod gang 第一次就排上；3-Pod 形状反复停在 Pending</td></tr>
<tr><td>engram 表</td><td>宿主内存：<code>SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1</code>，布局钉 <code>private</code></td><td>留 HBM 实测 OOM（见下）。宿主表 6 rank × 7.88 GiB = <b>47.3 GiB/Pod</b>，现有 64Gi 上限盖得住（实测约 60 GiB 占用，无 cgroup OOM）。<code>shared</code> 布局要求所有 TP rank 在同一个 PID namespace，跨 Pod 用不了</td></tr>
<tr><td><code>chunked_prefill_size</code></td><td><code>6144</code></td><td>必须是 <code>dp_size × page_size</code> 的倍数，而 DSV4 model override 把 <code>page_size</code> 强制为 <code>256</code> ⇒ 取 3 × 256 = 768 的倍数。实测日志：<code>DP attention is enabled. chunked prefill size is adjusted from 6144 to 2048</code>（每 rank 2048）</td></tr>
<tr><td><code>mem_fraction_static</code></td><td><code>0.80</code></td><td>本形状的起步值</td></tr>
</tbody></table></div>
<h3>更正 #3 的实测 / 未实测分栏</h3>
<p><b>实测（可以照写）：</b></p>
<ol>
<li>配置校验通过：<code>Use dsv4 attention backend ... setting page_size to 256</code>。</li>
<li>模型构造通过：用了 <code>attn_tp=8</code> 的那一轮里，<b>没有任何</b> <code>not divisible by 24</code>。</li>
<li>运行在<b>所有 rank</b> 上到达 <code>Load weight begin. avail mem=30.75 GB</code>，engram 宿主表已建起来（每节点宿主内存涨到 ~81 GiB，仍有 ~44 GiB 可用）。</li>
<li>4-Pod gang 能排上（一次成功）；入口脚本的 rank 契约为此从硬编码的 <code>0|1|2</code> 泛化成 <code>0..LWS_GROUP_SIZE-1</code>。</li>
<li>engram 留 HBM、24 rank 时实测 OOM：<code>Tried to allocate 7.63 GiB</code>，卡上已用 <code>24.78 GiB</code>、只剩 <code>6.59 GiB</code>（31.37 GiB 卡）。</li>
</ol>
<p class="warn"><b>【留痕 · 2026-09-14 当刻的「未实测」栏，三条都已被 2026-09-15 更正 #4 取代，逐条标注】未实测（不许写成已做到）：</b></p>
<ul>
<li><s><b>从未走到 KV-cache 分配、CUDA-graph capture、HTTP 服务或一个 token</b>——dummy 权重没有，真实权重也没有。</s>【当刻为真；2026-09-15 已全部走到。】</li>
<li><s><b>权重还没全上 3FS</b>：撰写时 48 个分片里到了 <b>37 个</b>。</s>【当刻为真；2026-09-15 已 89/89 齐。】原记录：撰写时 48 个分片里到了 <b>37 个</b>。那次跑到 <code>Load weight begin</code> 的排练随后不再前进，原因是 <b>engram 宿主表即使 <code>LOAD_FORMAT=dummy</code> 也从真实 checkpoint 建</b>，而两个 engram 分片（<code>model-00047/00048</code>）正好是下载队列的最后两项。</li>
<li><s>《用户手册》里的性能表继续空着：<b>没有任何延迟或吞吐被测量过</b>。</s>【已被 2026-09-15 取代：四档压测跑完，⑤ 性能表已按实测回填。】</li>
</ul>
<p class="warn"><b>【2026-09-15 更正 #4 之后能说的】</b>更正 #3 找到的那个形状<b>已经上线并实际服务</b>：4/4 Pod Ready、restarts 0、<code>SMOKE PASS</code>、<code>BENCH PASS gates=16 failed=0</code>。<b>仍然不能说的</b>：多副本 / 高可用（单副本）、长上下文（<code>max_model_len=131072</code> 以上未测）、持续负载与 SLA（未测）。</p>
<h3>【已作废】更正 #2（2026-09-13，已被更正 #3 推翻）——原文照留，供对照</h3>
<p class="muted"><b>更正 #2 错在哪：</b>它把约束 C 读成了对 world <code>tp_size</code> 的约束（「TP 必须是 2 的幂 ⇒ 最大 TP=8」），
而 C 绑的是 <code>attn_tp = tp_size / dp_size</code>。B 绑 world <code>tp_size</code>（24 | 72 成立，2304/24 = 96），C 绑 <code>attn_tp</code>（24/3 = 8，32768 % 8 == 0）——两者不冲突，
所以 world TP=24 的 dp-attention 形状成立。下面 #2 的原文一字不改、一条不删。</p>
<p class="muted"><s><b>★ 本块结论已三次修正（2026-09-13）。当前生效的是更正 #2：本集群依然跑不了这个模型。</b></s>
更正 #2 的判据不是推理，是一条可复现的断言：不读权重的 dummy 排练（<code>manifests/14-dummy-rehearsal-lws.yaml</code>，3 节点 × 8 卡、<code>LOAD_FORMAT=dummy</code>，2026-09-13 21:36–21:47）
在<b>每一个 rank 上</b>、每次约 2 分钟后、确定性地撞在 <code>AssertionError: 32768 is not divisible by 24</code> 上
（<code>deepseek_v4.py:865</code> 的 <code>self.wq_b = ColumnParallelLinear(</code> → <code>linear.py:365</code> 的 <code>divide(self.output_size, tp_size)</code>）；容器随之 crash-loop（<code>restartCount</code> 1→5，<code>restartPolicy None</code> 所以整组没有被重建），整组从未起到 HTTP。
断言发生在<b>构造 attention 层</b>时、任何权重被读之前 ⇒ <code>LOAD_FORMAT=dummy</code> 与这件事无关，真实运行撞的是同一面墙；日志存于 <code>results/dummy-rehearsal-20260913/leader-failure.log</code>。</p>
<p class="warn"><b>【已作废·更正 #2 的推导，原文照留】第三条约束 C（此前每一版分析都漏了它）：</b>checkpoint 自己的 <code>config.json</code> 里 <code>num_attention_heads = 64</code>、<code>head_dim = 512</code>，
所以 attention <code>wq_b</code> 的输出 = 64 × 512 = <b>32768 = 2^15</b> ⇒ <b>TP 必须整除 32768，即 TP 必须是 2 的幂</b>（1, 2, 4, 8, 16, 32, 64, 128）。
C 与补丁无关、与显存无关，是一条纯几何约束。与 B 取交集：<b>B ∩ C = {1, 2, 4, 8} ⇒ 最大 TP = 8</b>；
TP=8 时 475.24 GiB / 8 = <b>59.41 GiB/卡</b> 权重，对本集群每卡 <b>31.86 GiB</b> ⇒ <b>本集群跑不了这个模型，原判是对的。</b>
<b>更正 #3 的修正：</b>这里把 C 绑到了 world <code>tp_size</code>；C 实际绑的是 <code>attn_tp = tp_size / dp_size</code>，所以「TP 必须是 2 的幂」应读作「<code>attn_tp</code> 必须是 2 的幂」，world TP=24 配 <code>dp_size=3</code> 仍然成立（见本块顶部）。</p>
<p class="warn"><b>词表补丁不是承重墙（更正 #2 的推论）：</b>对 C 允许的每一个 2 的幂 TP（一直到 256），<code>129280 % TP == 0</code> 都成立
（<code>129280 = 2^8 × 5 × 101</code>；TP = 1,2,4,8,16,32,64,128,256 逐个实测为真）。所以<b>约束 A 在任何可行 TP 上都不生效</b>，
把 A 抬掉的补丁对「这个模型能不能跑」是个 no-op：补丁本身是对的（它修的是 SGLang GPU 路径上一个真实缺口），但它<b>不承重</b>。
顺带一提，最早那版按 A ∩ B 算出的集合恰好也是 {1, 2, 4, 8}——<b>数字对，理由不全对</b>：真正封顶的是 C，不是 A。
<b>（更正 #3 改了读法：这里的「C 允许的 2 的幂」是 <code>attn_tp</code>；C 封的是 <code>attn_tp</code>，不封 world TP。⚠️ 因此本段最后那句「A 不承重」<u>不再成立</u>：world TP 既然可以是 24，而 <code>129280 % 24 = 16</code>，A 就会拦住它——真正放行的是 vocab-pad 补丁，所以补丁是承重件。本段其余部分已作废，照留。）</b></p>
<p class="muted"><b>【已作废】更正 #1（2026-09-13 早先版本，已被更正 #2 推翻；原文照留，不改写、不删除）：</b>
<s><b>★ 本块结论已二次修正（2026-09-13）。</b>上一版写在这里的判断——「它们同时成立时 <b>TP 只能取 1 / 2 / 4 / 8</b>」「TP 封顶 8」「<b>本集群 8×32GB 无论用几个节点都跑不了这个模型</b>」——<b>已被推翻</b>：错在把约束 A 当成了模型的属性，它其实是 SGLang <b>GPU 路径上的一个缺口</b>，本档的部署补丁已把它关闭。原判断留一句在此，只为记录当时怎么想的：「真提交任务后撞到两条硬几何约束，它们同时成立时 TP 只能取 1 / 2 / 4 / 8 …… 于是『加节点』这条路是死的：TP 封顶 8 …… 本集群 8×32GB 无论用几个节点都跑不了这个模型。」⚠️ 但要看清楚补丁证到了哪一步：<b>只证到「模型构造通过」，端到端（权重加载完 → 起 HTTP → 出 token）仍未验证</b>，见本块末尾。</s>
<b>它错在哪：</b>只检查了 A 与 B，漏掉了 C；而 C 与补丁无关。抬掉 A 之后剩下的可行集是 B ∩ C = {1, 2, 4, 8}，不是 B。</p>
<p>【已作废·更正 #2 的表】三条约束与实测报错如下（报错原文一字未改；C 行对 <code>attn_tp</code> 的读法见本块顶部更正 #3）：</p>
<div class="tw"><table>
<thead><tr><th>约束</th><th>实测报错</th><th>推出</th></tr></thead>
<tbody>
<tr><td>A 词表整除</td><td><code>AssertionError: 129280 is not divisible by 24</code>（<code>vocab_parallel_embedding.py:73</code>）</td><td>不打补丁时 TP 必须整除 <code>129280 = 2^8×5×101</code> ⇒ 排除 24。<b>但补齐词表的分支本来就有</b>（<code>vocab_parallel_embedding.py:265-271</code>），只是被 <code>_is_cpu</code> 挡在 GPU 之外；补丁解除该门控 ⇒ <b>此约束在本部署中不再生效</b>。更正 #2 起还要看到：C 允许的 TP 全是 2 的幂，而 <code>129280</code> 含 <code>2^8</code> ⇒ <b>A 在任何可行 TP 上本来也不生效</b>——补丁修的是真缺口，但对可行性<b>不承重</b></td></tr>
<tr><td>B FP8 分块</td><td><code>ValueError: output_partition_size = 144 is not divisible by block_n = 32</code>（<code>fp8.py:552</code>，144×16 = 2304 = <code>moe_inter_dim</code>）</td><td>TP 必须整除 72 ⇒ 排除 16，也排除 32</td></tr>
<tr><td><b>C attention <code>wq_b</code></b>（2026-09-13 才测出来的第三条）</td><td><code>AssertionError: 32768 is not divisible by 24</code>（<code>deepseek_v4.py:865</code> 的 <code>wq_b = ColumnParallelLinear(</code> → <code>linear.py:365</code> 的 <code>divide()</code>；<code>manifests/14-dummy-rehearsal-lws.yaml</code> 的 dummy 排练实测，日志 <code>results/dummy-rehearsal-20260913/leader-failure.log</code>）</td><td><code>wq_b</code> 输出 = <code>num_attention_heads × head_dim</code> = 64 × 512 = <code>32768 = 2^15</code> ⇒ <b>TP 必须整除 32768，即必须是 2 的幂</b>。断言发生在构造 attention 层时、读权重之前 ⇒ <b>与补丁、与 <code>LOAD_FORMAT</code> 都无关</b></td></tr>
<tr><td><b>交集</b></td><td>—</td><td><b>B ∩ C = {1, 2, 4, 8} ⇒ 最大 TP = 8</b>（C 与补丁无关，B 也不受补丁影响）。<b>TP=24 不整除 32768（32768 % 24 = 8）⇒ 构造即断言失败</b>，「加节点」这条路仍然是死的。更正 #1 的旧交集结论<b>【已作废】</b>，原文见下表后。</td></tr>
</tbody></table></div>
<p class="muted"><b>【已作废】上表「交集」一行的重读（更正 #3）：</b>B 绑 world <code>tp_size</code>、C 绑 <code>attn_tp</code>，两者并不冲突，
所以交集不是 <code>{1, 2, 4, 8}</code>：world TP=24 配 <code>dp_size=3</code> 时 <code>attn_tp = 8</code>，B 与 C 同时成立，24 是可达的。</p>
<p class="muted"><b>【已作废】更正 #1 的「交集」一行原文：</b><s>原判（<b>仅不打补丁时成立</b>）：<b>TP ∈ {1, 2, 4, 8}</b>。补丁解除 A 后只剩 B 生效 ⇒ <b>TP ∈ {1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 72}</b>，<b>TP=24 满足 B</b>（2304/24 = 96，96 % 32 = 0）</s>
——错在「只剩 B 生效」：C 一直都在，它跟补丁没关系；所以旧行把 16 / 24 这些不可达的 TP 也列进了可行集。</p>
<p class="warn"><b>★【已作废】「于是『加节点』这条路是通的」——更正 #1 的结论，已被更正 #2 推翻：</b><s>3 节点 × 8 卡 = <b>TP24 是本档选定的形状</b>，显存上也成立——475.24 GiB / 24 = <b>19.80 GiB/卡</b> 权重，对每卡 <b>31.86 GiB</b> 留 12.06 GiB。</s>
<b>更正 #2：</b>19.80 GiB/卡 这笔算术没错，但它对应的 <b>TP=24 构造不出来</b>（C 要求 TP 是 2 的幂，24 ∤ 32768）；C 允许的最大 TP=8 下每卡要 <b>59.41 GiB</b>，超过每卡 <b>31.86 GiB</b> ⇒ <b>「加节点」这条路依然是死的</b>。
补丁本身仍固化在 <code>manifests/04-entrypoint-cm.yaml</code>（<code>V41F_VOCAB_PAD_PATCH=1</code>），<b>找不到预期源码串就拒绝启动</b>，不做盲打——它修的是 SGLang 的一个真实缺口，只是在这台集群上不承重。</p>
<p class="warn"><b>没有被推翻的单节点账：</b>TP=8 时全量权重 <b>59.41 GiB/卡</b>（把 engram 移出后仍要 <b>35.76 GiB/卡</b>），
两种都超过本集群每卡 <b>31.86 GiB</b> ⇒ <b>单节点 8×32GB 依然放不下</b>，缺的不是显存总量，是单卡容量。
单节点最低配置仍是每卡 ≥ 59.41 GiB（实际只有 8×80GB 这一档），或 engram 落宿主内存时每卡 ≥ 35.76 GiB（8×48GB 勉强）。</p>
<p class="warn"><b>★【已作废】「补丁已证到模型构造通过」——更正 #1 的实测依据，已不成立：</b><s>补丁目前只证到「模型构造通过」——实测（<code>manifests/13-vocab-pad-probe.yaml</code>，2026-09-13）TP=24 下 <code>grep -c 'is not divisible by' /tmp/probe.log</code> = <b>0</b>，日志走到 <code>Auto-detected DSV4 routed-expert layout: is_fp4_experts=True</code> 与 <code>Hybrid SWA model detected. architectures=['DeepseekV4ForCausalLM']</code>。</s>
<b>更正 #2：那份日志没有可复核的凭据。</b>它写在<b>一个已经不存在的 Pod 里的 <code>/tmp/probe.log</code></b>，从未被复制出来——全仓 <code>grep -rl VOCAB_ASSERT</code> 只能搜到清单自己。而且被引作证据的那两行都打印在 <b>transformer 层开始构造之前</b>，看到它们不等于构造走完；这个探针还会输出 <code>--- other errors ---</code> 段，本块顶部那条断言本来会出现在那里。最可能的经过是：探针在 600 s 预算内被杀在 attention 层构造之前，grep 什么都没搜到，于是「还没搜到」被读成了「墙没了」。
<b>要判断这件事，需要的恰好是那个探针从来没有、而现在才有的东西：一份存下来的日志</b>（<code>results/dummy-rehearsal-20260913/leader-failure.log</code>，见本块顶部）。</p>
<p class="warn"><b>【已作废·更正 #2 的收尾；当时的下载进度是 19/48 分片，更正 #3 撰写时为 37/48】⚠️ 仍然没有被验证、也不该被夸大的部分：</b><b>没有任何一次运行完成过权重加载、起过 HTTP 服务、产出过 token</b>——权重还没全上 3FS（19/48 分片）。
更正 #2 说的是<b>这个形状构造不出来</b>，不是「跑过并看到了别的失败」；它和「端到端能不能服务」无关，因为墙在更前面。
<b>更正 #3 只在「形状」这一层推翻它：形状现在构造得出来、也已排上并跑到加载开始；「没有完成过加载、没有 HTTP、没有 token」这句本身，到更正 #3 时依然是事实（2026-09-15 更正 #4 起不再成立：加载、HTTP、token 均已跑通）。</b></p>
<p>集群实卡每张 <code>32623 MiB = 31.86 GiB</code>（<code>nvidia.com/gpu.memory</code>，RTX PRO 4500 Blackwell，compute 12.0，无 NVLink）。</p>
<div class="tw"><table>
<thead><tr><th>方案</th><th>每卡权重</th><th>每卡余量</th><th>判定</th></tr></thead>
<tbody>
<tr><td>1 节点 × 8 卡</td><td>59.41 GiB</td><td><b>−27.55 GiB</b></td><td>❌ 权重比整卡还大，加载即 OOM</td></tr>
<tr><td>2 节点 × 16 卡，engram 留 HBM</td><td>29.70 GiB</td><td>2.16 GiB</td><td>❌ 少于 SGLang 自身预留（约 5.5 GiB），KV 池为负，启动抛 <code>Loaded weights leave no GPU memory for the KV cache</code></td></tr>
<tr><td><b>3 节点 × 24 卡，engram 留 HBM</b></td><td><b>19.80 GiB</b></td><td><b>12.06 GiB</b></td><td>❌ <b>【已作废】</b><s>✅ 当前选定：不碰宿主内存、不需要大页</s>——更正 #2：约束 C 否决 TP=24（32768 % 24 = 8），构造即断言失败</td></tr>
<tr><td>2 节点，engram→宿主 <code>shared</code></td><td>17.90 GiB</td><td>13.96 GiB</td><td>❌ 宿主内存要 188.83 GiB &gt; 节点 125.50 GiB；且跨节点 memfd 传不过去</td></tr>
<tr><td>2 节点，engram→宿主 <code>private</code></td><td>17.90 GiB</td><td>13.96 GiB</td><td>⚠️ 2 节点唯一可行解：每节点钉 94.42 GiB 宿主内存（allocatable 117.50 GiB）+ 大页</td></tr>
</tbody></table></div>
<p class="warn"><b>★ 这张「方案」表要按更正 #3 重读：</b>2 节点（16 卡）与 3 节点（24 卡）这几行隐含 <b>TP=16 / TP=24</b>。
<b>TP=16 仍然撞 B</b>（2304/16 = 144，144 % 32 = 16 ≠ 0）⇒ 2 节点的两行<b>构造不出来</b>，包括原来标「2 节点唯一可行解」的那一行。
「3 节点 × 24 卡，engram 留 HBM」这一行：TP=24 本身在更正 #3 下成立（<code>dp_size=3</code> ⇒ <code>attn_tp=8</code>），但 <b>engram 留 HBM 在 24 rank 下实测 OOM</b>
（<code>Tried to allocate 7.63 GiB</code>，卡上已用 24.78 GiB、只剩 6.59 GiB）⇒ 判定仍是 ❌，换的理由是显存不够，不是约束 C。
行里的显存算术保留原样、可以复算。除第一行 TP=8（59.41 GiB/卡）之外，表里没有第二个算得出来的档。</p>
<p class="muted"><b>【已作废】更正 #2 的「当刻结论」（原文照留）：</b><s>单节点最低配置是 8×80GB（640 GiB）那一档，不是 8×32GB。8×32GB 差 1.86 倍，调参救不回来。
更正 #2 之后这条下限<b>就是整个集群的下限</b>：约束 C 把 TP 压回 ≤8，权重摊不到更多卡上 ⇒ <b>本集群无论用几个节点都跑不了这个模型</b>；
③ 顶部的 vocab-pad 补丁不改变这条下限（它甚至不承重——C 允许的 TP 全是 2 的幂，约束 A 从不生效）。
这份 475.24 GiB 的权重因此不是白下的：它对 8×80GB、TP=8 的机器仍然有用（59.41 GiB/卡），供应链与下载部分也不因此作废。</s>
<b>更正 #3：</b>「整个集群的下限」那半句错了——C 压的是 <code>attn_tp</code> 而不是 world TP，24 个 rank 配 <code>dp_size=3</code> 就满足它；4 Pod × 6 卡已实测排上并跑到 <code>Load weight begin</code>。</p>
<p><b>结论（2026-09-14 第四次修正后的当刻结论）：</b>单节点最低配置仍是 8×80GB（640 GiB）那一档，不是 8×32GB——这半句没有被推翻：单卡 31.86 GiB 装不下 TP=8 的 59.41 GiB/卡，8×32GB 差 1.86 倍，调参救不回来。
但「本集群跑不了」是错的：<b>world TP=24 / attn_tp=8 / dp_size=3 / EP=24 的 4 Pod × 6 卡形状满足全部实测约束</b>，并已被推进到权重加载开始处。
scope 也要写清楚：到更正 #3 时<b>能说的是「形状已定并已走到加载开始」，不能说的是「服务跑得起来」</b>——KV 分配、CUDA graph、HTTP、token 一个都没到过；<b>2026-09-15 更正 #4 已改掉后半句：这些全跑通了，服务已上线。</b>
这份 475.24 GiB 的权重无论走哪条路都不是白下的：它就是 8×80GB、TP=8 的机器也要用（59.41 GiB/卡），供应链与下载部分不因此作废。</p>
<p class="warn"><b>【已作废】更正 #2 的「唯一还没被排除的方向」（原文照留）：</b><s>attention 走 TP=8、专家走 EP=24、engram 表落宿主内存，此时每卡 HBM 约 13 GiB。
它<b>没有被试过</b>；而且本块上面已经记过：<code>shared</code> 宿主表布局要求所有 TP rank 共用一个 PID namespace，3 节点组不具备这个条件。
所以它现在只是一个问题，不是方案。</s>
<b>更正 #3：它已经不是一个开放问题——它就是选定的形状。</b>world TP=24 配 <code>dp_size=3</code> 得到 <code>attn_tp=8</code>、EP=24、engram 宿主表钉 <code>private</code>；
实测 4 Pod gang 排上并跑到 <code>Load weight begin</code>（仍未起 HTTP / 未出 token）。
那半句仍然成立：<code>shared</code> 布局要求所有 TP rank 在同一个 PID namespace，跨 Pod 的组用不了 ⇒ 本形状必须钉 <code>private</code>。</p>
<h3>engram 放宿主内存的开关，文档没说全</h3>
<p>SGLang cookbook 只说 <code>SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1</code> 把表放到「一份共享的宿主内存副本」。读源码（分支 <code>dsv4.1</code>，<code>python/sglang/srt/layers/engram.py</code>）后发现两条决定性约束：</p>
<div class="tw"><table>
<thead><tr><th>layout</th><th>物理副本</th><th>能跨节点吗</th><th>每节点宿主 RAM</th></tr></thead>
<tbody>
<tr><td><code>shared</code></td><td>TP 组一份 memfd，rank0 建、其余 rank 经 <code>/proc/&lt;rank0_pid&gt;/fd/&lt;fd&gt;</code> 映射</td><td>❌ 报 <code>the TP ranks must share a PID namespace</code></td><td>全表 188.83 GiB，且必须集中在单节点</td></tr>
<tr><td><code>private</code></td><td>每 rank 一份匿名映射，只装自己那 1/tp 的行</td><td>✅</td><td>188.83 × 本节点 rank 数 / tp</td></tr>
</tbody></table></div>
<p>而 <code>choose_layout()</code> 的 <code>auto</code> 判定是：THP <code>shmem_enabled</code> 属于 <code>{advise,always,within_size,force}</code> → <code>shared</code>；否则看 <code>enabled</code> → <code>private</code>；再否则 → <code>shared</code>。<b>即默认很可能判成 <code>shared</code>，而它在跨节点/跨 Pod 部署上会启动即崩。</b>任何跨节点的组都必须显式写 <code>LAYOUT=private</code>——本档的做法是入口脚本在 <code>ENGRAM_HOST_TABLE=1</code> 时自动 export <code>SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=private</code>（见 ③ 更正 #3 的形状）。</p>
<p>额外性能硬前提：表若拿不到大页，源码会打 <code>No huge pages: expect ~10x slower lookups (one TLB miss per row)</code>。</p>
<p>engram 尺寸可独立复算：行宽 = 256 FP8 字节 + 8 scale 字节 = 264 B（FP8_BLOCK_SIZE=32），两表 <code>(384006168 + 384016682) × 264 = 202,758,032,400 B = 188.83 GiB</code>，与官方 PR 的 188.83 GiB 逐字节吻合。</p>
</section>

<section id="s4">
<h2>④ 部署形态与清单</h2>
<div class="tw"><table>
<thead><tr><th>项</th><th>取值</th><th>理由</th></tr></thead>
<tbody>
<tr><td>命名空间</td><td><code>vllm-v41-serving</code></td><td><code>gpu-serving</code> 是 PSA <code>baseline</code>，实测拒绝 <code>hostNetwork</code>/<code>hostPath</code>/<code>IPC_LOCK</code> 三样，而多节点 NCCL 三样都要</td></tr>
<tr><td>节点</td><td><b>h3c0 / h3c1 / h3c2 / h3c3，每台 6 张</b>（4 Pod × 6 卡）</td><td>4×6 只要<b>每台 6 张空卡</b>，四台都满足 ⇒ gang 一次排上（实测）。历史：3×8 需要三台各 8 张空卡，而别线的 worker 长期占着 <code>h3c1</code> 一张卡、<code>h3c2</code> 上有轮换的冒烟 Pod（<code>threefs-smoke/gpu-fe-worker</code>）⇒ 那个形状反复停在 <code>Pending</code>。这个坑是 24-rank NCCL 预飞时 Pod 卡 <code>Pending</code> 才暴露的（见 ⑥ 预飞清单 <code>11-nccl-smoke</code>）——只看「节点 Ready、GPU capacity=8」是看不出来的，要看 <code>allocatable</code> 减去在跑 Pod 实际占用的余量</td></tr>
<tr><td>并行度</td><td><code>--tp-size 24 --dp-size 3 --ep-size 24</code>（<code>--enable-dp-attention</code>）</td><td><code>attn_tp = 24 / 3 = 8</code> ⇒ 过约束 C（<code>32768 % 8 == 0</code>）；<code>2304 / 24 = 96</code> ⇒ 过约束 B；384 专家 / 24 = 16 整。cookbook 里 EP 恒等于 TP</td></tr>
<tr><td>跨节点发现</td><td><code>--nnodes $LWS_GROUP_SIZE --node-rank $LWS_WORKER_INDEX --dist-init-addr $LWS_LEADER_ADDRESS:20000</code></td><td>LWS 注入的三个环境变量直接喂给 SGLang；4 Pod 时 <code>nnodes = 4</code></td></tr>
<tr><td>engram</td><td><code>SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1</code>，布局钉 <code>private</code></td><td>留 HBM 在 24 rank 下实测 OOM；宿主表 6 rank × 7.88 GiB = 47.3 GiB/Pod，64Gi 上限盖得住。<code>shared</code> 需要一个 PID namespace，跨 Pod 用不了</td></tr>
<tr><td>NCCL</td><td><code>NCCL_P2P_DISABLE=1</code> / <code>NCCL_NET_GDR_LEVEL=LOC</code> / <code>NCCL_IB_DISABLE=0</code> / <code>NCCL_SOCKET_IFNAME=ibs*</code></td><td>本集群定谳档，不是调优：漏 P2P 曾复现 6m32s 挂死，GDR=SYS 曾复现 16-rank 永不完成</td></tr>
<tr><td>显存策略</td><td><code>--mem-fraction-static 0.80</code>、<code>--chunked-prefill-size 6144</code>、<code>--cuda-graph-max-bs-decode 64</code></td><td><code>6144</code> 是 <code>dp_size × page_size = 3 × 256 = 768</code> 的倍数（实测解析成每 rank 2048）；其余是起步值，冒烟后按实测调。（mem-fraction 旧值 <code>0.85</code> 是 3×8 时代的起步值，随更正 #3 的形状改为 <code>0.80</code>。）</td></tr>
</tbody></table></div>
<p>清单在 <code>ops/deepseek-v41-flash-serving/manifests/</code>，按序：<code>00-namespace</code>（NS + LimitRange + Quota 24 卡）→ <code>02b-weights-pv-3fs</code>（3FS PV/PVC）→ <code>04-entrypoint-cm</code>（rank 契约 + 启动脚本）→ <code>05-mount-probe</code>（存储预飞）→ <code>03-serving-lws</code>（PodGroup + Service + LWS，<b>4 Pod × 6 卡</b>）。</p>
<p>另有三份<b>不烧权重</b>的预飞件，用来把「起不来」和「模型加载慢」分开：<code>11-nccl-smoke</code>（真起一个 3 节点 × 8 卡 = 24 rank 的 NCCL 组做 all_reduce，用与服务端<b>逐条同源</b>的 rank 契约与 NCCL 导出）、<code>09/09b-dryrun-lws</code>（跑到 <code>sglang.launch_server</code> 之前就停，验 LWS 环境注入与 rank 契约）、<code>06/07/08</code>（镜像能否在本机 GPU 上跑 / 参数名是否还在 / 镜像里是否真有 dsv4.1 的 engram 实现）。</p>
<p><b>NCCL 预飞实测结果（2026-09-13，h3c0/h3c1/h3c3）：</b><code>NCCL_SMOKE world=24 expect=300.0 got=300.0 ok=True</code>，24 个 rank 全部 <code>allreduce_ok=True</code>。这一条把「TP24 跨三节点起不起得来」从假设变成实测：在本集群强制的 <code>NCCL_P2P_DISABLE=1</code> + <code>NCCL_NET_GDR_LEVEL=LOC</code> 下，24 rank 的 <code>init_process_group</code> 与 all_reduce 都正常。
⚠️ 那次 smoke 的形状是 <b>3 节点 × 8 卡</b>；现在选定的 <b>4 Pod × 6 卡</b>形状没有单独跑过 NCCL 预飞——它的 24-rank 组目前只有彩排里的一条实测记录：<b>所有 rank 都到 <code>Load weight begin</code></b>。</p>
<p>顺带确认两个反直觉事实：①三台选中的网口都是 <code>ibs3</code>（glob 序第一个 up 的 <code>ibs*</code>），不是清单里标的主轨；对 NCCL 而言同轨比主轨重要，所以这与既有生产件行为一致。②<b>三台 HCA 名不同</b> —— h3c0/h3c1 是 <code>ibp23s0</code>、h3c3 是 <code>ibp24s0</code>。每台用自己那张卡是正常的（<code>NCCL_IB_HCA==name</code> 是精确匹配语义），但<b>不能假设三台 HCA 同名</b>，写死一个名字会让其中一台起不来。</p>
<p>入口脚本把「会静默失败」的前置条件全部断言并 <code>exit 64</code>：LWS 注入的三个变量必须在、rank 必须在 <code>0..LWS_GROUP_SIZE-1</code>（原先硬编码 <code>0|1|2</code>，为 4-Pod 组已泛化）、模型 <code>config.json</code>、权重 index 与 <b>两个 tokenizer 文件</b>都必须可读、必须有 <code>operstate=up</code> 的 <code>ibs*</code> 口且能反查出 HCA。宁可大声起不来，也不要看起来在加载其实拿错了 rank。</p>
<h3>早启探针：<code>12-arch-probe</code>（权重只下到 10/48 时跑的）</h3>
<p>权重没下完就跑，注定失败——但会失败在<b>「只有 475 GiB 到位后才测得出来」的那些环节之后</b>，
所以它提前回答了四个问题。实测结论：</p>
<div class="tw"><table>
<thead><tr><th>问题</th><th>实测答案</th></tr></thead>
<tbody>
<tr><td>SGLang 认不认这个模型？</td><td>认。<code>Use dsv4 attention backend for DeepseekV4ForCausalLM</code>、<code>flashinfer_mxfp4</code> 作 MoE runner、KV dtype 自动置 <code>fp8_e4m3</code>、<code>Auto-detected DSV4 routed-expert layout: is_fp4_experts=True</code></td></tr>
<tr><td>启动参数成组能不能过？</td><td>能。8 个 TP rank 全部 <code>Init torch distributed begin</code>，<code>sglang is using nccl==2.30.7</code>，多模态处理器起得来。<b>并且 <code>auto</code> 真的解析出了值</b>（不是留空）：<code>reasoning_parser='deepseek-v41'</code>、<code>tool_call_parser='deepseekv41'</code>、<code>attention_backend='dsv4'</code>、<code>moe_runner_backend='flashinfer_mxfp4'</code>、<code>kv_cache_dtype='fp8_e4m3'</code>。这条只能实测——cookbook 只是「说」会自动解析，而解析失败时服务照起，只是思考块与工具调用不再被拆出来</td></tr>
<tr><td>提示词格式谁来编？</td><td><b>没有 Jinja chat template</b>（<code>tokenizer_config.json</code> 里就没有 <code>chat_template</code> 键，模型卡也明说本版不提供）。但 SGLang 自带 <code>srt/entrypoints/openai/encoding_dsv41.py</code>（文件头写着「Adapted from the DeepSeek-V4.1 release reference implementation」），<code>serving_chat.py</code> 会调它 ⇒ 日志里 <code>No HuggingFace chat template found</code> 是<b>预期且无害</b>的，不要照着这句去补模板</td></tr>
<tr><td>起服要不要预热？</td><td><b>要，而且很久。</b>8 张卡在启动阶段长时间 100% 利用率而显存只占 ~630 MiB —— 这是 kernel autotune/JIT 的形状，不是加载权重的形状。探针跑满 900 s 仍在这一阶段（<code>LAUNCH_RC=124</code> 是超时杀，不是崩）。所以 Pod 不要配会在启动期杀容器的 livenessProbe</td></tr>
</tbody></table></div>
<p>它还顺带暴露一个会把排查带偏的假象：<b>tokenizer 文件缺失时，报错不是「文件不在」</b>，
而是 transformers 深处的 <code>Couldn't instantiate the backend tokenizer ... You need to have sentencepiece or tiktoken installed</code> ——
读起来像镜像缺依赖，实际是 checkpoint 少文件。所以入口脚本把这两个文件加进了前置断言。</p>
</section>

<section id="s5">
<h2>⑤ 供应链：镜像 / 权重 / 存储</h2>
<h3>镜像</h3>
<p>V4.1 支持<b>尚未进 SGLang 正式版</b>，必须用 preview 镜像 <code>lmsysorg/sglang:dev-dsv41</code>。集群节点没有公网出口，走本集群既有的镜像代理 <code>m.daocloud.io/docker.io/...</code>（calico / volcano / grafana 都走这条）。本档钉住解析到的 digest：</p>
<p><code>m.daocloud.io/docker.io/lmsysorg/sglang@sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860</code></p>
<p><code>dev</code> 标签会漂移，清单里必须用 digest，不要用 <code>:dev-dsv41</code>。已实测该镜像：torch 2.13.0+cu130 / CUDA 13.0 / sglang 0.0.0.dev1+gda64c5cbb；容器内可见 <code>capability 12.0</code>、32623 MiB；<code>sglang.srt.layers.engram</code> 与 <code>sglang.srt.layers.attention.dsv4</code> 都在场，且本档要用到的 17 个启动参数逐个 <code>FLAG_OK</code>。</p>
<h3>权重</h3>
<p>国内源 = ModelScope <code>deepseek-ai/DeepSeek-V4.1-Flash</code>，48 个 shard 合计 <b>510,296,708,312 B</b>，与 HF 逐字节一致，且每个文件都有 <code>Sha256</code> 可作完整性判据。</p>
<p>落点 <b>3FS</b>：<code>/3fs/research3fs/data/deepseek-v41-flash-serving/weights</code>（infra:infra 0775）。
抓取拓扑见 ⑥：<b>取件在 astrill 上做、成品过局域网直落 3FS</b>，每个 shard 校验两次 SHA256
（astrill 上取完一次、传回后再一次），所以「文件在」永远等于「文件对」。管道必须以 <code>infra</code> 身份跑——
3FS 数据树是 infra 的，<code>mch2</code> 写不进去。</p>
<h3>存储</h3>
<p>PV <code>v41f-weights-3fs</code>（<b>hostPath <code>/3fs</code></b>，<code>type: Directory</code>，RWX，Retain）→
PVC <code>v41f-weights-3fs</code>；三个 Pod 以 <code>mountPropagation: HostToContainer</code> 只读挂到 <code>/3fs</code>，
模型路径由 <code>MODEL_PATH</code> 显式给到上面那个 weights 目录。</p>
<p>为什么不用 NFS：早先那版是 <code>192.168.2.189:/data/k8s/v41f-weights</code>，而 192.168.2.189 就是 hadoop6 本机——
<b>权重卷的单点就是一台开发机的本地盘</b>；而 3FS 本来就挂在四个节点上，Pod 读权重不依赖任何服务器在不在。
换掉之后顺带也不需要再跟那个服务端 NFSv3 挂死的问题打交道了（见 ⑦ 坑 1）。</p>
<p>三条硬约束（都实测过）：<code>hostPath.type</code> 必须是 <code>Directory</code>（写 <code>DirectoryOrCreate</code> 会在 3FS 掉线时
于节点系统盘造出空目录，把存储故障伪装成「Pod 正常但读不到权重」）；清单必须写 <code>/3fs/research3fs</code>
（<code>/hf3fs-jd</code> 只是软链，且<b>集群节点上根本没有这个路径</b>）；消费侧必须配
<code>mountPropagation: HostToContainer</code>（FUSE 重挂后不用重建整个 TP 组）。</p>
</section>

<section id="s6">
<h2>⑥ 部署与回滚</h2>
<h3>权重下载（约 475 GiB）</h3>
<pre><code># 取件跑在 astrill（hadoop6 的 shell 出网被策略代理挡），成品过局域网直落 3FS。
# 必须 infra 身份：3FS 数据树 infra:infra 0775，mch2 写不进去。
# ⚠️ 必须用 systemd transient unit，**不要用 setsid nohup**：setsid 只换进程会话、
#    不换 cgroup，会话/作业被回收时整条链会被一起杀掉（2026-09-14 实测：拉取器与
#    supervisor 同时消失，下载静默停了 8.5 小时）。systemd 的 unit 跑在系统管理器里，
#    与任何登录会话无关，并能自动重启。
F3=/3fs/research3fs/data/deepseek-v41-flash-serving
sudo systemctl reset-failed v41f-download 2>/dev/null
sudo systemd-run --unit=v41f-download --collect --property=User=infra \
  --property=WorkingDirectory=/data/dev/infra/ops/deepseek-v41-flash-serving \
  --property=Restart=on-failure --property=RestartSec=30 \
  --setenv=DEST=$F3/weights --setenv=LOGDIR=$F3/logs \
  --setenv=LOG=$F3/logs/orchestrator-supervisor.log --setenv=PARALLEL=16 --setenv=RATE=80 \
  /bin/bash -c 'exec bash tools/orchestrator_supervisor.sh'
systemctl is-active v41f-download     # 判据：active（会话内后台 job 不算数）
# 判定行：V41F_DOWNLOAD PASS files=89/89 bad=[]</code></pre>
<h3>起服</h3>
<pre><code>export KUBECONFIG=/home/mch/.kube/h3c-gpu-admin.conf
export NO_PROXY=127.0.0.1,localhost,192.168.0.0/16   # 策略代理对所有私网目标 403
cd /data/dev/infra/ops/deepseek-v41-flash-serving
kubectl apply -f manifests/00-namespace.yaml
kubectl apply -f manifests/02b-weights-pv-3fs.yaml   # 权重卷 = 3FS hostPath
kubectl apply -f manifests/04-entrypoint-cm.yaml
kubectl apply -f manifests/05-mount-probe.yaml       # 必跑：断言 REACHES_FUSE=yes
kubectl apply -f manifests/09-dryrun-lws.yaml        # ★ GPU-free 门：真读 3FS、真打补丁、真走 rank 契约
kubectl -n vllm-v41-serving logs -l leaderworkerset.sigs.k8s.io/name=v41f-flash-dryrun --tail=5 | grep -c DRY_RUN_OK
#   ↑ 判据：3（**每个** pod 都要过；旧工具只看第一个 pod，rank≥1 的契约缺陷会漏）
kubectl -n vllm-v41-serving delete leaderworkerset v41f-flash-dryrun
kubectl apply -f manifests/03-serving-lws.yaml
# 判据：4/4 Pod Running，且 leader 的 /health 200
# ⚠️ 到更正 #3（2026-09-14）为止，这两条都还没有实测到过——
kubectl -n vllm-v41-serving get pods -o wide
kubectl -n vllm-v41-serving port-forward service/v41f-flash-openai 18081:8082 &amp;
curl -fsS http://127.0.0.1:18081/health</code></pre>
<h3>回滚</h3>
<pre><code>kubectl -n vllm-v41-serving delete leaderworkerset v41f-flash-serving
kubectl -n vllm-v41-serving delete podgroup v41f-flash-serving
# 权重 PV/PVC 是 Retain，删除 LWS 不会碰数据</code></pre>
<p>注意：<code>ConfigMap</code> 改了<b>不会</b>自动重启 Pod，必须显式 roll LWS；否则会拿旧启动参数跑，看日志却像新配置。</p>
</section>

<section id="s7">
<h2>⑦ 已知坑与排查</h2>
<h3>坑 1：NFSv3 挂载会静默挂死（真踩过；权重卷现已不用 NFS，但这条对别的 NFS 卷仍然有效）</h3>
<p>给 PV 的 <code>mountOptions</code> 写 <code>nfsvers=3</code> 时，Pod 会永久卡在 <code>ContainerCreating</code> 且 <b>一条 Event 都没有</b>，kubelet 日志停在 <code>VerifyControllerAttachedVolume started</code>。逐层定位结果：从 h3c0 手工挂 <code>/data</code>、<code>/data/k8s/dsv4pro-runner</code>、<code>/data/k8s/v41f-weights</code> 三条全 timeout，<b>在 NFS 服务端自己身上 loopback 挂也一样失败</b>——所以不是网络问题，是服务端 NFSv3 的 MOUNT 过程挂死；而 <code>showmount -e</code>（EXPORT 过程）正常、<code>rpcinfo</code> 正常、<b><code>vers=4.2</code> 一次成功</b>。</p>
<p>影响面：任何显式写 <code>nfsvers=3</code> 的 PV/PVC 都会这样。既有生产 PV <code>dsv4pro-runner-nfs</code> 没写 mountOptions、走内核默认（NFSv4.2），所以不受影响。<b>修法：用 <code>vers=4.2</code>，不要写 <code>nfsvers=3</code>。</b></p>
<p class="muted">本项目的权重卷已于 2026-09-13 从 NFS 换成 3FS hostPath（见 ⑤），所以这条对本项目不再是现役风险；留在这里是因为它对本集群其它 NFS 卷依然成立，而且它的失败形态——<b>零 Event 的静默挂死</b>——值得记住。</p>
<h3>坑 2：engram 布局默认可能是跨节点不能用的那个</h3>
<p>见 ③。<code>auto</code> 在 THP <code>shmem_enabled</code> 可读且非 <code>never</code> 时会选 <code>shared</code>，而 <code>shared</code> 要求所有 TP rank 在同一个 PID namespace ⇒ 跨节点/跨 Pod 启动即崩。跨节点的组必须显式 <code>LAYOUT=private</code>——更正 #3 选定的形状就是<b>启用宿主表 + 钉 <code>private</code></b>（入口脚本在 <code>ENGRAM_HOST_TABLE=1</code> 时自动 export），因为它必须在 24 个 rank 上摊 7.88 GiB/卡。</p>
<h3>坑 3：本集群的 GPU 不在 SGLang 的「已验证硬件」列表里</h3>
<p>SGLang V4.1 cookbook 的 <code>supportedHardware</code> 是 <code>[h200, b200, b300, gb300, mi350x]</code>，<b>不含 SM120（RTX PRO 4500 Blackwell，compute 12.0）</b>；vLLM 与 SGLang 都还挂着 DSV4.1 的 SM120 open issue。<b>「显存够」不等于「跑得起来」，更不等于「跑得好」</b>——所以本档把「起服冒烟」和「压测」当独立验收门，而不是拿「Pod Running」当交付。</p>
<h3>坑 4：准入与配额</h3>
<p><code>gpu-serving</code> 的 <code>ValidatingAdmissionPolicy</code> 只匹配 <code>batch/v1 Job</code> × <code>dsv4pro-runner</code> 身份，<b>挡不住 LWS</b>；真正挡路的是该命名空间的 PSA <code>baseline</code>。<code>LoadBalancer</code> 与 <code>NodePort</code> 在既有 quota 里被硬封为 0，所以对外只能 ClusterIP + port-forward。</p>
<h3>坑 5：镜像拉取会静默掉速到几乎停止</h3>
<p>13.8 GiB 的 <code>lmsysorg/sglang:dev-dsv41</code> 经 <code>m.daocloud.io</code> 拉取，先是 ~3 MiB/s，随后掉到
<b>0.19 MiB/s</b>——等于停滞，但 <code>kubectl get pods</code> 只会显示 <code>ContainerCreating</code>，没有任何错误。</p>
<p>改走 export → 中转 → import：从已缓存该镜像的节点 <code>ctr images export</code>，经 hadoop6 中转，
目标节点 <code>ctr images import</code>。单节点 import 约 <b>43 分钟</b>（期间 <code>ctr</code> 进程的 <code>rchar</code> 长时间近乎不增长，
看着像卡死，其实在做解包），但至少是确定性的，不需要跟源站的脾气打交道。
工具 <code>tools/distribute_image.sh</code>，落盘改用 3FS。</p>
<p>运维含义：<b>镜像预拉是必需步骤，不是优化。</b>三个节点如果等服务启动时才拉，会串行等一个多小时，
而且现象是「模型加载慢」，排查方向一开始就会指错。</p>
<h3>坑 6：<code>capacity=8</code> 不等于「有 8 张能用」</h3>
<p>选服务节点时只看了 <code>kubectl get nodes</code> 的 <code>nvidia.com/gpu=8</code>，以为 h3c0/1/2 都一样。
实际把 24-rank 的 NCCL 预飞件一提交，第三个 Pod 直接 <code>Pending</code>：
<code>3 Insufficient nvidia.com/gpu</code>。</p>
<p>真因是 <code>h3c2</code> 上 <code>threefs-smoke/gpu-fe-worker</code> 从 09-12 起一直占着 <b>1 张卡</b>，
整台只剩 7 张 —— 而本项目每个 Pod 要 8 张。<code>capacity</code> 是节点出厂口径，<code>allocatable</code> 是 kubelet
扣除预留后的口径，两个都<b>不会</b>减去正在跑的业务 Pod；要算的是
<code>allocatable − 该节点在跑 Pod 的 GPU limits 之和</code>。</p>
<p>这条只有真提交任务才会暴露（<code>--dry-run=server</code> 不做调度，查不出来），而它暴露的时机
如果是权重下载完之后，损失就是「等了一个小时发现没地方跑」。所以最早的 3×8 节点集取
<b>h3c0 / h3c1 / h3c3</b>（h3c3 实测 0/8 在用）。
<b>更正 #3 之后这条坑的解法变了：</b>不再去找三台各有 8 张空卡的机器，而是把每个 Pod 降到 <b>6 张</b>、组 4 个 Pod（见 ③）——
四台各 6 张的窗口在实测时全部满足，所以「共享集群上排不上」这个问题被形状本身绕开了。</p>
<h3>坑 7：kubelet 的 GPU 记账会短暂滞后（<code>UnexpectedAdmissionError</code>）</h3>
<p>一个占满 8 张卡的 Pod 退出/被强删之后，紧接着再提交同形状的 Pod，会撞上：</p>
<p><code>UnexpectedAdmissionError ... Allocate failed due to requested number of devices unavailable
for nvidia.com/gpu. Requested: 8, Available: 7, which is unexpected</code></p>
<p>而此刻 <code>kubectl get pods</code> 显示该节点 GPU 占用为 0、<code>allocatable</code> 也还是 8 ——
两边对不上。实测处置：把那个 Pod 再删一次（<code>--force --grace-period=0</code>）后重新提交即恢复正常，
不需要动 device plugin、也不需要重启 kubelet。</p>
<p>这条值得记的原因是它的<b>归因方向是错的</b>：「Available: 7」会让人去查谁占了那张卡、
去查 device plugin 是否挂了，而真实原因只是上一位租户的释放还没被 kubelet 记账。</p>
</section>

<section id="s8">
<h2>⑧ 权威源与复算</h2>
<div class="tw"><table>
<thead><tr><th>事实</th><th>复算入口</th></tr></thead>
<tbody>
<tr><td>权重分桶 / 总量</td><td><code>tools/v41_shapes.py</code>（对 48 个 shard 各取 safetensors 头）；结果存 <code>ANALYSIS-vram.md</code></td></tr>
<tr><td>engram 语义</td><td><code>sgl-project/sglang</code> 分支 <code>dsv4.1</code> @ <code>ac1a5698</code>，<code>python/sglang/srt/layers/engram.py</code>；<b>已在钉住的镜像内复读</b> <code>choose_layout</code> 与 <code>_open_shared_fd</code></td></tr>
<tr><td>集群节点真值</td><td><code>ops/h3c-gpu-cluster/inventory/nodes.yaml</code></td></tr>
<tr><td>LWS/NCCL 既有形态</td><td><code>ops/h3c-gpu-cluster/manifests/w4a16-vllm-canary.yaml</code>、<code>dsv4-remediation/capacity/runs/.../pre-lws.yaml</code></td></tr>
<tr><td>镜像 digest</td><td><code>kubectl get node h3c0 -o json</code> 的 <code>status.images</code> 中 <code>lmsysorg/sglang</code> 条目</td></tr>
</tbody></table></div>
<p class="muted">本档随部署推进更新：起服冒烟与吞吐/延迟实测见《用户手册》。⚠️ 到更正 #3（2026-09-14）为止，起服冒烟尚未发生，《用户手册》的性能表也仍然是空的；<b>该状态已于 2026-09-15（更正 #4）结束：<code>SMOKE PASS</code>、<code>BENCH PASS gates=16 failed=0</code>，性能表已按实测回填。</b></p>
</section>
</div>
