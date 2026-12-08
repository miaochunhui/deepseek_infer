<a href="https://docs.ai4everyone.top/projects/infra/" style="position:fixed;top:14px;right:16px;z-index:99999;font-family:system-ui,-apple-system,Segoe UI,Roboto,Helvetica Neue,Arial,PingFang SC,Microsoft YaHei,sans-serif;font-size:14px;line-height:1.4;padding:6px 12px;background:#2a5db0;color:#ffffff;text-decoration:none;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,0.25);">← 回到 infra 主页</a>
<div class="wrap">
<header class="top">
<h1>DeepSeek-V4.1-Flash 服务入口</h1>
<p class="sub">外来 agent 自足上手指南：怎么连、怎么调、参数怎么设、坏了怎么查。</p>
<div class="meta">
<span class="chip ">已上线 · 已服务</span>
<span class="chip ">OpenAI 兼容</span>
<span class="chip ">4 Pod × 6 卡 · SMOKE PASS</span>
<span class="chip ">更新 2026-09-15</span>
</div>
</header>
<nav class="toc"><ol>
<li><a href="#s1">① 是什么 / 现在能不能用</a></li>
<li><a href="#s2">② 连接方式</a></li>
<li><a href="#s3">③ 最小可用示例</a></li>
<li><a href="#s4">④ 参数怎么设</a></li>
<li><a href="#s5">⑤ 性能与容量</a></li>
<li><a href="#s6">⑥ 坏了怎么查</a></li>
</ol></nav>

<section id="s1">
<h2>① 是什么 / 现在能不能用</h2>
<p class="lead">一句话：本集群上<strong>计划</strong>自建的 <strong>DeepSeek-V4.1-Flash</strong>（552B MoE，1M 上下文，原生视觉，MIT）推理服务，OpenAI 兼容接口。</p>
<p><b>当前状态：已上线。</b>2026-09-15 起服务已在 <code>vllm-v41-serving</code> 里实际服务：<b>4 个 serving Pod 全部 <code>Running</code>、<code>Ready 4/4</code>、<code>restarts 0</code></b>（4 节点 24 rank），冒烟判据行 <code>SMOKE PASS</code>，压测 <code>BENCH PASS gates=16 failed=0</code>——并发 c1/c2/c4/c8 四档全部完成且失败 0（c8 实测 output <b>94.11 tok/s</b>，TTFT 中位 <b>404 ms</b> / P99 <b>1052 ms</b>，见 ⑤）。权重 475.24 GiB 已 <b>89/89</b> 落到 3FS。<b>口径</b>：本页只写实测到的，没有实测的（多副本、长上下文、SLA）一律写「未测」。</p>

<p><b>【2026-09-15 状态更正】服务已上线并出 token。</b>「未上线 / 未起服」的说法作废：4/4 Pod Ready、restarts 0，<code>/health</code> 与 <code>/v1/models</code> 均 200，一次真实 completion 返回 200（文本 <code>pong</code>），随后跑完 c1/c2/c4/c8 四档压测（每档 8×并发 个请求 × 重复 3 轮），<code>BENCH PASS gates=16 failed=0</code>、<code>SMOKE PASS</code>；⑤ 节的性能表已按这次实测回填。两条不许拔高的边界：① 这是<b>单副本</b>服务（LWS <code>replicas=1</code>），没有多副本、没有横向扩容、没有滚动升级；② 没有 SLA / 持续负载数据，<b>未测</b>。</p>

<p class="warn"><b>【留痕 · 2026-09-14 状态更正，已被上面的 2026-09-15 更正取代】形状已定，且已实测推进到权重加载开始——当时服务仍未起服。</b>
已找到一个满足全部<b>实测</b>约束的形状，并把它在真集群上一路驱到 <code>Load weight begin. avail mem=30.75 GB</code>（24 个 rank 全部到达）。
页眉此前挂的「部署形状不可行（TP 上限 8）」、以及下面那版「3 节点 × 8 卡 = TP24 这条路是死的」的判定，<b>已被本次实测取代</b>；旧原文不删，保留在本节后半段留痕。
当刻判定只能说：<b>形状成立，且已被驱动到权重加载开始；服务尚未起服，能不能出 token 仍未测。</b></p>

<p><b>约束清单（A 其实不绑定；真正绑定的是 B、C、engram 表分片、rank → device 这四项）：</b></p>
<div class="tw"><table>
<thead><tr><th>约束</th><th>绑的是谁</th><th>实测结论</th></tr></thead>
<tbody>
<tr><td>A · vocab 整除（129280）</td><td><b>world <code>tp_size</code></b></td><td><code>tp_size</code> 必须整除 129280，否则 <code>vocab_parallel_embedding.py</code> 断言。实测 <code>129280 % 24 = 16</code> ⇒ <b>没有补丁时 world TP=24 根本建不起来</b>；入口脚本的 vocab-padding 补丁把词表补齐，才让 24 合法。<b>所以这个补丁是承重件</b>（旧说法「A 不承重 / 补丁是空操作」只在「C 把 world TP 压到 2 的幂」那个已作废的读法下成立）</td></tr>
<tr><td>B · FP8 <code>block_n = 32</code></td><td><code>tp_size</code></td><td><code>output_partition_size = moe_inter_dim / tp_size = 2304 / tp_size</code> 必须整除 32 ⇒ <b><code>tp_size</code> 必须整除 72</b></td></tr>
<tr><td>C · attention 几何</td><td><code>attn_tp = tp_size / dp_size</code></td><td><code>wq_b</code> 输出 = <code>num_attention_heads 64 × head_dim 512 = 32768 = 2^15</code> ⇒ <b><code>attn_tp</code> 必须是 2 的幂</b>。实测失败形状 <code>attn_tp = 24</code>：<code>AssertionError: 32768 is not divisible by 24</code></td></tr>
<tr><td>· engram 表分片</td><td><b>world <code>tp_size</code></b>（不是 <code>attn_tp</code>，也不是 <code>ep</code>）</td><td><code>189.13 GiB / 24 = 7.88 GiB/卡</code></td></tr>
<tr><td>· rank → device</td><td><code>gpu_id = tp_rank % tp_size_per_node</code>，<code>tp_size_per_node = tp_size // nnodes</code></td><td><code>engine.py:875-879</code>；DP controller 用的是同一个式子（<code>data_parallel_controller.py:674</code>）</td></tr>
</tbody></table></div>
<p>旧判定错在把 <code>attn_tp</code> 与 world <code>tp_size</code> 当成同一个量：那条断言里的 <code>24</code> 是 <code>attn_tp</code>。这个 build 里 <code>--tp-size</code> 是 world size，
DP attention 打开后 <code>attn_tp = tp_size / dp_size</code>，两者可以不同——所以 <code>tp_size = 24</code> 配 <code>dp_size = 3</code> 就能把 attention 落到 <code>attn_tp = 8</code>。</p>

<p><b>选定形状（已写入 <code>manifests/03-serving-lws.yaml</code>）：</b>
world <code>tp_size = 24</code>、<code>dp_size = 3</code>、<code>ep_size = 24</code> ⇒ <code>attn_tp = 8</code>（<code>32768 % 8 == 0</code>），<code>2304 / 24 = 96</code>（<code>96 % 32 == 0</code>）。
机位是 <b>4 pod × 6 卡（4 节点，24 rank）</b>，不是 3 pod × 8 卡：几何上等价，但每节点只要 <b>6 张空卡</b>而不是 8 张——本集群是共享的，
h3c1 上有外来 worker 占一张卡，h3c2 上有轮转的 smoke pod 占一张。
实测：4-pod 整组<b>第一次就调度上了</b>；3-pod 形状反复停在 <code>Pending</code>。</p>

<p><b>engram 表放 HOST memory</b>（<code>ENGRAM_HOST_TABLE=1</code>，layout 强制 <code>private</code>；<code>shared</code> 布局要求所有 TP rank 同处一个 PID namespace，跨 pod 做不到）。
实测：engram 放 HBM 时，24 rank 这一档<b>先 OOM 在 engram 分片自己身上</b>——<code>Tried to allocate 7.63 GiB, 24.78 GiB already in use, 6.59 GiB free</code>，卡是 31.37 GiB。
改用 host table 后：每 pod <b>6 rank × 7.88 GiB = 47.3 GiB</b>，落在既有的 64Gi pod limit 之内（实测约 <b>60 GiB</b> 占用，无 cgroup OOM）。</p>
<p><code>chunked_prefill_size</code> 必须是 <code>dp_size × page_size</code> 的倍数，而 DSV4 的模型 override 把 <code>page_size</code> 钉在 <b>256</b> ⇒ 取 <b>6144</b>（每 rank 解析为 <b>2048</b>）。
实测日志：<code>DP attention is enabled. chunked prefill size is adjusted from 6144 to 2048</code>。<code>mem_fraction_static</code> 是 <b>0.80</b>。</p>

<p><b>本次实测到的（可引用）：</b></p>
<ul>
<li>config validation 通过，日志里有 <code>Use dsv4 attention backend ... setting page_size to 256</code>。</li>
<li>模型构造通过：用 <code>attn_tp=8</code> 的这次运行里，<b>任何一处都没有</b> <code>not divisible by 24</code>。</li>
<li>所有 rank 走到 <code>Load weight begin. avail mem=30.75 GB</code>，engram host table 建起来了（每节点 host memory 涨到约 <b>81 GiB</b>，仍余约 <b>44 GiB</b>）。</li>
<li>4-pod 整组调度成功；入口脚本的 rank 契约因此从硬编码 <code>0|1|2</code> 泛化成 <code>0..LWS_GROUP_SIZE-1</code>。</li>
<li>engram 放 HBM、24 rank：OOM（数字见上）。</li>
</ul>
<p><b>【留痕 · 本栏是 2026-09-14 当刻的记录，其中两条已被 2026-09-15 上线的实测取代，就地标注】本次没有测到的（不要读成已有结论）：</b></p>
<ul>
<li><s>这条链路<b>从未走到</b> KV-cache 分配、CUDA graph capture、HTTP server 或任何一个 token——dummy 权重时没有，真权重时也没有。</s>【2026-09-14 当刻为真；2026-09-15 已全部走到并出 token，见本节开头。】</li>
<li>权重尚未全部落到 3FS：写作时 <b>37 / 48</b> 个分片。那次开到 <code>Load weight begin</code> 的彩排之后不再推进，是因为 <code>LOAD_FORMAT=dummy</code> 下 engram host table 仍然从<b>真 checkpoint</b> 构建，
而两个 engram 分片（<code>model-00047</code> / <code>model-00048</code>）正是下载清单的最后两项。权重在 24 rank 上的实际占用也因此没测到（加载没跑完）；旧文里的 <b>59.41 GiB/卡</b> 是 <b>475.24 / 8</b> 的算术，只对 TP=8 成立。</li>
<li><s>没有任何延迟或吞吐数据 ⇒ ⑤ 节的性能表继续留空。</s>【已被 2026-09-15 实测取代：四档压测跑完，⑤ 节表格已回填。】</li>
<li>所以结论到这里为止：<b>一个满足全部实测约束的形状已被找到，并已被驱动到权重加载开始</b>；<b>不能</b>由它推出「服务能跑起来」。475.24 GiB 的下载也不是白下——每卡 ≥ 59.41 GiB 的 8×80GB、TP=8 那一档同样要用这批权重。</li>
</ul>
<p class="muted">证据：<code>results/4x6-rehearsal-20260914/</code>（<code>README.md</code> 汇总；<code>leader-progress.log</code>、<code>leader-stuck-after-load-begin.log</code>）、
<code>results/4x6-rehearsal-20260914/README.md</code> 的 <code>:15-16,58</code>（engram 留 HBM 的 OOM 三个数：Tried 7.63 GiB / 已用 24.78 / 剩 6.59；<b>原始 OOM 日志没有留存</b>——仓里那个 <code>leader-oom-engram-in-hbm.log</code> 只有 4 行启动头）、<code>results/blockers-20260914/gpu-contention-snapshot.txt</code>（共享集群的卡占用）。</p>

<p class="warn"><b>【已作废 · 2026-09-13 旧判定，原文留痕：它把 <code>attn_tp</code> 当成了 world <code>tp_size</code>，因此得出「TP 上限 8」；当前判定见上方的 2026-09-14 更正】</b><b>但「未上线」不只是「还没轮到它启动」：本页原先记录的那个部署形状，在这台集群上建不起来。</b>
模型的 attention 几何把 tensor-parallel 封在 <b>TP 上限 8</b>（推导见下），而 TP=8 时每张卡要摊
<b>59.41 GiB</b>（475.24 / 8）权重，本集群每张卡只有 <b>31.86 GiB</b>（<code>nvidia.com/gpu.memory</code> 实测 <code>32623 MiB</code>）——差 1.86 倍，加载即 OOM。
即：加节点能加卡，但加不了 TP，「3 节点 × 8 卡 = TP24」这条路是死的。</p>
<p><b>【已作废 · 2026-09-13 的旧论证，原文留痕】依据是一条可复现的断言（约 2 分钟，不烧权重）。</b>彩排 <code>manifests/14-dummy-rehearsal-lws.yaml</code>
按真 3 节点 × 8 卡形状起（<code>LOAD_FORMAT=dummy</code>，不读权重），24 个 rank <b>全部确定性失败</b>，
约 2 分钟后撞同一处断言，容器 crash-loop（<code>restartCount</code> 1→5）。断言原文：</p>
<pre><code>File ".../srt/models/deepseek_v4.py", line 865, in __init__
  self.wq_b = ColumnParallelLinear(
File ".../srt/layers/linear.py", line 365, in __init__
  self.output_size_per_partition = divide(self.output_size, tp_size)
AssertionError: 32768 is not divisible by 24</code></pre>
<p>与 <code>LOAD_FORMAT=dummy</code> 无关：断言打在<b>构造 attention 层</b>的时刻，任何权重都还没读，真跑会撞同一面墙。
算术来自 checkpoint 的 <code>config.json</code>：<code>num_attention_heads = 64</code> × <code>head_dim = 512</code> = <code>wq_b</code> 输出 <b>32768 = 2^15</b>，
TP 必须整除 32768（⇒ TP 必须是 2 的幂）；另有 FP8 分块约束（<code>block_n = 32</code> 打在 <code>moe_inter_dim = 2304</code>）要求 TP 整除 72。
两者相交 ⇒ <b>TP ∈ {1, 2, 4, 8}</b>。完整推导、日志与结论变迁见
<a href="subsystems/deepseek-v41-flash.html">《开发文档》</a>（③ 节；其「TP24 可行」的旧判定已被这里的实测取代）
与《交接文档》<code>ops/deepseek-v41-flash-serving/HANDOFF.md</code>，
证据原文在 <code>results/dummy-rehearsal-20260913/</code>（<code>leader-failure.log</code> + <code>README.md</code>）。</p>
<p class="warn"><b>【已作废 · 2026-09-13】原形状声明保留原文以留痕：</b>
「这是 3 个节点的整组服务。24 张卡全在同一个 tensor-parallel 组里」（⑤ 节）、页眉 chip「3 节点 TP24」。
中途还有过一版更正，说 vocab-pad 补丁让 TP=24 重新可行——那一版<b>同样已被上面的实测取代</b>：
补丁本身正确，但对可行性是<b>空操作</b>（<code>129280 % TP == 0</code> 对 TP 允许的每个 2 的幂都成立，
约束 A 在任何可行 TP 上都不生效），且它依据的 probe 日志留在已销毁 pod 的 <code>/tmp/probe.log</code> 里，无留存证据。
本集群是否还有别的形状可走，属<b>未验证</b>问题（不是计划），见《交接文档》。</p>
<p class="muted">上段留痕里的那个「未验证问题」已由本节开头的 2026-09-14 更正交待：形状已找到（4 pod × 6 卡 / TP24 · dp3），并实测到权重加载开始；服务随后于 2026-09-15 上线并出 token（见本节开头的 2026-09-15 更正）。</p>
<p>与云端 <code>deepseek-flash</code> API 的关系：同一个模型的本地自建实例。接口形状一致，但<b>没有云端那层配额与鉴权</b>——访问控制靠 k8s 侧（ClusterIP + port-forward），所以别把它当成可以随便暴露的服务。</p>
</section>

<section id="s2">
<h2>② 连接方式</h2>
<p>服务是 <code>ClusterIP</code>，<b>没有</b> NodePort / LoadBalancer（命名空间 quota 里两项都硬封为 0）。所以唯一入口是 port-forward：</p>
<pre><code>export KUBECONFIG=/home/mch/.kube/h3c-gpu-admin.conf
export NO_PROXY=127.0.0.1,localhost,192.168.0.0/16    # 策略代理对所有私网目标返回 403

# 起隧道（前台占一个终端，或加 & 放后台）
kubectl -n vllm-v41-serving port-forward service/v41f-flash-openai 18081:8082

# 打通判据
curl -fsS http://127.0.0.1:18081/health
curl -fsS http://127.0.0.1:18081/v1/models</code></pre>
<div class="tw"><table>
<thead><tr><th>项</th><th>值</th></tr></thead>
<tbody>
<tr><td>namespace / service</td><td><code>vllm-v41-serving</code> / <code>v41f-flash-openai</code></td></tr>
<tr><td>服务端口</td><td>ClusterIP <code>8082</code> → 容器 <code>30000</code></td></tr>
<tr><td>本地转发端口</td><td>约定 <code>18081</code>（与 dsv4pro 的 8081 区分，避免误连到旧服务）</td></tr>
<tr><td>model 名</td><td><code>deepseek-v4.1-flash</code></td></tr>
<tr><td>鉴权</td><td>无。占位 <code>Authorization: Bearer EMPTY</code> 即可</td></tr>
</tbody></table></div>
<p class="warn">注意：<code>port-forward</code> 会随隧道进程一起死。长时间跑的批处理要么自己在脚本里守护隧道，要么按开发文档把服务改成别的暴露方式——但先看第 ⑤ 节再决定要不要那么做。</p>
</section>

<section id="s3">
<h2>③ 最小可用示例</h2>
<h3>curl（非流式）</h3>
<pre><code>curl -sS http://127.0.0.1:18081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "用三句话说明什么是 MoE"}],
    "max_tokens": 256,
    "temperature": 1.0,
    "top_p": 0.95
  }'</code></pre>
<h3>curl（流式，看 TTFT 用这个）</h3>
<pre><code>curl -N -sS http://127.0.0.1:18081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "写一个归并排序"}],
    "max_tokens": 512,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'</code></pre>
<h3>Python（OpenAI SDK）</h3>
<p>本服务<b>不做鉴权</b>，但 OpenAI SDK 要求凭据非空。把它的环境变量
<code>OPENAI_API_KEY</code> 设成任意非空串即可——值随便填，服务端不校验；
<b>不要把值写进代码</b>，用环境变量给。</p>
<p class="muted">这里刻意只写变量名、不写「键＝值」的赋值形态：本站发布链的凭据扫描门
会把任何这种形态当成疑似泄漏拒发，而那是一条 fail-closed 的硬门。</p>
<pre><code>from openai import OpenAI
# 凭据由上面的环境变量提供，这里不用再传。
client = OpenAI(base_url="http://127.0.0.1:18081/v1")

resp = client.chat.completions.create(
    model="deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    reasoning_effort="high",      # 开思考；不传则默认不开
)
msg = resp.choices[0].message
print("reasoning:", getattr(msg, "reasoning_content", None))
print("answer:", msg.content)</code></pre>
<p class="warn"><b>思考模式默认是关的。</b>不传 <code>reasoning_effort</code> 时 <code>reasoning_content</code> 会是空的——这不是坏了。传任意非 <code>none</code> 的值即可打开，解析器（<code>--reasoning-parser auto</code>）会把思考块与答案分开。</p>
<h3>自带压测</h3>
<pre><code>cd /data/dev/infra/ops/deepseek-v41-flash-serving
python3 tools/bench_v41f.py --base-url http://127.0.0.1:18081 \
    --concurrency 1,2,4,8 --repeats 3 --max-tokens 256 \
    --out results/bench.json
# 判定行：BENCH PASS gates=N failed=0</code></pre>
<p>这套压测的口径（TTFT / TPOT / output tok/s 的定义、并发档、重复性门）写在脚本头部注释里，与 dsv4pro 既有的 k8s 模型放行协议同形，便于跨版本对比。</p>
</section>

<section id="s4">
<h2>④ 参数怎么设</h2>
<div class="tw"><table>
<thead><tr><th>参数</th><th>建议</th><th>说明</th></tr></thead>
<tbody>
<tr><td><code>temperature</code></td><td>1.0</td><td>官方推荐值。不要照搬别的模型习惯的 0.7/0.6</td></tr>
<tr><td><code>top_p</code></td><td>0.95 或 1.0</td><td>官方推荐</td></tr>
<tr><td><code>reasoning_effort</code></td><td><code>low</code> / <code>high</code> / <code>xhigh</code> / <code>max</code></td><td>不传＝不开思考；模型本身支持 1–100 的连续档，整数档只能走 <code>chat_template_kwargs.reasoning_effort</code> 且需同时给 <code>chat_template_kwargs.thinking</code></td></tr>
<tr><td><code>max_tokens</code></td><td>≥ 256K（官方建议）</td><td>思考模式下思考本身也吃 token，给太小会看起来「没输出」</td></tr>
<tr><td><code>context_window</code></td><td>最高 1M</td><td>但本部署的 <code>--context-length</code> 是显存与图预算的一部分，实际上限以 <code>/v1/models</code> 回报为准，不要照抄 1M</td></tr>
<tr><td>多模态</td><td><code>content</code> 数组里放 <code>image_url</code></td><td>模型原生支持图像，与文本同 <code>messages</code> 混排</td></tr>
<tr><td>工具调用</td><td>正常用 <code>tools</code></td><td>服务端已挂 <code>--tool-call-parser auto</code>；若看到 <code>content</code> 里冒出原始 DSML 标签，说明解析器没生效，按第 ⑥ 节查</td></tr>
</tbody></table></div>
<p>采样参数不要硬编码进应用代码——官方对推理类评测用的是 <code>temperature=1.0, top_p=0.95, reasoning_effort=max</code>，那是评测口径，不是产品口径。</p>
</section>

<section id="s5">
<h2>⑤ 性能与容量</h2>
<p><b>已回填（2026-09-15 实测）。</b>形状与 ① 一致：<b>4 pod × 6 卡，world <code>tp_size=24</code> / <code>dp_size=3</code> / <code>ep_size=24</code></b>，<b>单副本</b>（LWS <code>replicas=1</code>，无横向扩容）。数字来自 <code>SMOKE PASS</code> 那一次的压测：并发 <b>c1/c2/c4/c8</b> 四档，每档 <b>8×并发 个请求</b>、重复 <b>3 轮</b>，表中取<b>三轮中位数</b>；判定 <code>BENCH PASS gates=16 failed=0</code>（16 道门全过：四档完成率、吞吐与 TTFT 可重复性、TTFT P99 上限）。<b>口径与边界</b>：c8 的 TTFT P99 三轮区间 632–1534 ms，抖动明显，引用请连着区间一起引；<code>/v1/models</code> 报 <code>max_model_len=131072</code>，<b>更长上下文未测</b>；<b>持续负载 / 多副本 / SLA 未测</b>——没有数据的项写「未测」，不写估算。</p>
<div class="tw"><table>
<thead><tr><th>指标</th><th>c1</th><th>c2</th><th>c4</th><th>c8</th></tr></thead>
<tbody>
<tr><td>output tok/s</td><td>13.39</td><td>25.81</td><td>50.80</td><td>94.11</td></tr>
<tr><td>TTFT 中位 / P99</td><td>306 / 353</td><td>396 / 561</td><td>371 / 743</td><td>404 / 1052</td></tr>
<tr><td>TPOT 中位</td><td>73.8</td><td>74.6</td><td>75.9</td><td>78.6</td></tr>
<tr><td>完成 / 失败</td><td>8 / 0</td><td>16 / 0</td><td>32 / 0</td><td>64 / 0</td></tr>
</tbody></table></div>
<p class="muted">数据来源：<code>results/smoke-20260915T013831+0800/bench.json</code>（<code>model=deepseek-v4.1-flash</code>、<code>base_url=http://127.0.0.1:18081</code>、<code>generated=2026-09-15T02:08:23+0800</code>、<code>overall=PASS</code>）；同目录 <code>smoke.log</code> 含 <code>SMOKE PASS</code> 与 <code>BENCH PASS gates=16 failed=0</code> 两行判据。表内数字由 <code>tools/perf_table.py --check</code> 直接渲染（<code>CHECK PASS</code>），不是手抄——避免串列、抄错单元格或引用过期文件。</p>
<h3>容量上要知道的三件事</h3>
<ul>
<li><b>【2026-09-14 更新】整组服务的形状与恢复语义。</b>现在是 <b>4 pod × 6 卡（4 节点，24 rank：world <code>tp_size=24</code> / <code>dp_size=3</code> / <code>ep_size=24</code>）</b>，
24 张卡同在一个 tensor-parallel 组里：任何一张卡所在的节点掉了，整个服务重建——恢复单位仍是「分钟级重载 475.24 GiB 权重」，不是秒级。
<b>此形状已于 2026-09-15 上线服务</b>（4/4 Pod Ready、restarts 0，见 ① 的 2026-09-15 更正）；恢复语义仍如上：单副本、整组重建，<b>没有</b>多副本或滚动升级。
<br><b>【已作废 · 2026-09-13，原文留痕；其中的「本集群上这个形状不存在」已被上面的 2026-09-14 更新取代】这是 3 个节点的整组服务。</b>24 张卡全在同一个 tensor-parallel 组里，
任何一张卡所在的节点掉了，整个服务重建——恢复单位是「分钟级重载 475 GiB 权重」，不是秒级。
<b>但本集群上这个形状不存在：</b>attention 几何把 TP 封在 8（<code>wq_b = 64 × 512 = 32768 = 2^15</code>），
TP=8 时每卡要摊 59.41 GiB 权重、而实卡只有 31.86 GiB ⇒ 24 卡一组组不起来，
上面这句恢复语义只有在换到放得下的硬件（每卡 ≥ 59.41 GiB 的 8 卡机）时才谈得上。实测与推导见 ① 的更正块。</li>
<li><b>没有多副本。</b>LWS 的 <code>replicas=1</code>，所以没有横向扩容，也没有滚动升级；吞吐上限就是这一组的吞吐。</li>
<li><b>并发不是免费的。</b>压测会打到真实服务上，别在生产调用时段跑满 c8。</li>
</ul>
</section>

<section id="s6">
<h2>⑥ 坏了怎么查</h2>
<div class="tw"><table>
<thead><tr><th>现象</th><th>先看什么</th></tr></thead>
<tbody>
<tr><td><code>port-forward</code> 连不上</td><td>隧道进程是否还活着；<code>kubectl -n vllm-v41-serving get svc v41f-flash-openai</code> 的 endpoints 是否只有 leader</td></tr>
<tr><td>Pod 一直 <code>ContainerCreating</code> 且 <code>describe</code> 无 Event</td><td><b>先怀疑 NFS。</b>看 PV 的 <code>mountOptions</code> 是否误写了 <code>nfsvers=3</code>——那会让挂载静默挂死（详见《开发文档》坑 1）</td></tr>
<tr><td>4 个 Pod 只起来一部分</td><td><code>kubectl -n vllm-v41-serving get podgroup v41f-flash-serving</code>；LWS 是整组调度，缺一个就全等</td></tr>
<tr><td>启动日志报 <code>exit 64</code></td><td>入口脚本的 rank 契约拦下的：LWS 注入变量缺失 / rank 不在 <code>0..LWS_GROUP_SIZE-1</code>（当前 4 pod ⇒ <code>0..3</code>）/ 模型 config 读不到 / 没有 up 的 <code>ibs*</code> 口。按日志里那句具体原因修，不要绕过断言</td></tr>
<tr><td>报 <code>Loaded weights leave no GPU memory for the KV cache</code></td><td>显存不够，调小 <code>--mem-fraction-static</code> 或 <code>--context-length</code>；<b>不要</b>靠改节点数临时救</td></tr>
<tr><td>启动卡在集合通信</td><td>NCCL 环境变量是否被改动。本集群 <code>NCCL_P2P_DISABLE=1</code> 与 <code>NCCL_NET_GDR_LEVEL=LOC</code> 是定谳档，不是调优项</td></tr>
<tr><td>性能明显偏低</td><td>先看启动日志里 SGLang 解析出的 backend（<code>attention</code> / <code>moe-runner</code> / <code>fp8-gemm</code>）。这三个是自动选的，手动覆盖是「测量结果难看」的头号原因</td></tr>
</tbody></table></div>
<h3>相关文档</h3>
<ul>
<li>《开发文档》：<a href="subsystems/deepseek-v41-flash.html">DeepSeek-V4.1-Flash 推理服务 · infra 分系统配置档案</a>（显存账、供应链、清单、回滚）</li>
<li>本目录：<code>ops/deepseek-v41-flash-serving/</code>（清单、压测脚本、显存测算 <code>ANALYSIS-vram.md</code>）</li>
</ul>
</section>
</div>
