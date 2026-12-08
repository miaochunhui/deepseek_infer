# DeepSeek-V4.1-Flash 推理服务

## 一句话用途

在 h3c GPU 集群（4 节点 × 8 卡 RTX PRO 4500 32GB）上把 **DeepSeek-V4.1-Flash**（552B MoE / CED / 权重 475.24 GiB）
作为 OpenAI 兼容推理服务跑起来：显存下限测算、权重国内源限速下载、4 pod × 6 卡（world TP24 / dp-attention）部署清单、吞吐延迟压测。
Keywords: DeepSeek V4.1 Flash 部署 / deepseek-v41-flash serving / SGLang dsv4 / engram host table /
k8s LeaderWorkerSet multi-node inference / 权重下载 ModelScope 国内源 / VRAM sizing 显存测算。

## 用法

```bash
cd /data/dev/infra/ops/deepseek-v41-flash-serving

# 0. 先读显存账（决定要几个节点，不要跳过）
less ANALYSIS-vram.md

# 1. 权重下载：取件在 astrill 上做，成品过局域网直落 3FS（不落本地盘）。
#    数据路径不变式（2026-09-14 明确）：**astrill 只当 staging 窗口**，其余全部写在 3FS ——
#    包括拼装中的 `<path>.incoming` 半成品；**K8s 三节点的本地盘不落任何权重**，服务只从
#    3FS 挂载读。判据：节点上 `/tmp`、`/var/tmp`、containerd 树里 `*.safetensors`/`*.incoming`
#    必须为 0（`tools/preflight_v41f.sh` 第 2b 段每台都查：以 root 扫、区分「读不到」与「真没有」，
#    并带阳性对照——同一次扫描必须能看见 /3fs 上那 46 个分片，否则「没找到」不作数）；puller 侧若 --dest
#    不在 /3fs 下会打 WARNING，避免无意漂移。
#    每个 shard 校验两次 SHA256（取完一次、传回后再一次）。
#    必须用 infra 身份跑：3FS 数据树是 infra:infra 0775，mch2 写不进去。
#
#    ⚠ astrill 的盘只有 98 GB（全部拉空后最多空 ~79 GB），装不下两个 94.6 GiB 的
#    engram 分片 model-00047/00048 —— 老版本会在 wait_space() 里**无声卡死**。
#    现在大文件按 <=20 GiB 切片（--segment-bytes）分段搬：每片落 astrill 后必须被
#    拉走才取下一片，标记名 `<path>.seg<i>of<k>.ready`；`.drained` 是断点计数
#    （stager 重启从它续，不重下 94 GiB）；整文件拼完按 size+sha256 验，再 rename
#    进 weights/ 并写 `.done`（失败写 `.failed` 触发重取）。两边只用 (size,k) 算
#    同一套切片边界。协议自测（scratch 目录、真取 ModelScope、不碰生产状态）：
#        sudo -n -u infra bash tools/segtest_v41f_download.sh
#    只补某几个文件用 --only <正则>（例：--only 'model-0004[78]'）。
F3=/3fs/research3fs/data/deepseek-v41-flash-serving
#    用 systemd 跑，别用 setsid nohup：setsid 只换进程会话、**不换 cgroup**，
#    会话/作业被清理时整条链仍会被一起杀掉（2026-09-14 实测：拉取器与 supervisor 在 00:59:59
#    同时消失，下载静默停了 8.5 小时）。systemd 的 transient unit 在系统管理器里，与任何
#    登录会话无关，并且能自动重启：
sudo systemd-run --unit=v41f-download --collect --property=User=infra \
  --property=WorkingDirectory=/data/dev/infra/ops/deepseek-v41-flash-serving \
  --property=Restart=on-failure --property=RestartSec=30 \
  --setenv=DEST=$F3/weights --setenv=LOGDIR=$F3/logs \
  --setenv=LOG=$F3/logs/orchestrator-supervisor.log --setenv=PARALLEL=16 --setenv=RATE=68 \
  /bin/bash -c 'exec bash tools/orchestrator_supervisor.sh'
systemctl is-active v41f-download          # 判据：active
#    ⚠ RATE 是**载荷**上限（Mbps），不是线上占用：实测这条隧道 payload→外网网卡 ×1.14
#    （+5.5% TLS/TCP +8% VPN 封装）⇒ RATE=68 才让 100 Mbps 的外网线稳在 ~78 Mbps。
#    RATE=80 会把外网线推到 89–96 Mbps（2026-09-14 实测），这就是「下载一开全网卡顿」的原因。
#    stager 现在是**先计费再读取**（以前是读完才计费，允许 16×64 MiB=1 GiB 的超前预取，
#    每个空闲期后能以线速 ~96 Mbps 冲 ~90 s）⇒ 严格上限成立。
#    进度判定行：V41F_DOWNLOAD PASS files=89/89 bad=[]

# 2. 起服（4 pod × 6 卡：world tp=24 / dp_size=3 / ep_size=24，engram 表走宿主内存）
#    先跑只读预检：权重是否 48/48、四台节点是否各 ≥6 张真空卡（gang minMember=4，
#    别的线的瞬时 pod 占 1 张就整组 Pending）、namespace/quota 是否干净（GPU 配额恰好 24）、
#    3FS 与镜像是否在位、live ConfigMap 是否与仓里**逐字一致**。判定行：PREFLIGHT PASS
sudo -n -u infra bash tools/preflight_v41f.sh
export KUBECONFIG=/home/mch/.kube/h3c-gpu-admin.conf
export NO_PROXY=127.0.0.1,localhost,192.168.0.0/16    # 策略代理对所有私网目标 403
kubectl apply -f manifests/00-namespace.yaml
kubectl apply -f manifests/02b-weights-pv-3fs.yaml   # 权重卷 = 3FS hostPath
kubectl apply -f manifests/04-entrypoint-cm.yaml
kubectl apply -f manifests/09-dryrun-lws.yaml        # ★ GPU-free 门：真读 3FS、真打补丁、真走 rank 契约
kubectl -n vllm-v41-serving logs -l leaderworkerset.sigs.k8s.io/name=v41f-flash-dryrun --tail=5 | grep -c DRY_RUN_OK
#                                                          # 判据：3（每个 pod 都要过，leader 过不算）
kubectl -n vllm-v41-serving delete leaderworkerset v41f-flash-dryrun
kubectl apply -f manifests/05-mount-probe.yaml       # 必跑：断言挂到的真是 3FS（REACHES_FUSE=yes）
kubectl apply -f manifests/03-serving-lws.yaml
kubectl -n vllm-v41-serving get pods -o wide          # 判据：4/4 Running

# 2b. 或者一条命令走完四道门（预检 → apply CM → GPU-free dry-run → 彩排裁决 → apply 真 LWS）
#     --go 之前必须有**新鲜且 ALL_READY** 的彩排裁决（results/dummy-rehearsal-*/verdict.txt，
#     且必须比 manifests/03-serving-lws.yaml 新）；没有就先跑下面第 4 节那条彩排。
#     确实要带风险硬上：ALLOW_STALE_REHEARSAL=1
sudo -n -u infra bash tools/deploy_v41f.sh --check-only   # 只跑门，什么都不改
sudo -n -u infra bash tools/deploy_v41f.sh                # 门 + apply（不启服务组）
sudo -n -u infra bash tools/deploy_v41f.sh --go           # 连服务组一起 apply，然后接冒烟

# 3. 打通 endpoint 并压测（推荐直接用 tools/smoke_v41f.sh：等 Ready → /health → /v1/models →
#    真出一次 token（空 body 的 200 也算失败）→ 自动接压测，证据全落 results/smoke-<stamp>/）
bash tools/smoke_v41f.sh          # KUBECONFIG 由脚本自己钉，与 deploy/preflight/rehearse 一致
#    或者手动：
kubectl -n vllm-v41-serving port-forward service/v41f-flash-openai 18081:8082 &
curl -fsS http://127.0.0.1:18081/health
python3 tools/bench_v41f.py --base-url http://127.0.0.1:18081 \
    --concurrency 1,2,4,8 --repeats 3 --out results/smoke-manual/bench.json
#    判定行：BENCH PASS gates=N failed=0

# 3b. 把实测值渲染成《用户手册》⑤ 的性能表要粘贴的那几行（重复轮取中位；
#     缺档会 WARN，--check 在压测门没过时 exit 1）
python3 tools/perf_table.py                             # 取**最新那次** smoke 目录里的 bench.json
python3 tools/perf_table.py --check                     # 起服流程用这个当门：最新那次没跑到压测就 exit 2，
                                                        # 不会退回去拿上一轮的 PASS 顶替（要读旧的就显式 --bench）
python3 tools/perf_table.py --bench <file>              # 明确要读旧的一轮时才用

# 4. 回滚
kubectl -n vllm-v41-serving delete leaderworkerset v41f-flash-serving
kubectl -n vllm-v41-serving delete podgroup v41f-flash-serving   # PV/PVC 是 Retain，不碰数据
```

只读探针（不烧 GPU、不起模型，用于换环境后重新确认真值）：

```bash
kubectl apply -f manifests/06-runtime-probe.yaml   # 镜像能否在本机 GPU 上跑（SM120 / CUDA / 模块在场）
kubectl apply -f manifests/07-flagcheck.yaml       # 启动参数名是否都还在
kubectl apply -f manifests/08-codecheck.yaml       # 钉住的镜像里是否真有 dsv4.1 的 engram 实现
kubectl apply -f manifests/05-mount-probe.yaml     # 权重卷挂得上吗 + 是不是真 3FS
kubectl apply -f manifests/10-hostpath-probe.yaml   # hostPath 三种形态哪几种能看到 FUSE（已判定）
kubectl apply -f manifests/11-nccl-smoke.yaml       # 真起 3 节点 × 8 卡 = 24 rank NCCL 组做 all_reduce
                                                    # 判据：NCCL_SMOKE world=24 ... ok=True
sudo -n -u infra bash tools/rehearse_v41f_dummy.sh      # 默认等 30 min 找节点；**不要**传 --wait-min 0
#   无权重彩排：在**任意四台**当时各空 ≥6 张卡的节点上跑 4 pod × 6 卡形状（LOAD_FORMAT=dummy），
#   自动渲染临时清单、跟到 ALL_READY / 首个失败断言、存 leader 日志、跑完自己删。
#   它会先 apply 04-entrypoint-cm.yaml 并断言 live 与仓里**逐字一致**：以前直接吃 live 副本，
#   旧副本会跳过「engram 走宿主也要查分片」这道门，于是 46/48 片时不报错、静默挂 28 分钟。
#   用途：不等权重就能验 entrypoint/补丁/rank 契约/page_size 这些每次都要踩的东西；
#   权重齐了之后这一次是**唯一**能验「宿主表 + KV + CUDA graph + HTTP + token」的步骤。
#   判据行：REHEARSAL_ALL_READY 或 HIT: <断言原文>（见 results/dummy-rehearsal-<ts>/）
```

## 两份对外文档（开发文档 / 用户手册）

```bash
# 源在 docs-src/，生成后【直接写进 docs/external/】，不要在这里留第二份拷贝。
python3 tools/build_doc.py /tmp/k8s_head.html \
    ../../docs/external/subsystems/deepseek-v41-flash.html \
    "DeepSeek-V4.1-Flash 推理服务" docs-src/dev-doc-body.html.frag
python3 tools/build_doc.py /tmp/k8s_head.html \
    ../../docs/external/deepseek-v41-flash-agent-guide-20260913.html \
    "DeepSeek-V4.1-Flash 服务入口" docs-src/user-guide-body.html.frag
```

`build_doc.py` 的 head 参数是从既有页面偷一份 `<head>`（它的内联 CSS 就是全站样式），
所以新页面不用抄样式表、也不会跟站点样式漂移。`/tmp/k8s_head.html` 的取法：
`python3 -c "s=open('../../docs/external/subsystems/k8s.html',encoding='utf-8').read(); open('/tmp/k8s_head.html','w',encoding='utf-8').write(s[:s.find('<body>')])"`。

上站：改动 `docs/external/index.html` 加一行，用
`ops/docs-site/scripts/verify-publish-allowlist.py approve --force infra <published 路径>` 放行，
再按 `ops/docs-site/README.md` 的发布身份要求（**必须以仓属主 `mch` 跑**）走 `publish-all.sh`。
注意本仓 `.git/hooks/post-commit` 是 **commit 即发布** 的：只想提交不想上线时用
`POST_COMMIT_DRYRUN=1 git commit ...`。


## 背景

上一代 V4-Flash 权重 148.7 GiB，一台 8×32GB（256 GiB）机器就能跑，所以「1 个节点」在这个项目里是默认假设。
V4.1-Flash 是 475.24 GiB——**同一台机器差 1.86 倍，怎么调都放不下**，节点数、并行度、engram 表放哪全被这个数逼出来。
本目录就是把这个测算过程、被逼出来的形态、以及沿途真踩到的坑固定下来，免得下次重新推一遍。

四个具体坑值得单独记：

0. **数据统一放 3FS，不落本地盘。** 权重与镜像 tar 都在
   `/3fs/research3fs/data/deepseek-v41-flash-serving/` 下（infra:infra 0775）。
   集群三节点本来就挂载同一份 3FS，所以权重卷从 NFS 换成了 **hostPath: /3fs**：
   少一个单点（原来的 NFS 服务端就是 hadoop6 本地盘），也不再依赖 NFS 的脾气。
   两个实测要点：①`/hf3fs-jd` 只是 `/3fs/research3fs` 的软链，**集群节点上根本没有**，
   清单必须写 `/3fs/research3fs`；②`hostPath` 的 `type` 必须是 `Directory`，
   写成 `DirectoryOrCreate` 会在 3FS 掉线时于节点系统盘上造出空目录，
   让「存储故障」伪装成「Pod 正常启动但读不到权重」。
   消费侧配 `mountPropagation: HostToContainer`：容器里已经验过能看到真的 `fuse.hf3fs`。
1. **NFSv3 挂载会静默挂死。** PV 的 `mountOptions` 写 `nfsvers=3` 时，Pod 永久卡在 `ContainerCreating`
   且**一条 Event 都没有**；在 NFS 服务端自己身上 loopback 挂也一样失败 ⇒ 是服务端 NFSv3 的 MOUNT 过程挂死，
   不是网络问题，而 `vers=4.2` 一次成功。既有生产 PV 没写 mountOptions 走内核默认，所以一直没暴露。
2. **engram 宿主表的 `shared` 布局跨节点不能用。** SGLang cookbook 没写这条；源码里它靠
   `/proc/<rank0_pid>/fd/<fd>` 共享一份 memfd，要求所有 TP rank 在同一个 PID namespace。
   而 `auto` 判定在多数机器上会选 `shared`。
3. **本集群 GPU 不在 SGLang 的「已验证硬件」列表里。** cookbook 的 `supportedHardware` 只有
   H200/B200/B300/GB300/MI350X，不含 SM120。所以「显存够」不等于「跑得起来」，
   本目录把冒烟与压测当独立验收门，不拿 `Pod Running` 当交付。
4. **镜像拉取会静默掉速。** `m.daocloud.io` 拉 13.8 GiB 镜像先是 ~3 MiB/s，随后掉到 0.19 MiB/s
   等于停滞；改走「已在场的节点 export → hadoop6 中转 → 目标节点 ctr import」后，
   单节点 import 约 43 分钟，但至少是确定性的。工具 `tools/distribute_image.sh`。
