# v13.7 candidate: kernel_trim + async prefill 2-chunk overlap（staged，未安装）

> 本文件由 sync-public-v137.py 从 benchmarks/v137_kernel_async.json 渲染；数据源为已过内部发布门的 staged 发布物；生产 installed 未变（pcie_ep_static 33aa04d8 / model_runner 9c028acd / mlp 98938b51）。

## 补丁

| role | file | md5 | sha256 | base installed md5 |
|---|---|---|---|---|
| pcie | pcie_ep_static.trim_async.py | cbd3addd2325ff7725f931f2539b52d0 | a7402992acbd437d9b70d5f5f05bbfff… | 33aa04d849295847c91aa52d10119302 |
| mlp | mlp_gate.py | 6be695b47e6a34777715d1fcb7b13dcf | e6103f12a3ff5cdad86387d41341a713… | 98938b51e83f54c4c41bc93274bda3c1 |

## 开关（本候选显式开启；关闭即 serial byte-identical）

| flag | 值 |
|---|---|
| DEEPINFER_KERNEL_TRIM | 1 |
| DEEPINFER_PCIE_EP_STATIC_ASYNC_COMM | 1 |
| DEEPINFER_PREFILL_CHUNK2_OVERLAP | 1 |
| DEEPINFER_PREFILL_CHUNK2_MIN_REQS | 4 |
| DEEPINFER_PREFILL_CHUNK2_MIN_TOKENS | 0 |

## 最终 interleaved 5pt（base1 → cand → base2 括号对照，AIV+g1+batch2048，repeats=2）

| N | prefill base→cand | delta | decode_step ms base→cand | delta | TTFT_est ms base→cand | delta |
|---|---|---|---|---|---|---|
| 1 | 405.5 → 432.6 | +6.7% | 37.03 → 35.49 | -4.2% | 271.3 → 255.1 | -6.0% |
| 4 | 789.5 → 939.0 | +18.9% | 53.34 → 51.92 | -2.7% | 534.7 → 456.6 | -14.6% |
| 8 | 1601.5 → 1796.9 | +12.2% | 67.30 → 65.14 | -3.2% | 541.9 → 488.1 | -9.9% |
| 16 | 1708.1 → 2033.6 | +19.1% | 91.37 → 89.86 | -1.7% | 981.3 → 837.3 | -14.7% |
| 32 | 1611.2 → 1735.4 | +7.7% | 132.78 → 130.24 | -1.9% | 2019.5 → 1882.0 | -6.8% |

- graph: 7/7（base/cand）；overflow: 0 both arms
- parity: merged trim PASS；async dyn PASS（async dyn parity world1+world7：structural tensors bitwise；y within sync-control noise）
- async component wall: serial 0.1145s vs async 0.0808s = 1.417x（dummy expert GEMM + dyn a2a, tokens=2048）

## root-cause（早期阈值窗口失败原因）

- **MIN_TOKENS 阈值错误导致流水被关闭**：per-step prefill tokens at N16 < 512，MIN_TOKENS=512 会关闭 pipeline 而杀掉收益；改为 InputMetadata.num_reqs>=4 后恢复并超过原收益。
- 无阈值臂复现：N16 prefill +19.2% / ttft -15.0%；N32 prefill +7.9% / ttft -6.7%；decode -2.2~-2.5。
- N1 pipeline-off，仍由 trim 得到 +6.7% prefill / -4.2% decode

## 限制

- staged 候选：生产安装态未变（pcie_ep_static 33aa04d8 / model_runner 9c028acd / mlp 98938b51），本页不是已安装版本。
- 所有 flag 默认关（serial byte-identical 路径）；收益来自显式开 TRIM/ASYNC_COMM/CHUNK2_OVERLAP + MIN_REQS=4。
- 单窗口 interleaved 5pt（base1→cand→base2，repeats=2）；引擎非确定 => 精度同级非 bitwise，绝对值不可跨窗口/跨版本混比。
- 通信仍为 host-relay HCCL AIV ceiling 的 82.3%；GEMM 363.6 TFLOPS roof、prefill MFU ~10-11%、HBM 734 GB/s 未饱和（未变）。
- async 组件 wall 1.417x 是组件级（dummy expert GEMM + dyn a2a）证据，不等于端到端 1.417x。

## 安装 / 回滚（未执行；安装窗口待裁决）

```
cp pcie_ep_static.trim_async.py deepinfer/pcie_ep_static.py
cp mlp_gate.py deepinfer/model_executor/models/v4_modules/mlp.py
launch with flags: DEEPINFER_KERNEL_TRIM=1 DEEPINFER_PCIE_EP_STATIC_ASYNC_COMM=1 DEEPINFER_PREFILL_CHUNK2_OVERLAP=1 DEEPINFER_PREFILL_CHUNK2_MIN_REQS=4 DEEPINFER_PREFILL_CHUNK2_MIN_TOKENS=0
```

```
restore backups /home/mch/dev/handoff-patches/*/pcie_ep_static.py.bak + mlp.py.bak
verify md5 33aa04d849295847c91aa52d10119302 / 98938b51e83f54c4c41bc93274bda3c1
```

- 数据文件：benchmarks/v137_kernel_async.json sha256 2f41a7bde2ec2e7c65746c9a314202456b8a7887c9391ad9b3c6feb9b2f00730
- 补丁：deploy/patches/pcie-trim-async-v137.patch / deploy/patches/mlp-gate-2chunk-v137.patch
- 公开页：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f-vers13-7.html
