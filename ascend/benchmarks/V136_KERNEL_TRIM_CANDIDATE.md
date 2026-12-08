# v13.6 candidate: kernel_trim（staged，未安装）

> 本文件由 sync-public-v136.py 从 benchmarks/v136_kernel_trim.json 渲染；数据源为已过内部发布门的 staged 发布物；生产 installed 未变。

- patch: pcie_ep_static.trim.py md5 fb51beb08f1c38054fe304c0506498ae（sha256 7aa84bcde52b56c64d3a7df8569da1e0ab2adfc2055dd5c6dddce6ff9c45bbe2）；flag DEEPINFER_KERNEL_TRIM=1
- base installed: 33aa04d849295847c91aa52d10119302；model_runner: 9c028acd9b17f521e3a6602a7b2626ae
- 配置：batch 2048、AIV + graph-int 1、dispatch-only NOZERO、cap legacy(C=n)
- 预期收益：约 -880 kernels/step（约 -8.9%，参考 ~9900/step），K2 另省 276 MB/step memset
- 发布门：PASS / 5pt paired PASS / graph 7/7 / overflow=0

## 5 点同窗配对（kt0 基座 vs kt1 kernel_trim）

| N | prefill tok/s/rank base → trim | decode_step_ms base → trim | TTFT_batch_ms base → trim | tok/s/user base → trim |
|---|---|---|---|---|
| 1 | 402.9 → 426.4（+5.84%） | 37.19 → 34.92（-6.10%） | 1811.0 → 1716.6（-5.21%） | 26.89 → 28.64 |
| 4 | 789.5 → 810.6（+2.67%） | 53.24 → 51.75（-2.80%） | 2095.7 → 2001.7（-4.49%） | 18.78 → 19.32 |
| 8 | 1602.0 → 1630.0（+1.75%） | 66.88 → 65.23（-2.47%） | 2092.8 → 2004.3（-4.23%） | 14.95 → 15.33 |
| 16 | 1692.3 → 1720.4（+1.66%） | 91.65 → 90.08（-1.71%） | 2521.4 → 2426.1（-3.78%） | 10.91 → 11.10 |
| 32 | 1604.7 → 1614.4（+0.61%） | 133.09 → 130.05（-2.29%） | 3526.6 → 3429.0（-2.77%） | 7.51 → 7.69 |

## 限制与未决

- staged 候选：生产安装态未变（pcie_ep_static 33aa04d8 / model_runner 9c028acd），本页不是已安装版本。
- 单窗口、5pt 配对（kt0/kt1，repeats=2）；引擎非确定 ⇒ 精度同级而非 bitwise，绝对值不可跨窗口/跨版本混比。
- 收益随 batch 增大收敛（N32 decode_step −2.29%），kernel 地板下移是当前主要杠杆；comm/compute overlap 仍未落地。
- 组件 parity 只覆盖 no-model 静态 EP dispatch+combine；模型级 token parity 受引擎非确定性限制（既有结论）。

## 负结果（本 goal 归档）

- **fastdyn（EP dyn host trim）**：interleaved −0.26% / −0.24% ⇒ no gain
- **pipeline v1（stream 包整次）**：prefill +1.5% 但 TTFT +3.2% 更差 ⇒ rejected
- **align=128**：deep_gemm 组件 valid 行 bitwise 不等（maxdiff 212992 vs align=256 control bitwise） ⇒ align<256 不可用
- **async codegen v1/v2**：生成文件 SyntaxError/缩进错误 ⇒ 停止通用 codegen，手写闭包拆分待办

## 安装 / 回滚（未执行；安装窗口待裁决）

```
cp pcie_ep_static.trim.py /home/mch/dev/DeepInfer/deepinfer/pcie_ep_static.py
launch with DEEPINFER_KERNEL_TRIM=1（其它 env 沿用 v13.5 recipe）
```

```
cp /home/mch/dev/handoff-patches/<backup> /home/mch/dev/DeepInfer/deepinfer/pcie_ep_static.py
verify md5 = 33aa04d849295847c91aa52d10119302
```

- 数据文件：benchmarks/v136_kernel_trim.json sha256 65fc72239bddbdc86ea1b8559ac4d1aebfad79461ebc1ffa376c9bf5de4e45ea
- patch 文件：deploy/patches/kernel-trim-candidate.patch sha256 607ebd038da7ce705768d0518037e3109ab0a9ea8ec4ac757430fc1d8e68f981
- 公开页：https://docs.ai4everyone.top/projects/opensource/ascend-950pr-dsv41f-vers13-6.html
