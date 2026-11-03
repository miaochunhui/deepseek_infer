# deploy/ —— 可复现部署件

| 路径 | 用途 |
|---|---|
| `patches/` | 5 件代码补丁（按序 apply 到 DeepInfer BASE_COMMIT）：pcie-fallback、pcie-epbuffer-static、pcie-engram-graphsafe、model-runner-lazy-graph、graphsafe-bench-scripts；另含 vendor 补丁（flashmla/deepselect）、包装器（bisheng/cxx）、npu shim 与 a5 参考备份 |
| `scripts/` | verify-env/model/hccl、benchmark（metrics/engram parity/e2e/twopass/engine-overhead/smoke/aggbench）、run-* 启动器、render_results、restore_verify |
| `env/` | `deepinfer-env.sh.template`（按机器改路径） |
| `tools/` | `download_model.py`（断点续传，不发布权重） |
| `docs/` | `GRAPHSAFE.md`（设计/口径/回滚）、`DEPLOY.md`、`RUNBOOK_FIX_ASCEND_STACK.md`、`RESULTS.md`、`RESULTS_SUMMARY.md` |

补丁应用顺序以 `patches/MANIFEST.json` 为准；干净基线验证记录见根 `MANIFEST.json` 的 `verification` 段。
