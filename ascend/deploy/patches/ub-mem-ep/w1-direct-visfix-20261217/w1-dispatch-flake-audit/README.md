# w1-dispatch-flake-audit

审计 W1 dispatch T32 sender row36 ext mismatch 间歇失败；产出源码证据、flush/visibility 假设与 UB+MTE3 最小修复候选。

见 `REPORT.md` 与 `PATCH/w1-dispatch-write-ext-mte3.patch`。未运行 NPU，未改共享 fork。
