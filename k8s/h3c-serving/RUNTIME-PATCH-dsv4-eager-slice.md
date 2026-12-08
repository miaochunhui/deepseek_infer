# DSV4.1-Flash eager prefill `repeat_interleave` 断言：运行时补丁设计

目标镜像：`lmsysorg/sglang:dev-dsv41` @ `sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860`
源码副本：`/tmp/dsv41-img/srt/`（与镜像内 `/sgl-workspace/sglang/python/sglang/srt/` 同一修订，核对见 §4.1）
交付物：本文件 + `patch/dsv41_eager_trim_patch.py` + `patch/sitecustomize.py`
**本机无 sglang 运行时、无 GPU、无容器**：下面凡标「只能进容器/上卡才能验」的，都是没验的，没有假装验过。

---

## 0. 结论

| 项 | 结论 |
|---|---|
| 根因 | eager extend 时 `positions`（连同 `x`/`q_lora`）被 MLP-sync padding 补到 `num_tokens`（`ceil_align(193, attn_tp_size=8)=200`），而 `extend_seq_lens` 只补到 `bs`、填 0，和仍是 193；`forward_low_ratio_sources` 把 `positions.shape[0]=200` 当 `num_tokens` 喂给 `token_req_indices`，`repeat_interleave` 的 `output_size(200) != sum(repeats)(193)` → `Repeat.cu:20` 设备端断言 |
| 修法 | 在 **`forward_low_ratio_sources` 入口**把 `x` / `q_lora` / `positions` 一起切到真实行数（= BCG 包装已在做的事），而不是去补 `repeats` |
| 为什么切在入口 | 4 个调用点的唯一咽喉（BCG 包装已切故幂等；extend 实际只走 eager `:1841`，见 §1.1(b)）；顺带修掉同一入口之下 `:3193-3197` 的**第二处同源缺陷**，并让"忘记切"这个 bug 成因不再复发 |
| 注入 | **推荐**：往已有的 `v41f-entrypoint` ConfigMap 加两个 key（`sitecustomize.py`、`dsv41_eager_trim_patch.py`），它已只读挂在 `/opt/v41f`（`03-serving-lws.yaml:232-234`、`:400-402`）⇒ entrypoint 只需 1 行 `PYTHONPATH` + 1 个自检门；**不动 03-serving-lws.yaml、不重建镜像、不用 base64 巨行** |
| 响亮失败 | 三层：① entrypoint 门检查 `sitecustomize._TAG`（不是"import 成功"——见 §3.4 的假绿陷阱）；② 每个进程 patch 成功时打一行 `[dsv41-eager-trim] installed on ... pid=...`；③ 运行时若无法重建 `positions.shape[0] == sum(extend_seq_lens)` 就抛 `Dsv41EagerTrimError`，绝不猜 |
| 本地验证到什么程度 | 18 个测试全过（补丁机制 13 + 投递机制 5）、CM key 的 YAML 往返**逐字节一致**、两个交付文件 `py_compile` 通过、镜像源码三处调用点行号与仓库里已记录的 traceback **逐帧对上**；**sglang 语义与「真 prefill 不再崩」未验** |

---

## 1. 精确读代码

### 1.1 三处逐字代码

**(a) 发起断言的那一行** —— `srt/layers/attention/deepseek_v4_backend.py:2752-2753`（在 `DeepseekV4AttnBackend.forward_low_ratio_sources`，方法定义在 `:2712`）：

```python
2752:            req = token_req_indices(forward_batch, num_tokens=positions.shape[0])
2753:            pos = positions.to(torch.int64)
```

上下文（`:2740-2753`，注意上面的 hoisted 分支在 eager extend 下不成立，所以必然落到 2752）：

```python
2740:        meta = self.forward_metadata
2741:        hoisted_req = getattr(meta, "low_ratio_req_indices", None)
2742:        hoisted_pos = getattr(meta, "low_ratio_pos_i64", None)
2743:        if (
2744:            hoisted_req is not None
2745:            and hoisted_pos is not None
2746:            and hoisted_pos.shape[0] == positions.shape[0]
2747:        ):
2748:            # Bucket-sized under the prefill graph; an eager break sees the
2749:            # live rows only and falls through.
2750:            req, pos = hoisted_req, hoisted_pos
2751:        else:
2752:            req = token_req_indices(forward_batch, num_tokens=positions.shape[0])
2753:            pos = positions.to(torch.int64)
```

消费端 `srt/layers/attention/dsv4/dsv41_sparse.py:75-77`：

```python
75:    return torch.repeat_interleave(
76:        req, forward_batch.extend_seq_lens.to(torch.int64), output_size=num_tokens
77:    )
```

**(b) 缺切片的 eager 调用点** —— `srt/models/deepseek_v4.py:1840-1847`（在 `_forward_prepare` 里；
⚠️ **更正**：任务简报写的是 `deepseek_v4_backend.py:1841-1847`，实际在 `models/deepseek_v4.py`，仓库里已记录的 traceback 第 137 行也是 `deepseek_v4.py, line 1841, in _forward_prepare`）：

```python
1840:            else:
1841:                attn_backend.forward_low_ratio_sources(
1842:                    layer=self,
1843:                    x=x,
1844:                    q_lora=q_lora,
1845:                    positions=positions,
1846:                    forward_batch=forward_batch,
1847:                )
```

另有两条同样没切 `x`/`positions` 的调用点：`srt/models/deepseek_v4.py:1572-1579`（传 `q_lora=None`、`run_indexer=False`）
与 `:1604-1611`（`run_compressor=False`）。**但它们够不到这次崩溃**：两处都在 `if early_sources:`（`:1564`）里面，
而 `early_sources`（`:1547-1562`）要求 `forward_mode.is_decode() or is_target_verify()` —— 对 extend 恒为假，
于是 `src_stream is None`，`:1835` 的 `elif` 不成立，extend 路径唯一入口就是 `:1841`（与 traceback 一致）。

所以「切在方法入口」**不是**为了多覆盖那两条早源路径（它们在 decode/target-verify 下才走，
而 `token_req_indices` 对 decode 直接返回、对 target-verify 用 `draft_token_num`，不是同一断言），
而是为了三件事：**(i)** 把切片和不变量检查放在唯一咽喉，一处就能响亮失败；
**(ii)** 下一个"忘记切"的调用点不会再复现同一个 bug —— 本 bug 的成因恰恰是"某个调用点忘了切"；
**(iii)** 对其余路径显式透传，行为零变化。
上游 issue 的 Primary 建议（只改 `:1841` 的 `positions=positions[:real_num_tokens]`）是本 build 上
同样能修好这次崩溃的**最小替代**，代价是没有防线、且每加一个调用点就要记得再切一次。
另注意 `:1572` 传的是 `q_lora=None`，任何包装都必须处理 `None`（本补丁 T4 就是测这个）。

**(c) 正确写法（参照物）** —— `srt/models/deepseek_v4.py:721-737`：

```python
721: def deepseek_v4_low_ratio_sources(layer, x, q_lora, positions) -> None:
722:     # The compressor and prefill indexer sync with the host: run them outside
723:     # the prefill CUDA graph on the live batch, like the attention.
724:     forward_batch = get_tc_piecewise_forward_context().forward_batch
725:     real_num_tokens = forward_batch.num_token_non_padded_cpu
726:     if real_num_tokens == 0:
727:         return
728:     get_attn_backend().forward_low_ratio_sources(
729:         layer=layer,
730:         x=x[:real_num_tokens],
731:         q_lora=q_lora[:real_num_tokens],
732:         positions=positions[:real_num_tokens],
733:         forward_batch=forward_batch,
734:     )
735:
736:
737: bcg_deepseek_v4_low_ratio_sources = eager_on_graph(True)(deepseek_v4_low_ratio_sources)
```

### 1.2 切片写在哪、切什么

- **切什么**：`x`、`q_lora`、`positions` **三者一起**切到 `real_num_tokens`（`:730-732` 的配方）。
  只切 `positions` 会把一个"能炸的"不一致换成一个"悄悄错形状的"不一致，见 §1.4。
- **切到多少**：`real_num_tokens = forward_batch.num_token_non_padded_cpu`。
- **写在哪**：`forward_low_ratio_sources` 的**入口**（`:2725` 之前）。这一处同时把 `:2772` 之下的
  `_low_ratio_index_topk_dense`（第二处同源缺陷）一起治好，并让不变量检查只写一次。

### 1.3 `real_num_tokens` 从哪来：`num_token_non_padded_cpu`

不是 `sum(extend_seq_lens)` 的等价物之一，而是**已有的现成字段**，证据链：

| 事实 | 出处 |
|---|---|
| 它在 padding **之前**被记成 `len(batch.input_ids)`，即本 DP rank 的真实 token 数（本场景 193） | `srt/model_executor/forward_batch_info.py:862-869` |
| padding 把 `positions` 补到 `num_tokens`（对齐后的 200），**不动** `extend_seq_lens` | 同上 `:1517-1520`、`:1550`（`self.positions = self._pad_tensor_to_size(self.positions, num_tokens)`） |
| 对齐来源：`global_num_tokens[i] = ceil_align(global_num_tokens[i], attn_tp_size)`，`ceil_align(193, 8) = 200` | 同上 `:1313-1318` |
| `adjust_num_token_non_padded_for_attn_tp()` 只把**设备张量** `num_token_non_padded` 改成 attn-tp 局部值，**不写** `_cpu` | 同上 `:1014-1029` |
| `compute_local_num_token_non_padded_cpu` 的 docstring 明说：replay hook 手里那个 host int（`num_token_non_padded_cpu`）是**全局**计数，局部位是写进设备 buffer 的 | 同上 `:292-304`；唯一调用点在 `model_executor/cuda_graph_buffer_registry.py:916-917` |
| 同一个字段就是模型层 attention 包装与 BCG 包装的切片依据 | `srt/models/deepseek_v4.py:680`、`:725`；`srt/layers/radix_attention.py:326/534/605` |

**诚实标注**：「`_cpu` 是 DP-rank 级（193）而非 attn-tp 局部级（25）」这一条是**读码推断**，不是实测
（仓库 `UPSTREAM-ISSUE-dsv4-eager-repeat-interleave.md` 的 Open question 2 也把逐 rank 数值列为未确认）。
补丁对此设了防线：运行时**交叉核对** `num_token_non_padded_cpu == sum(extend_seq_lens_cpu)`，
对不上就抛错而不是照切。（另：由 §1.1(a) 的断言文本可知同 rank 上 `positions.shape[0]=200` 且
`sum(extend_seq_lens)=193`，若每张 attn-tp rank 只持 25 行分片，`positions.shape[0]` 就该是 25 而不是 200。）

### 1.4 为什么必须同时切 `x` / `q_lora` / `positions`

两个消费者都拿 `pos.shape[0]` 当行数，然后立刻用这个行数去索引 `x` / `q_lora`：

```python
# srt/layers/attention/deepseek_v4_backend.py:2978-2983
2978:    def _low_ratio_compress_torch(
2979:        self, layer, x, req, pos, projected=None, *, fuse_index_store=False
2980:    ) -> None:
2981:        core = self.forward_metadata.core_metadata
2982:        num_tokens = pos.shape[0]
2983:        kv, score = projected if projected is not None else layer.compressor.project(x)
```

```python
# srt/layers/attention/deepseek_v4_backend.py:3178-3191（第二处同源缺陷）
3178:        num_tokens = pos.shape[0]
...
3186:        q = indexer.queries(q_lora, layer.freqs_cis[pos])  # [T, H, 128] fp4 grid
3189:        q_fp4 = q_fp4.view(num_tokens, num_heads, 64)
3191:        weights = indexer.head_weights(x).float()
3192:        compress_lens = ((pos + 1) // ratio).to(torch.int32)
3193:        ks = torch.repeat_interleave(
3194:            torch.tensor(starts, dtype=torch.int32, device=device),
3195:            q_lens.to(torch.int64),
3196:            output_size=num_tokens,
3197:        )
```

`num_tokens` 在 `:3196` 又当 `output_size` 用了一次 —— **这就是第二处**：即使只切 `positions` 让 `:2752` 过关，
`:3189` 的 `view(193, ...)` 也会撞上一个仍然 200 行的 `q`（本机测试 T12 就是照这个断言写的）。
`x`/`q_lora`/`positions` 三者同长是这条路径的隐式契约，补丁把三者一起恢复。

### 1.5 为什么不改别的地方

- **不改 `token_req_indices`**（例如让它自己 `min(num_tokens, sum(repeats))`）：它只修好 `req` 的长度，
  `pos`/`x`/`q_lora` 仍是 200 行，于是 `:3196`/`:3189` 的第二处照样错；而且 target-verify 分支
  （`dsv41_sparse.py:69-71`）共用同一个 `output_size` 参数，改它要连带审那条调用者。
- **不只改 `:1841` 一个调用点**：见 §1.1(b)，`:1572`/`:1604` 会走同一个断言。
- **不把 padded 行喂进去**：padding 行是 dummy 行，`out_cache_loc == 0`；让它们进 compressor 会往
  保留槽 0 写 group state（`deepseek_v4_backend.py:3002` 的 `pad=core.raw_out_loc[:num_tokens] == 0`
  正是为拦这个）。切片后 `pad` 全 False，语义反而更干净。

---

## 2. 补丁

### 2.1 canonical payload（`patch/dsv41_eager_trim_patch.py`，sha256 `e0fc61f2605270336d26052e678d595ab0aec1156a5055062bbf0d400710a718`）

同一份代码有两种投递方式，内容逐字节相同（§3.5）。它只依赖 stdlib，不 `import torch`。

```python
"""Runtime repair for the DSV4.1-Flash eager-prefill `repeat_interleave` assert.

Target build
------------
`lmsysorg/sglang:dev-dsv41` @ sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860.
Every line number below is for that digest and was checked against the local
source copy at /tmp/dsv41-img, which was confirmed to be the same revision: the
five innermost frames of the recorded traceback
(deepseek_v4.py:1841 -> deepseek_v4_backend.py:2752 -> dsv41_sparse.py:75, plus
:2770/:2829/:2996) land on exactly the expected statements there.

Defect
------
Eager extend: `positions` (and `x`, `q_lora`) are padded to `num_tokens`, the
per-DP-rank token count ceil-aligned to `attn_tp_size` (193 -> 200 here), while
`forward_batch.extend_seq_lens` still sums to the real 193.
`DeepseekV4AttnBackend.forward_low_ratio_sources` (deepseek_v4_backend.py:2752)
then calls `token_req_indices(forward_batch, num_tokens=positions.shape[0])`,
which runs `torch.repeat_interleave(req, extend_seq_lens, output_size=200)` with
`repeats` summing to 193 -> CUDA device-side assert at Repeat.cu:20.
The BCG wrapper (`models/deepseek_v4.py:721-734`) already trims its inputs to
`forward_batch.num_token_non_padded_cpu`; the three eager callers
(`models/deepseek_v4.py:1572`, `:1604`, `:1841`) do not.

Repair
------
Trim `x`, `q_lora` and `positions` to the real token count, once, on entry to
`forward_low_ratio_sources`.  That is the single choke point all four callers
funnel through, so it also repairs the second, latent instance of the same
defect inside `_low_ratio_index_topk_dense`
(`deepseek_v4_backend.py:3193-3197`), which is reached from the same entry point
at `:2772`.

Why trim and not pad `repeats`
------------------------------
Both consumers take their row count from `pos.shape[0]` and then index `x` /
`q_lora` with it -- `_low_ratio_compress_torch` (`:2982`) and
`_low_ratio_index_topk_dense` (`:3178`) -- so the three tensors must agree.  The
padded rows are dummy rows: they carry `out_cache_loc == 0`, and letting them
through would make the compressor write group state at the reserved slot 0.
Trimming is what the BCG wrapper already does and what `token_req_indices`
documents as its contract ("req_pool_indices repeated once per token of the
batch", `dsv41_sparse.py:64`).

Loudness
--------
`token_req_indices` needs `positions.shape[0] == sum(extend_seq_lens)`.  If this
patch cannot re-establish that invariant it raises `Dsv41EagerTrimError` instead
of calling through, so a mis-application aborts the scheduler with a message
that names the patch -- it can never be mistaken for a fix.
"""

import os
import sys

_MARKER = "_dsv41_eager_trim_patch"
_TAG = "[dsv41-eager-trim]"


class Dsv41EagerTrimError(RuntimeError):
    """`token_req_indices`'s shape invariant could not be re-established."""


def _padded_and_real(forward_batch, positions):
    """(padded rows, real rows) as ints, or None where unknown.

    `num_token_non_padded_cpu` is the real, un-padded token count for this DP
    rank: it is recorded before padding (forward_batch_info.py:862-869) and only
    the device tensor twin is re-scoped per attention-TP rank
    (`adjust_num_token_non_padded_for_attn_tp`, :1014-1029; the int twin exists
    for capture bookkeeping only, :292-304).  The BCG wrapper trusts it the same
    way at models/deepseek_v4.py:725.
    """
    padded = int(positions.shape[0])
    real = getattr(forward_batch, "num_token_non_padded_cpu", None)
    lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if lens is None:
        # Not observed on this path (the CP branch at :2786 reads it too), but
        # do not guess silently: fall back to the device tensor.
        tensor = getattr(forward_batch, "extend_seq_lens", None)
        if tensor is not None:
            try:
                lens = [int(tensor.sum().item())]
            except Exception:
                lens = None
    repeats_sum = None if lens is None else sum(int(v) for v in lens)
    return padded, real, repeats_sum


def install(*, quiet=False, module=None):
    """Wrap `DeepseekV4AttnBackend.forward_low_ratio_sources`.  Idempotent.

    `module` is the already-loaded `deepseek_v4_backend` module.  Pass it when
    this block is appended to that file (the tail call uses
    `sys.modules[__name__]`, which avoids the half-initialised-parent-attribute
    trap); leave it None when running from sitecustomize.
    """
    if module is None:
        import importlib

        module = importlib.import_module(
            "sglang.srt.layers.attention.deepseek_v4_backend"
        )

    cls = module.DeepseekV4AttnBackend
    original = cls.forward_low_ratio_sources
    if getattr(original, _MARKER, False):
        if not quiet:
            print(f"{_TAG} already installed pid={os.getpid()}", file=sys.stderr)
        return original

    cp_active = module.dsa_use_prefill_cp

    def forward_low_ratio_sources(self, **kwargs):
        forward_batch = kwargs.get("forward_batch")
        positions = kwargs.get("positions")
        if forward_batch is None or positions is None:
            raise Dsv41EagerTrimError(
                f"{_TAG} called without forward_batch/positions; refusing to "
                f"run unpatched (keys={sorted(kwargs)})"
            )
        try:
            is_extend = bool(forward_batch.forward_mode.is_extend())
        except Exception:
            is_extend = False
        # Two shapes are deliberately left alone:
        #  * context-parallel prefill re-materialises the global token order and
        #    reads the un-trimmed x (deepseek_v4_backend.py:2794-2797), so a trim
        #    here would be wrong rather than merely useless;
        #  * the prefill-CUDA-graph branch is bucket-sized (deepseek_v4_backend.py
        #    :2743-2767) and already receives trimmed inputs from the BCG wrapper.
        trim_ok = is_extend and not cp_active(forward_batch)
        if trim_ok:
            try:
                trim_ok = not self._low_ratio_in_prefill_graph()
            except Exception:
                trim_ok = True

        if trim_ok:
            padded, real, repeats_sum = _padded_and_real(forward_batch, positions)
            if repeats_sum != padded:
                if real is None or repeats_sum is None:
                    raise Dsv41EagerTrimError(
                        f"{_TAG} cannot verify the invariant: "
                        f"positions.shape[0]={padded} real={real} "
                        f"sum(extend_seq_lens)={repeats_sum}; refusing to run "
                        f"unpatched"
                    )
                if int(real) != int(repeats_sum) or not 0 <= int(real) < padded:
                    raise Dsv41EagerTrimError(
                        f"{_TAG} padding mismatch is not the known one: "
                        f"positions.shape[0]={padded} "
                        f"num_token_non_padded_cpu={real} "
                        f"sum(extend_seq_lens)={repeats_sum}; refusing to guess"
                    )
                for name in ("x", "q_lora", "positions"):
                    value = kwargs.get(name)
                    if value is not None:
                        kwargs[name] = value[: int(real)]
                if not quiet:
                    print(
                        f"{_TAG} trimmed {padded} -> {int(real)} rows "
                        f"pid={os.getpid()}",
                        file=sys.stderr,
                    )
        return original(self, **kwargs)

    forward_low_ratio_sources.__name__ = original.__name__
    forward_low_ratio_sources.__qualname__ = original.__qualname__
    forward_low_ratio_sources.__doc__ = original.__doc__
    setattr(forward_low_ratio_sources, _MARKER, True)
    cls.forward_low_ratio_sources = forward_low_ratio_sources
    if not quiet:
        print(
            f"{_TAG} installed on {cls.__module__}.{cls.__name__} "
            f"pid={os.getpid()}",
            file=sys.stderr,
        )
    return forward_low_ratio_sources
```

### 2.2 投递壳（`patch/sitecustomize.py`，sha256 `0462e2f9704ed5940c375789210b53ffc3ef43cd50711b534d3e6fbdbba372ae`）

它做三件事：装一个 `sys.meta_path` finder，在 `sglang.srt.layers.attention.deepseek_v4_backend`
**导入完成的那一刻**打补丁（而不是在解释器启动时 import torch/sglang）；把被我们遮住的
同名 `sitecustomize` 链式执行（见 §5 风险 R6）；提供 `_selftest()` 给 entrypoint 当门。

```python
"""PYTHONPATH-injected loader for the DSV4.1 eager-prefill trim patch.

Loaded automatically by CPython's `site` module in **every** interpreter that
starts with this directory on `PYTHONPATH` -- including the `spawn`ed scheduler
workers (`srt/entrypoints/engine.py:1747` forces `mp.set_start_method("spawn")`,
and `multiprocessing.spawn.prepare()` restores the parent's `sys.path`, while
PYTHONPATH is already in the child's `sys.path` before `site` runs).

It deliberately does **not** import sglang at interpreter start-up: doing so
would drag torch into every `python3 -c` in the entrypoint and would run the
patch before SGLang has configured itself.  Instead it registers a
`sys.meta_path` finder that installs the patch at the moment
`sglang.srt.layers.attention.deepseek_v4_backend` finishes importing -- the
earliest point at which the class exists.  If the patch cannot be installed the
import raises, so the process dies loudly instead of serving unpatched.

Set `V41F_TRIM_PATCH_QUIET=1` to silence the per-process banner.
"""

import os
import sys

_TARGET = "sglang.srt.layers.attention.deepseek_v4_backend"
_TAG = "[dsv41-eager-trim]"
_quiet = os.environ.get("V41F_TRIM_PATCH_QUIET", "0") == "1"


class _InstallOnImport:
    """Wrap the real loader so the patch runs right after `exec_module`."""

    def __init__(self, callback):
        self._callback = callback
        self._armed = True

    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET or not self._armed:
            return None
        import importlib.util

        sys.meta_path.remove(self)  # do not re-enter ourselves
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        self._armed = False  # the module is imported at most once
        spec.loader = _WrappedLoader(spec.loader, self._callback)
        return spec

    # Python 3.4-3.11 use find_module/load_module on some paths; keep a compat
    # shim so this cannot silently become a no-op on an older interpreter.
    def find_module(self, fullname, path=None):  # pragma: no cover
        return None


class _WrappedLoader:
    def __init__(self, inner, callback):
        self._inner = inner
        self._callback = callback

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        self._callback()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _install():
    import dsv41_eager_trim_patch

    dsv41_eager_trim_patch.install(quiet=_quiet)


def _selftest():
    """Prove, in this interpreter, that the import hook fires and patches.

    Used as an entrypoint pre-launch gate: exits non-zero rather than letting the
    server come up with an unpatched module.
    """
    import importlib

    importlib.import_module(_TARGET)
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        DeepseekV4AttnBackend,
    )

    method = DeepseekV4AttnBackend.forward_low_ratio_sources
    if not getattr(method, "_dsv41_eager_trim_patch", False):
        raise SystemExit(
            f"{_TAG} SELFTEST FAILED: import hook did not patch "
            f"{_TARGET}.DeepseekV4AttnBackend.forward_low_ratio_sources "
            f"(pid={os.getpid()})"
        )
    print(f"{_TAG} selftest ok pid={os.getpid()}", file=sys.stderr)
    return True


def _hook_installed():
    return any(isinstance(f, _InstallOnImport) for f in sys.meta_path)


_CHAIN_BUSY = []
_CHAIN_DONE = []


def _chain_preexisting():
    """Run the sitecustomize we shadowed, if any.

    `site.execsitecustomize()` imports exactly one module named `sitecustomize`,
    the first on `sys.path`.  Because our directory is on PYTHONPATH it comes
    before site-packages, so without this our file would silently disable an
    image-provided sitecustomize (Ubuntu ships one that installs the apport
    hook).  Found and reported, never assumed: the path is printed.

    Three guards keep this from re-executing *ourselves* (a ConfigMap volume is
    a symlink farm, so `__file__` and a resolved path can differ): a re-entrancy
    flag, a realpath comparison, and a marker scan of the candidate's first 4 KiB.
    """
    import os

    if _CHAIN_BUSY:
        return None
    if _CHAIN_DONE:
        return _CHAIN_DONE[0]
    _CHAIN_BUSY.append(True)
    try:
        real_here = os.path.realpath(os.path.abspath(__file__))
        for entry in list(sys.path):
            if not entry:
                continue
            candidate = os.path.join(entry, "sitecustomize.py")
            if not os.path.isfile(candidate):
                continue
            if os.path.realpath(candidate) == real_here:
                continue
            try:
                with open(candidate, encoding="utf-8", errors="replace") as handle:
                    head = handle.read(4096)
            except OSError:
                continue
            if _TAG in head:
                continue  # another copy of this very file
            try:
                import importlib.util

                spec = importlib.util.spec_from_file_location(
                    "_dsv41_shadowed_sitecustomize", candidate
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            except Exception as exc:  # noqa: BLE001 - never break start-up
                print(
                    f"{_TAG} WARNING could not run shadowed sitecustomize "
                    f"{candidate}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
            else:
                print(
                    f"{_TAG} chained shadowed sitecustomize {candidate}",
                    file=sys.stderr,
                )
            _CHAIN_DONE.append(candidate)
            return candidate
        _CHAIN_DONE.append(None)
        return None
    finally:
        _CHAIN_BUSY.pop()


if not _hook_installed():
    _chain_preexisting()
    sys.meta_path.insert(0, _InstallOnImport(_install))
    if not _quiet:
        print(
            f"{_TAG} sitecustomize loaded, hook armed for {_TARGET} "
            f"pid={os.getpid()}",
            file=sys.stderr,
        )

if __name__ == "__main__":
    _selftest()
```

### 2.3 行为矩阵

设 `padded = positions.shape[0]`，`real = num_token_non_padded_cpu`，`s = sum(extend_seq_lens_cpu)`。
`token_req_indices` 需要的契约是 `padded == s`（`:2752` 把 `padded` 当 `num_tokens`）。

| 场景 | 条件 | 行为 |
|---|---|---|
| 崩溃场景（eager extend，有 padding 差） | `padded != s`，且 `real == s`，`0 <= real < padded` | 把 `x`/`q_lora`/`positions` 切成 `real` 行再调原方法 |
| 本就一致（如 chunked 后正好整除） | `padded == s` | 原样透传，不切（补丁对上游修好后自然失活） |
| 真值未知 | `padded != s` 且 `real` 或 `s` 为 None | 抛 `Dsv41EagerTrimError`（"cannot verify the invariant"） |
| 不是这个已知缺陷 | `padded != s` 且 `real != s` | 抛 `Dsv41EagerTrimError`（"refusing to guess"） |
| decode / target-verify | `forward_mode.is_extend()` 为假 | 原样透传（不碰 draft/verify 的 `num_token_non_padded_cpu` 语义） |
| context-parallel prefill | `dsa_use_prefill_cp(fb)` 为真 | 原样透传（CP 分支 `:2794-2797` 需要**未切**的 `x` 去 materialize 全局序） |
| prefill CUDA graph 分支 | `self._low_ratio_in_prefill_graph()` 为真 | 原样透传（该分支是 bucket-sized，且入参本来就被 BCG 包装切过） |
| 重复安装 | 方法上已有 `_dsv41_eager_trim_patch` 标记 | 打印 `already installed` 后返回，不叠第二层包装 |

### 2.4 幂等性

- 进程内：`install()` 认方法上的标记位，重复调用不叠加包装（测试 T6）。
- 容器级：payload 是 CM 的 key，本身不会被改；entrypoint 的门不写任何文件，重跑入口脚本无副作用。

---

## 3. 注入方式

### 3.1 主推：复用已挂载的 `v41f-entrypoint` ConfigMap

`03-serving-lws.yaml` 已经把这个 CM 只读挂在 `/opt/v41f`（leader `:232-234`、worker `:400-402`，
`defaultMode: 0755`）。**所以只需给 CM 加两个 key，两个 `.py` 就出现在 `/opt/v41f/` 下**，
`03-serving-lws.yaml` 一个字都不用改。CM 总量 32 KB（限 1 MiB）。

`04-entrypoint-cm.yaml` 的差量（在现有 `v41f-entrypoint.sh` key 之后追加两个 key）：

```yaml
 data:
   v41f-entrypoint.sh: |
     ...
+  sitecustomize.py: |
+    <patch/sitecustomize.py 的全文，逐行缩进 4 空格>
+  dsv41_eager_trim_patch.py: |
+    <patch/dsv41_eager_trim_patch.py 的全文，逐行缩进 4 空格>
```

生成用（缩进与往返校验见 §4.1，已在本地跑通、YAML 取回后逐字节一致）：

```bash
cd ops/deepseek-v41-flash-serving/manifests
python3 -c "
import pathlib
cm=pathlib.Path('04-entrypoint-cm.yaml'); add=[]
for n in ('sitecustomize.py','dsv41_eager_trim_patch.py'):
    b=pathlib.Path('/tmp/patch-design/patch/'+n).read_text().rstrip('\n')
    add.append('  '+n+': |'); add += ['    '+l if l.strip() else '' for l in b.split('\n')]
cm.write_text(cm.read_text().rstrip('\n')+'\n'+'\n'.join(add)+'\n')"
python3 -c "
import yaml,pathlib,hashlib
d=yaml.safe_load(pathlib.Path('04-entrypoint-cm.yaml').read_text())['data']
print(sorted(d))
for k in ('sitecustomize.py','dsv41_eager_trim_patch.py'):
    print(k, hashlib.sha256(d[k].encode()).hexdigest())"
```

### 3.2 entrypoint 里要加的确切几行

插在现有 vocab-pad 补丁块之后（`04-entrypoint-cm.yaml:105` 之后），这样"运行时补丁"两件事放在一起，
且**在 475 GiB 权重加载之前就失败**。`fail()`（`:26`）已存在，退出码 64。

```bash
    # ---------------------------------------------------------------------
    # Runtime repair for the DeepSeek-V4.1 eager-prefill `repeat_interleave`
    # assert (Repeat.cu:20: output_size 200 vs sum(repeats) 193).  No image
    # rebuild: the two payload keys live in THIS ConfigMap, already mounted
    # read-only at /opt/v41f (03-serving-lws.yaml:232-234, :400-402), so
    # PYTHONPATH is the whole injection.  It is loaded by every interpreter
    # started below, including the `spawn`ed scheduler workers, which inherit
    # os.environ (engine.py:1747 forces spawn; no Process(env=...) is used).
    #
    # The gate checks our _TAG, NOT that the import succeeded: `import
    # sitecustomize` also succeeds through the distro's own file when
    # PYTHONPATH is not honoured -- that is exactly the silent-failure mode
    # this must not have (see design.md §3.4).
    # ---------------------------------------------------------------------
    if [ "${V41F_TRIM_PATCH:-1}" = "1" ]; then
      export PYTHONPATH="/opt/v41f${PYTHONPATH:+:$PYTHONPATH}"
      export PYTHONDONTWRITEBYTECODE=1
      python3 -c "import sys, sitecustomize as sc; sys.exit(0) if getattr(sc, '_TAG', '') == '[dsv41-eager-trim]' else sys.exit('FATAL: /opt/v41f/sitecustomize.py was not imported -- PYTHONPATH not honoured; refusing to serve a prefill that will die on Repeat.cu:20')" \
        || fail "dsv41 trim patch gate: sitecustomize did not load from PYTHONPATH"
      if [ "${V41F_TRIM_PATCH_SELFTEST:-0}" = "1" ]; then
        python3 -c "import sitecustomize; sitecustomize._selftest()" \
          || fail "dsv41 trim patch selftest failed (target method not patched)"
      fi
      echo "dsv41 trim patch armed: PYTHONPATH=$PYTHONPATH; expect one '[dsv41-eager-trim] installed on ...' line per scheduler process"
    else
      echo "WARNING: V41F_TRIM_PATCH=0 -- starting WITHOUT the DSV4.1 eager-prefill repair; the first real prefill is expected to die on Repeat.cu:20" >&2
    fi
```

`V41F_TRIM_PATCH_SELFTEST` 默认 **0**：它 `import sglang...deepseek_v4_backend`（连带 torch），
而"启动器进程里 import 这个模块是否安全"是本机无法验证的（§4.2）。建议在 `LOAD_FORMAT=dummy`
的排练里开 1 跑一次，之后生产保持 0；生产里的权威证据是 §3.4 的每进程日志行。

⚠️ 改 CM **不会**重启 pod（这是 CM 文件自己 `:5-7` 的说明），必须显式 roll LWS 才生效。

### 3.3 多进程 / 多 rank：`sitecustomize` 都会被加载吗

**会，逐条给依据：**

1. `PYTHONPATH` 目录在解释器**启动时**就进了 `sys.path`（早于 `site` 模块跑），
   而 `site.execsitecustomize()` 就是一句 `import sitecustomize` ⇒ 我们的文件赢过 site-packages 里的同名文件。
2. SGLang 的 scheduler 进程是 **spawn** 出来的：`srt/entrypoints/engine.py:1747`
   `mp.set_start_method("spawn", force=True)`。spawn 的子进程是一条**全新的解释器启动**，
   同样会跑 `site` ⇒ 同样加载我们的 sitecustomize。
3. spawn 子进程**继承 `os.environ`**：`engine.py:912-921`（以及 `:885`/`:974`/`:989`/`:1000`）都是
   `mp.Process(target=..., kwargs=...)`，**没有任何 `env=` 参数**（全文件 grep 无 `env=` 关键字实参），
   所以 `PYTHONPATH` 一定带到 worker；`multiprocessing.spawn.prepare()` 还会用父进程的 `sys.path` 覆盖子进程的。
4. 若将来换成 fork：子进程直接继承已打补丁的模块对象，只会更稳。
5. 本机实测（stub 目标，非 sglang）：`PYTHONPATH=<dir with sitecustomize.py> python3 -c "..."` 时
   sitecustomize **无需显式 import 即自动加载**，且与目标模块导入**同进程**完成打补丁（证据 §4.1 D1）。
6. 反面已实测：`python3 -S` 时 `site` 不跑，sitecustomize **不会**加载（§5 风险 R2）；SGLang 不用 `-S`。
7. 该容器里 **24 个 rank = 24 个 scheduler 进程**（4 pod × 6 卡），所以生产日志里应看到
   **每个 rank 各一行** `installed on ... pid=<不同 pid>`；这一条就是"每个 rank 都真的打上了"的判据。

### 3.4 如何验证它真的被加载了（三层，由弱到强）

| 层 | 手段 | 证明什么 | 什么时候看 |
|---|---|---|---|
| L1 | entrypoint 门：`sitecustomize._TAG == '[dsv41-eager-trim]'`，否则 `fail` 退 64 | 文件在 `PYTHONPATH` 上且**是我们的那份**被 import 了 | 进程启动即验，不通过就不起服务 |
| L2 | 每进程一行 `[dsv41-eager-trim] installed on sglang...DeepseekV4AttnBackend pid=<pid>` | 该进程里 finder 命中、方法被替换 | 权重加载期间（模型构建时导入该模块），数行数应等于 rank 数 |
| L3 | 首次真实 prefill 不再出现 `Repeat.cu:20`；若形状不符则出现 `Dsv41EagerTrimError` 而非断言 | 语义真的修好了 | 第一次请求 |

**L1 为什么不能只写 `import sitecustomize`**：本机（Ubuntu）`/usr/lib/python3.10/sitecustomize.py`
是发行版自带的，`import sitecustomize` 在没有 `PYTHONPATH` 时**也会成功**——那就是一个假绿。
所以门必须比对 `_TAG`。（本机实测：不带 PYTHONPATH 时 `sitecustomize.__file__` 指向
`/usr/lib/python3.10/sitecustomize.py`。）

### 3.5 备选机制评估

| 机制 | 可行性 | 评价 |
|---|---|---|
| **A. `sitecustomize.py` + `PYTHONPATH`（推荐）** | 可行，本机以 stub 端到端验证通过 | 不改镜像、不改 LWS、payload 是可评审的 CM key。代价：依赖 `site` 与 `PYTHONPATH` 传播（§3.3 已给依据），且会遮住同名文件（已用链式执行补齐）。**注意 `.pth` 不行**：`.pth` 只在 site 目录被处理，放 `PYTHONPATH` 目录里不会执行 |
| **B. 直接往镜像源码追加**（`/sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py` 末尾 append 本 payload + `install(module=sys.modules[__name__])`） | 可行：该目录可写（vocab-pad 补丁就是改这里的源码，实测生效）；追加点唯一（文件末尾 5 行锚点全文件仅 1 处），追加后仍能 `compile()`（§4.1） | 不依赖 `site`/`PYTHONPATH`，**每个进程天然都带上**。代价：改容器内文件；需要 `python3 -c` 一行式（该 CM 是 YAML block scalar，**不能**用 heredoc——见 `:126-127` 的既有教训）；`.pyc` 失效依赖 mtime，建议顺手删 `__pycache__` 里对应 `.pyc`。作为 A 的备用 |
| **C. SGLang 自带 `source_patcher`**（`srt/debug_utils/source_patcher/`，`install` 式 `patch_function` 直接替换 `target.__code__`） | 机制存在且很干净：`DUMPER_SOURCE_PATCHER_CONFIG=<yaml path>`（`dumper.py:151/397-414`） | **不推荐**：它挂在 debug dumper 下面，`model_runner.py:1263` 是 `if dumper.may_enable:`，而 `may_enable = enable or server_port_parsed is not None`（`dumper.py:266-268`）⇒ 必须 `DUMPER_ENABLE=1`，等于为了打一个补丁在生产打开整个调试 dump 子系统。要在卡上排练才敢用 |
| **D. 改 server flag** | 无 | 上游 issue 已确认：没有 `low_ratio`/`index_topk`/`C4` 开关；`SGLANG_DSV41_TORCH_PREFILL_INDEXER` 够不到 `:2752`；`--disable-prefill-cuda-graph` 无用（DSV4 的 prefill graph 本来就被 `cuda_graph_hook.py:286-289` 关掉）。即"没有配置层面的绕法" |

---

## 4. 自检

### 4.1 本机做了什么（全部可复跑，命令与输出见 `tests/all-evidence.txt`、`tests/*.txt`）

1. **修订一致性核对（最重要的一条）**：拿仓库里已记录的两次真实 traceback 的帧行号，逐个对本地副本，
   全部对上 —— `deepseek_v4.py:1841`（`attn_backend.forward_low_ratio_sources(`）、
   `deepseek_v4_backend.py:2752`、`:2770`、`:2829`、`:2996`；`dsv41_sparse.py:75`。
   ⇒ `/tmp/dsv41-img/srt/` 与镜像 digest 内文件属同一修订。（`deepseek_v4_backend.py` 本地 sha256 = `486900ed693af0573a941d6b6656ebc01ccb7ff1c44584e43ad3c0fb00a3c3a9`）
2. **补丁机制测试 13/13 通过**（`python3 tests/run_tests.py`）：用**我自己写的** stub 复刻了
   `positions=200` vs `sum(extend_seq_lens)=193` 的断言（T1 未打补丁必炸），再验证：
   切到 193（T3）、`q_lora=None`（T4，覆盖 `:1572`）、本就一致时透传（T5）、幂等（T6）、
   子类 `DeepseekV4MultiStepBackend` 继承到补丁（T7）、未知不一致时响亮抛错（T8）、
   真值缺失时响亮抛错（T9）、prefill-graph 与 CP 路径不动（T10/T11）、
   "只切 positions 不够"（T12）、一致但无真值不误杀（T13）。
3. **投递机制测试 5/5 通过**（`python3 tests/run_sitecustomize_tests.py`）：PYTHONPATH 自动加载 +
   finder 命中 + 打上补丁 + `_selftest()` 通过（D1）；把 finder 摘掉后 `_selftest()` **必须**失败（D2，
   证明门不是假绿）；无关 `python3 -c` 不 import torch/sglang、耗时 0.025 s（D3，证明延迟加载有效）；
   遮住的同名 sitecustomize 被链式执行（D4）；自己的副本/软链绝不会被自己链式执行（D5）。
4. **CM key 拼接往返校验**：把两个 payload 作为 key 追加到 `04-entrypoint-cm.yaml` 的**副本**后
   `yaml.safe_load` 取回，与磁盘文件**逐字节一致**（sha256 相同），`v41f-entrypoint.sh` key 未被改动，
   CM 总大小 32,401 字节 < 1 MiB。输出见 `tests/cm-splice-check.txt`。
5. **语法/可编译**：`python3 -m py_compile` 两个交付文件通过；把 payload 追加到镜像源码副本末尾后
   `compile()` 通过（`tests/m1-append-check.txt`，另用 stub 树实测"追加即生效、无需 sitecustomize"）。
6. **锚点唯一性**：M1 方案用的文件末尾 5 行锚点在 `deepseek_v4_backend.py` 中全文**仅 1 处**，
   且文件确实以它结尾（append 安全）。

### 4.2 本机做不到的（**只能进容器/上卡才能验**，不要当成已验证）

- **sglang 语义**：stub 是我按读码写的，不是真模块。真实的 `forward_low_ratio_sources` 全链路
  （compressor/indexer/C4、`_low_ratio_compress_torch` 的 `out_loc` 记账、`:3002` 的 `pad` 掩码）
  在切到 193 行后是否处处自洽 —— **未验**，只有上卡跑真 prefill 才知道。
- **`num_token_non_padded_cpu` 在本部署下真的等于 `sum(extend_seq_lens_cpu)`** —— 未实测（§1.3 已标注）。
  这是补丁的前提；补丁对不上会响亮抛错，但仍需一次真实验证。
- **镜像里是否已存在同名 `sitecustomize.py`**（本机有；镜像未知）—— 需要进容器
  `python3 -c "import sys,os;print([os.path.join(p,'sitecustomize.py') for p in sys.path if p and os.path.isfile(os.path.join(p,'sitecustomize.py'))])"`。
  已做链式执行兜底，但"镜像里那份到底干了什么"没验。
- **launcher 进程里 import torch 是否安全**（决定 `V41F_TRIM_PATCH_SELFTEST=1` 能不能进生产）—— 未验。
- **镜像内文件的 sha256 是否等于 `486900ed693af0573a941d6b6656ebc01ccb7ff1c44584e43ad3c0fb00a3c3a9`** —— 未验（只能进容器 `sha256sum` 比对）。
  说明：这个哈希只用在文档里做修订指纹；**补丁本身不依赖它**（注入走 CM key + sitecustomize）。
- **性能**：每层每 forward 多一次 Python 包装帧 + 一次对 `extend_seq_lens_cpu` 的 Python `sum`
  （~193 个 int）—— 量级可达 μs，但**未在卡上测**。

---

## 5. 风险清单（诚实版）

| # | 风险 | 触发条件 | 影响 | 是否响亮 | 缓解 |
|---|---|---|---|---|---|
| R1 | 运行时前提不成立 | `num_token_non_padded_cpu != sum(extend_seq_lens_cpu)`，或真值缺失 | 补丁**抛异常**、调度器挂 | 响亮（`Dsv41EagerTrimError`） | 这是刻意设计：宁可挂也不猜。首发若报此错，说明前提错了，改补丁而不是放着跑 |
| R2 | `site` 被禁用 | 用 `python3 -S`（或 `-I`）启动 | sitecustomize 不加载，补丁静默失效 | entrypoint L1 门会 `fail` 退 64（本机实测 `-S` 下确实不加载） | 不改启动方式；门拦在前面 |
| R3 | `PYTHONPATH` 未传播到某个子进程 | 有人给 `Process(env=...)` 传了清洗过的环境 | 该进程未打补丁 | L2 日志行**少一行**（数 pid 即可发现）；L1 门拦不住这种 | 现状无 `env=`（§3.3.3）；若将来出现，L2 的 pid 计数是探针 |
| R4 | prefill CUDA graph 被打开 | 上游修好/换 flag 使 `low_ratio_prefill_graph=True` | 包装透传 ⇒ 回到未修状态（若届时仍有 padding 差） | 不响亮（透传无日志） | 与 DSV4 现状（graph 被自动关闭）相斥；若真要开，需重验 |
| R5 | context parallel 路径 | `attn_cp_size > 1` | 透传不修（本部署 cp 关闭） | 不响亮 | 本配置 `--dp-size 3`、cp 未启用；CP 若上，需单独验 §1.5 的 CP 分支 |
| R6 | 遮住镜像自带的 `sitecustomize` | 镜像里已有同名文件且其在 PYTHONPATH 之后 | 那份的行为被跳过 | 已链式执行并**打印路径**；失败只 WARNING 不阻断 | 本机已实测链式生效（D4）；镜像里那份的内容未验（§4.2） |
| R7 | 别的进程也 import 了这份 sitecustomize | entrypoint 里的 `python3 -c` 等 | 多一行 banner；已验证不 import torch | 无害 | 要安静可设 `V41F_TRIM_PATCH_QUIET=1` |
| R8 | 包装帧被绕过 | 有代码直接持有原函数对象／用 `functools.wraps` 复制过一份／C 层直接调用 | 该调用点未打补丁 | 不响亮（但会崩在 `Repeat.cu:20`，即原症状） | 本文件三处调用点都是 `attn_backend.forward_low_ratio_sources(...)` 绑定方法调用（已逐处核对）；`DeepseekV4MultiStepBackend` 未覆写该方法；无 C 层调用 |
| R9 | 上游修好后补丁变毒 | 上游在别处也补齐了切片 | `padded == s` ⇒ 透传，无害；若上游改成"补 repeats"，则 `real != s` ⇒ 抛错 | 响亮 | 抛错信息里带三个数（padded/real/s）便于判读 |
| R10 | CM 改了没生效 | ConfigMap 改动不触发 pod 重启 | 以为修了其实没修 | L1/L2 都看不到新日志行 | CM 顶部注释已写明；必须 roll LWS |
| R11 | M1 备用方案的 `.pyc` 陈旧 | 用 `--invalidation-mode unchecked-hash` 编译过 | 追加的源码可能不被重编 | M1 自带的锚点/marker 门会先过，但可能不生效 | M1 里顺手删 `__pycache__/*.pyc`；或设 `PYTHONDONTWRITEBYTECODE=1` |
| R12 | 包装签名 | 有人**位置参数**调用 `forward_low_ratio_sources` | `TypeError` | 响亮 | 原方法签名是 `def forward_low_ratio_sources(self, *, layer, x, q_lora, positions, forward_batch, ...)`，关键字专用 ⇒ 位置调用不可能（已核对全部 4 处调用点） |
| R13 | 每层每 forward 的额外开销 | 一直如此 | 微不足道但未测 | — | 仅 ratio 1/2 层走该入口；`padded == s` 时连切片都不做 |

---

## 6. 进容器后的验收清单（按顺序，尽量少烧卡）

1. 不启动服务，只验注入：把两个 key 加进 CM、roll 一个 pod，进容器执行
   ```bash
   ls -l /opt/v41f/                                  # 两个 .py 在不在
   PYTHONPATH=/opt/v41f python3 -c "import sitecustomize as sc; print(sc._TAG, sc.__file__)"
   PYTHONPATH=/opt/v41f python3 -c "import sitecustomize; sitecustomize._selftest()"   # 会 import torch
   sha256sum /sgl-workspace/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py   # 对 486900ed693af0573a941d6b6656ebc01ccb7ff1c44584e43ad3c0fb00a3c3a9
   python3 -c "import sys,os;print([p for p in sys.path if p and os.path.isfile(os.path.join(p,'sitecustomize.py'))])"  # 有没有镜像自带的
   ```
2. 起服务（`LOAD_FORMAT=dummy` 可先只验启动链路），确认日志里每个 rank 一行
   `[dsv41-eager-trim] installed on ... pid=...`，且 pid 互不相同、条数 = rank 数。
3. 首次真实 prefill：确认不再出现 `Repeat.cu:20`；同时确认**没有** `Dsv41EagerTrimError`。
   若出现 `trimmed 200 -> 193 rows` 这一行，说明补丁真的在干活（这一行只在需要切的时候打印）。
4. 抓一次 `attn_tp_size`/`global_num_tokens_cpu`/`len(extend_seq_lens)`/`sum(extend_seq_lens)`/
   `positions.shape[0]`/`num_token_non_padded_cpu`，把 §1.3 的推断变成实测（顺带结掉上游 issue 的
   Open question 1 与 2）。
5. 若第 3 步报 `Dsv41EagerTrimError`：**不要**把补丁摘掉重跑，把异常里的三个数带回来改设计。

---

## 附：产物清单

| 文件 | 说明 | sha256 |
|---|---|---|
| `/tmp/patch-design/design.md` | 本文件 | — |
| `/tmp/patch-design/patch/dsv41_eager_trim_patch.py` | 补丁本体（§2.1） | `e0fc61f2605270336d26052e678d595ab0aec1156a5055062bbf0d400710a718` |
| `/tmp/patch-design/patch/sitecustomize.py` | 投递壳（§2.2） | `0462e2f9704ed5940c375789210b53ffc3ef43cd50711b534d3e6fbdbba372ae` |
| `/tmp/patch-design/stub/`、`/tmp/patch-design/tests/` | 离线测试用 stub 与 18 个测试 | — |
| `/tmp/patch-design/tests/all-evidence.txt` | 全部测试输出 | — |
| `/tmp/patch-design/tests/cm-splice-check.txt` | CM key 拼接往返校验 | — |
| `/tmp/patch-design/tests/m1-append-check.txt` | M1 备用方案（追加源码）校验 | — |

**本设计未改动仓库任何文件，未 deploy、未拉起任何 pod、未触碰集群。**
