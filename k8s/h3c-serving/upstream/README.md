# upstream/ — vendored reference material

Third-party files kept here because they are the **authority** for decisions made in this
directory, and because the machines that fetch them are not always reachable.

They are snapshots, not live copies. Nothing here is executed as part of the deployment; the
serving stack comes from the pinned container image. If upstream changes, re-fetch rather than
patching these by hand.

**On the `.upstream` / `.md` naming:** files that upstream renders with *upstream-relative* links
(`LICENSE`, `assets/*.png`, `encoding/README.md`, …) get a `.upstream` suffix. Those links resolve
inside the HuggingFace repo, not here, so leaving them as `.md`/`.html` makes the site's dead-link
gate report eight broken links in a file that was never a site page. The suffix keeps vendored
content out of that scan without rewriting the vendored bytes or adding whitelist entries that a
future reader would have to keep re-justifying. Do not "tidy" it back to `.md`.

| File | Source | Why it is here |
|---|---|---|
| `model-card.md.upstream` | `huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash` → `README.md` | Architecture and deployment facts: 552B MoE, 40-layer CED, 890 bytes/token KV, FP4 experts, DSpark, the Engram table being the largest single weight block |
| `config.json` | same repo → `config.json` | The authoritative hyperparameters the weight accounting is derived from (`expert_dtype: fp4`, layer lists, engram ids) |
| `inference_config.json` | same repo → `inference/config.json` | DeepSeek's own reference-inference config; the shape/quantisation source of truth for the per-rank arithmetic |
| `inference_*.py`, `inference_run.sh`, `inference_requirements.txt`, `inference_README.md` | same repo → `inference/` | DeepSeek's reference implementation. Read to understand the intended tensor-parallel sharding (`convert.py`) and the memory model. **This is not a serving engine** — the model card says so explicitly, which is why the deployment uses SGLang instead |
| `sglang-engram-dsv41.py` | `sgl-project/sglang` branch `dsv4.1` @ `ac1a5698` → `python/sglang/srt/layers/engram.py` | The file that decided the node count: `choose_layout()` and `_open_shared_fd()` prove the `shared` layout needs all TP ranks in one PID namespace |
| `sglang-encoding-dsv41.py` | same branch → `python/sglang/srt/entrypoints/openai/encoding_dsv41.py` | SGLang's port of DeepSeek's prompt-format reference. This is what settles the "no chat template" question: the checkpoint ships **no** Jinja template, so SGLang encodes V4.1 prompts itself and `serving_chat.py` calls this module. The startup warning `No HuggingFace chat template found` is therefore expected, not a defect |
| `sglang-server_args.py` | same branch → `python/sglang/srt/server_args.py` | Confirms `--nnodes` / `--node-rank` / `--dist-init-addr` exist |
| `sglang-v4_1-cookbook.mdx` | `sgl-project/sglang` → `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx` | The upstream deployment recipe. Note its `supportedHardware` list is H200/B200/B300/GB300/MI350X — **this cluster's SM120 is not on it** |
| `sglang-deepseek-v4_1.jsx` | same repo → `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx` | The per-hardware launch cells (TP sizes, memory fractions). Its "verified" cells are all single-node |

Two caveats worth carrying forward:

* These were fetched through the `astrill` jump host (this host cannot reach GitHub directly).
  Re-fetch with the same route, not from a local shell.
* The SGLang files come from a **branch and preview image**, not a release. The branch sha is
  recorded above precisely so a future reader can tell whether the image in use has moved on.
