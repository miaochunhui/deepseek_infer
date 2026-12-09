# site/ — 《LLM部署》《deepseek》《deepseek flash》三页的生成器与机读数据

- `gen_pages.py`：确定性生成器（只读 `page-data.json`，不连集群/网络）。
- `gen_pages.py` 里的 `page_flash()` 自 module 2026-12-09.3 起生成的是**整体方案**页，四个部分：① K8s RTX PRO 4500 部署、② 昇腾 950PR 部署、③ B300 部署（带 NVLink；规划中、未实施——只放公开规格与算术，门序沿用本线“先过后量”方法论）、④ OpenRouter 卖 token（入口、限电参数、流程、回滚）；另有总览、口径与边界、复现入口。
- `page-data.json`：唯一易变事实源——状态快照时刻、卡片状态/亮点、K8s 线现状块（`k8s_status`）、历程（`milestones`）、OpenRouter 对外入口块（`openrouter`：入口 URL、限电参数、验证时刻与检查计数、能力验证 `capabilities`（已验证项 / 尚未声明项 / 用例数 / 验证时刻 / 复跑脚本）、SOP 路径）、B300 规划块（`b300`：状态标签、规划基线、公开规格与派生算术、引擎支持依据、**硬件需求 `hardware`**（GPU 数量与 NVLink 域、主机内存下限 / 建议值、CPU 核数、权重本地盘与系统盘容量、到网关带宽、共享存储方案所需 RoCE 带宽——均为规划值 / 估算值，页面表 5 逐行标注口径）、未决项）、`module_version`。静态叙述（形态、口径、边界）写在生成器里。
- `out/`：生成物（三页 HTML + `MANIFEST.json`）。**不要手改**，改 `page-data.json` / `gen_pages.py` 后重生成并跑脱敏门。
- `check_page_sanitized.py`：**脱敏门**（2026-12-09 owner「页面内容必须脱敏，并且需要精简」起）。扫描 `out/**/*.html`、`portal-module/module.json`、`page-data.json`，禁止出现：任何 IPv4、集群/节点/站点名、内部绝对路径、隧道/边缘/证书设施术语、集群对象与调度器名、工单式判定码、镜像摘要与运行时开关名、16 位以上哈希/UID 片段。页面只给对外摘要（模型、硬件规模、并行形态、对外入口与限电参数、口径与边界）；逐条判定行与运行细节留在 `docs/`、`k8s/`、`openrouter/`。
- `portal-module/module.json`：给 opensource 站点生产者 `module_release.py` 用的模块描述（页面清单 + 首页卡片 fragment）。

## 生成

```bash
cd /data/dev/deepseek_infer
python3 -B site/gen_pages.py --data site/page-data.json --out site/out --module-dir site/portal-module
# 判据行：SITE_GEN verdict=PASS pages=3 bytes=<N> edited_at=2026-12-09 out=site/out
#         SITE_PAGE path=llm/index.html sha256=<16> bytes=…
#         SITE_PAGE path=llm/deepseek/index.html sha256=…
#         SITE_PAGE path=llm/deepseek/deepseek-flash/index.html sha256=…

# ② 脱敏门（必须 findings=0 才允许发布）
python3 -B site/check_page_sanitized.py
# 判据行：PAGE_SANITIZED verdict=PASS files=5 findings=0 rules_fired=0
# 自检（阴性反证，脏样本必须被抓到）：python3 -B site/check_page_sanitized.py --selftest
#         → PAGE_SANITIZED_SELFTEST verdict=PASS want=8 caught=8 clean_sample_findings=0 missing=-
```

公开 URL：

- <https://docs.ai4everyone.top/projects/opensource/llm/>
- <https://docs.ai4everyone.top/projects/opensource/llm/deepseek/>
- <https://docs.ai4everyone.top/projects/opensource/llm/deepseek/deepseek-flash/>

## 发布链（三处写集，顺序固定）

| 步 | 仓 / 工作树 | 动作 | 判据 |
|---|---|---|---|
| 1 | `mch/web`（工作树 `/data/dev/wt-dsflash-web-20261208`，分支 `feat/deepseek-flash-portal-20261208`） | 把 `out/llm/**` 三页原字节复制到 `sites/opensource/llm/**`；`ops/local-path/check-local-paths.py --apply` 注入 LOCALPATH 覆盖块；`record_page_version.py --site opensource --page <p> --mode upstream --upstream-meta '{…owner:"module-release",cadence:"随模块发版重发"}' --version v1 --reason …` 登记为 upstream 镜像；三连门 + 19 腿 pre-commit；提交并 push | `PAGE_VERSIONS … site=opensource`、`PAGE_VERSION_INJECT … site=opensource`、`OPENSOURCE_PAGES verdict=PASS`、`WEB_PRECOMMIT verdict=PASS` |
| 2 | `infra` 仓共享生产者（工作树 `/data/dev/.worktrees/infra-opensource-merge-20261105`，分支 `seat/opensource-merge-20261105`，cron `*/10` 从这里 compose-index） | `ops/opensource-deploy/gen_opensource_pages.py` 的 `COLUMNS` 增加 `LLM部署 → deepseek`；`opensource-projects.json` 更新 intro 与 `delegated_assets`；新增 `projects/deepseek-flash.json`；提交并 push 分支 | 差量渲染探针 `INDEX_RENDER_PROBE verdict=PASS`（10 项） |
| 3 | 同上工作树 | 页面 + fragment 发布：`python3 -B ops/opensource-deploy/module_release.py --module /data/dev/deepseek_infer/site/portal-module --hosts 192.168.1.183,192.168.1.184 --ssh-key /home/infra/.ssh/id_ed25519 --i-confirm --evidence <新文件>`；随后 `publish_opensource.py compose-index --check-only --project _shared` → `--i-confirm --project _shared` | `MODULE_RELEASE verdict=PASS module=deepseek-flash …`；`OPENSOURCE_INDEX_COMPOSE verdict=PASS …`；匿名回读三页 + 首页含 `LLM部署` |
| 4 | `mch/web` | 首页在其 next tick 后同步镜像：`python3 -B ops/opensource-store/sync_upstream_pages.py --write --only index.html`（三页若被重发同理 `--only <path>`）；门 + 提交 + push | `OPENSOURCE_SYNC verdict=PASS …`；`check-opensource-pages.py --check --live` |

首页（`index.html`）是 upstream 单写页：`mch/web` 只做镜像登记，卡片内容来自 **live registry fragment**（`module_release` 写入两台 edge），所以「卡片文案/状态/亮点」以 `portal-module/module.json` 的 `registry` 为准，`projects/deepseek-flash.json` 是同一内容的仓内记录（供本地全量生成与审计）。

## 更新（例如部署验收收口后把状态从“部署中”改为“已上线”）

1. 改 `site/page-data.json`（`captured_at` / `edited_at` / `card.*` / `k8s_status` / `milestones` / `openrouter`，`module_version` 递增），重生成，跑脱敏门（`findings=0`）。
2. `module_release.py … --i-confirm` 重发（页面同 path、新字节；fragment 更新），`compose-index --i-confirm --project _shared`（cron 也会在 10 分钟内自动收敛）。
3. `mch/web`：`sync_upstream_pages.py --write --only index.html --only llm/index.html --only llm/deepseek/index.html --only llm/deepseek/deepseek-flash/index.html`（逐页登记 v2），跑门，提交 push。

回滚：页面属于 upstream 页，回滚 = 把旧字节重新走一遍 module_release（生成物在 git 历史里）；**回滚线上页面需用户明确确认**。
