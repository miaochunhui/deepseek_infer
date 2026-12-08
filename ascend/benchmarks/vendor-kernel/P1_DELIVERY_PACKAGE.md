# P1 交付包（供 a5-pack 收录进公开仓 deepseek_v41f_ascend）

日期：2026-11-03 · 席位：vendor-kernel · 状态：P1 PASS（GPU 实证），P2 已 FINAL（负结果，不随包）

## 1. 包与哈希

    dist/p1_delivery_20261103.tar.gz
      sha256 ff5a3ad7b5924af7bfb836f354e7b2b0d4d3147b0e519e1a271382c247073c71
      bytes 51615, files 32 (deterministic archive: normalised metadata + gzip mtime=0,
      rebuilds produce the same sha256)
    dist/p1_delivery_20261103.json          # manifest: 每文件 sha256 + 判定行
    patches/SHA256SUMS                      # patch + scripts 的 sha256 清单

    patches/0001-28core-adaptation.patch    sha256 9a0800a6110858607325c363749cf4b479aeede9d15deaef5d51e66f3434476d
    patches/0002-cann921-header-compat.patch sha256 5061a598a004942b99066cbc6ff27db36336384944f5b5d736d08076976b2a82
    patches/0003-all-in-one.patch           sha256 bf14cb060a639d103def60ff9abea981e24696625b8e86b0663cfa062bb85b72

## 2. 基线 / 应用

- 基线：vendor/DeepGEMM-Ascend commit 3a35326271b069b8b5bf1a754435acd6cc91575b + 本机已有 setup.py 修改
  （[vendor-ep] build_libraries += nnopbase；不在本包内，需保留）。
- 应用（在 vendor/DeepGEMM-Ascend 根目录，按顺序）：

      git apply patches/0001-28core-adaptation.patch
      git apply patches/0002-cann921-header-compat.patch

  或等价的 python 补丁脚本：scripts/patch_28core.py、scripts/patch_cann_headers.py（先 28core 后 header）。
  0003 是两者合并版，便于一次 apply。
- 回滚：git checkout -- .（独立 clone）或 git apply -R 两 patch；不触碰主树/安装态。

## 3. 内容清单（32 文件）

- patches/：0001（28 核适配，5 文件）、0002（CANN 9.2.1 两行 header 补丁，2 文件）、0003、README、SHA256SUMS
- scripts/：patch_28core.py、patch_cann_headers.py、compile_check_28core.py（无 GPU 设备编译复现，CI 入口）、
  verify_patch_clean_baseline.py（干净基线 apply→编译→host build→回滚）、repro_compile_matrix.py（三态编译矩阵）、
  run_compile_check.py、p1_single_card_28core.py（world=1 vs 独立 FP32 参考测试）、gpu_window_p1.py（GPU 窗口 runbook）、remote.py
- P1_FEASIBILITY_AND_CHANGES.md（改动清单/28 核方案/CANN 归因/GPU 判定/干净基线，§0–§10）
- evidence/offline_compile/：compile_check.json、compile_matrix.json（A 原样 FAIL / B header 补丁 PASS / C +28core PASS）、
  bisheng 日志、kernel.asc、host_build.txt、cleanroom_verification.json/verdict.log
- evidence/gpu/：p1_single_card_{small,overlap}.json、window_run_*.log、window_health_before/after.txt

## 4. 判定行（交付验收）

    COMPILE_CHECK_28CORE verdict=PASS small=53432 overlap=61624
    COMPILE_MATRIX verdict=PASS (A_vendor_baseline FAIL / B_vendor_headfix PASS / C_28core_headfix PASS)
    BUILD_RC=0 _C.so sha256=1f61f5bb1641a4de749f7b78f938a5c5d5e793f2d3f958667f7165e2e5c1c237
    CLEANROOM_VERIFICATION verdict=PASS
    P1_28CORE case=small t16 verdict=PASS diff=0.000e+00
    P1_28CORE case=small t2048 verdict=PASS diff=1.027e-09
    P1_28CORE case=small invalid_routes verdict=PASS diff=0.000e+00
    P1_28CORE case=overlap t1024 verdict=PASS (smoke)
    P1_28CORE_OVERALL verdict=PASS

设备：Ascend950PR_9579 cube_core_num=28 vector_core_num=56 num_sms=28；world=1 单卡窗口 38 s，
开窗前后 7/7 health，GPU 已释放 free、无残留。

## 5. 公开仓收录建议（交 a5-pack 决定最终路径）

- vendor patch：vendor/DeepGEMM-Ascend/patches/（或该仓既有的 patch 目录）放 0001/0002 + README；
- 复现工具：tools/ 或 ops/ 下的 compile_check_28core.py + verify_patch_clean_baseline.py（CI 可只跑前者，无 GPU）；
- 证据：docs/ 或 artifacts/ 下放 evidence/ 摘要（JSON + 判定行），完整 tar 可外置 3FS；
- 说明：P1_FEASIBILITY_AND_CHANGES.md 建议入 docs/handoff/（≤其篇幅规则，必要时压缩）。
- 注意：P2 的负结果/脚本不进本包；若公开仓需要 CANN 缺口，见 design/P2_FINAL_NEGATIVE_RESULT_1A4.md（单独件）。

## 6. 约束与风险

- 本包只解决单卡融合 MegaMoE 可用性（P1）；7 卡 PCIe 融合路径仍受传输层阻塞（P2-a FAIL，已单独报告）。
- 0002 的两行 header 是 CANN 9.2.1 宿主机本地已部署补丁的上游化（ascend.hpp/transform_sf.hpp）；换 CANN 版本需重验。
- host 扩展 build 依赖本机 vendor-ep 环境（elfutils CPATH、aclnn-shim、gcc14、nnopbase）；CI 若只跑 compile_check 则不需要。
- 28 核适配把 JIT 模板按 runtime->get_num_sms() 特化，layout 保持 32 设计点；32 核设备默认行为不变（kNumCores=32）。
