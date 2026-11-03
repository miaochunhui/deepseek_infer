#!/bin/bash
# cxx-dispatch: Ascend host/device compiler dispatcher for DeepInfer vendor builds.
#   .asc  -> bisheng (AscendC device compiler, with --gcc-toolchain=<GCC14>)
#   other -> GCC 14 g++ (host compiler; bisheng/clang-only flags are stripped)
# Env:
#   DEEPINFER_GCC_TOOLCHAIN     default openEuler gcc-toolset-14 prefix
#   DEEPINFER_BISHENG           default CANN 9.2.1 bisheng
#   DEEPINFER_CXX_DISPATCH_LOG  if set, append each invocation + chosen branch
G="${DEEPINFER_GCC_TOOLCHAIN:-/home/mch/dev/gcc-toolset-14/opt/openEuler/gcc-toolset-14/root/usr}"
BISHENG="${DEEPINFER_BISHENG:-/usr/local/Ascend/cann-9.2.1/bin/bisheng}"
is_asc=0
for a in "$@"; do
    case "$a" in *.asc) is_asc=1; break;; esac
done
if [ -n "${DEEPINFER_CXX_DISPATCH_LOG:-}" ]; then
    if [ "$is_asc" -eq 1 ]; then br=asc; else br=host; fi
    { printf '%s branch=%s argc=%d' "$(date '+%F %T')" "$br" "$#"
      for a in "$@"; do printf ' %q' "$a"; done
      printf '\n'
    } >> "$DEEPINFER_CXX_DISPATCH_LOG"
fi
if [ "$is_asc" -eq 1 ]; then
    has_tc=0
    for a in "$@"; do case "$a" in --gcc-toolchain=*) has_tc=1;; esac; done
    if [ "$has_tc" -eq 1 ]; then
        exec "$BISHENG" "$@"
    else
        exec "$BISHENG" "--gcc-toolchain=$G" "$@"
    fi
fi
args=()
skip=0
for a in "$@"; do
    if [ "$skip" -eq 1 ]; then skip=0; continue; fi
    case "$a" in
        --npu-arch=*|--gcc-toolchain=*|--cce-*) continue ;;
        -mllvm) skip=1; continue ;;
        -Wno-microsoft-template|-Wno-unneeded-internal-declaration) continue ;;
        -Ofast) args+=("-O3"); continue ;;
        *) args+=("$a") ;;
    esac
done
exec "$G/bin/g++" "${args[@]}"
