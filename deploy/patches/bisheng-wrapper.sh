#!/bin/bash
# Wrapper: make deep_jit JIT compiles use the patched GCC 14 toolchain so that
# clang 15 (bisheng) does not choke on the system GCC 12 stl_pair.h.
G=/home/mch/dev/gcc-toolset-14/opt/openEuler/gcc-toolset-14/root/usr
for a in "$@"; do
  case "$a" in
    --gcc-toolchain=*) exec /usr/local/Ascend/cann-9.2.1/bin/bisheng "$@" ;;
  esac
done
exec /usr/local/Ascend/cann-9.2.1/bin/bisheng --gcc-toolchain="$G" "$@"
