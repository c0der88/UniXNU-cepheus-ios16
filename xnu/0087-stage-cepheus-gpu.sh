#!/usr/bin/env bash
# Stage cepheus Adreno 640 GPU + IOAcceleratorES sources into the XNU tree.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
install -m 644 "$HERE/cepheus_gpu.c" bsd/dev/cepheus_gpu.c
install -m 644 "$HERE/cepheus_gpu_vm.c" bsd/dev/cepheus_gpu_vm.c
install -m 644 "$HERE/cepheus_gpu_vm.h" bsd/dev/cepheus_gpu_vm.h
install -m 644 "$HERE/cepheus_gpu_abi.h" bsd/dev/cepheus_gpu_abi.h
install -m 644 "$HERE/cepheus_gpu_vm.h" iokit/Kernel/arm/cepheus_gpu_vm.h
install -m 644 "$HERE/cepheus_gpu_abi.h" iokit/Kernel/arm/cepheus_gpu_abi.h
install -m 644 "$HERE/SweetMetal.cpp" iokit/Kernel/arm/SweetMetal.cpp
