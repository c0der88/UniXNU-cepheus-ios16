/*
 * Shared kernel <-> userspace ABI for the Cepheus Adreno 640 IOAcceleratorES
 * UserClient (xnu/SweetMetal.cpp <-> metal/CepheusMetal/CepheusMetalDevice.mm).
 *
 * Pure fixed-width C/C++ types so both XNU and arm64 iOS userspace compile it
 * identically.
 */
#ifndef CEPHEUS_GPU_ABI_H
#define CEPHEUS_GPU_ABI_H

#include <stdint.h>

#define CEPHEUS_GPU_ABI_VERSION     1u
#define CEPHEUS_GPU_ID_A640         0x06040001u
#define CEPHEUS_GPU_GMEM_SIZE       0x00100000u  /* 1 MiB */
#define CEPHEUS_GPU_CPU_PAGE_SIZE   16384u
#define CEPHEUS_GPU_GPU_PAGE_SIZE   4096u
#define CEPHEUS_GPU_VA_START        0x100000000ULL
#define CEPHEUS_GPU_VA_SIZE         0x7f00000000ULL
#define CEPHEUS_GPU_MAX_INLINE_DW   256u
#define CEPHEUS_GPU_MAX_LOG_BYTES   220u

enum cepheus_gpu_selector {
	kCepheusGpuGetInfo          = 0,  /* out: struct cepheus_gpu_info */
	kCepheusGpuAllocBO          = 1,  /* in:  alloc_in,  out: alloc_out */
	kCepheusGpuFreeBO           = 2,  /* scalar in: [handle] */
	kCepheusGpuImportIOSurface  = 3,  /* in:  import_in, out: import_out */
	kCepheusGpuSubmitIB         = 4,  /* in:  submit_ib_in, out: submit_out */
	kCepheusGpuSubmitInlinePM4  = 5,  /* in:  uint32_t dwords[], out: submit_out */
	kCepheusGpuSyncBO           = 6,  /* scalar in: [handle, op] or [handle, op, offset, length] */
	kCepheusGpuLog              = 7,  /* in:  char msg[<=220] */
	kCepheusGpuSelectorCount    = 8,
};

enum cepheus_gpu_job_status {
	kCepheusGpuStatusOK         = 0,
	kCepheusGpuStatusFault      = 1,
	kCepheusGpuStatusLost       = 2,
};

enum cepheus_gpu_sync_op {
	kCepheusGpuSyncCpuToGpu     = 0,
	kCepheusGpuSyncGpuToCpu     = 1,
	kCepheusGpuSyncBoth         = 2,
};

enum cepheus_gpu_bo_flags {
	kCepheusGpuBoFlagExplicitSync = (1u << 0),
};

struct cepheus_gpu_info {
	uint32_t abi_version;
	uint32_t gpu_id;
	uint32_t gmem_size;
	uint32_t gpu_ready;
	uint32_t cpu_page_size;
	uint32_t gpu_page_size;
	uint64_t va_start;
	uint64_t va_size;
	uint32_t asid;
	uint32_t reserved;
};

struct cepheus_gpu_alloc_in {
	uint64_t size;
	uint32_t flags;
	uint32_t reserved;
};

struct cepheus_gpu_alloc_out {
	uint32_t handle;
	uint32_t reserved;
	uint64_t gpu_va;
	uint64_t aligned_size;
};

struct cepheus_gpu_import_in {
	uint32_t surface_id;
	uint32_t flags;
};

struct cepheus_gpu_import_out {
	uint32_t handle;
	uint32_t width;
	uint32_t height;
	uint32_t bytes_per_row;
	uint32_t pixel_format;
	uint32_t reserved;
	uint64_t gpu_va;
	uint64_t alloc_size;
};

struct cepheus_gpu_submit_ib_in {
	uint32_t ib_handle;
	uint32_t ib_offset;
	uint32_t ib_dwords;
	uint32_t flags;
};

struct cepheus_gpu_submit_out {
	uint32_t fence_seq;
	uint32_t status;  /* enum cepheus_gpu_job_status */
};

#endif /* CEPHEUS_GPU_ABI_H */
