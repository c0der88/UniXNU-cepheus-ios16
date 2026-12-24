/*
 * D4: one GPU address space per process. cepheus_gpu_vm.c owns the page tables;
 * cepheus_gpu.c owns the registers and the jobs.
 * Sources: ARMv8-A long descriptors and SMMUv2 (ARM documents), Mesa's
 * adreno_pm4.xml (MIT) for the packets, and what D1 to D3 measured.
 */
#ifndef CEPHEUS_GPU_VM_H
#define CEPHEUS_GPU_VM_H

#include <stdint.h>
#include <stdbool.h>
#include <mach/vm_types.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPU_VM_CHUNKS   128u    /* 128 x 16 KiB of tables -> ~1 GiB per process */

enum gpu_job_result {
	GPU_JOB_OK, GPU_JOB_FAULT,              /* the job touched memory that is not its own; the GPU goes on */
	GPU_JOB_LOST,                           /* the GPU had to be reset, or is stopped */
};

struct gpu_vm {
	uint64_t *l1;
	uint64_t root;
	uint32_t asid, used, mapped;            /* used: tables taken from the chunks; mapped: 4 KiB pages */
	bool stuck;                             /* the SMMU did not confirm: nothing of this space is ever released */
	vm_offset_t chunk[GPU_VM_CHUNKS];
};

/* cepheus_gpu.c */
uint64_t cepheus_gpu_kernel_entry(void);        /* L1 entry 0 of the kernel's table; 0: GPU off */
bool cepheus_gpu_forget(uint32_t asid);         /* drops the translations that the SMMU remembers; false: it did not confirm */
bool cepheus_gpu_ensure_ready(void);            /* lazily runs D1 power-up under gpu_hw_lock */
enum gpu_job_result cepheus_gpu_job(uint64_t root, uint32_t asid, const uint32_t *pkt, uint32_t n);
enum gpu_job_result cepheus_gpu_submit_ib(uint64_t root, uint32_t asid, uint64_t ib_gpu_va, uint32_t ib_dwords, uint32_t *out_fence);
enum gpu_job_result cepheus_gpu_submit_pm4(uint64_t root, uint32_t asid, const uint32_t *pkt, uint32_t n, uint32_t *out_fence);

/* cepheus_gpu_vm.c */
bool gpu_vm_create(struct gpu_vm *vm);
bool gpu_vm_map(struct gpu_vm *vm, uint64_t va, const ppnum_t *pn, uint32_t pages, bool readonly);
bool gpu_vm_unmap(struct gpu_vm *vm, uint64_t va, uint32_t pages);
bool gpu_vm_destroy(struct gpu_vm *vm);
uint64_t gpu_vm_root(const struct gpu_vm *vm);
uint32_t gpu_vm_asid(const struct gpu_vm *vm);
void cepheus_gpu_vm_test(uint32_t rounds);

#ifdef __cplusplus
}
#endif

#endif
