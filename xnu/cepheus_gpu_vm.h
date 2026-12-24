/*
 * D4: one GPU address space per process. cepheus_gpu_vm.c owns the page tables; cepheus_gpu.c owns the registers and the jobs.
 * Sources: ARMv8-A long descriptors and SMMUv2 (ARM documents), Mesa's adreno_pm4.xml (MIT) for the packets, and what D1 to D3 measured.
 */
#ifndef CEPHEUS_GPU_VM_H
#define CEPHEUS_GPU_VM_H

enum gpu_job_result {
	GPU_JOB_OK, GPU_JOB_FAULT,              /* the job touched memory that is not its own; the GPU goes on */
	GPU_JOB_LOST,                           /* the GPU had to be reset, or is stopped */
};

/* cepheus_gpu.c. Only the console thread may call these for now. */
uint64_t cepheus_gpu_kernel_entry(void);        /* L1 entry 0 of the kernel's table: firmware, ring and fence, the same in every table; 0: GPU off */
bool cepheus_gpu_forget(uint32_t asid);         /* drops the translations that the SMMU remembers; false: it did not confirm */
enum gpu_job_result cepheus_gpu_job(uint64_t root, uint32_t asid, const uint32_t *pkt, uint32_t n);

/* cepheus_gpu_vm.c */
void cepheus_gpu_vm_test(uint32_t rounds);

#endif
