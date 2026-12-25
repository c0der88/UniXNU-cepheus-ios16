/*
 * IOAcceleratorES + CepheusGPUUserClient for Adreno 640 on Xiaomi Mi 9 (cepheus).
 *
 * boot-arg cepheusmetal:
 *   0 (default) - disabled
 *   1           - publish IOAcceleratorES with no plugin (skips CoreAnimation 30s stall)
 *   2           - publish IOAcceleratorES with MetalPluginName="../../../Developer/CepheusMetal"
 *                 and MetalPluginClassName="CepheusMetalDevice" (bundle mounted on /Developer)
 *   3           - same as 2; userspace bundle decides whether to publish live MTLDevice
 */
#include <pexpert/arm64/board_config.h>

#if defined(SWEET)
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <pexpert/pexpert.h>
#include <mach/vm_param.h>
#include <sys/proc.h>
#include "SweetSurface.h"
#include "cepheus_gpu_abi.h"
#include "cepheus_gpu_vm.h"

extern "C" {
extern void flush_dcache64(addr64_t addr, unsigned count, boolean_t phys);
extern boolean_t pmap_valid_page(ppnum_t pn);
extern int proc_selfpid(void);
}

#define CEPHEUS_GPU_MAX_BOS             512u
#define CEPHEUS_GPU_MAX_BO_SIZE         (128ull << 20)   /* 128 MiB single BO */
#define CEPHEUS_GPU_MAX_CLIENT_BYTES    (512ull << 20)   /* 512 MiB per client */
#define CEPHEUS_GPU_VA_ALIGN            0x10000ull       /* 64 KiB alignment */

struct cepheus_gpu_bo {
	bool used;
	bool is_surface;
	bool explicit_sync;
	uint32_t handle;
	uint64_t gpu_va;
	uint64_t aligned_size;
	uint32_t num_pages;      /* in CPU PAGE_SIZE (16 KiB) units */
	ppnum_t *pages;
	IOMemoryDescriptor *mem; /* retained (buffer or surface->memory) */
	SweetSurface *surface;   /* retained if is_surface */
};

class IOAcceleratorES : public IOService {
	OSDeclareDefaultStructors(IOAcceleratorES);
public:
	bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
	IOReturn newUserClient(task_t owningTask, void *securityID, UInt32 type,
	    IOUserClient **handler) APPLE_KEXT_OVERRIDE;
};

class CepheusGPUUserClient : public IOUserClient {
	OSDeclareDefaultStructors(CepheusGPUUserClient);

private:
	task_t fTask;
	IOLock *fLock;
	struct gpu_vm fVM;
	bool fVMReady;
	uint64_t fNextVA;
	uint64_t fTotalBytes;
	struct cepheus_gpu_bo *fBOs;

	bool ensureVM_locked();
	void flushBO_locked(const struct cepheus_gpu_bo *bo);
	void flushBORange_locked(const struct cepheus_gpu_bo *bo, uint64_t offset, uint64_t bytes);
	void flushAllBOs_locked();
	int findFreeSlot_locked();
	struct cepheus_gpu_bo *findBO_locked(uint32_t handle);
	bool mapMemoryIntoBO_locked(IOMemoryDescriptor *mem, uint64_t size,
	    SweetSurface *surface, struct cepheus_gpu_bo **outBO);
	bool freeBO_locked(uint32_t handle);
	void cleanupAllBOs_locked();

	IOReturn doGetInfo(IOExternalMethodArguments *args);
	IOReturn doAllocBO(IOExternalMethodArguments *args);
	IOReturn doFreeBO(IOExternalMethodArguments *args);
	IOReturn doImportIOSurface(IOExternalMethodArguments *args);
	IOReturn doSubmitIB(IOExternalMethodArguments *args);
	IOReturn doSubmitInlinePM4(IOExternalMethodArguments *args);
	IOReturn doSyncBO(IOExternalMethodArguments *args);
	IOReturn doLog(IOExternalMethodArguments *args);

public:
	bool initWithTask(task_t owningTask, void *securityID, UInt32 type,
	    OSDictionary *properties) APPLE_KEXT_OVERRIDE;
	bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
	void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
	void free() APPLE_KEXT_OVERRIDE;
	IOReturn clientClose() APPLE_KEXT_OVERRIDE;
	IOReturn clientMemoryForType(UInt32 type, IOOptionBits *options,
	    IOMemoryDescriptor **memory) APPLE_KEXT_OVERRIDE;
	IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args,
	    IOExternalMethodDispatch *dispatch, OSObject *target, void *reference) APPLE_KEXT_OVERRIDE;
};

OSDefineMetaClassAndStructors(IOAcceleratorES, IOService);
OSDefineMetaClassAndStructors(CepheusGPUUserClient, IOUserClient);

bool
IOAcceleratorES::start(IOService *provider)
{
	uint32_t mode = 0;
	PE_parse_boot_argn("cepheusmetal", &mode, sizeof(mode));
	if (mode == 0 || !IOService::start(provider)) {
		return false;
	}
	if (mode >= 2) {
		setProperty("MetalPluginName", "../../../Developer/CepheusMetal");
		setProperty("MetalPluginClassName", "CepheusMetalDevice");
		setProperty("IOClass", "IOAcceleratorES");
	}
	registerService();
	IOLog("CEPHEUS METAL: IOAcceleratorES published, plugin %s (mode=%u)\n",
	    mode >= 2 ? "CepheusMetal" : "none", mode);
	return true;
}

IOReturn
IOAcceleratorES::newUserClient(task_t owningTask, void *securityID, UInt32 type,
    IOUserClient **handler)
{
	if (!handler) {
		return kIOReturnBadArgument;
	}
	*handler = NULL;
	CepheusGPUUserClient *uc = OSTypeAlloc(CepheusGPUUserClient);
	if (!uc) {
		return kIOReturnNoMemory;
	}
	if (!uc->initWithTask(owningTask, securityID, type, NULL) ||
	    !uc->attach(this) ||
	    !uc->start(this)) {
		uc->detach(this);
		uc->release();
		return kIOReturnError;
	}
	*handler = uc;
	return kIOReturnSuccess;
}

bool
CepheusGPUUserClient::initWithTask(task_t owningTask, void *securityID, UInt32 type,
    OSDictionary *properties)
{
	if (!IOUserClient::initWithTask(owningTask, securityID, type, properties)) {
		return false;
	}
	fTask = owningTask;
	fLock = IOLockAlloc();
	if (!fLock) {
		return false;
	}
	fVMReady = false;
	fNextVA = CEPHEUS_GPU_VA_START;
	fTotalBytes = 0;
	fBOs = (struct cepheus_gpu_bo *)IOMalloc(sizeof(struct cepheus_gpu_bo) * CEPHEUS_GPU_MAX_BOS);
	if (!fBOs) {
		IOLockFree(fLock);
		fLock = NULL;
		return false;
	}
	bzero(&fVM, sizeof(fVM));
	bzero(fBOs, sizeof(struct cepheus_gpu_bo) * CEPHEUS_GPU_MAX_BOS);
	return true;
}

bool
CepheusGPUUserClient::start(IOService *provider)
{
	return IOUserClient::start(provider);
}

void
CepheusGPUUserClient::cleanupAllBOs_locked()
{
	if (fBOs) {
		for (uint32_t i = 0; i < CEPHEUS_GPU_MAX_BOS; ++i) {
			if (fBOs[i].used) {
				(void)freeBO_locked(fBOs[i].handle);
			}
		}
	}
	if (fVMReady) {
		if (gpu_vm_destroy(&fVM)) {
			fVMReady = false;
		} else {
			IOLog("CEPHEUS METAL: gpu_vm_destroy failed (ASID=%u left pinned)\n",
			    gpu_vm_asid(&fVM));
		}
	}
}

IOReturn
CepheusGPUUserClient::clientClose()
{
	if (fLock) {
		IOLockLock(fLock);
		cleanupAllBOs_locked();
		IOLockUnlock(fLock);
	}
	terminate();
	return kIOReturnSuccess;
}

void
CepheusGPUUserClient::stop(IOService *provider)
{
	if (fLock) {
		IOLockLock(fLock);
		cleanupAllBOs_locked();
		IOLockUnlock(fLock);
	}
	IOUserClient::stop(provider);
}

void
CepheusGPUUserClient::free()
{
	if (fBOs) {
		IOFree(fBOs, sizeof(struct cepheus_gpu_bo) * CEPHEUS_GPU_MAX_BOS);
		fBOs = NULL;
	}
	if (fLock) {
		IOLockFree(fLock);
		fLock = NULL;
	}
	IOUserClient::free();
}

bool
CepheusGPUUserClient::ensureVM_locked()
{
	if (!cepheus_gpu_ensure_ready()) {
		return false;
	}
	if (!fVMReady) {
		if (!gpu_vm_create(&fVM)) {
			return false;
		}
		fVMReady = true;
	}
	return true;
}

void
CepheusGPUUserClient::flushBO_locked(const struct cepheus_gpu_bo *bo)
{
	if (!bo || !bo->pages) {
		return;
	}
	for (uint32_t i = 0; i < bo->num_pages; ++i) {
		flush_dcache64((addr64_t)ptoa_64(bo->pages[i]), (unsigned)PAGE_SIZE, TRUE);
	}
}

void
CepheusGPUUserClient::flushBORange_locked(const struct cepheus_gpu_bo *bo, uint64_t offset, uint64_t bytes)
{
	if (!bo || !bo->pages || bytes == 0) {
		return;
	}
	uint64_t start = offset / PAGE_SIZE;
	uint64_t end = (offset + bytes + PAGE_SIZE - 1) / PAGE_SIZE;
	if (start >= bo->num_pages) {
		return;
	}
	if (end > bo->num_pages) {
		end = bo->num_pages;
	}
	for (uint64_t i = start; i < end; ++i) {
		flush_dcache64((addr64_t)ptoa_64(bo->pages[i]), (unsigned)PAGE_SIZE, TRUE);
	}
}

void
CepheusGPUUserClient::flushAllBOs_locked()
{
	for (uint32_t i = 0; i < CEPHEUS_GPU_MAX_BOS; ++i) {
		if (fBOs[i].used) {
			flushBO_locked(&fBOs[i]);
		}
	}
}

int
CepheusGPUUserClient::findFreeSlot_locked()
{
	for (uint32_t i = 0; i < CEPHEUS_GPU_MAX_BOS; ++i) {
		if (!fBOs[i].used) {
			return (int)i;
		}
	}
	return -1;
}

struct cepheus_gpu_bo *
CepheusGPUUserClient::findBO_locked(uint32_t handle)
{
	if (handle == 0 || handle > CEPHEUS_GPU_MAX_BOS) {
		return NULL;
	}
	struct cepheus_gpu_bo *bo = &fBOs[handle - 1];
	return bo->used ? bo : NULL;
}

bool
CepheusGPUUserClient::mapMemoryIntoBO_locked(IOMemoryDescriptor *mem, uint64_t size,
    SweetSurface *surface, struct cepheus_gpu_bo **outBO)
{
	if (!mem || size == 0 || size > CEPHEUS_GPU_MAX_BO_SIZE) {
		return false;
	}
	uint64_t aligned = (size + PAGE_SIZE - 1) & ~(uint64_t)(PAGE_SIZE - 1);
	if (fTotalBytes + aligned > CEPHEUS_GPU_MAX_CLIENT_BYTES) {
		return false;
	}
	int slot = findFreeSlot_locked();
	if (slot < 0) {
		return false;
	}
	uint32_t numPages = (uint32_t)(aligned / PAGE_SIZE);
	ppnum_t *pages = (ppnum_t *)IOMalloc(sizeof(ppnum_t) * numPages);
	if (!pages) {
		return false;
	}
	for (uint32_t i = 0; i < numPages; ++i) {
		IOByteCount segLen = 0;
		addr64_t pa = mem->getPhysicalSegment((IOByteCount)i * PAGE_SIZE, &segLen, kIOMemoryMapperNone);
		if (pa == 0 || (pa & PAGE_MASK) != 0 || segLen < PAGE_SIZE) {
			IOFree(pages, sizeof(ppnum_t) * numPages);
			return false;
		}
		ppnum_t pn = (ppnum_t)(pa >> PAGE_SHIFT);
		if (!pmap_valid_page(pn)) {
			IOFree(pages, sizeof(ppnum_t) * numPages);
			return false;
		}
		pages[i] = pn;
	}
	uint64_t va = (fNextVA + CEPHEUS_GPU_VA_ALIGN - 1) & ~(CEPHEUS_GPU_VA_ALIGN - 1);
	if (va + aligned > CEPHEUS_GPU_VA_START + CEPHEUS_GPU_VA_SIZE) {
		IOFree(pages, sizeof(ppnum_t) * numPages);
		return false;
	}
	if (!gpu_vm_map(&fVM, va, pages, numPages, false)) {
		IOFree(pages, sizeof(ppnum_t) * numPages);
		return false;
	}

	struct cepheus_gpu_bo *bo = &fBOs[slot];
	bo->used = true;
	bo->is_surface = (surface != NULL);
	bo->handle = (uint32_t)(slot + 1);
	bo->gpu_va = va;
	bo->aligned_size = aligned;
	bo->num_pages = numPages;
	bo->pages = pages;
	bo->mem = mem;
	mem->retain();
	bo->surface = surface;
	if (surface) {
		surface->retain();
	}

	fNextVA = va + aligned;
	fTotalBytes += aligned;
	flushBO_locked(bo);
	*outBO = bo;
	return true;
}

bool
CepheusGPUUserClient::freeBO_locked(uint32_t handle)
{
	struct cepheus_gpu_bo *bo = findBO_locked(handle);
	if (!bo) {
		return false;
	}
	/* D4 memory safety: never free/release pages unless SMMU confirms unmap. */
	if (!gpu_vm_unmap(&fVM, bo->gpu_va, bo->num_pages)) {
		IOLog("CEPHEUS METAL: gpu_vm_unmap failed for handle=%u va=%#llx (pages kept pinned)\n",
		    handle, (unsigned long long)bo->gpu_va);
		return false;
	}
	fTotalBytes -= bo->aligned_size;
	if (bo->pages) {
		IOFree(bo->pages, sizeof(ppnum_t) * bo->num_pages);
	}
	OSSafeReleaseNULL(bo->surface);
	OSSafeReleaseNULL(bo->mem);
	bzero(bo, sizeof(*bo));
	return true;
}

IOReturn
CepheusGPUUserClient::clientMemoryForType(UInt32 type, IOOptionBits *options,
    IOMemoryDescriptor **memory)
{
	if (!options || !memory || !fLock) {
		return kIOReturnBadArgument;
	}
	IOLockLock(fLock);
	struct cepheus_gpu_bo *bo = findBO_locked(type);
	if (!bo || !bo->mem) {
		IOLockUnlock(fLock);
		return kIOReturnNotFound;
	}
	bo->mem->retain();
	*memory = bo->mem;
	*options = 0; /* normal cached mapping; explicit flush_dcache64 on submit/sync */
	IOLockUnlock(fLock);
	return kIOReturnSuccess;
}

IOReturn
CepheusGPUUserClient::doGetInfo(IOExternalMethodArguments *args)
{
	if (!args->structureOutput || args->structureOutputSize < sizeof(struct cepheus_gpu_info)) {
		return kIOReturnBadArgument;
	}
	IOLockLock(fLock);
	bool ready = ensureVM_locked();
	struct cepheus_gpu_info info;
	bzero(&info, sizeof(info));
	info.abi_version = CEPHEUS_GPU_ABI_VERSION;
	info.gpu_id = CEPHEUS_GPU_ID_A640;
	info.gmem_size = CEPHEUS_GPU_GMEM_SIZE;
	info.gpu_ready = ready ? 1u : 0u;
	info.cpu_page_size = CEPHEUS_GPU_CPU_PAGE_SIZE;
	info.gpu_page_size = CEPHEUS_GPU_GPU_PAGE_SIZE;
	info.va_start = CEPHEUS_GPU_VA_START;
	info.va_size = CEPHEUS_GPU_VA_SIZE;
	info.asid = fVMReady ? gpu_vm_asid(&fVM) : 0u;
	IOLockUnlock(fLock);

	memcpy(args->structureOutput, &info, sizeof(info));
	args->structureOutputSize = sizeof(info);
	return kIOReturnSuccess;
}

IOReturn
CepheusGPUUserClient::doAllocBO(IOExternalMethodArguments *args)
{
	if (!args->structureInput || args->structureInputSize < sizeof(struct cepheus_gpu_alloc_in) ||
	    !args->structureOutput || args->structureOutputSize < sizeof(struct cepheus_gpu_alloc_out)) {
		return kIOReturnBadArgument;
	}
	struct cepheus_gpu_alloc_in in;
	memcpy(&in, args->structureInput, sizeof(in));
	if (in.size == 0 || in.size > CEPHEUS_GPU_MAX_BO_SIZE) {
		return kIOReturnBadArgument;
	}
	uint64_t aligned = (in.size + PAGE_SIZE - 1) & ~(uint64_t)(PAGE_SIZE - 1);

	IOBufferMemoryDescriptor *bmd = IOBufferMemoryDescriptor::inTaskWithOptions(
	    kernel_task, kIODirectionInOut | kIOMemoryKernelUserShared, aligned, PAGE_SIZE);
	if (!bmd) {
		return kIOReturnNoMemory;
	}
	void *kva = bmd->getBytesNoCopy();
	if (kva) {
		bzero(kva, aligned);
	}

	IOLockLock(fLock);
	if (!ensureVM_locked()) {
		IOLockUnlock(fLock);
		bmd->release();
		return kIOReturnNotReady;
	}
	struct cepheus_gpu_bo *bo = NULL;
	bool ok = mapMemoryIntoBO_locked(bmd, aligned, NULL, &bo);
	struct cepheus_gpu_alloc_out out;
	bzero(&out, sizeof(out));
	if (ok) {
		bo->explicit_sync = (in.flags & kCepheusGpuBoFlagExplicitSync) != 0;
		out.handle = bo->handle;
		out.gpu_va = bo->gpu_va;
		out.aligned_size = bo->aligned_size;
	}
	IOLockUnlock(fLock);
	bmd->release();

	if (!ok) {
		return kIOReturnNoMemory;
	}
	memcpy(args->structureOutput, &out, sizeof(out));
	args->structureOutputSize = sizeof(out);
	return kIOReturnSuccess;
}

IOReturn
CepheusGPUUserClient::doFreeBO(IOExternalMethodArguments *args)
{
	if (args->scalarInputCount < 1) {
		return kIOReturnBadArgument;
	}
	uint32_t handle = (uint32_t)args->scalarInput[0];
	IOLockLock(fLock);
	bool ok = freeBO_locked(handle);
	IOLockUnlock(fLock);
	return ok ? kIOReturnSuccess : kIOReturnNotFound;
}

IOReturn
CepheusGPUUserClient::doImportIOSurface(IOExternalMethodArguments *args)
{
	if (!args->structureInput || args->structureInputSize < sizeof(struct cepheus_gpu_import_in) ||
	    !args->structureOutput || args->structureOutputSize < sizeof(struct cepheus_gpu_import_out)) {
		return kIOReturnBadArgument;
	}
	struct cepheus_gpu_import_in in;
	memcpy(&in, args->structureInput, sizeof(in));

	SweetSurface *surf = sweet_surface_copy(in.surface_id);
	if (!surf) {
		return kIOReturnNotFound;
	}
	if (!surf->memory || surf->allocSize == 0) {
		surf->release();
		return kIOReturnUnsupported;
	}

	IOLockLock(fLock);
	if (!ensureVM_locked()) {
		IOLockUnlock(fLock);
		surf->release();
		return kIOReturnNotReady;
	}
	struct cepheus_gpu_bo *bo = NULL;
	bool ok = mapMemoryIntoBO_locked(surf->memory, surf->allocSize, surf, &bo);
	struct cepheus_gpu_import_out out;
	bzero(&out, sizeof(out));
	if (ok) {
		out.handle = bo->handle;
		out.width = surf->width;
		out.height = surf->height;
		out.bytes_per_row = surf->bytesPerRow;
		out.pixel_format = surf->pixelFormat;
		out.gpu_va = bo->gpu_va;
		out.alloc_size = bo->aligned_size;
	}
	IOLockUnlock(fLock);
	surf->release();

	if (!ok) {
		return kIOReturnError;
	}
	memcpy(args->structureOutput, &out, sizeof(out));
	args->structureOutputSize = sizeof(out);
	return kIOReturnSuccess;
}

IOReturn
CepheusGPUUserClient::doSubmitIB(IOExternalMethodArguments *args)
{
	if (!args->structureInput || args->structureInputSize < sizeof(struct cepheus_gpu_submit_ib_in) ||
	    !args->structureOutput || args->structureOutputSize < sizeof(struct cepheus_gpu_submit_out)) {
		return kIOReturnBadArgument;
	}
	struct cepheus_gpu_submit_ib_in in;
	memcpy(&in, args->structureInput, sizeof(in));
	if ((in.ib_offset & 3u) != 0 || in.ib_dwords == 0 || in.ib_dwords > 0xfffffu) {
		return kIOReturnBadArgument;
	}

	IOLockLock(fLock);
	if (!fVMReady) {
		IOLockUnlock(fLock);
		return kIOReturnNotReady;
	}
	struct cepheus_gpu_bo *bo = findBO_locked(in.ib_handle);
	if (!bo || (uint64_t)in.ib_offset + (uint64_t)in.ib_dwords * 4ull > bo->aligned_size) {
		IOLockUnlock(fLock);
		return kIOReturnBadArgument;
	}
	uint64_t ib_va = bo->gpu_va + in.ib_offset;
	const uint32_t ib_slot = in.ib_handle - 1u;
	/* Pre-submit: flush only the active range of the IB BO + non-explicit-sync BOs. */
	flushBORange_locked(bo, in.ib_offset, (uint64_t)in.ib_dwords * 4ull);
	for (uint32_t i = 0; i < CEPHEUS_GPU_MAX_BOS; ++i) {
		if (fBOs[i].used && i != ib_slot && !fBOs[i].explicit_sync) {
			flushBO_locked(&fBOs[i]);
		}
	}
	uint32_t fence = 0;
	enum gpu_job_result res = cepheus_gpu_submit_ib(
	    gpu_vm_root(&fVM), gpu_vm_asid(&fVM), ib_va, in.ib_dwords, &fence);
	/* Post-submit: in live mode (>= 32 MiB allocated) only flush imported IOSurfaces
	 * read by AppleCLCD::swap(); in small acceptance tests flush all non-IB BOs. */
	const bool live_fast = (fTotalBytes >= (32ULL << 20));
	for (uint32_t i = 0; i < CEPHEUS_GPU_MAX_BOS; ++i) {
		if (!fBOs[i].used || i == ib_slot) {
			continue;
		}
		if (!live_fast || fBOs[i].surface != NULL) {
			flushBO_locked(&fBOs[i]);
		}
	}
	IOLockUnlock(fLock);

	struct cepheus_gpu_submit_out out;
	out.fence_seq = fence;
	out.status = (res == GPU_JOB_OK) ? kCepheusGpuStatusOK :
	    (res == GPU_JOB_FAULT) ? kCepheusGpuStatusFault : kCepheusGpuStatusLost;
	memcpy(args->structureOutput, &out, sizeof(out));
	args->structureOutputSize = sizeof(out);
	return kIOReturnSuccess;
}

IOReturn
CepheusGPUUserClient::doSubmitInlinePM4(IOExternalMethodArguments *args)
{
	if (!args->structureInput || args->structureInputSize == 0 ||
	    (args->structureInputSize & 3u) != 0 ||
	    args->structureInputSize > CEPHEUS_GPU_MAX_INLINE_DW * 4u ||
	    !args->structureOutput || args->structureOutputSize < sizeof(struct cepheus_gpu_submit_out)) {
		return kIOReturnBadArgument;
	}
	uint32_t dwords = args->structureInputSize / 4u;
	uint32_t buf[CEPHEUS_GPU_MAX_INLINE_DW];
	memcpy(buf, args->structureInput, args->structureInputSize);

	IOLockLock(fLock);
	if (!ensureVM_locked()) {
		IOLockUnlock(fLock);
		return kIOReturnNotReady;
	}
	flushAllBOs_locked();
	uint32_t fence = 0;
	enum gpu_job_result res = cepheus_gpu_submit_pm4(
	    gpu_vm_root(&fVM), gpu_vm_asid(&fVM), buf, dwords, &fence);
	flushAllBOs_locked();
	IOLockUnlock(fLock);

	struct cepheus_gpu_submit_out out;
	out.fence_seq = fence;
	out.status = (res == GPU_JOB_OK) ? kCepheusGpuStatusOK :
	    (res == GPU_JOB_FAULT) ? kCepheusGpuStatusFault : kCepheusGpuStatusLost;
	memcpy(args->structureOutput, &out, sizeof(out));
	args->structureOutputSize = sizeof(out);
	return kIOReturnSuccess;
}

IOReturn
CepheusGPUUserClient::doSyncBO(IOExternalMethodArguments *args)
{
	if (args->scalarInputCount < 1) {
		return kIOReturnBadArgument;
	}
	uint32_t handle = (uint32_t)args->scalarInput[0];
	IOLockLock(fLock);
	struct cepheus_gpu_bo *bo = findBO_locked(handle);
	if (!bo) {
		IOLockUnlock(fLock);
		return kIOReturnNotFound;
	}
	if (args->scalarInputCount >= 4) {
		flushBORange_locked(bo, args->scalarInput[2], args->scalarInput[3]);
	} else {
		flushBO_locked(bo);
	}
	IOLockUnlock(fLock);
	return kIOReturnSuccess;
}

IOReturn
CepheusGPUUserClient::doLog(IOExternalMethodArguments *args)
{
	if (!args->structureInput || args->structureInputSize == 0) {
		return kIOReturnBadArgument;
	}
	char msg[CEPHEUS_GPU_MAX_LOG_BYTES + 1];
	uint32_t n = args->structureInputSize;
	if (n > CEPHEUS_GPU_MAX_LOG_BYTES) {
		n = CEPHEUS_GPU_MAX_LOG_BYTES;
	}
	memcpy(msg, args->structureInput, n);
	msg[n] = '\0';
	char name[32];
	bzero(name, sizeof(name));
	proc_selfname(name, sizeof(name));
	printf("CEPHEUS METAL [%s pid=%d]: %s\n", name, proc_selfpid(), msg);
	return kIOReturnSuccess;
}

IOReturn
CepheusGPUUserClient::externalMethod(uint32_t selector, IOExternalMethodArguments *args,
    __unused IOExternalMethodDispatch *dispatch, __unused OSObject *target, __unused void *reference)
{
	switch (selector) {
	case kCepheusGpuGetInfo:         return doGetInfo(args);
	case kCepheusGpuAllocBO:         return doAllocBO(args);
	case kCepheusGpuFreeBO:          return doFreeBO(args);
	case kCepheusGpuImportIOSurface: return doImportIOSurface(args);
	case kCepheusGpuSubmitIB:        return doSubmitIB(args);
	case kCepheusGpuSubmitInlinePM4: return doSubmitInlinePM4(args);
	case kCepheusGpuSyncBO:          return doSyncBO(args);
	case kCepheusGpuLog:             return doLog(args);
	default:                         return kIOReturnUnsupported;
	}
}
#endif /* SWEET */
