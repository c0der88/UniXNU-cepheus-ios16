/*
 * D4: one GPU address space per process (see cepheus_gpu_vm.h).
 *
 * A table has 4 KiB pages, 39 bits and three levels, like the kernel's one that D1 set up. Entry 0 of L1 (the first GiB) is the kernel's in
 * every table, because the GPU reads its firmware and its ring through whatever table is on. A process only gets addresses from 4 GiB up.
 *
 * The rule that protects the RAM of the phone: a page may only be released after gpu_vm_unmap() or gpu_vm_destroy() has said true, that is,
 * once the SMMU has confirmed that it no longer remembers it. If it does not confirm, the pages stay taken for good.
 */
#include <pexpert/arm64/board_config.h>

#if defined(ARM64_BOARD_CONFIG_SWEET)
#include <sys/param.h>
#include <sys/systm.h>
#include <mach/mach_time.h>
#include <machine/machine_routines.h>
#include <arm/caches_internal.h>
#include <vm/pmap.h>
#include <vm/vm_kern.h>
#include <IOKit/IOLocks.h>
#include <libkern/OSAtomic.h>
#include "cepheus_gpu_vm.h"

extern ppnum_t pmap_find_phys(pmap_t pmap, addr64_t va);
extern boolean_t pmap_valid_page(ppnum_t pn);

#define VM_START        (4ull << 30)
#define VM_END          (512ull << 30)
#define VM_TABLE        4096u
#define VM_CHUNKS       GPU_VM_CHUNKS
#define VM_ASIDS        64u             /* shortcut: 63 processes at a time */
#define PTE_NEXT        3ull            /* valid, and a table or a page */
#define PTE_PAGE        0xf43ull        /* measured in D1: accessed, not global, inner shareable, unprivileged, uncached */
#define PTE_RO          0x80ull
#define PTE_PA          0x0000fffffffff000ull

static uint64_t vm_asids = 1;                   /* bit n: ASID n is taken; 0 is the kernel's */
static int32_t vm_live;                         /* 16 KiB pages that this file has allocated */
static IOLock *vm_asid_lock;

static void
vm_lock(void)
{
	if (vm_asid_lock == NULL) {
		IOLock *l = IOLockAlloc();
		if (!OSCompareAndSwapPtr(NULL, l, &vm_asid_lock)) {
			IOLockFree(l);
		}
	}
	IOLockLock(vm_asid_lock);
}

static void
vm_unlock(void)
{
	IOLockUnlock(vm_asid_lock);
}

static vm_offset_t
vm_page_new(uint64_t *pa)
{
	vm_offset_t va = 0;
	if (kmem_alloc(kernel_map, &va, PAGE_SIZE, KMA_DATA | KMA_ZERO, VM_KERN_MEMORY_IOKIT) != KERN_SUCCESS) {
		return 0;
	}
	*pa = ptoa_64(pmap_find_phys(kernel_pmap, (addr64_t)va));
	flush_dcache64((addr64_t)*pa, (unsigned)PAGE_SIZE, TRUE);
	++vm_live;
	return va;
}

static void
vm_page_drop(vm_offset_t va)
{
	flush_dcache64((addr64_t)ptoa_64(pmap_find_phys(kernel_pmap, (addr64_t)va)), (unsigned)PAGE_SIZE, TRUE);
	kmem_free(kernel_map, va, PAGE_SIZE);
	--vm_live;
}

/* A zeroed 4 KiB table */
static uint64_t *
vm_table_new(struct gpu_vm *vm, uint64_t *pa)
{
	const uint32_t per = (uint32_t)PAGE_SIZE / VM_TABLE, c = vm->used / per, at = vm->used % per * VM_TABLE;
	if (c >= VM_CHUNKS) {
		return NULL;
	}
	if (at == 0 && !(vm->chunk[c] = vm_page_new(pa))) {
		return NULL;
	}
	++vm->used;
	*pa = ptoa_64(pmap_find_phys(kernel_pmap, (addr64_t)vm->chunk[c])) + at;
	return (uint64_t *)(vm->chunk[c] + at);
}

static void
vm_set(uint64_t *entry, uint64_t v)
{
	*(volatile uint64_t *)entry = v;
	flush_dcache64((addr64_t)(ptoa_64(pmap_find_phys(kernel_pmap, (addr64_t)(vm_offset_t)entry)) + ((vm_offset_t)entry & PAGE_MASK)), 8, TRUE);
}

/* The L3 entry of va; with make, the tables on the way are created */
static uint64_t *
vm_entry(struct gpu_vm *vm, uint64_t va, bool make)
{
	uint64_t *t = vm->l1;
	for (unsigned shift = 30; shift > 12; shift -= 9) {
		uint64_t *e = &t[va >> shift & 511], pa;
		if (!(*e & 1)) {
			uint64_t *next = make ? vm_table_new(vm, &pa) : NULL;
			if (!next) {
				return NULL;
			}
			vm_set(e, pa | PTE_NEXT);
		}
		/* back from the physical address to one of our chunks */
		pa = *e & PTE_PA;
		t = NULL;
		for (uint32_t c = 0; c < VM_CHUNKS && vm->chunk[c]; ++c) {
			if (ptoa_64(pmap_find_phys(kernel_pmap, (addr64_t)vm->chunk[c])) == (pa & ~(uint64_t)PAGE_MASK)) {
				t = (uint64_t *)(vm->chunk[c] + (vm_offset_t)(pa & PAGE_MASK));
				break;
			}
		}
		if (!t) {
			return NULL;
		}
	}
	return &t[va >> 12 & 511];
}

static bool
vm_range_ok(uint64_t va, uint32_t pages)
{
	return !(va & PAGE_MASK) && pages && va >= VM_START && va < VM_END && pages <= (VM_END - va) / PAGE_SIZE;
}

bool gpu_vm_create(struct gpu_vm *vm);
bool gpu_vm_map(struct gpu_vm *vm, uint64_t va, const ppnum_t *pn, uint32_t pages, bool readonly);
bool gpu_vm_unmap(struct gpu_vm *vm, uint64_t va, uint32_t pages);
bool gpu_vm_destroy(struct gpu_vm *vm);

bool
gpu_vm_create(struct gpu_vm *vm)
{
	const uint64_t kernel = cepheus_gpu_kernel_entry();
	bzero(vm, sizeof(*vm));
	if (!kernel) {
		return false;
	}
	vm_lock();
	uint32_t asid = 0;
	while (asid < VM_ASIDS && (vm_asids >> asid & 1)) {
		++asid;
	}
	if (asid == VM_ASIDS) {
		vm_unlock();
		return false;
	}
	vm_asids |= 1ull << asid;
	vm_unlock();

	vm->asid = asid;
	vm->l1 = vm_table_new(vm, &vm->root);
	if (!vm->l1) {
		vm_lock();
		vm_asids &= ~(1ull << asid);
		vm_unlock();
		bzero(vm, sizeof(*vm));
		return false;
	}
	vm_set(vm->l1, kernel);
	return true;
}

/* The caller keeps the pages (pn: 16 KiB pages of ordinary RAM) alive until gpu_vm_unmap says true. All or nothing. */
bool
gpu_vm_map(struct gpu_vm *vm, uint64_t va, const ppnum_t *pn, uint32_t pages, bool readonly)
{
	const uint32_t per = (uint32_t)PAGE_SIZE / VM_TABLE;
	if (vm->stuck || !vm_range_ok(va, pages)) {
		return false;
	}
	for (uint32_t i = 0; i < pages * per; ++i) {            /* check everything before the first change */
		const uint64_t *e = vm_entry(vm, va + (uint64_t)i * VM_TABLE, true);
		if (!e || *e || !pmap_valid_page(pn[i / per])) {        /* no room, taken, or memory that is not XNU's (TrustZone, firmware) */
			return false;
		}
	}
	for (uint32_t i = 0; i < pages * per; ++i) {
		vm_set(vm_entry(vm, va + (uint64_t)i * VM_TABLE, false), (ptoa_64(pn[i / per]) + i % per * VM_TABLE) | PTE_PAGE | (readonly ? PTE_RO : 0));
	}
	vm->mapped += pages * per;
	__asm__ volatile ("dsb sy" ::: "memory");
	return true;
}

/* false: the pages must not be released */
bool
gpu_vm_unmap(struct gpu_vm *vm, uint64_t va, uint32_t pages)
{
	const uint32_t n = pages * ((uint32_t)PAGE_SIZE / VM_TABLE);
	if (vm->stuck || !vm_range_ok(va, pages)) {
		return false;
	}
	for (uint32_t i = 0; i < n; ++i) {
		const uint64_t *e = vm_entry(vm, va + (uint64_t)i * VM_TABLE, false);
		if (!e || !*e) {
			return false;
		}
	}
	for (uint32_t i = 0; i < n; ++i) {
		vm_set(vm_entry(vm, va + (uint64_t)i * VM_TABLE, false), 0);
	}
	vm->mapped -= n;
	__asm__ volatile ("dsb sy" ::: "memory");
	vm->stuck = !cepheus_gpu_forget(vm->asid);
	return !vm->stuck;
}

/* Everything must be unmapped before. false: the tables and the number of the space stay taken. */
bool
gpu_vm_destroy(struct gpu_vm *vm)
{
	if (vm->stuck || vm->mapped || !cepheus_gpu_forget(vm->asid)) {
		vm->stuck = true;
		return false;
	}
	for (uint32_t c = 0; c < VM_CHUNKS && vm->chunk[c]; ++c) {
		vm_page_drop(vm->chunk[c]);
	}
	uint32_t asid = vm->asid;
	vm_lock();
	vm_asids &= ~(1ull << asid);
	vm_unlock();
	bzero(vm, sizeof(*vm));
	return true;
}

uint64_t
gpu_vm_root(const struct gpu_vm *vm)
{
	return vm ? vm->root : 0;
}

uint32_t
gpu_vm_asid(const struct gpu_vm *vm)
{
	return vm ? vm->asid : 0;
}

/*
 * g vm [N]: the test of D4. Two spaces, A and B, and three pages: X and Y at the same address of A and B, and Z only in B. The GPU works
 * for each one and tries to get out of it.
 */
#define TEST_VA         VM_START
#define TEST_VA2        (VM_START + (40ull << 20))      /* another L3 table */

struct test_page {
	vm_offset_t va;
	uint64_t pa;
	ppnum_t pn;
};

static struct gpu_vm test_a, test_b;                    /* too big for the stack */

static bool
test_new(struct test_page *p)
{
	p->va = vm_page_new(&p->pa);
	p->pn = (ppnum_t)atop(p->pa);
	return p->va != 0;
}

static uint32_t
test_get(const struct test_page *p, uint32_t word)
{
	flush_dcache64((addr64_t)p->pa, (unsigned)PAGE_SIZE, TRUE);
	return ((volatile uint32_t *)p->va)[word];
}

static void
test_put(const struct test_page *p, uint32_t word, uint32_t v)
{
	((volatile uint32_t *)p->va)[word] = v;
	flush_dcache64((addr64_t)p->pa, (unsigned)PAGE_SIZE, TRUE);
}

static enum gpu_job_result
test_write(struct gpu_vm *vm, uint64_t va, uint32_t v)
{
	const uint32_t pkt[4] = { 0x703d8003, (uint32_t)va, (uint32_t)(va >> 32), v };                                  /* CP_MEM_WRITE */
	return cepheus_gpu_job(vm->root, vm->asid, pkt, 4);
}

static enum gpu_job_result
test_copy(struct gpu_vm *vm, uint64_t to, uint64_t from)
{
	const uint32_t pkt[6] = {                                                                                       /* CP_MEM_TO_MEM */
		0x70738005, 0, (uint32_t)to, (uint32_t)(to >> 32), (uint32_t)from, (uint32_t)(from >> 32),
	};
	return cepheus_gpu_job(vm->root, vm->asid, pkt, 6);
}

static bool
test_say(const char *what, bool ok)
{
	printf("CEPHEUS GPU: vm: %s: %s\n", what, ok ? "ok" : "FALLO");
	return ok;
}

static bool
test_walls(struct test_page *x, struct test_page *y, struct test_page *z)
{
	struct gpu_vm *a = &test_a, *b = &test_b;
	static const ppnum_t not_ram = (ppnum_t)atop(0x98f15000u);      /* where the zap lives: TrustZone's */
	if (!test_say("dos memorias separadas", gpu_vm_create(a) && gpu_vm_create(b) && gpu_vm_map(a, TEST_VA, &x->pn, 1, false) &&
	    gpu_vm_map(b, TEST_VA, &y->pn, 1, false) && gpu_vm_map(b, TEST_VA2, &z->pn, 1, false)) ||
	    !test_say("el kernel rechaza direcciones y paginas prohibidas", !gpu_vm_map(a, 0x10000000, &z->pn, 1, false) &&
	    !gpu_vm_map(a, VM_END, &z->pn, 1, false) && !gpu_vm_map(a, TEST_VA + 0x1000, &z->pn, 1, false) &&
	    !gpu_vm_map(a, TEST_VA, &z->pn, 1, false) && !gpu_vm_map(a, TEST_VA + PAGE_SIZE, &not_ram, 1, false)) ||
	    !test_say("cada una escribe en la suya", test_write(a, TEST_VA, 0xaaaa0001) == GPU_JOB_OK &&
	    test_write(b, TEST_VA, 0xbbbb0002) == GPU_JOB_OK && test_get(x, 0) == 0xaaaa0001 && test_get(y, 0) == 0xbbbb0002)) {
		return false;
	}
	test_put(z, 0, 0x5ec2e700);
	if (!test_say("B lee su dato", test_copy(b, TEST_VA + 4, TEST_VA2) == GPU_JOB_OK && test_get(y, 1) == 0x5ec2e700) ||
	    !test_say("A no puede escribir en lo de B", test_write(a, TEST_VA2, 0xbad) == GPU_JOB_FAULT && test_get(z, 0) == 0x5ec2e700) ||
	    !test_say("A no puede leer lo de B", test_copy(a, TEST_VA + 4, TEST_VA2) == GPU_JOB_FAULT && test_get(x, 1) != 0x5ec2e700) ||
	    !test_say("A sigue funcionando", test_write(a, TEST_VA, 0xaaaa0003) == GPU_JOB_OK && test_get(x, 0) == 0xaaaa0003)) {
		return false;
	}
	/* the most important one: a page that was taken away is out of reach, although the GPU has just used it */
	if (!test_say("quitar una pagina a A", gpu_vm_unmap(a, TEST_VA, 1)) ||
	    !test_say("A ya no llega a ella", test_write(a, TEST_VA, 0xbad) == GPU_JOB_FAULT && test_get(x, 0) == 0xaaaa0003) ||
	    !test_say("solo lectura", gpu_vm_map(a, TEST_VA, &x->pn, 1, true) && test_write(a, TEST_VA, 0xbad) == GPU_JOB_FAULT &&
	    test_get(x, 0) == 0xaaaa0003)) {
		return false;
	}
	return test_say("cerrar las dos", gpu_vm_unmap(a, TEST_VA, 1) && gpu_vm_unmap(b, TEST_VA, 1) && gpu_vm_unmap(b, TEST_VA2, 1) &&
	           gpu_vm_destroy(a) && gpu_vm_destroy(b));
}

void
cepheus_gpu_vm_test(uint32_t rounds)
{
	struct test_page p[3] = { { 0 } };
	const int32_t before = vm_live;
	uint32_t i = 0;
	bool ok = true;
	if (test_a.l1 || test_b.l1) {
		printf("CEPHEUS GPU: vm: una prueba anterior no acabo bien: reinicia antes de repetirla\n");
		return;
	}
	for (unsigned k = 0; k < 3; ++k) {
		ok = test_new(&p[k]) && ok;
	}
	ok = ok && test_walls(&p[0], &p[1], &p[2]);
	for (; ok && i < rounds; ++i) {                 /* a different page behind the same address each time */
		const uint32_t v = 0x10000 + i;
		ok = gpu_vm_create(&test_a) && gpu_vm_map(&test_a, TEST_VA, &p[i % 3].pn, 1, false) &&
		    test_write(&test_a, TEST_VA, v) == GPU_JOB_OK && test_get(&p[i % 3], 0) == v && gpu_vm_unmap(&test_a, TEST_VA, 1) &&
		    gpu_vm_destroy(&test_a);
	}
	if (ok) {
		for (unsigned k = 0; k < 3; ++k) {
			vm_page_drop(p[k].va);
		}
	}
	/* after a failure the pages stay taken on purpose: the GPU might still reach them */
	printf("CEPHEUS GPU: vm: %u de %u vueltas; memoria sin devolver: %d; %s\n", i, rounds, vm_live - before,
	    ok && vm_live == before ? "=== D4 SUPERADA ===" : "FALLO");
}
#endif /* ARM64_BOARD_CONFIG_SWEET */
