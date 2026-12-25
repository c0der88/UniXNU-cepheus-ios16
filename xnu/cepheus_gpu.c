/*
 * Adreno 640 bring-up console, gates G0, G1, G2a, G2b-0, G2b-1, G2b-2 and the guarded read/write console G2c. Lines that start with "g " arrive from cepheus_usb.c (UDP port 5141
 * of the phone); the answers go to the live log as "CEPHEUS GPU:". The only writes are those of "g g1", through a
 * closed list of registers (gpu_wr_cc / gpu_wr_gcc); everything else is read only.
 *   g survey          state of the GPU clock branches in the GCC and, only if that is safe, of the gpucc
 *   g g1              G1: power the CX domain and the GMU clocks, then read the GMU
 *   g smmu [map|cb N] G2a: read only inventory of the GPU SMMU (needs g g1 first), in steps
 *   g smmu wtest      G2b-0: does the SMMU take writes? Neutral values in stream group 0 and context bank 1, read back
 *   g smmu gtest [valid]  G2b-1: which of the six stream groups take writes? A value that differs from the current one,
 *                     then restored; with "valid" the SMR written has VALID = 1 (for the GMU stream, id 5 mask 0x400)
 *   g smmu clk        G2b-2: turn on gcc_ddrss_gpu_axi_clk, the "mem" clock of the SMMU that Linux enables before any access
 *   g r ADDR [N]      read N 32-bit words (default 1, at most 16) at the physical address ADDR (hex)
 * G2c, to explore from the PC without rebuilding the kernel (all numbers are hex):
 *   g w ADDR VAL              write one word and read it back
 *   g wq ADDR V0 [V1..V7]     write up to 8 consecutive words, quietly (to load the GMU firmware)
 *   g wm ADDR MASK VAL        read-modify-write: new = (old & ~MASK) | (VAL & MASK)
 *   g poll ADDR MASK VAL [US] wait until (reg & MASK) == VAL (default 1000 us, at most 1000000)
 *   g ram [KIB]               a physically contiguous scratch buffer in RAM (default 0x400 KiB, at most 0x1000), zeroed
 *   g rr OFF [N]              read N words (at most 16) of the buffer, at byte offset OFF
 *   g rw OFF V0 [V1..V7]      write up to 8 words of the buffer at byte offset OFF, then clean the cache
 * Writable: gpucc, GMU and SMMU (they only serve the GPU) once g g1 has powered them; in the GCC only wm, only on the GPU
 * registers of gpu_gcc_wm_ok and only on their listed bits. gcc_gpu_cfg_ahb_clk (0x71004) is left out on purpose: turning
 * it off would hang every access to the gpucc.
 * G3 (0119): r, w, wm and poll also reach the windows below, with their own rules (gpu_g3_ok):
 *   PDC of the GPU            0xb290000 (config) and 0xb490000 (sequencer): read; write only what a6xx_gmu_rpmh_init writes
 *   GPU core                  0x2c00000..0x2c3ffff: only while the GX domain is powered (else the bus hangs); write only the
 *                             registers of gpu_core_wr_ok (G4, 0120)
 *   cmd-db pointer, cmd-db    0xc3f000c (address, size) and RAM 0x85f20000..0x85f3ffff: read only
 * G4 (0120):
 *   g zap OFF                 load the zap shader of the phone, already copied to the g ram buffer at OFF, through TrustZone
 * Windows: GCC 0x100000..0x1fffff always; gpucc 0x2c90000..0x2c98fff only while gcc_gpu_cfg_ahb_clk is running (reading
 * it with that clock off would hang the bus); the GMU 0x2c6a000..0x2c8ffff only once G1 has left it readable. Offsets and bits come from the Linux
 * drivers/clk/qcom/gcc-sm8150.c and gpucc-sm8150.c; the base of the gpucc is the one of cepheus.dts.
 */
#if defined(ARM64_BOARD_CONFIG_SWEET)
#include <sys/param.h>
#include <sys/systm.h>
#include <sys/errno.h>
#include <sys/fcntl.h>
#include <sys/vnode.h>
#include <kern/clock.h>
#include <machine/machine_routines.h>
#include <arm/caches_internal.h>
#include <vm/pmap.h>
#include <kern/sched_prim.h>
#include <vm/vm_kern.h>
#include <IOKit/IOLocks.h>
#include <libkern/OSAtomic.h>
#include <pexpert/pexpert.h>
#include <pexpert/device_tree.h>
#include <libkern/crypto/sha2.h>
#include "cepheus_gpu_vm.h"

static IOLock *gpu_hw_lock;

static void
gpu_lock(void)
{
	if (gpu_hw_lock == NULL) {
		IOLock *l = IOLockAlloc();
		if (!OSCompareAndSwapPtr(NULL, l, &gpu_hw_lock)) {
			IOLockFree(l);
		}
	}
	IOLockLock(gpu_hw_lock);
}

static void
gpu_unlock(void)
{
	IOLockUnlock(gpu_hw_lock);
}

extern vm_offset_t ml_io_map(vm_offset_t, vm_size_t);
extern ppnum_t pmap_find_phys(pmap_t pmap, addr64_t va);
extern boolean_t pmap_valid_page(ppnum_t pn);
void cepheus_gpu_console(const char *line);
void cepheus_gpu_tick(void);
bool cepheus_gpu_irq(uint32_t intid);

#define GPU_GCC_PA      0x00100000u
#define GPU_GCC_SIZE    0x00100000u
#define GPU_CC_PA       0x02c90000u
#define GPU_CC_SIZE     0x00009000u
#define GPU_GMU_MAP_PA  0x02c68000u         /* 16 KiB aligned start of the mapping */
#define GPU_GMU_MAP_SIZE 0x00028000u
#define GPU_GMU_PA      0x02c6a000u         /* the GMU registers; they end where the gpucc begins */
#define GPU_GMU_SIZE    0x00026000u
#define GPU_SMMU_PA     0x02ca0000u         /* kgsl-smmu (ARM MMU-500) */
#define GPU_SMMU_SIZE   0x00010000u
#define GPU_PDC_PA      0x0b290000u         /* kgsl_gmu_pdc_cfg */
#define GPU_PDCSEQ_PA   0x0b490000u         /* kgsl_gmu_pdc_seq */
#define GPU_PDC_SIZE    0x00010000u         /* each of the two */
#define GPU_CORE_PA     0x02c00000u         /* kgsl_3d0_reg_memory */
#define GPU_CORE_SIZE   0x00040000u
#define GPU_DBPTR_PA    0x0c3f000cu         /* qcom,cmd-db node of the phone: address and size of the cmd-db */
#define GPU_DBPTR_SIZE  0x00000008u
#define GPU_CMDDB_PA    0x85f20000u         /* cmd-db, in RAM; inside the no-map region xbl_aop_mem of the phone */
#define GPU_CMDDB_SIZE  0x00020000u
#define GPU_CBCR_OFF    (1u << 31)          /* branch status: 1 = clock off */
#define GPU_CBCR_EN     (1u << 0)
#define GPU_GDSC_PWR_ON (1u << 31)          /* GDSCR status: 1 = domain powered */
#define GPU_GDSC_SWCOL  (1u << 0)           /* GDSCR control: 1 = software asks for collapse */

struct gpu_reg {
	const char *name;
	uint32_t off;
};

/* GCC (base 0x100000): CBCR branches of the GPU. */
static const struct gpu_reg gpu_gcc_br[] = {
	{ "gcc_gpu_cfg_ahb_clk", 0x71004u },
	{ "gcc_gpu_memnoc_gfx_clk", 0x7100cu },
	{ "gcc_gpu_snoc_dvm_gfx_clk", 0x71018u },
	{ "gcc_ddrss_gpu_axi_clk", 0x71154u },
	{ "gcc_gpu_iref_clk", 0x8c010u },
};

/* gpucc (base 0x2c90000): CBCR branches. */
static const struct gpu_reg gpu_cc_br[] = {
	{ "gpu_cc_ahb_clk", 0x1078u },
	{ "gpu_cc_crc_ahb_clk", 0x107cu },
	{ "gpu_cc_cx_apb_clk", 0x1088u },
	{ "gpu_cc_cx_gmu_clk", 0x1098u },
	{ "gpu_cc_cx_snoc_dvm_clk", 0x108cu },
	{ "gpu_cc_cxo_aon_clk", 0x1004u },
	{ "gpu_cc_cxo_clk", 0x109cu },
	{ "gpu_cc_gx_gmu_clk", 0x1064u },
};

static vm_offset_t gpu_gcc, gpu_cc, gpu_gmu, gpu_smmu;

/* Windows of G3; gpu_window() numbers them from GPU_WIN_G3 in this order. Mapped on first use, as device memory (also the
 * cmd-db, so that the CPU never reads it speculatively). */
#define GPU_WIN_G3      5
enum { G3_PDC, G3_PDCSEQ, G3_CORE, G3_DBPTR, G3_CMDDB, G3_COUNT };
static struct {
	uint32_t pa, size;
	vm_offset_t va;
} gpu_g3[G3_COUNT] = {
	[G3_PDC] = { GPU_PDC_PA, GPU_PDC_SIZE, 0 },
	[G3_PDCSEQ] = { GPU_PDCSEQ_PA, GPU_PDC_SIZE, 0 },
	[G3_CORE] = { GPU_CORE_PA, GPU_CORE_SIZE, 0 },
	[G3_DBPTR] = { GPU_DBPTR_PA, GPU_DBPTR_SIZE, 0 },
	[G3_CMDDB] = { GPU_CMDDB_PA, GPU_CMDDB_SIZE, 0 },
};

static bool
gpu_map(void)
{
	if (!gpu_gcc) {
		gpu_gcc = ml_io_map(GPU_GCC_PA, GPU_GCC_SIZE);
	}
	if (!gpu_cc) {
		gpu_cc = ml_io_map(GPU_CC_PA, GPU_CC_SIZE);
	}
	if (!gpu_gmu) {
		vm_offset_t m = ml_io_map(GPU_GMU_MAP_PA, GPU_GMU_MAP_SIZE);
		gpu_gmu = m ? m + (GPU_GMU_PA - GPU_GMU_MAP_PA) : 0;
	}
	if (!gpu_smmu) {
		gpu_smmu = ml_io_map(GPU_SMMU_PA, GPU_SMMU_SIZE);
	}
	return gpu_gcc != 0 && gpu_cc != 0 && gpu_gmu != 0 && gpu_smmu != 0;
}

static uint32_t
gpu_rd(vm_offset_t base, uint32_t off)
{
	uint32_t v = *(volatile uint32_t *)(base + off);
	__asm__ volatile ("dmb oshld" ::: "memory");
	return v;
}

/* True while gcc_gpu_cfg_ahb_clk runs: the only condition under which the gpucc registers may be read. */
static bool
gpu_cc_readable(void)
{
	return !(gpu_rd(gpu_gcc, 0x71004u) & GPU_CBCR_OFF);
}

/* "2c90000" or "0x2c90000" -> value. Returns false if it is not 1 to 8 hex digits. */
static bool
gpu_hex(const char *s, uint32_t *out)
{
	uint32_t v = 0;
	unsigned n = 0;
	if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
		s += 2;
	}
	for (; *s && *s != ' '; ++s, ++n) {
		unsigned d;
		if (*s >= '0' && *s <= '9') {
			d = (unsigned)(*s - '0');
		} else if (*s >= 'a' && *s <= 'f') {
			d = (unsigned)(*s - 'a') + 10;
		} else if (*s >= 'A' && *s <= 'F') {
			d = (unsigned)(*s - 'A') + 10;
		} else {
			return false;
		}
		v = (v << 4) | d;
	}
	*out = v;
	return n >= 1 && n <= 8;
}

static void
gpu_branch_line(const char *where, vm_offset_t base, uint32_t size, const struct gpu_reg *r)
{
	if (r->off + 4 > size) {        /* never read outside the mapped window (that is a kernel data abort) */
		printf("CEPHEUS GPU: %s %#07x %-26s omitido: fuera de la ventana mapeada\n", where, r->off, r->name);
		return;
	}
	uint32_t v = gpu_rd(base, r->off);
	printf("CEPHEUS GPU: %s %#07x %-26s = %08x  %s (clk_off=%u enable=%u)\n", where, r->off, r->name, v,
	    (v & GPU_CBCR_OFF) ? "APAGADO" : "ENCENDIDO", (v >> 31) & 1u, v & GPU_CBCR_EN);
}

static void
gpu_gdsc_line(const char *name, uint32_t off, uint32_t extra_off, const char *extra_name)
{
	uint32_t v = gpu_rd(gpu_cc, off), e = gpu_rd(gpu_cc, extra_off);
	printf("CEPHEUS GPU: gpucc %#07x %-14s = %08x  %s, sw_collapse=%u | %s %#07x = %08x\n", off, name, v,
	    (v & GPU_GDSC_PWR_ON) ? "ENCENDIDO" : "APAGADO", v & GPU_GDSC_SWCOL, extra_name, extra_off, e);
}

static void
gpu_survey(void)
{
	printf("CEPHEUS GPU: === G0: GCC (siempre legible) ===\n");
	printf("CEPHEUS GPU: gcc   0x00000 gpll0 mode           = %08x  (bit31 = bloqueado)\n", gpu_rd(gpu_gcc, 0x0u));
	printf("CEPHEUS GPU: gcc   0x52000 voto gpll0           = %08x  (bit0 = voto de apps)\n", gpu_rd(gpu_gcc, 0x52000u));
	uint32_t v = gpu_rd(gpu_gcc, 0x52004u);
	printf("CEPHEUS GPU: gcc   0x52004 votos de la gpu      = %08x  gpu_gpll0_clk_src(bit15)=%u gpu_gpll0_div(bit16)=%u\n", v,
	    (v >> 15) & 1u, (v >> 16) & 1u);
	for (unsigned i = 0; i < sizeof(gpu_gcc_br) / sizeof(gpu_gcc_br[0]); ++i) {
		gpu_branch_line("gcc  ", gpu_gcc, GPU_GCC_SIZE, &gpu_gcc_br[i]);
	}
	if (!gpu_cc_readable()) {
		printf("CEPHEUS GPU: gpucc NO se lee: gcc_gpu_cfg_ahb_clk esta apagado (leerlo colgaria el bus)\n");
		return;
	}
	printf("CEPHEUS GPU: === G0: gpucc (gcc_gpu_cfg_ahb_clk esta encendido) ===\n");
	gpu_gdsc_line("cx_gdsc", 0x106cu, 0x1540u, "hw_ctrl");
	gpu_gdsc_line("gx_gdsc", 0x100cu, 0x1508u, "clamp_io");
	for (unsigned i = 0; i < sizeof(gpu_cc_br) / sizeof(gpu_cc_br[0]); ++i) {
		gpu_branch_line("gpucc", gpu_cc, GPU_CC_SIZE, &gpu_cc_br[i]);
	}
	printf("CEPHEUS GPU: gpucc 0x01120 gmu_clk_src cmd/cfg  = %08x / %08x  (cmd bit31 = raiz apagada)\n", gpu_rd(gpu_cc, 0x1120u),
	    gpu_rd(gpu_cc, 0x1124u));
	printf("CEPHEUS GPU: gpucc 0x00100 pll1 mode / l_val    = %08x / %08x\n", gpu_rd(gpu_cc, 0x100u), gpu_rd(gpu_cc, 0x104u));
}

/*
 * G1. Order and values follow Linux: the gcc_gpu_gpll0 votes, gpu_cx_gdsc (gdsc.c), gpu_cc_gmu_clk_src at 200 MHz from
 * GPLL0_DIV ("a known rate to bring up the GMU", a6xx_gmu_resume), then the branches ahb, cxo and cx_gmu. A failed step
 * stops the sequence and leaves things as they are (a reboot puts everything back).
 */
static const uint32_t gpu_cc_wr_ok[] = { 0x106cu, 0x1078u, 0x1098u, 0x109cu, 0x1120u, 0x1124u };

static bool
gpu_wr_cc(uint32_t off, uint32_t val)
{
	for (unsigned i = 0; i < sizeof(gpu_cc_wr_ok) / sizeof(gpu_cc_wr_ok[0]); ++i) {
		if (gpu_cc_wr_ok[i] == off) {
			*(volatile uint32_t *)(gpu_cc + off) = val;
			__asm__ volatile ("dsb sy" ::: "memory");
			return true;
		}
	}
	printf("CEPHEUS GPU: escritura rechazada: gpucc %#07x no esta en la lista\n", off);
	return false;
}

static bool
gpu_wr_gcc(uint32_t off, uint32_t val)
{
	if (off != 0x52004u && off != 0x71154u) {
		printf("CEPHEUS GPU: escritura rechazada: gcc %#07x no esta en la lista\n", off);
		return false;
	}
	*(volatile uint32_t *)(gpu_gcc + off) = val;
	__asm__ volatile ("dsb sy" ::: "memory");
	return true;
}

/* Wait up to us microseconds for (register & mask) == want. */
static bool
gpu_poll(vm_offset_t base, uint32_t off, uint32_t mask, uint32_t want, unsigned us)
{
	for (unsigned i = 0; i < us; ++i) {
		if ((gpu_rd(base, off) & mask) == want) {
			return true;
		}
		delay(1);
	}
	return (gpu_rd(base, off) & mask) == want;
}

/* True when the GMU registers can be read: cx_gdsc powered and the ahb and cx_gmu clocks running. */
static bool
gpu_gmu_readable(void)
{
	return gpu_cc_readable() && (gpu_rd(gpu_cc, 0x1540u) & GPU_GDSC_PWR_ON) && !(gpu_rd(gpu_cc, 0x1098u) & GPU_CBCR_OFF) &&
	       !(gpu_rd(gpu_cc, 0x1078u) & GPU_CBCR_OFF);
}

static bool
gpu_step_votes(void)
{
	uint32_t before = gpu_rd(gpu_gcc, 0x52004u);
	if (!gpu_wr_gcc(0x52004u, before | (1u << 15) | (1u << 16))) {
		return false;
	}
	delay(10);
	uint32_t after = gpu_rd(gpu_gcc, 0x52004u);
	printf("CEPHEUS GPU:   gcc 0x52004 %08x -> %08x\n", before, after);
	return ((after >> 15) & 3u) == 3u;
}

static bool
gpu_step_cx(void)
{
	uint32_t g = gpu_rd(gpu_cc, 0x106cu);
	/* the wait values Linux programs at probe: EN_REST 2, EN_FEW 8, CLK_DIS 2 */
	g = (g & ~((0xfu << 20) | (0xfu << 16) | (0xfu << 12))) | (2u << 20) | (8u << 16) | (2u << 12);
	if (!gpu_wr_cc(0x106cu, g)) {
		return false;
	}
	g &= ~GPU_GDSC_SWCOL;                       /* power on */
	if (!gpu_wr_cc(0x106cu, g)) {
		return false;
	}
	delay(1);
	bool on = gpu_poll(gpu_cc, 0x1540u, GPU_GDSC_PWR_ON, GPU_GDSC_PWR_ON, 2000);
	printf("CEPHEUS GPU:   cx_gdsc 0x106c = %08x, hw_ctrl 0x1540 = %08x\n", gpu_rd(gpu_cc, 0x106cu), gpu_rd(gpu_cc, 0x1540u));
	if (!on) {
		return false;
	}
	g |= (1u << 14) | (1u << 13);               /* RETAIN_MEM | RETAIN_PERIPH, as gdsc_force_mem_on */
	if (!gpu_wr_cc(0x106cu, g)) {
		return false;
	}
	delay(1);
	return true;
}

static bool
gpu_step_gmu_rcg(void)
{
	/* source GPLL0_DIV (6), divider 1.5 (hid_div = 2 * 1.5 - 1 = 2) */
	uint32_t cfg = (gpu_rd(gpu_cc, 0x1124u) & ~0x71fu) | (6u << 8) | 2u;
	if (!gpu_wr_cc(0x1124u, cfg) || !gpu_wr_cc(0x1120u, gpu_rd(gpu_cc, 0x1120u) | 1u)) {
		return false;
	}
	bool done = gpu_poll(gpu_cc, 0x1120u, 1u, 0, 500);
	printf("CEPHEUS GPU:   gmu_clk_src cfg 0x1124 = %08x, cmd 0x1120 = %08x\n", gpu_rd(gpu_cc, 0x1124u), gpu_rd(gpu_cc, 0x1120u));
	return done;
}

static bool
gpu_branch_on(uint32_t off, bool poll)
{
	if (!gpu_wr_cc(off, gpu_rd(gpu_cc, off) | GPU_CBCR_EN)) {
		return false;
	}
	bool ok = true;
	if (poll) {
		ok = gpu_poll(gpu_cc, off, GPU_CBCR_OFF, 0, 1000);
	} else {
		delay(10);
	}
	printf("CEPHEUS GPU:   gpucc %#07x = %08x\n", off, gpu_rd(gpu_cc, off));
	return ok;
}

static bool gpu_step_ahb(void) { return gpu_branch_on(0x1078u, false); }
static bool gpu_step_cxo(void) { return gpu_branch_on(0x109cu, true); }
static bool gpu_step_cx_gmu(void) { return gpu_branch_on(0x1098u, true); }

static bool
gpu_run(unsigned n, const char *what, bool (*fn)(void))
{
	printf("CEPHEUS GPU: G1 paso %u: %s\n", n, what);
	bool ok = fn();
	printf("CEPHEUS GPU: G1 paso %u: %s\n", n, ok ? "ok" : "FALLO, se detiene la secuencia");
	return ok;
}

static void
gpu_gmu_line(const char *name, uint32_t pa)
{
	printf("CEPHEUS GPU: gmu %#09x %-22s = %08x\n", pa, name, gpu_rd(gpu_gmu, pa - GPU_GMU_PA));
}

static bool
gpu_g1(void)
{
	if (!gpu_cc_readable()) {
		printf("CEPHEUS GPU: G1 rechazado: gcc_gpu_cfg_ahb_clk esta apagado\n");
		return false;
	}
	printf("CEPHEUS GPU: === G1: dominio CX y relojes del GMU ===\n");
	if (!gpu_run(1, "votos de GPLL0 para la gpu", gpu_step_votes) || !gpu_run(2, "dominio cx_gdsc", gpu_step_cx) ||
	    !gpu_run(3, "gmu_clk_src a 200 MHz", gpu_step_gmu_rcg) || !gpu_run(4, "gpu_cc_ahb_clk", gpu_step_ahb) ||
	    !gpu_run(5, "gpu_cc_cxo_clk", gpu_step_cxo) || !gpu_run(6, "gpu_cc_cx_gmu_clk", gpu_step_cx_gmu)) {
		return false;
	}
	if (!gpu_gmu_readable()) {
		printf("CEPHEUS GPU: G1: los registros del GMU siguen sin ser legibles\n");
		return false;
	}
	printf("CEPHEUS GPU: === G1: registros del GMU (ya legibles) ===\n");
	gpu_gmu_line("cm3_sysreset", 0x2c7e000u);
	gpu_gmu_line("cm3_boot_config", 0x2c7e004u);
	gpu_gmu_line("cm3_fw_init_result", 0x2c7e070u);
	gpu_gmu_line("cm3_cfg", 0x2c7e0b4u);
	printf("CEPHEUS GPU: === G1 superada ===\n");
	return true;
}

/*
 * G2a: read only inventory of the GPU SMMU, in steps so that a protected register shows where it is (the log names what
 * is about to be read before reading it). Field positions come from Linux arm-smmu.h; the context banks start at page
 * (1 << (NUMPAGENDXB + 1)) of the SMMU, global registers 0 and 1 are pages 0 and 1.
 */
struct gpu_smmu_geo {
	unsigned numsmrg, numcb, pgshift, numpage;
};

static uint32_t
gpu_srd(uint32_t off)
{
	return gpu_rd(gpu_smmu, off);
}

static bool
gpu_smmu_ok(void)
{
	if (!gpu_gmu_readable()) {
		printf("CEPHEUS GPU: smmu: el dominio CX esta apagado (ejecuta g g1 antes)\n");
		return false;
	}
	return true;
}

static bool
gpu_smmu_geo(struct gpu_smmu_geo *g)
{
	uint32_t id0 = gpu_srd(0x20u), id1 = gpu_srd(0x24u);
	if (id0 == 0 || id0 == 0xffffffffu || id1 == 0 || id1 == 0xffffffffu) {
		printf("CEPHEUS GPU: smmu: IDR0 = %08x, IDR1 = %08x no son validos: no se sigue\n", id0, id1);
		return false;
	}
	g->numsmrg = id0 & 0xffu;
	g->numcb = id1 & 0xffu;
	g->pgshift = (id1 & (1u << 31)) ? 16u : 12u;
	g->numpage = 1u << (((id1 >> 28) & 7u) + 1);
	return true;
}

static void
gpu_smmu_global(void)
{
	static const unsigned bits[8] = { 32, 36, 40, 42, 44, 48, 48, 48 };
	struct gpu_smmu_geo g;
	if (!gpu_smmu_ok()) {
		return;
	}
	printf("CEPHEUS GPU: === G2a: SMMU de la GPU (0x2ca0000), registros globales ===\n");
	printf("CEPHEUS GPU: smmu: leyendo IDR0 (0x20)\n");
	if (!gpu_smmu_geo(&g)) {
		return;
	}
	uint32_t id0 = gpu_srd(0x20u), id1 = gpu_srd(0x24u), id2 = gpu_srd(0x28u), id7 = gpu_srd(0x3cu);
	printf("CEPHEUS GPU: smmu IDR0 = %08x  NUMSMRG=%u S1TS=%u S2TS=%u NTS=%u SMS=%u CTTW=%u\n", id0, g.numsmrg, (id0 >> 30) & 1u,
	    (id0 >> 29) & 1u, (id0 >> 28) & 1u, (id0 >> 27) & 1u, (id0 >> 14) & 1u);
	printf("CEPHEUS GPU: smmu IDR1 = %08x  NUMCB=%u paginas de %u KiB, NUMPAGENDXB=%u (bancos desde la pagina %u)\n", id1, g.numcb,
	    1u << (g.pgshift - 10), (id1 >> 28) & 7u, g.numpage);
	printf("CEPHEUS GPU: smmu IDR2 = %08x  IAS=%u bits OAS=%u bits PTFS 4K=%u 16K=%u 64K=%u\n", id2, bits[id2 & 7u], bits[(id2 >> 4) & 7u],
	    (id2 >> 12) & 1u, (id2 >> 13) & 1u, (id2 >> 14) & 1u);
	printf("CEPHEUS GPU: smmu IDR7 = %08x  version %u.%u\n", id7, (id7 >> 4) & 0xfu, id7 & 0xfu);
	printf("CEPHEUS GPU: smmu sCR0 = %08x  sACR = %08x  sGFSR = %08x  sGFSYNR0 = %08x\n", gpu_srd(0x0u), gpu_srd(0x10u), gpu_srd(0x48u),
	    gpu_srd(0x50u));
	printf("CEPHEUS GPU: smmu: siguiente paso: g smmu map (SMR y S2CR), luego g smmu cb 0, 1, 2...\n");
}

static void
gpu_smmu_map(void)
{
	struct gpu_smmu_geo g;
	if (!gpu_smmu_ok() || !gpu_smmu_geo(&g)) {
		return;
	}
	unsigned n = g.numsmrg > 48 ? 48 : g.numsmrg;
	printf("CEPHEUS GPU: === smmu: %u grupos de stream (se muestran %u): smr / s2cr ===\n", g.numsmrg, n);
	for (unsigned i = 0; i < n; i += 2) {
		if (i + 1 < n) {
			printf("CEPHEUS GPU: smr[%02u]=%08x s2cr=%08x | smr[%02u]=%08x s2cr=%08x\n", i, gpu_srd(0x800u + 4 * i), gpu_srd(0xc00u + 4 * i),
			    i + 1, gpu_srd(0x800u + 4 * (i + 1)), gpu_srd(0xc00u + 4 * (i + 1)));
		} else {
			printf("CEPHEUS GPU: smr[%02u]=%08x s2cr=%08x\n", i, gpu_srd(0x800u + 4 * i), gpu_srd(0xc00u + 4 * i));
		}
	}
}

static void
gpu_smmu_cb(const char *args)
{
	struct gpu_smmu_geo g;
	uint32_t n;
	if (!gpu_smmu_ok()) {
		return;
	}
	while (*args == ' ') {
		++args;
	}
	if (!gpu_hex(args, &n)) {
		printf("CEPHEUS GPU: smmu cb: indica el numero del banco (por ejemplo: g smmu cb 0)\n");
		return;
	}
	if (!gpu_smmu_geo(&g)) {
		return;
	}
	uint32_t cb = (g.numpage + n) << g.pgshift, gr1 = 1u << g.pgshift;
	if (n >= g.numcb || cb + 0x5cu > GPU_SMMU_SIZE || gr1 + 0x800u + 4 * n + 4 > GPU_SMMU_SIZE) {
		printf("CEPHEUS GPU: smmu cb %u: no existe (NUMCB=%u) o cae fuera de la ventana\n", n, g.numcb);
		return;
	}
	printf("CEPHEUS GPU: smmu: leyendo el banco %u (pagina %#x, GR1 %#x)\n", n, cb, gr1);
	printf("CEPHEUS GPU: cb%u CBAR = %08x  CBA2R = %08x\n", n, gpu_srd(gr1 + 4 * n), gpu_srd(gr1 + 0x800u + 4 * n));
	printf("CEPHEUS GPU: cb%u SCTLR = %08x  TCR = %08x  TCR2 = %08x  TTBR0 = %08x_%08x  MAIR0 = %08x  FSR = %08x\n", n, gpu_srd(cb),
	    gpu_srd(cb + 0x30u), gpu_srd(cb + 0x10u), gpu_srd(cb + 0x24u), gpu_srd(cb + 0x20u), gpu_srd(cb + 0x38u), gpu_srd(cb + 0x58u));
}

/*
 * G2b-0: does the SMMU take writes? Only neutral values, only in stream group 0 and context bank 1 (both unused: the
 * bank must be off, SCTLR.M = 0, and the SMR invalid), and each write is read back. The registers come from a closed
 * list. Zeros for the bank (a bank that is off keeps garbage after the CX domain is powered, and Linux rewrites all of it
 * at reset), a FAULT type for S2CR, an invalid SMR and a write-one-to-clear of FSR: what arm_smmu_device_reset() writes.
 */
#define GPU_SMMU_CB1    0x9000u
#define GPU_SMMU_NSMRG  6u                  /* NUMSMRG of this SMMU, read by g smmu */

static bool
gpu_smmu_wr_ok(uint32_t off)
{
	static const uint32_t cb1[] = { 0x00u, 0x10u, 0x20u, 0x24u, 0x30u, 0x38u, 0x58u };
	if (off & 3u) {
		return false;
	}
	if ((off >= 0x800u && off < 0x800u + 4 * GPU_SMMU_NSMRG) || (off >= 0xc00u && off < 0xc00u + 4 * GPU_SMMU_NSMRG)) {
		return true;                        /* SMR[n] and S2CR[n] */
	}
	for (unsigned i = 0; i < sizeof(cb1) / sizeof(cb1[0]); ++i) {
		if (off == GPU_SMMU_CB1 + cb1[i]) {
			return true;
		}
	}
	return false;
}

static bool
gpu_wr_smmu(uint32_t off, uint32_t val)
{
	if (!gpu_smmu_wr_ok(off)) {
		printf("CEPHEUS GPU: escritura rechazada: smmu %#06x no esta en la lista\n", off);
		return false;
	}
	*(volatile uint32_t *)(gpu_smmu + off) = val;
	__asm__ volatile ("dsb sy" ::: "memory");
	return true;
}

/* Write val, read back, and say whether the register changed and whether it holds what was expected (under mask). */
static bool
gpu_smmu_wstep(const char *name, uint32_t off, uint32_t val, uint32_t expect, uint32_t mask, unsigned *changed)
{
	uint32_t before = gpu_srd(off);
	if (!gpu_wr_smmu(off, val)) {
		return false;
	}
	uint32_t after = gpu_srd(off);
	bool ok = (after & mask) == (expect & mask);
	if (after != before) {
		++*changed;
	}
	printf("CEPHEUS GPU:   %-10s %#06x: %08x -> %08x (escrito %08x, se esperaba %08x): %s\n", name, off, before, after, val, expect,
	    ok ? "ok" : "NO COINCIDE");
	return ok;
}

static void
gpu_smmu_wtest(void)
{
	struct gpu_smmu_geo g;
	unsigned changed = 0, good = 0, total = 0;
	if (!gpu_smmu_ok() || !gpu_smmu_geo(&g)) {
		return;
	}
	if (((g.numpage + 1) << g.pgshift) != GPU_SMMU_CB1 || g.numcb < 2) {
		printf("CEPHEUS GPU: wtest rechazado: el banco 1 no esta donde se esperaba (pagina %#x, NUMCB=%u)\n",
		    (g.numpage + 1) << g.pgshift, g.numcb);
		return;
	}
	if ((gpu_srd(GPU_SMMU_CB1) & 1u) || (gpu_srd(0x800u) & (1u << 31))) {
		printf("CEPHEUS GPU: wtest rechazado: el banco 1 esta habilitado o el SMR 0 es valido (estan en uso)\n");
		return;
	}
	printf("CEPHEUS GPU: === G2b-0: prueba de escritura en la SMMU (grupo 0, banco 1) ===\n");
#define WSTEP(name, off, val, expect, mask) (++total, good += gpu_smmu_wstep(name, off, val, expect, mask, &changed))
	WSTEP("S2CR[0]", 0xc00u, 0x00020000u, 0x00020000u, 0x000300ffu);                 /* TYPE = FAULT, CBNDX = 0 */
	WSTEP("SMR[0]", 0x800u, 0x00000000u, 0x00000000u, 0xffffffffu);                  /* invalid */
	WSTEP("cb1 SCTLR", GPU_SMMU_CB1 + 0x00u, 0x00000000u, 0x00000000u, 0xffffffffu);
	WSTEP("cb1 TTBR0lo", GPU_SMMU_CB1 + 0x20u, 0x00000000u, 0x00000000u, 0xffffffffu);
	WSTEP("cb1 TTBR0hi", GPU_SMMU_CB1 + 0x24u, 0x00000000u, 0x00000000u, 0xffffffffu);
	WSTEP("cb1 TCR", GPU_SMMU_CB1 + 0x30u, 0x00000000u, 0x00000000u, 0xffffffffu);
	WSTEP("cb1 TCR2", GPU_SMMU_CB1 + 0x10u, 0x00000000u, 0x00000000u, 0xffffffffu);
	WSTEP("cb1 MAIR0", GPU_SMMU_CB1 + 0x38u, 0x00000000u, 0x00000000u, 0xffffffffu);
	WSTEP("cb1 FSR", GPU_SMMU_CB1 + 0x58u, 0xffffffffu, 0x00000000u, 0xffffffffu);   /* write one to clear */
#undef WSTEP
	if (good == total) {
		printf("CEPHEUS GPU: === G2b-0 superada: la SMMU acepta escrituras (%u de %u registros cambiaron) ===\n", changed, total);
	} else if (changed == 0) {
		printf("CEPHEUS GPU: === G2b-0: las escrituras se IGNORAN (ningun registro cambio): la SMMU esta protegida ===\n");
	} else {
		printf("CEPHEUS GPU: === G2b-0 parcial: %u de %u coinciden, %u cambiaron ===\n", good, total, changed);
	}
}

/*
 * G2b-1: which stream groups take writes? G2b-0 showed that S2CR[0] ignores a write, and left SMR[0] untested (it held
 * zero and zero was written). For each group: a value that differs from the current one (an SMR with VALID = 0, so that it
 * can never match traffic, and an S2CR of type FAULT with another bank), read back, and then the original is written
 * back. A register is taken as writable if it changed. Refuses to run unless the six SMRs are all invalid.
 */
static void
gpu_smmu_gtest(bool valid)
{
	struct gpu_smmu_geo g;
	unsigned smr_w = 0, s2cr_w = 0, both = 0;
	if (!gpu_smmu_ok() || !gpu_smmu_geo(&g)) {
		return;
	}
	if (g.numsmrg != GPU_SMMU_NSMRG) {
		printf("CEPHEUS GPU: gtest rechazado: NUMSMRG = %u y se esperaban %u\n", g.numsmrg, GPU_SMMU_NSMRG);
		return;
	}
	for (unsigned n = 0; n < GPU_SMMU_NSMRG; ++n) {
		if (gpu_srd(0x800u + 4 * n) & (1u << 31)) {
			printf("CEPHEUS GPU: gtest rechazado: el SMR %u es valido (hay un stream asignado)\n", n);
			return;
		}
	}
	printf("CEPHEUS GPU: === G2b-1: prueba de escritura en los %u grupos de stream (SMR %s) ===\n", GPU_SMMU_NSMRG,
	    valid ? "VALIDO" : "invalido");
	for (unsigned n = 0; n < GPU_SMMU_NSMRG; ++n) {
		uint32_t so = 0x800u + 4 * n, co = 0xc00u + 4 * n;
		uint32_t smr0 = gpu_srd(so), s2cr0 = gpu_srd(co);
		printf("CEPHEUS GPU: grupo %u: probando (SMR %08x, S2CR %08x)\n", n, smr0, s2cr0);
		gpu_wr_smmu(so, valid ? 0x84000005u : 0x04000005u); /* VALID = 1 or 0, MASK = 0x400, ID = 5 */
		uint32_t smr1 = gpu_srd(so);
		gpu_wr_smmu(co, 0x00020001u);                       /* TYPE = FAULT, CBNDX = 1 */
		uint32_t s2cr1 = gpu_srd(co);
		gpu_wr_smmu(co, s2cr0);                             /* put back what was there: S2CR first, while the SMR may */
		gpu_wr_smmu(so, smr0);                              /* still be valid, then the SMR */
		bool sw = smr1 != smr0, cw = s2cr1 != s2cr0;
		smr_w += sw;
		s2cr_w += cw;
		both += sw && cw;
		printf("CEPHEUS GPU:   SMR %08x -> %08x (%s) | S2CR %08x -> %08x (%s) | restaurado: SMR %08x S2CR %08x\n", smr0, smr1,
		    sw ? "ACEPTA" : "ignora", s2cr0, s2cr1, cw ? "ACEPTA" : "ignora", gpu_srd(so), gpu_srd(co));
		if (valid && !(smr1 & (1u << 31))) {
			printf("CEPHEUS GPU:   (el SMR no conservo el bit de validez: esta variante no se probo de verdad en este grupo)\n");
		}
	}
	printf("CEPHEUS GPU: === G2b-1: SMR acepta escrituras en %u de %u grupos, S2CR en %u de %u, los dos en %u ===\n", smr_w,
	    GPU_SMMU_NSMRG, s2cr_w, GPU_SMMU_NSMRG, both);
}

/*
 * G2b-2: the "mem" clock of the SMMU. The device tree lists three clocks for it (iface, mem, mem_iface) and Linux enables
 * all of them before any register access. iface (gcc_gpu_cfg_ahb_clk) and mem_iface (gcc_gpu_memnoc_gfx_clk) are already
 * running; mem (gcc_ddrss_gpu_axi_clk, CBCR at 0x71154) was off. Its halt status is polled like in Linux.
 */
static void
gpu_smmu_clk(void)
{
	if (!gpu_smmu_ok()) {
		return;
	}
	uint32_t before = gpu_rd(gpu_gcc, 0x71154u);
	if (!gpu_wr_gcc(0x71154u, before | GPU_CBCR_EN)) {
		return;
	}
	bool on = gpu_poll(gpu_gcc, 0x71154u, GPU_CBCR_OFF, 0, 1000);
	printf("CEPHEUS GPU: gcc 0x71154 gcc_ddrss_gpu_axi_clk: %08x -> %08x: %s\n", before, gpu_rd(gpu_gcc, 0x71154u),
	    on ? "EN MARCHA" : "SIGUE DETENIDO (clk_off=1)");
}

static void
gpu_smmu_cmd(const char *a)
{
	while (*a == ' ') {
		++a;
	}
	if (*a == 0) {
		gpu_smmu_global();
	} else if (!strncmp(a, "map", 3) && (a[3] == 0 || a[3] == ' ')) {
		gpu_smmu_map();
	} else if (!strncmp(a, "cb", 2) && (a[2] == 0 || a[2] == ' ')) {
		gpu_smmu_cb(a + 2);
	} else if (!strncmp(a, "wtest", 5) && (a[5] == 0 || a[5] == ' ')) {
		gpu_smmu_wtest();
	} else if (!strncmp(a, "gtest", 5) && (a[5] == 0 || a[5] == ' ')) {
		const char *o = a + 5;
		while (*o == ' ') {
			++o;
		}
		gpu_smmu_gtest(!strncmp(o, "valid", 5));
	} else if (!strncmp(a, "clk", 3) && (a[3] == 0 || a[3] == ' ')) {
		gpu_smmu_clk();
	} else {
		printf("CEPHEUS GPU: smmu: g smmu | g smmu map | g smmu cb N | g smmu wtest | g smmu gtest [valid] | g smmu clk\n");
	}
}

/* Which window an address belongs to: 1 = GCC, 2 = gpucc, 3 = GMU, 4 = SMMU, GPU_WIN_G3 + n = gpu_g3[n], 0 = none. */
static int
gpu_window(uint32_t a)
{
	if (a + 4 < a) {                        /* the last word: a + 4 wraps to 0 and would pass the checks below */
		return 0;
	}
	if (a >= GPU_GCC_PA && a + 4 <= GPU_GCC_PA + GPU_GCC_SIZE) {
		return 1;
	}
	if (a >= GPU_CC_PA && a + 4 <= GPU_CC_PA + GPU_CC_SIZE) {
		return 2;
	}
	if (a >= GPU_GMU_PA && a + 4 <= GPU_GMU_PA + GPU_GMU_SIZE) {
		return 3;
	}
	if (a >= GPU_SMMU_PA && a + 4 <= GPU_SMMU_PA + GPU_SMMU_SIZE) {
		return 4;
	}
	for (int i = 0; i < G3_COUNT; ++i) {
		if (a >= gpu_g3[i].pa && a - gpu_g3[i].pa <= gpu_g3[i].size - 4) {
			return GPU_WIN_G3 + i;
		}
	}
	return 0;
}

static volatile uint32_t *gpu_ptr(uint32_t a, bool write, bool rmw, uint32_t mask);

static void
gpu_read(const char *args)
{
	uint32_t addr, n = 1;
	char tok[12];
	unsigned t = 0;
	while (*args == ' ') {
		++args;
	}
	while (*args && *args != ' ' && t + 1 < sizeof(tok)) {
		tok[t++] = *args++;
	}
	tok[t] = 0;
	if (!gpu_hex(tok, &addr) || (addr & 3u)) {
		printf("CEPHEUS GPU: r: direccion en hex y alineada a 4 (por ejemplo: g r 2c90000 4)\n");
		return;
	}
	while (*args == ' ') {
		++args;
	}
	if (*args && (!gpu_hex(args, &n) || n < 1 || n > 16)) {
		printf("CEPHEUS GPU: r: N debe ser de 1 a 16\n");
		return;
	}
	for (uint32_t i = 0; i < n; ++i) {
		uint32_t a = addr + 4 * i;
		volatile uint32_t *p = gpu_ptr(a, false, false, 0);     /* says why if it may not be read */
		if (!p) {
			return;
		}
		uint32_t v = *p;
		__asm__ volatile ("dmb oshld" ::: "memory");
		printf("CEPHEUS GPU: r %#09x = %08x\n", a, v);
	}
}

/*
 * G2c: guarded read/write console.
 */
struct gpu_gcc_wm {
	uint32_t off, mask;
};

static const struct gpu_gcc_wm gpu_gcc_wm_ok[] = {
	{ 0x52004u, (1u << 15) | (1u << 16) },  /* votes of the GPU to GPLL0 */
	{ 0x7100cu, 0x3u },                     /* gcc_gpu_memnoc_gfx_clk: enable and hardware control */
	{ 0x71018u, 0x3u },                     /* gcc_gpu_snoc_dvm_gfx_clk */
	{ 0x71154u, 0x3u },                     /* gcc_ddrss_gpu_axi_clk */
	{ 0x8c010u, 0x3u },                     /* gcc_gpu_iref_clk */
};

/*
 * Up to n hex words separated by spaces. Returns how many were read, or -1 if any token is not a hex word or if there are
 * more than n words: a word is never dropped in silence (a load of firmware shifted by one word would not warn).
 */
static int
gpu_words(const char *s, uint32_t *v, unsigned n)
{
	unsigned k = 0;
	for (;;) {
		char tok[12];
		unsigned t = 0;
		uint32_t w;
		while (*s == ' ') {
			++s;
		}
		if (*s == 0) {
			return (int)k;
		}
		while (*s && *s != ' ' && t + 1 < sizeof(tok)) {
			tok[t++] = *s++;
		}
		tok[t] = 0;
		if ((*s && *s != ' ') || !gpu_hex(tok, &w) || k >= n) {
			return -1;
		}
		v[k++] = w;
	}
}

/* "name" or "name args" -> the text after the name; NULL if the line is another command. */
static const char *
gpu_cmd(const char *line, const char *name)
{
	size_t n = strlen(name);
	if (strncmp(line, name, n) != 0 || (line[n] != 0 && line[n] != ' ')) {
		return NULL;
	}
	return line + n;
}

/* PDC registers that Linux writes for the A640 (a6xx_gmu_rpmh_init), as byte offsets. */
static bool
gpu_pdc_wr_ok(int n, uint32_t off)
{
	if (n == G3_PDCSEQ) {
		return off <= 0x10u;                    /* SEQ_MEM_0, 5 words */
	}
	return n == G3_PDC && (off == 0x4500u || off == 0x4520u ||      /* ENABLE_PDC, SEQ_START_ADDR */
	       (off >= 0x55c8u && off <= 0x55fcu) ||                    /* TCS1: control and three commands */
	       (off >= 0x5758u && off <= 0x578cu));                     /* TCS3: the same */
}

/*
 * GPU registers that may be written, as word offsets: those that hw_init and a6xx_flush of Linux write for the A640 to start the
 * CP. RBBM_SECVID_TRUST_CNTL (0xf400) is left out on purpose: before the zap shader runs, writing it is a security violation.
 */
static bool
gpu_core_wr_ok(uint32_t off)
{
	static const struct { uint16_t first, last; } ok[] = {
		{ 0x0011, 0x0011 }, { 0x0016, 0x0016 }, { 0x001f, 0x001f },     /* RBBM: GBIF QoS, GBIF halt, hang detection */
		{ 0x0037, 0x0038 }, { 0x0043, 0x0043 },                         /* RBBM_INT_CLEAR_CMD, RBBM_INT_0_MASK, RBBM_SW_RESET_CMD */
		{ 0x0800, 0x0802 }, { 0x0807, 0x0808 }, { 0x0830, 0x0831 },     /* CP_RB_BASE, _CNTL, _WPTR, CP_SQE_CNTL, _INSTR_BASE */
		{ 0x0842, 0x0842 }, { 0x084f, 0x086f }, { 0x08c1, 0x08c3 }, { 0x098d, 0x098d },     /* CP: address mode, PROTECT, ROQ and pool sizes, AHB */
		{ 0x0c01, 0x0c01 }, { 0x0e00, 0x0e00 }, { 0x0e05, 0x0e0e }, { 0x0e17, 0x0e19 },         /* VSC, UCHE */
		{ 0x3c03, 0x3c06 }, { 0x3c45, 0x3c45 },                         /* GBIF_QSB_SIDE0..3, GBIF_HALT */
		{ 0x8601, 0x8601 }, { 0x8e05, 0x8e05 }, { 0x9601, 0x9601 }, { 0x9e00, 0x9e01 },         /* GRAS, RB, VPC, PC */
		{ 0xa601, 0xa601 }, { 0xae01, 0xae01 }, { 0xb601, 0xb601 }, { 0xbe05, 0xbe05 },         /* VFD, SP, TPL1, HLSQ */
		{ 0xf800, 0xf803 }, { 0xf810, 0xf810 },                         /* RBBM_SECVID_TSB: no trusted range */
	};
	for (unsigned i = 0; i < sizeof(ok) / sizeof(ok[0]); ++i) {
		if (off / 4 >= ok[i].first && off / 4 <= ok[i].last) {
			return true;
		}
	}
	return false;
}

/* May word a of gpu_g3[n] be accessed now? Maps the window the first time. */
static bool
gpu_g3_ok(int n, uint32_t a, bool write)
{
	uint32_t off = a - gpu_g3[n].pa;
	if (write && !(n == G3_CORE ? gpu_core_wr_ok(off) : gpu_pdc_wr_ok(n, off))) {
		printf("CEPHEUS GPU: %#09x: esa direccion es de solo lectura\n", a);
		return false;
	}
	if (n == G3_CORE) {
		if (!gpu_gmu_readable()) {
			printf("CEPHEUS GPU: %#09x: la GPU necesita el dominio CX (ejecuta g g1 antes)\n", a);
			return false;
		}
		/* a6xx_gmu_gx_is_on, plus the GDSC: before the GMU runs, a zero in the first register proves nothing */
		uint32_t st = gpu_rd(gpu_gmu, 0x2c7e340u - GPU_GMU_PA), gx = gpu_rd(gpu_cc, 0x100cu);
		if ((st & 0xc0u) || !(gx & GPU_GDSC_PWR_ON)) {
			printf("CEPHEUS GPU: %#09x: el dominio GX esta apagado (pwr_clk_status = %08x, gx_gdsc = %08x)\n", a, st, gx);
			return false;
		}
	}
	if (n == G3_CMDDB) {
		for (uint32_t o = 0; o < GPU_CMDDB_SIZE; o += 0x1000u) {
			if (pmap_valid_page((ppnum_t)atop(GPU_CMDDB_PA + o))) {
				printf("CEPHEUS GPU: %#09x: XNU usa esa RAM como suya: ya no contiene la cmd-db\n", a);
				return false;
			}
		}
	}
	if (!gpu_g3[n].va) {
		gpu_g3[n].va = ml_io_map(gpu_g3[n].pa, gpu_g3[n].size);
	}
	return gpu_g3[n].va != 0;
}

/* The word at address a if it may be accessed that way, else NULL after saying why. */
static volatile uint32_t *
gpu_ptr(uint32_t a, bool write, bool rmw, uint32_t mask)
{
	int w = gpu_window(a);
	if ((a & 3u) || w == 0) {
		printf("CEPHEUS GPU: %#09x: direccion no alineada o fuera de las ventanas\n", a);
		return NULL;
	}
	if (w == 2 && !gpu_cc_readable()) {
		printf("CEPHEUS GPU: %#09x: gpucc no se puede acceder ahora (gcc_gpu_cfg_ahb_clk apagado)\n", a);
		return NULL;
	}
	if ((w == 3 || w == 4) && !gpu_gmu_readable()) {
		printf("CEPHEUS GPU: %#09x: el GMU y la SMMU necesitan el dominio CX (ejecuta g g1 antes)\n", a);
		return NULL;
	}
	if (w >= GPU_WIN_G3) {
		int n = w - GPU_WIN_G3;
		return gpu_g3_ok(n, a, write) ? (volatile uint32_t *)(gpu_g3[n].va + (a - gpu_g3[n].pa)) : NULL;
	}
	switch (w) {
	case 1: {
		uint32_t off = a - GPU_GCC_PA;
		if (!write) {
			return (volatile uint32_t *)(gpu_gcc + off);
		}
		if (!rmw) {
			printf("CEPHEUS GPU: %#09x: en el GCC solo se escribe con wm (con mascara)\n", a);
			return NULL;
		}
		for (unsigned i = 0; i < sizeof(gpu_gcc_wm_ok) / sizeof(gpu_gcc_wm_ok[0]); ++i) {
			if (gpu_gcc_wm_ok[i].off == off) {
				if (mask & ~gpu_gcc_wm_ok[i].mask) {
					printf("CEPHEUS GPU: %#09x: la mascara %08x toca bits no permitidos (solo %08x)\n", a, mask, gpu_gcc_wm_ok[i].mask);
					return NULL;
				}
				return (volatile uint32_t *)(gpu_gcc + off);
			}
		}
		printf("CEPHEUS GPU: %#09x: ese registro del GCC no esta en la lista\n", a);
		return NULL;
	}
	case 2:
		return (volatile uint32_t *)(gpu_cc + (a - GPU_CC_PA));
	case 3:
		return (volatile uint32_t *)(gpu_gmu + (a - GPU_GMU_PA));
	default:
		return (volatile uint32_t *)(gpu_smmu + (a - GPU_SMMU_PA));
	}
}

static void
gpu_cmd_w(const char *args, bool quiet)
{
	uint32_t v[9];
	int r = gpu_words(args, v, quiet ? 9 : 2);
	if (r < 2 || (!quiet && r != 2)) {
		printf("CEPHEUS GPU: uso: g w ADDR VAL | g wq ADDR V0 [V1..V7]  (hex, sin palabras de mas)\n");
		return;
	}
	unsigned n = (unsigned)r;
	for (unsigned i = 0; i + 1 < n; ++i) {      /* every address is checked before the first write */
		if (!gpu_ptr(v[0] + 4 * i, true, false, 0xffffffffu)) {
			return;
		}
	}
	for (unsigned i = 0; i + 1 < n; ++i) {
		volatile uint32_t *p = gpu_ptr(v[0] + 4 * i, true, false, 0xffffffffu);
		uint32_t before = quiet ? 0 : *p;
		*p = v[1 + i];
		__asm__ volatile ("dsb sy" ::: "memory");
		if (!quiet) {
			printf("CEPHEUS GPU: w %#09x: %08x -> %08x (escrito %08x)\n", v[0], before, *p, v[1]);
		}
	}
}

static void
gpu_cmd_wm(const char *args)
{
	uint32_t v[3];
	if (gpu_words(args, v, 3) != 3) {
		printf("CEPHEUS GPU: uso: g wm ADDR MASK VAL  (hex, sin palabras de mas)\n");
		return;
	}
	volatile uint32_t *p = gpu_ptr(v[0], true, true, v[1]);
	if (!p) {
		return;
	}
	uint32_t before = *p, now = (before & ~v[1]) | (v[2] & v[1]);
	*p = now;
	__asm__ volatile ("dsb sy" ::: "memory");
	printf("CEPHEUS GPU: wm %#09x: %08x -> %08x (mascara %08x, valor %08x)\n", v[0], before, *p, v[1], v[2]);
}

static void
gpu_cmd_poll(const char *args)
{
	uint32_t v[4];
	int n = gpu_words(args, v, 4);
	if (n < 3) {
		printf("CEPHEUS GPU: uso: g poll ADDR MASK VAL [US]  (hex, sin palabras de mas)\n");
		return;
	}
	uint32_t us = n == 4 ? v[3] : 1000;
	if (us > 1000000u) {
		us = 1000000u;
	}
	volatile uint32_t *p = gpu_ptr(v[0], false, false, 0);
	if (!p) {
		return;
	}
	uint32_t waited = 0, val = *p;
	while ((val & v[1]) != v[2] && waited < us) {
		delay(1);
		++waited;
		val = *p;
	}
	printf("CEPHEUS GPU: poll %#09x: (valor & %08x) == %08x: %s tras %u us (valor %08x)\n", v[0], v[1], v[2],
	    (val & v[1]) == v[2] ? "SI" : "NO", waited, val);
}

/* A physically contiguous scratch buffer in RAM, for page tables and the parts of the GMU firmware that live in memory. */
static vm_offset_t gpu_ram_va;
static uint64_t gpu_ram_pa;
static uint32_t gpu_ram_size;

static void
gpu_cmd_ram(const char *args)
{
	uint32_t kib = 0x400;
	if (!gpu_ram_va) {
		int n = gpu_words(args, &kib, 1);
		if (n == 0) {
			kib = 0x400;
		}
		if (n < 0 || kib < 4 || kib > 0x1000) {
			printf("CEPHEUS GPU: ram: el tamano va en KiB (hex), de 4 a 0x1000\n");
			return;
		}
		vm_offset_t va = 0;
		if (kmem_alloc_contig(kernel_map, &va, (vm_size_t)kib * 1024, PAGE_MASK, 0, 0, KMA_DATA | KMA_ZERO | KMA_PERMANENT,
		    VM_KERN_MEMORY_IOKIT) != KERN_SUCCESS) {
			printf("CEPHEUS GPU: ram: no se pudo reservar %#x KiB\n", kib);
			return;
		}
		ppnum_t pn = pmap_find_phys(kernel_pmap, (addr64_t)va);
		if (!pn) {
			printf("CEPHEUS GPU: ram: no se pudo obtener la direccion fisica\n");
			return;
		}
		gpu_ram_va = va;
		gpu_ram_pa = ptoa_64(pn);
		gpu_ram_size = kib * 1024;
		flush_dcache64((addr64_t)gpu_ram_pa, gpu_ram_size, TRUE);
	}
	printf("CEPHEUS GPU: ram: direccion fisica %#llx, tamano %#x bytes (%#x KiB)\n", (unsigned long long)gpu_ram_pa, gpu_ram_size,
	    gpu_ram_size / 1024);
}

static void
gpu_cmd_rr(const char *args)
{
	uint32_t v[2];
	int n = gpu_words(args, v, 2);
	uint32_t count = n == 2 ? v[1] : 1;
	if (!gpu_ram_va) {
		printf("CEPHEUS GPU: rr: reserva primero el buffer con g ram\n");
		return;
	}
	if (n < 1 || (v[0] & 3u) || count < 1 || count > 16 || v[0] > gpu_ram_size || 4 * count > gpu_ram_size - v[0]) {
		printf("CEPHEUS GPU: uso: g rr OFF [N]  (hex, OFF alineado a 4, N de 1 a 16, dentro de %#x)\n", gpu_ram_size);
		return;
	}
	flush_dcache64((addr64_t)(gpu_ram_pa + v[0]), 4 * count, TRUE);   /* see what a device wrote */
	for (uint32_t i = 0; i < count; ++i) {
		printf("CEPHEUS GPU: rr %#07x = %08x\n", v[0] + 4 * i, *(volatile uint32_t *)(gpu_ram_va + v[0] + 4 * i));
	}
}

static void
gpu_cmd_rw(const char *args)
{
	uint32_t v[9];
	int r = gpu_words(args, v, 9);
	if (!gpu_ram_va) {
		printf("CEPHEUS GPU: rw: reserva primero el buffer con g ram\n");
		return;
	}
	if (r < 2 || (v[0] & 3u) || v[0] > gpu_ram_size || 4 * (unsigned)(r - 1) > gpu_ram_size - v[0]) {
		printf("CEPHEUS GPU: uso: g rw OFF V0 [V1..V7]  (hex, OFF alineado a 4, dentro de %#x, sin palabras de mas)\n", gpu_ram_size);
		return;
	}
	unsigned n = (unsigned)r;
	for (unsigned i = 1; i < n; ++i) {
		*(volatile uint32_t *)(gpu_ram_va + v[0] + 4 * (i - 1)) = v[i];
	}
	flush_dcache64((addr64_t)(gpu_ram_pa + v[0]), 4 * (n - 1), TRUE);     /* so that a device sees it */
	printf("CEPHEUS GPU: rw %#07x: %u palabras escritas\n", v[0], n - 1);
}

/*
 * G4 feasibility probe: can this kernel talk to TrustZone with SMC, the way Linux does it (qcom_scm)? Loading the GPU zap shader
 * needs the PAS service of TrustZone, so if the call cannot be made nothing else of the GPU path matters. Read only: the only
 * calls issued are "is this call available" (service INFO, command IS_CALL_AVAIL) and "does the PAS support peripheral N"
 * (service PIL, command PAS_IS_SUPPORTED). Nothing here loads, authenticates or resets anything.
 *   g el                       the exception level this kernel runs at
 *   g scm probe                is PAS_IS_SUPPORTED available? all four SMC conventions (SMC64/32, standard/fast)
 *   g scm avail SVC CMD [C [F]]   is the call SVC/CMD available? C = 1 for SMC64 (default), 0 for SMC32; F = 1 for a fast call
 *   g scm pas N [C [F]]        does the PAS support peripheral N? (Linux uses 13 for the GPU)
 */
#define GPU_SCM_SVC_INFO 0x6
#define GPU_SCM_INFO_IS_CALL_AVAIL 0x1
#define GPU_SCM_SVC_PIL 0x2
#define GPU_SCM_PIL_PAS_IS_SUPPORTED 0x7
#define GPU_SCM_OWNER_SIP 0x2

static void
gpu_smc(uint64_t r[4])
{
	register uint64_t x0 __asm__("x0") = r[0];
	register uint64_t x1 __asm__("x1") = r[1];
	register uint64_t x2 __asm__("x2") = r[2];
	register uint64_t x3 __asm__("x3") = r[3];
	__asm__ volatile ("smc #0"
	    : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3)
	    :
	    : "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "memory");
	r[0] = x0;
	r[1] = x1;
	r[2] = x2;
	r[3] = x3;
}

static uint64_t
gpu_current_el(void)
{
	uint64_t el;
	__asm__ volatile ("mrs %0, CurrentEL" : "=r"(el));
	return el;
}

static uint64_t
gpu_mpidr(void)
{
	uint64_t m;
	__asm__ volatile ("mrs %0, MPIDR_EL1" : "=r"(m));
	return m;
}

static void
gpu_cmd_el(void)
{
	uint64_t el = gpu_current_el();
	printf("CEPHEUS GPU: el: CurrentEL = EL%u (raw %#llx), MPIDR_EL1 = %#llx\n", (unsigned)((el >> 2) & 3), (unsigned long long)el,
	    (unsigned long long)gpu_mpidr());
}

/* One SCM call with one register argument, as qcom_scm_smc does it: x0 = call id, x1 = argument descriptor, x2 = the argument. */
static void
gpu_scm_call(uint32_t svc, uint32_t cmd, uint64_t arg0, int conv64, int fast, uint64_t out[4])
{
	out[0] = ((uint64_t)(fast ? 1 : 0) << 31) | ((uint64_t)(conv64 ? 1 : 0) << 30) | ((uint64_t)GPU_SCM_OWNER_SIP << 24) |
	    ((uint64_t)(svc & 0xff) << 8) | (cmd & 0xff);
	out[1] = 1;
	out[2] = arg0;
	out[3] = 0;
	gpu_smc(out);
}

static const char *
gpu_scm_verdict(const uint64_t r[4])
{
	if (r[0] == 0) {
		return r[1] ? "SI (disponible)" : "NO (no disponible)";
	}
	if (r[0] == (uint64_t)-1 || r[0] == 0xffffffffull) {
		return "nadie atiende esa llamada (SMC desconocida)";
	}
	if (r[0] == 1) {
		return "TrustZone la interrumpio (esta prueba no la reanuda)";
	}
	return "TrustZone devolvio un codigo de error";
}

static void
gpu_scm_show(const char *what, int conv64, int fast, const uint64_t r[4])
{
	printf("CEPHEUS GPU: scm %s (SMC%d, %s): a0=%#llx a1=%#llx a2=%#llx a3=%#llx -> %s\n", what, conv64 ? 64 : 32, fast ? "rapida" : "estandar",
	    (unsigned long long)r[0], (unsigned long long)r[1], (unsigned long long)r[2], (unsigned long long)r[3], gpu_scm_verdict(r));
}

static void
gpu_cmd_scm(const char *args)
{
	uint32_t v[4];
	uint64_t r[4];
	while (*args == ' ') {
		++args;
	}
	if (gpu_cmd(args, "probe")) {
		uint64_t fn = ((uint64_t)GPU_SCM_PIL_PAS_IS_SUPPORTED) | ((uint64_t)GPU_SCM_SVC_PIL << 8) | ((uint64_t)GPU_SCM_OWNER_SIP << 24);
		printf("CEPHEUS GPU: scm probe: se va a ejecutar la primera llamada SMC, desde EL%u\n", (unsigned)((gpu_current_el() >> 2) & 3));
		delay(200000);
		for (int conv64 = 1; conv64 >= 0; --conv64) {
			for (int fast = 0; fast <= 1; ++fast) {
				gpu_scm_call(GPU_SCM_SVC_INFO, GPU_SCM_INFO_IS_CALL_AVAIL, fn, conv64, fast, r);
				gpu_scm_show("probe PAS_IS_SUPPORTED", conv64, fast, r);
				delay(50000);
			}
		}
		return;
	}
	if (gpu_cmd(args, "avail")) {
		int n = gpu_words(gpu_cmd(args, "avail"), v, 4);
		int conv64 = 1, fast = 0;
		if (n < 2 || (n >= 3 && v[2] > 1) || (n >= 4 && v[3] > 1) || v[0] > 0xff || v[1] > 0xff) {
			printf("CEPHEUS GPU: scm avail SVC CMD [C [F]]: SVC y CMD de 0 a 0xff, C y F valen 0 o 1\n");
			return;
		}
		if (n >= 3) {
			conv64 = (int)v[2];
		}
		if (n >= 4) {
			fast = (int)v[3];
		}
		gpu_scm_call(GPU_SCM_SVC_INFO, GPU_SCM_INFO_IS_CALL_AVAIL,
		    ((uint64_t)v[1] & 0xff) | (((uint64_t)v[0] & 0xff) << 8) | ((uint64_t)GPU_SCM_OWNER_SIP << 24), conv64, fast, r);
		gpu_scm_show("avail", conv64, fast, r);
		return;
	}
	if (gpu_cmd(args, "pas")) {
		int n = gpu_words(gpu_cmd(args, "pas"), v, 3);
		int conv64 = 1, fast = 0;
		if (n < 1 || (n >= 2 && v[1] > 1) || (n >= 3 && v[2] > 1)) {
			printf("CEPHEUS GPU: scm pas N [C [F]]: N es el periferico (hex), C y F valen 0 o 1\n");
			return;
		}
		if (n >= 2) {
			conv64 = (int)v[1];
		}
		if (n >= 3) {
			fast = (int)v[2];
		}
		gpu_scm_call(GPU_SCM_SVC_PIL, GPU_SCM_PIL_PAS_IS_SUPPORTED, v[0], conv64, fast, r);
		gpu_scm_show("pas", conv64, fast, r);
		return;
	}
	printf("CEPHEUS GPU: scm probe | scm avail SVC CMD [C [F]] | scm pas N [C [F]]\n");
}

/*
 * G4: the zap shader. Same calls and same order as qcom_mdt_load() and adreno_zap_shader_load() of Linux: init_image with the
 * metadata (ELF headers + hash segment), mem_setup with the memory the phone reserves for it, copy of the only loadable segment,
 * auth_and_reset. TrustZone checks the signature. Only for the GPU (PAS 13) and only for a file with the layout below, the one of
 * the a640_zap of the Mi 9; the file itself comes from the PC (gpu-lab.py checks its sha256) and is not part of the kernel.
 */
#define GPU_ZAP_PA      0x98f15000u         /* pil_gpu_region of the phone, no-map */
#define GPU_ZAP_SIZE    0x00002000u
#define GPU_ZAP_PAS     13u
#define GPU_ZAP_META    0x4000u             /* the metadata goes after the file, in pages of its own */
#define GPU_ZAP_HDR     0x94u
#define GPU_ZAP_HASH    0x1a38u
#define GPU_ZAP_CODE    0x7b0u
#define GPU_ZAP_TOTAL   0x6000u             /* bytes of the buffer that g zap uses from OFF */

static const uint32_t gpu_zap_phdr[3][8] = {        /* type, offset, vaddr, paddr, filesz, memsz, flags, align */
	{ 0, 0, 0, 0, GPU_ZAP_HDR, 0, 0x07000000u, 0 },
	{ 0, 0x1000, 0x6000, 0x6000, GPU_ZAP_HASH, 0x2000, 0x02200000u, 0x1000 },
	{ 1, 0x3000, 0x5000, 0x5000, GPU_ZAP_CODE, GPU_ZAP_CODE, 0x08000007u, 0x100000 },
};

static void
gpu_smc_resumable(uint64_t r[7])
{
	register uint64_t x0 __asm__("x0") = r[0];
	register uint64_t x1 __asm__("x1") = r[1];
	register uint64_t x2 __asm__("x2") = r[2];
	register uint64_t x3 __asm__("x3") = r[3];
	register uint64_t x4 __asm__("x4") = r[4];
	register uint64_t x5 __asm__("x5") = r[5];
	register uint64_t x6 __asm__("x6") = r[6];
	__asm__ volatile ("smc #0"
	    : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3), "+r"(x4), "+r"(x5), "+r"(x6)
	    :
	    : "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "memory");
	r[0] = x0;
	r[1] = x1;
	r[6] = x6;
}

/* One PAS call for the GPU, with the retries of __scm_smc_do(): interrupted calls are resumed, busy ones repeated. */
static bool
gpu_zap_call(const char *what, uint32_t cmd, uint64_t arginfo, uint64_t a1, uint64_t a2)
{
	const uint64_t fn = (1ull << 30) | ((uint64_t)GPU_SCM_OWNER_SIP << 24) | (GPU_SCM_SVC_PIL << 8) | cmd;
	uint64_t r[7];
	unsigned resumed = 0;
	for (unsigned busy = 0;; ++busy) {
		uint64_t x0 = fn, session = 0;
		do {
			r[0] = x0;
			r[1] = arginfo;
			r[2] = GPU_ZAP_PAS;
			r[3] = a1;
			r[4] = a2;
			r[5] = 0;
			r[6] = session;
			gpu_smc_resumable(r);
			x0 = 1;
			session = r[6];
		} while (r[0] == 1 && ++resumed < 1000000u);
		if ((int64_t)r[0] != -12 || busy >= 20) {
			break;
		}
		delay(30000);
	}
	bool ok = r[0] == 0 && r[1] == 0;
	printf("CEPHEUS GPU: zap %s: a0=%#llx a1=%#llx (reanudada %u veces) -> %s\n", what, (unsigned long long)r[0], (unsigned long long)r[1],
	    resumed, ok ? "ok" : "RECHAZADO");
	return ok;
}

static bool
gpu_cmd_zap(const char *args)
{
	static vm_offset_t region;
	static bool sent;
	uint32_t off;
	if (gpu_words(args, &off, 1) != 1 || !gpu_ram_va || (off & 0xfffu) || off > gpu_ram_size || gpu_ram_size - off < GPU_ZAP_TOTAL) {
		printf("CEPHEUS GPU: uso: g zap OFF  (hex, multiplo de 0x1000, con %#x bytes libres dentro del buffer de g ram)\n", GPU_ZAP_TOTAL);
		return false;
	}
	if (sent) {
		printf("CEPHEUS GPU: zap: ya se entrego en este arranque; esa RAM puede estar protegida y no se vuelve a tocar\n");
		return false;
	}
	const uint8_t *file = (const uint8_t *)(gpu_ram_va + off);
	const uint32_t *w = (const uint32_t *)(const void *)file;
	if (w[0] != 0x464c457fu || w[7] != 0x34 || (w[11] & 0xffffu) != 3 || memcmp(w + 13, gpu_zap_phdr, sizeof(gpu_zap_phdr)) != 0) {
		printf("CEPHEUS GPU: zap: el buffer no contiene el a640_zap de este movil\n");
		return false;
	}
	if (!gpu_g3_ok(G3_CORE, GPU_CORE_PA, false)) {
		return false;                                 /* TrustZone touches the GPU: it must be on */
	}
	for (uint32_t o = 0; o < GPU_ZAP_SIZE; o += 0x1000u) {
		if (pmap_valid_page((ppnum_t)atop(GPU_ZAP_PA + o))) {
			printf("CEPHEUS GPU: zap: XNU usa como suya la RAM %#x: no se toca\n", GPU_ZAP_PA + o);
			return false;
		}
	}
	if (!region && !(region = ml_io_map(GPU_ZAP_PA, GPU_ZAP_SIZE))) {
		printf("CEPHEUS GPU: zap: no se pudo mapear su region\n");
		return false;
	}
	/* TrustZone takes the metadata pages away during init_image: they hold nothing else and no dirty cache line is left. */
	uint8_t *meta = (uint8_t *)(gpu_ram_va + off + GPU_ZAP_META);
	memcpy(meta, file, GPU_ZAP_HDR);
	memcpy(meta + GPU_ZAP_HDR, file + 0x1000, GPU_ZAP_HASH);
	flush_dcache64((addr64_t)(gpu_ram_pa + off + GPU_ZAP_META), GPU_ZAP_TOTAL - GPU_ZAP_META, TRUE);
	__asm__ volatile ("dsb sy" ::: "memory");
	if (!gpu_zap_call("init_image", 1, 0x82, gpu_ram_pa + off + GPU_ZAP_META, 0) ||         /* 2 arguments: value, buffer */
	    !gpu_zap_call("mem_setup", 2, 3, GPU_ZAP_PA, 0x1000)) {
		return false;
	}
	volatile uint32_t *dst = (volatile uint32_t *)region;   /* device memory: whole words only */
	for (uint32_t i = 0; i < GPU_ZAP_CODE / 4; ++i) {
		dst[i] = w[0x3000 / 4 + i];
	}
	__asm__ volatile ("dsb sy" ::: "memory");
	for (uint32_t i = 0; i < GPU_ZAP_CODE / 4; ++i) {
		if (dst[i] != w[0x3000 / 4 + i]) {
			printf("CEPHEUS GPU: zap: su region no guarda lo escrito (palabra %u): no se sigue\n", i);
			return false;
		}
	}
	sent = true;
	if (!gpu_zap_call("auth_and_reset", 5, 1, 0, 0)) {
		return false;
	}
	printf("CEPHEUS GPU: zap: CARGADO, TrustZone lo ha aceptado\n");
	return true;
}

/*
 * D1: the whole power up, G3 to G5, without the PC. "g auto" runs it by hand; the boot-arg cepheusgpu=1 (default 0) runs it once,
 * a minute after boot, so that iOS and the USB log are already up if it fails. Same order and values as tools/gpu-lab.py of the
 * GPU repository, measured on the phone on 2026-12-23. At the first unexpected value it stops and iOS goes on drawing with the CPU.
 *
 * The firmware is not in the kernel: it comes from the PC in the initrd slot of the payload (/chosen/memory-map RAMDisk), at
 * fixed offsets, and nothing is used unless its SHA-256 matches.
 */
#define AU_GMU_OFF      0x10000u
#define AU_GMU_SIZE     37680u
#define AU_SQE_OFF      0x20000u
#define AU_SQE_SIZE     32304u
#define AU_ZAP_OFF      0x30000u
#define AU_ZAP_SIZE     14256u
#define AU_FW_END       0x40000u

/* The buffer of g ram, by offset: first what the GMU sees, then what the GPU sees, then the zap file */
enum {
	AU_L1 = 0, AU_L2A = 0x1000, AU_L3A = 0x2000, AU_L2B = 0x4000, AU_L3B = 0x5000, AU_ICACHE = 0x6000, AU_DCACHE = 0x42000,
	AU_DUMMY = 0x7e000, AU_LOG = 0x7f000, AU_HFI = 0x83000, AU_GL1 = 0x88000, AU_GL2 = 0x89000, AU_GL3 = 0x8a000, AU_SQE = 0x8b000,
	AU_RING = 0x93000, AU_DATA = 0x9b000, AU_ZAP = 0x9c000, AU_END = 0xa2000,
};
#define AU_VA_HFI       0x60005000u
#define AU_VA_GPU       0x10000000u         /* the GPU sees there AU_SQE, AU_RING and AU_DATA, one after the other */
#define AU_VA_DATA      (AU_VA_GPU + (AU_DATA - AU_SQE))
#define AU_CORE(w)      (GPU_CORE_PA + 4 * (w))

/* us == 0: write val, then (register & mask) must be expect. us != 0: wait up to us until (register & mask) == val. */
struct au_step {
	uint32_t addr, val, mask, expect, us;
};
#define AU_W(a, v)              { (a), (v), 0xffffffffu, (v), 0 }
#define AU_WX(a, v, m, e)       { (a), (v), (m), (e), 0 }
#define AU_WO(a, v)             { (a), (v), 0, 0, 0 }           /* write only, or it changes by itself */
#define AU_P(a, m, v, t)        { (a), (v), (m), 0, (t) }

static bool
au_run(const char *what, const struct au_step *s, unsigned n)
{
	for (unsigned i = 0; i < n; ++i) {
		volatile uint32_t *p = gpu_ptr(s[i].addr, s[i].us == 0, false, 0xffffffffu);
		uint32_t want = s[i].us ? s[i].val : s[i].expect, v;
		if (!p) {
			printf("CEPHEUS GPU: auto: %s: FALLO en el paso %u: no se puede acceder\n", what, i);
			return false;
		}
		if (s[i].us == 0) {
			*p = s[i].val;
			__asm__ volatile ("dsb sy" ::: "memory");
		}
		v = *p;
		for (uint32_t t = 0; s[i].us && (v & s[i].mask) != want && t < s[i].us; t += 10) {
			delay(10);
			v = *p;
		}
		if ((v & s[i].mask) != want) {
			printf("CEPHEUS GPU: auto: %s: FALLO en el paso %u: %#09x = %08x, se esperaba %08x (mascara %08x)\n", what, i, s[i].addr, v,
			    want, s[i].mask);
			return false;
		}
	}
	printf("CEPHEUS GPU: auto: %s: ok\n", what);
	return true;
}
#define AU_RUN(what, table) au_run(what, table, sizeof(table) / sizeof((table)[0]))

static uint32_t *
au_ram(uint32_t off)
{
	return (uint32_t *)(gpu_ram_va + off);
}

static void
au_flush(uint32_t off, uint32_t len)
{
	flush_dcache64((addr64_t)(gpu_ram_pa + off), len, TRUE);
	__asm__ volatile ("dsb sy" ::: "memory");
}

static void
au_desc(uint32_t off, uint64_t d)
{
	au_ram(off)[0] = (uint32_t)d;
	au_ram(off)[1] = (uint32_t)(d >> 32);
}

/* n page descriptors from table offset off on, for the pages from buffer offset page on */
static void
au_pages(uint32_t off, uint32_t page, unsigned n, uint64_t attr)
{
	for (unsigned i = 0; i < n; ++i) {
		au_desc(off + 8 * i, (gpu_ram_pa + page + 0x1000u * i) | attr);
	}
}
#define AU_PRIV 0xf03u                      /* page, AF, inner shareable, nG */
#define AU_USER 0xf43u
#define AU_RO   0xfc3u

static bool
au_fw_check(const uint8_t *base)
{
	static const struct {
		uint32_t off, size;
		uint8_t sha[SHA256_DIGEST_LENGTH];
	} fw[] = {
		{ AU_GMU_OFF, AU_GMU_SIZE, {
			0x3f, 0xf0, 0xc0, 0x27, 0x08, 0xbb, 0xe7, 0x86, 0x41, 0xdb, 0x88, 0x7f, 0xa6, 0x2f, 0x3a, 0x7f,
			0x93, 0x37, 0x93, 0x4d, 0x0c, 0x2c, 0xe0, 0xb9, 0x61, 0xef, 0x7c, 0x43, 0x17, 0x25, 0x91, 0xd2 } },
		{ AU_SQE_OFF, AU_SQE_SIZE, {
			0xa0, 0xe1, 0xb5, 0x83, 0xf6, 0x20, 0xfa, 0xbe, 0x32, 0x72, 0x9c, 0xe3, 0x67, 0x95, 0x9d, 0x19,
			0x60, 0x63, 0x86, 0x63, 0x24, 0x4d, 0x7d, 0x0c, 0xfc, 0x21, 0xb9, 0xa5, 0x21, 0x5a, 0x01, 0x8b } },
		{ AU_ZAP_OFF, AU_ZAP_SIZE, {
			0x74, 0xa9, 0x48, 0xe8, 0x4f, 0x0a, 0xac, 0x83, 0x0b, 0x31, 0x4e, 0xd0, 0x5d, 0x26, 0x00, 0x6b,
			0x35, 0x71, 0xc9, 0xa3, 0xf9, 0x06, 0x00, 0xc7, 0x08, 0xca, 0x76, 0xc2, 0x56, 0x12, 0x66, 0x0d } },
	};
	for (unsigned i = 0; i < sizeof(fw) / sizeof(fw[0]); ++i) {
		SHA256_CTX ctx;
		uint8_t sha[SHA256_DIGEST_LENGTH];
		SHA256_Init(&ctx);
		SHA256_Update(&ctx, base + fw[i].off, fw[i].size);
		SHA256_Final(sha, &ctx);
		if (memcmp(sha, fw[i].sha, sizeof(sha)) != 0) {
			return false;
		}
	}
	return true;
}

static bool
au_fw_read_file(const char *path, uint8_t *dst, uint32_t expected_size)
{
	vnode_t vp = NULLVP;
	vfs_context_t ctx = vfs_context_kernel();
	int err = vnode_open(path, FREAD, 0, 0, &vp, ctx);
	if (err != 0 || vp == NULLVP) {
		printf("CEPHEUS GPU: firmware open %s err=%d\n", path, err);
		return false;
	}
	int resid = 0;
	err = vn_rdwr(UIO_READ, vp, (caddr_t)dst, (int)expected_size, 0, UIO_SYSSPACE, 0, vfs_context_ucred(ctx), &resid, vfs_context_proc(ctx));
	(void)vnode_close(vp, FREAD, ctx);
	if (err != 0 || resid != 0) {
		printf("CEPHEUS GPU: firmware read %s err=%d resid=%d\n", path, err, resid);
		return false;
	}
	return true;
}

static const uint8_t *
au_firmware(void)
{
	static uint8_t *vfs_fw_buf;
	DTEntry node;
	uintptr_t const *reg = NULL;
	unsigned int size = 0;
	if (SecureDTLookupEntry(NULL, "/chosen/memory-map", &node) == kSuccess &&
	    SecureDTGetProperty(node, "RAMDisk", (void const **)&reg, &size) == kSuccess && size >= 2 * sizeof(uintptr_t) &&
	    reg[0] != 0 && reg[1] >= AU_FW_END) {
		const uint8_t *base = (const uint8_t *)ml_static_ptovirt((vm_offset_t)reg[0]);
		if (au_fw_check(base)) {
			printf("CEPHEUS GPU: firmware loaded from raw RAMDisk\n");
			return base;
		}
	}
	if (!vfs_fw_buf) {
		vm_offset_t va = 0;
		if (kmem_alloc(kernel_map, &va, AU_FW_END, KMA_DATA | KMA_ZERO, VM_KERN_MEMORY_IOKIT) != KERN_SUCCESS) {
			printf("CEPHEUS GPU: firmware buffer alloc failed\n");
			return NULL;
		}
		vfs_fw_buf = (uint8_t *)va;
	}
	bzero(vfs_fw_buf, AU_FW_END);
	if (!au_fw_read_file("/Developer/fw/a640_gmu.bin", vfs_fw_buf + AU_GMU_OFF, AU_GMU_SIZE) ||
	    !au_fw_read_file("/Developer/fw/a630_sqe.fw", vfs_fw_buf + AU_SQE_OFF, AU_SQE_SIZE) ||
	    !au_fw_read_file("/Developer/fw/a640_zap.elf", vfs_fw_buf + AU_ZAP_OFF, AU_ZAP_SIZE)) {
		printf("CEPHEUS GPU: auto: el cargador no ha entregado el firmware\n");
		return NULL;
	}
	if (!au_fw_check(vfs_fw_buf)) {
		printf("CEPHEUS GPU: auto: SHA-256 mismatch in /Developer/fw\n");
		return NULL;
	}
	printf("CEPHEUS GPU: firmware loaded from /Developer/fw\n");
	return vfs_fw_buf;
}

/* Copies n bytes of the cmd-db (device memory: whole words only). */
static bool
au_db(uint32_t off, void *out, uint32_t n)
{
	if (off > GPU_CMDDB_SIZE || n > GPU_CMDDB_SIZE - off) {
		return false;
	}
	for (uint32_t i = 0; i < n; ++i) {
		volatile uint32_t *p = gpu_ptr(GPU_CMDDB_PA + ((off + i) & ~3u), false, false, 0);
		if (!p) {
			return false;
		}
		((uint8_t *)out)[i] = (uint8_t)(*p >> (8 * ((off + i) & 3u)));
	}
	return true;
}

/* Address of a resource of the cmd-db, 0 if it is not there; with lvl, also its voltage levels (and how many in *n). */
static uint32_t
au_resource(const char *name, uint16_t *lvl, unsigned *n)
{
	char want[8] = { 0 };
	for (unsigned i = 0; i < sizeof(want) && name[i]; ++i) {
		want[i] = name[i];
	}
	for (uint32_t s = 0; s < 8; ++s) {
		uint16_t h[4];                          /* slave id, offset of the entries, offset of the data, count */
		if (!au_db(8 + 16 * s, h, sizeof(h)) || h[0] == 0) {
			break;
		}
		for (uint32_t i = 0; i < h[3]; ++i) {
			struct { char id[8]; uint32_t prio[2], addr; uint16_t len, off; } e;
			if (!au_db(0x90u + h[1] + 24 * i, &e, sizeof(e))) {
				return 0;
			}
			if (memcmp(e.id, want, sizeof(want)) != 0) {
				continue;
			}
			if (lvl) {
				*n = e.len / 2u < 16 ? e.len / 2u : 16;
				if (!au_db(0x90u + h[2] + e.off, lvl, 2 * *n)) {
					return 0;
				}
			}
			return e.addr;
		}
	}
	return 0;
}

/* a6xx_gmu_rpmh_arc_votes_init: level << 16 | index in mx << 8 | index in its own rail */
static bool
au_vote(const uint16_t *own, unsigned nown, const uint16_t *mx, unsigned nmx, uint32_t level, uint32_t *vote)
{
	unsigned p = 0, s = 0;
	while (p < nown && own[p] < level) {
		++p;
	}
	if (p == nown) {
		return false;
	}
	for (unsigned i = 0; i < nmx; ++i) {
		if (mx[i] >= level) {
			s = i;
			break;
		}
		if (mx[i]) {
			s = i;
		}
	}
	*vote = (uint32_t)own[p] << 16 | s << 8 | p;
	return true;
}

/* The bodies of PERF_TABLE and BW_TABLE, from the cmd-db of this phone */
static bool
au_tables(uint32_t perf[58], uint32_t bw[159])
{
	static const struct { uint32_t khz, level; } gpu[] = {      /* no 675 MHz: only some chips take it (fuse) */
		{ 0, 0 }, { 257000, 0x40 }, { 345000, 0x80 }, { 427000, 0xc0 }, { 499200, 0xe0 }, { 585000, 0x100 },
	}, gmu[] = { { 0, 0 }, { 200000, 0x30 } };
	static const struct { const char *name; uint32_t addr; } need[] = {
		{ "MC0", 0x50000 }, { "SH0", 0x5003c }, { "ACV", 0x5000c }, { "SH2", 0x50034 }, { "SN15", 0x5007c }, { "SN3", 0x5004c },
		{ "mx.lvl", 0x30010 }, { "cx.lvl", 0x30000 }, { "xo.lvl", 0x30090 },
	};
	uint16_t gfx[16], cx[16], mx[16];
	unsigned ngfx = 0, ncx = 0, nmx = 0;
	uint32_t w[2];
	if (!au_db(0, w, sizeof(w)) || w[1] != 0x0c0330dbu) {
		printf("CEPHEUS GPU: auto: la cmd-db no tiene su marca\n");
		return false;
	}
	for (unsigned i = 0; i < sizeof(need) / sizeof(need[0]); ++i) {
		if (au_resource(need[i].name, NULL, NULL) != need[i].addr) {
			printf("CEPHEUS GPU: auto: %s no esta en %#x en la cmd-db\n", need[i].name, need[i].addr);
			return false;
		}
	}
	au_resource("gfx.lvl", gfx, &ngfx);
	au_resource("cx.lvl", cx, &ncx);
	if (!au_resource("gmxc.lvl", mx, &nmx)) {
		au_resource("mx.lvl", mx, &nmx);
	}
	bzero(perf, 58 * sizeof(*perf));
	perf[0] = 6;
	perf[1] = 2;
	for (unsigned i = 0; i < 6; ++i) {
		if (!au_vote(gfx, ngfx, mx, nmx, gpu[i].level, &perf[2 + 3 * i])) {
			printf("CEPHEUS GPU: auto: gfx.lvl no tiene el nivel %#x\n", gpu[i].level);
			return false;
		}
		perf[3 + 3 * i] = 0xffffffffu;
		perf[4 + 3 * i] = gpu[i].khz;
	}
	for (unsigned i = 0; i < 2; ++i) {
		if (!au_vote(cx, ncx, mx, nmx, gmu[i].level, &perf[50 + 2 * i])) {
			printf("CEPHEUS GPU: auto: cx.lvl no tiene el nivel %#x\n", gmu[i].level);
			return false;
		}
		perf[51 + 2 * i] = gmu[i].khz;
	}
	/* shortcut: a single DDR level ("off"), like Linux; vote real bandwidth when the GPU has to be fast */
	static const uint32_t head[] = {
		1, 3, 3, 1, 1, 0x50034, 0x5007c, 0x5004c, 0, 0, 0, 0x40000000, 0, 0x40000000, 0, 0, 0,
		0x60000001, 0x20000001, 0x60000001, 0, 0, 0, 0x50000, 0x5003c, 0x5000c, 0, 0, 0, 0, 0,
		0x40000000, 0x40000000, 0x40000000,
	};
	bzero(bw, 159 * sizeof(*bw));
	memcpy(bw, head, sizeof(head));
	return true;
}

/* Sends one HFI message (queue 0) and demands its good answer (queue 1). */
static bool
au_hfi(const char *what, uint32_t id, const uint32_t *body, uint32_t len)
{
	const struct au_step ring[] = {
		AU_WO(0x2c7e650, 1), AU_P(0x2c7e648, 1, 1, 100000), AU_WO(0x2c7e644, 1),
	};
	uint32_t n = len + 1;
	au_flush(AU_HFI, 0x4000);
	uint32_t at = au_ram(AU_HFI + 0x44)[0], seq = at / 4 + 1, end = at + ((n + 3) & ~3u);
	if (end >= 0x400) {                     /* shortcut: no wrap around, enough for the start up */
		printf("CEPHEUS GPU: auto: la cola del GMU esta llena\n");
		return false;
	}
	uint32_t *m = au_ram(AU_HFI + 0x1000 + 4 * at);
	m[0] = seq << 20 | (n & 0xffu) << 8 | id;
	for (uint32_t i = 1; i < end - at; ++i) {
		m[i] = i < n ? body[i - 1] : 0xfafafafau;
	}
	au_flush(AU_HFI + 0x1000 + 4 * at, 4 * (end - at));
	au_flush(AU_HFI + 0x40, 0x40);          /* the GMU writes in this cache line too: fetch it again just before */
	au_ram(AU_HFI + 0x44)[0] = end;
	au_flush(AU_HFI + 0x40, 0x40);
	if (!AU_RUN(what, ring)) {
		return false;
	}
	au_flush(AU_HFI + 0x40, 0x40);
	au_flush(AU_HFI + 0x2000, 0x1000);
	uint32_t rd = au_ram(AU_HFI + 0x70)[0], wr = au_ram(AU_HFI + 0x74)[0];
	bool good = false;
	while (rd != wr) {
		uint32_t r[3], size = rd < 0x400 ? au_ram(AU_HFI + 0x2000 + 4 * rd)[0] >> 8 & 0xffu : 0;
		if (size < 2 || size > 19) {
			printf("CEPHEUS GPU: auto: %s: respuesta del GMU imposible\n", what);
			return false;
		}
		for (uint32_t i = 0; i < 3; ++i) {
			r[i] = au_ram(AU_HFI + 0x2000 + 4 * ((rd + i) & 0x3ffu))[0];
		}
		if ((r[0] & 0xffu) != 100 && size >= 3 && r[1] >> 20 == seq) {
			good = r[2] == 0;
		}
		rd = (rd + ((size + 3) & ~3u)) & 0x3ffu;
	}
	au_flush(AU_HFI + 0x40, 0x40);
	au_ram(AU_HFI + 0x70)[0] = rd;
	au_flush(AU_HFI + 0x40, 0x40);
	if (!good) {
		printf("CEPHEUS GPU: auto: el GMU no acepta %s\n", what);
	}
	return good;
}

/* Gives stream smr to context bank cb in the first free group that takes it. The groups are tried from the last one. */
static bool
au_stream(uint32_t smr, uint32_t mask, uint32_t cb)
{
	for (uint32_t n = GPU_SMMU_NSMRG; n-- > 0;) {
		volatile uint32_t *s = gpu_ptr(0x2ca0800u + 4 * n, true, false, 0), *c = gpu_ptr(0x2ca0c00u + 4 * n, true, false, 0);
		if (!s || !c) {
			return false;
		}
		if (*s >> 31) {
			continue;
		}
		*c = cb;
		__asm__ volatile ("dsb sy" ::: "memory");
		*s = smr;
		__asm__ volatile ("dsb sy" ::: "memory");
		if ((*c & 0x300ffu) == cb && (*s & mask) == smr) {
			printf("CEPHEUS GPU: auto: stream %#x en el grupo %u, banco %u\n", smr, n, cb);
			return true;
		}
		*s = 0;
		__asm__ volatile ("dsb sy" ::: "memory");
	}
	printf("CEPHEUS GPU: auto: ningun grupo de la SMMU acepta el stream %#x\n", smr);
	return false;
}

/* Context bank cb (0 = GPU, 1 = GMU): stage 1, AArch64, 4 KiB pages, 39 bits, tables at buffer offset l1 */
static bool
au_bank(uint32_t cb, uint32_t l1, uint32_t sctlr)
{
	const uint32_t b = 0x2ca8000u + 0x1000u * cb;
	const uint64_t t = gpu_ram_pa + l1;
	const struct au_step s[] = {
		AU_WX(b, 0, 1, 0), AU_WX(0x2ca1800u + 4 * cb, 1, 1, 1), AU_WX(0x2ca1000u + 4 * cb, 0x1f300, 0x3f3ff, 0x1f300),
		AU_W(b + 0x20, (uint32_t)t), AU_W(b + 0x24, (uint32_t)(t >> 32)), AU_W(b + 0x30, 0x00803519),
		AU_WX(b + 0x10, 0x00038015, 0xffffff9f, 0x00038015), AU_W(b + 0x38, 0xf404ff44), AU_W(b + 0x3c, 0),
		AU_WX(b + 0x58, 0xffffffff, 0xfffff9ff, 0), AU_WO(b + 0x618, 0), AU_WO(b + 0x7f0, 0), AU_P(b + 0x7f4, 1, 0, 1000),
		AU_WX(b, sctlr, 0x67, 0x67),
	};
	return AU_RUN(cb ? "SMMU del GMU" : "SMMU de la GPU", s);
}

static bool
au_rpmh(void)
{
	static const struct au_step s[] = {
		AU_P(0x2c7e070, 0xffffffff, 0, 1),                      /* the GMU has not run since boot */
		AU_WO(0x2c8d010, 0x01000000), AU_W(0x2c8d02c, 1), AU_W(0x2c8d038, 0),
		AU_WX(0x2c8d034, 0, 0xffffffff, 0x82204514),            /* three addresses are fixed in this chip (measured) */
		AU_W(0x2c8d040, 0), AU_WX(0x2c8d03c, 0, 0xffffffff, 0x82204510), AU_W(0x2c8d048, 0x80000000),
		AU_WX(0x2c8d044, 0, 0xffffffff, 0x82204520), AU_W(0x2c8d400, 0), AU_W(0x2c8d020, 0x4520), AU_W(0x2c8d024, 0x4510),
		AU_W(0x2c8d028, 0x4514), AU_W(0x2c8d600, 0xa7a506a0), AU_W(0x2c8d604, 0xa1e6a6e7), AU_W(0x2c8d608, 0xa2e081e1),
		AU_W(0x2c8d60c, 0xe9a982e2), AU_W(0x2c8d610, 0x0020e8a8),
		AU_W(0xb490000, 0xfebea1e1), AU_W(0xb490004, 0xa5a4a3a2), AU_W(0xb490008, 0x8382a6e0), AU_W(0xb49000c, 0xbce3e284),
		AU_W(0xb490010, 0x002081fc),
#define AU_CMD(a, addr, data) AU_WX(a, 0x10108, 0xffffffff, 0x10100), AU_W((a) + 4, addr), AU_W((a) + 8, data)
		AU_W(0xb2955cc, 7), AU_W(0xb2955d0, 0), AU_W(0xb2955c8, 0),
		AU_CMD(0xb2955d4, 0x30010, 1), AU_CMD(0xb2955e4, 0x30000, 0), AU_CMD(0xb2955f4, 0x30090, 0),
		AU_W(0xb29575c, 7), AU_W(0xb295760, 0), AU_W(0xb295758, 0),
		AU_CMD(0xb295764, 0x30010, 2), AU_CMD(0xb295774, 0x30000, 3), AU_CMD(0xb295784, 0x30090, 3),
		AU_W(0xb294520, 0), AU_W(0xb294500, 0x80000001),
		AU_WO(0x2c8ec1c, 1), AU_P(0x2c8d010, 0x10000, 0x10000, 100000), AU_WO(0x2c8ec1c, 0),            /* sleep */
		AU_W(0x2c7e730, 1), AU_WO(0x2c8ec1c, 2), AU_P(0x2c8ec20, 2, 2, 100000),                         /* wake up */
		AU_P(0x2c8d404, 0xffffffff, 0, 100000), AU_WO(0x2c8ec1c, 0),
	};
	return AU_RUN("RSC y PDC", s);
}

static bool
au_gmu(const uint8_t *fw)
{
	static const struct au_step reset[] = { AU_P(0x171154, 1u << 31, 0, 1000), AU_W(0x2c7e000, 1) };
	static const struct au_step boot[] = {
		AU_W(0x2c7e730, 1), AU_W(0x2c7e070, 0), AU_W(0x2c7e004, 2), AU_W(0x2c7e614, AU_VA_HFI), AU_W(0x2c7e610, 1),
		AU_W(0x2c8ec44, 0x802800a0), AU_W(0x2c7e0b4, 0x4052), AU_W(0x2c7e608, 0x06040100), AU_W(0x2c7e400, 0x60001003),
		AU_W(0x2c7d03c, 1), AU_W(0x2c7d000, 1), AU_W(0x2c7d004, 1), AU_W(0x2c7e300, 0x09c40400),
		AU_WX(0x2c7e3a0, 0xf11, 0xf11, 0xf11), AU_W(0x2c7e000, 1), AU_W(0x2c7e404, 0), AU_W(0x2c7e000, 0),
		AU_P(0x2c7e070, 0xffffffff, 0xbabeface, 1000000), AU_WO(0x2c7e618, 1), AU_P(0x2c7e600, 1, 1, 100000),
	};
	au_desc(AU_L1, (gpu_ram_pa + AU_L2A) | 3);
	au_desc(AU_L1 + 8, (gpu_ram_pa + AU_L2B) | 3);
	au_desc(AU_L2A, (gpu_ram_pa + AU_L3A) | 3);
	au_desc(AU_L2B + 8 * 256, (gpu_ram_pa + AU_L3B) | 3);
	au_pages(AU_L3A + 8 * 4, AU_ICACHE, 60, AU_PRIV);           /* 0x4000 */
	au_pages(AU_L3A + 8 * 68, AU_DCACHE, 60, AU_PRIV);          /* 0x44000 */
	au_pages(AU_L3B, AU_DUMMY, 1, AU_PRIV);                     /* 0x60000000 */
	au_pages(AU_L3B + 8, AU_LOG, 8, AU_USER);                   /* 0x60001000: log, then hfi */
	uint32_t *q = au_ram(AU_HFI);
	static const uint32_t head[] = { 0, 168, 6, 12, 3, 3 };
	memcpy(q, head, sizeof(head));
	for (uint32_t i = 0; i < 3; ++i) {
		const uint32_t h[12] = { 1, AU_VA_HFI + 0x1000 * (i + 1), 10u << 8 | i, 0x400, 0, 0, 1, 1, 1, 0, 0, 0 };
		memcpy(q + 6 + 12 * i, h, sizeof(h));
	}
	gpu_smmu_clk();
	if (!AU_RUN("GMU en reset", reset)) {
		return false;
	}
	for (uint32_t off = 0; off + 16 <= AU_GMU_SIZE;) {          /* blocks: address, bytes, type, value, data */
		uint32_t h[4];
		memcpy(h, fw + off, sizeof(h));
		off += 16;
		if ((h[0] & 3u) || (h[1] & 3u) || h[1] > AU_GMU_SIZE - off) {
			printf("CEPHEUS GPU: auto: firmware del GMU mal formado\n");
			return false;
		}
		uint32_t to = 0;
		if (h[0] >= 0x4000 && h[0] < 0x40000 && h[1] <= 0x40000 - h[0]) {
			to = AU_ICACHE + h[0] - 0x4000;
		} else if (h[0] >= 0x44000 && h[0] < 0x80000 && h[1] <= 0x80000 - h[0]) {
			to = AU_DCACHE + h[0] - 0x44000;
		} else if (!(h[0] < 0x4000 && h[1] <= 0x4000 - h[0]) && !(h[0] >= 0x40000 && h[0] < 0x44000 && h[1] <= 0x44000 - h[0])) {
			printf("CEPHEUS GPU: auto: un bloque del GMU va a %#x, que no existe\n", h[0]);
			return false;
		}
		if (to) {
			memcpy(au_ram(to), fw + off, h[1]);
		}
		for (uint32_t i = 0; !to && i < h[1]; i += 4) {     /* ITCM at 0, DTCM at 0x40000: registers */
			volatile uint32_t *p = gpu_ptr((h[0] < 0x4000 ? 0x2c6d000u + h[0] : 0x2c71000u + h[0] - 0x40000u) + i, true, false, 0);
			uint32_t v;
			memcpy(&v, fw + off + i, 4);
			if (p) {
				*p = v;
			}
			if (!p || *p != v) {
				printf("CEPHEUS GPU: auto: la memoria del GMU no guarda la palabra %#x\n", h[0] + i);
				return false;
			}
		}
		off += h[1];
	}
	au_flush(0, AU_GL1);
	return au_bank(1, AU_L1, 0x1067) && au_stream(0x84000005u, 0x84007fffu, 1) && AU_RUN("GMU en marcha", boot);
}

static bool
au_gx(void)
{
	static const uint32_t zero[1] = { 0 }, vote[3] = { 4, 4, 0 };       /* 499.2 MHz */
	static const struct au_step on[] = {
		AU_WO(0x2c7e650, 1u << 30), AU_P(0x2c7e648, 1u << 31, 1u << 31, 100000), AU_WO(0x2c7e644, 1u << 31),
		AU_P(AU_CORE(0x210), 0xfffffffe, 0, 1000),
	};
	static uint32_t perf[58], bw[159];
	return au_tables(perf, bw) && au_hfi("PERF_TABLE", 4, perf, 58) && au_hfi("BW_TABLE", 3, bw, 159) &&
	       au_hfi("CORE_FW_START", 14, zero, 1) && au_hfi("START", 10, NULL, 0) && au_hfi("GX_BW_PERF_VOTE", 30, vote, 3) &&
	       AU_RUN("GPU encendida", on);
}

/* Puts packets in the ring and demands that the GPU finishes them without errors. */
static bool
au_submit(const char *what, const uint32_t *pkt, uint32_t n)
{
	volatile uint32_t *wptr = gpu_ptr(AU_CORE(0x807), true, false, 0);
	uint32_t at = wptr ? *wptr : 0x2000;
	if (at + n >= 0x2000) {                 /* shortcut: no wrap around, enough for the start up */
		return false;
	}
	memcpy(au_ram(AU_RING + 4 * at), pkt, 4 * n);
	au_flush(AU_RING, 0x8000);
	const struct au_step s[] = {
		AU_WO(AU_CORE(0x807), at + n), AU_P(AU_CORE(0x806), 0xffffffff, at + n, 1000000), AU_P(AU_CORE(0x210), 0xfffffffe, 0, 1000000),
		AU_P(AU_CORE(0x201), 0x03c002c2, 0, 1),                                 /* AHB, bus, hang and CP errors */
		AU_P(0x2ca0048, 0xffffffff, 0, 1), AU_P(0x2ca8058, 0xfffff9ff, 0, 1),   /* faults of the SMMU */
	};
	return AU_RUN(what, s);
}

/* Registers that the packets of a process may not write or (bit 31) not even read: a630_protect of Linux, used for the A640 */
static void
au_protect(void)
{
#define AU_RD(a, n)     ((uint32_t)(n) << 18 | (a))
#define AU_NO(a, n)     (1u << 31 | AU_RD(a, n))
	static const uint32_t regs[32] = {
		AU_RD(0x0000, 0x4ff), AU_RD(0x0501, 5), AU_RD(0x050b, 0x2f4), AU_NO(0x050e, 0), AU_NO(0x0510, 0), AU_NO(0x0534, 0),
		AU_NO(0x0800, 0x82), AU_NO(0x08a0, 8), AU_NO(0x08ab, 0x24), AU_RD(0x08de, 0xae), AU_NO(0x0900, 0x4d), AU_NO(0x098d, 0x272),
		AU_NO(0x0e00, 1), AU_NO(0x0e03, 0xc), AU_NO(0x3c00, 0xc3), AU_RD(0x3cc4, 0x1fff), AU_NO(0x8630, 0x1cf), AU_NO(0x8e00, 0),
		AU_NO(0x8e08, 0), AU_NO(0x8e50, 0x1f), AU_NO(0x9624, 0x1db), AU_NO(0x9e70, 1), AU_NO(0x9e78, 0x187), AU_NO(0xa630, 0x1cf),
		AU_NO(0xae02, 0), AU_NO(0xae50, 0x32f), AU_NO(0xb604, 0), AU_NO(0xbe02, 1), AU_NO(0xbe20, 0x17df), AU_NO(0xf000, 0xbff),
		AU_RD(0xfc00, 0x1fff), AU_NO(0x11c00, 0),
	};
	unsigned kept = 0;
	for (unsigned i = 0; i < 33; ++i) {             /* first the control: on, fault, and the last range has no end */
		volatile uint32_t *p = gpu_ptr(AU_CORE(i ? 0x84f + i : 0x84f), true, false, 0xffffffffu);
		const uint32_t v = i ? regs[i - 1] : 0xb;
		if (p) {
			*p = v;
			__asm__ volatile ("dsb sy" ::: "memory");
			kept += *p == v;
		}
	}
	printf("CEPHEUS GPU: auto: proteccion de registros: %u de 33\n", kept);
}

/* From a stopped CP to ME_INIT. Also after a reset. */
static bool
au_cp_start(void)
{
#define AU_C(w, v)      AU_W(AU_CORE(w), v)
	static const struct au_step hw[] = {
		AU_C(0x3c45, 0), AU_C(0x16, 0),
		AU_WO(AU_CORE(0xf803), 0), AU_WO(AU_CORE(0xf800), 0), AU_WO(AU_CORE(0xf801), 0), AU_WO(AU_CORE(0xf802), 0),     /* TrustZone's after the zap */
		AU_C(0x842, 1), AU_C(0xc01, 1), AU_C(0x8601, 1), AU_C(0x8e05, 1), AU_C(0x9e01, 1), AU_C(0xbe05, 1), AU_C(0xa601, 1),
		AU_C(0x9601, 1), AU_C(0xe00, 1), AU_C(0xae01, 1), AU_C(0xb601, 1), AU_C(0xf810, 1),
		AU_C(0x3c03, 0x00071620), AU_C(0x3c04, 0x00071620), AU_C(0x3c05, 0x00071620), AU_C(0x3c06, 0x00071620), AU_C(0x11, 3),
		AU_C(0xe05, 0xffffffc0), AU_C(0xe06, 0x1ffff), AU_C(0xe09, 0xfffff000), AU_C(0xe0a, 0x1ffff), AU_C(0xe07, 0xfffff000),
		AU_C(0xe08, 0x1ffff), AU_C(0xe0b, 0x100000), AU_C(0xe0c, 0),
		AU_WX(AU_CORE(0xe0d), 0x1fffff, 0xffffffff, 0x1ff000), AU_C(0xe0e, 0), AU_C(0xe18, 0x804), AU_C(0xe17, 4),
		/* THRESHOLDS_2 reads as 0 until THRESHOLDS_1 is written: keep this order */
		AU_WO(AU_CORE(0x8c2), 0x02000140), AU_C(0x8c1, 0x8040362c), AU_P(AU_CORE(0x8c2), 0xffffffff, 0x02000140, 1),
		AU_C(0x8c3, 128), AU_C(0x9e00, 0x00180000), AU_C(0x98d, 1), AU_C(0x1f, 0x401fffff), AU_C(0xe19, 1), AU_C(0x38, 0),
		AU_C(0x830, AU_VA_GPU), AU_C(0x831, 0), AU_C(0x800, AU_VA_GPU + 0x8000), AU_C(0x801, 0), AU_C(0x802, 0x0800020c),
		AU_WO(AU_CORE(0x37), 0xffffffff),
	};
	static const struct au_step go[] = { AU_WO(AU_CORE(0x808), 1) };
	static const uint32_t me_init[] = { 0x70c80008, 0x2f, 3, 0x20000000, 0, 0, 0, 0, 0 };
	if (!AU_RUN("registros de la GPU", hw)) {
		return false;
	}
	au_protect();
	return AU_RUN("CP en marcha", go) && au_submit("CP_ME_INIT", me_init, 9);
}

static bool
au_cp(const uint8_t *sqe)
{
	static const struct au_step off[] = { AU_P(AU_CORE(0x808), 1, 0, 1) };
	au_desc(AU_GL1, (gpu_ram_pa + AU_GL2) | 3);
	au_desc(AU_GL2 + 8 * (AU_VA_GPU >> 21), (gpu_ram_pa + AU_GL3) | 3);
	au_pages(AU_GL3, AU_SQE, 16, AU_RO);                        /* firmware and ring */
	au_pages(AU_GL3 + 8 * 16, AU_DATA, 1, AU_USER);
	memcpy(au_ram(AU_SQE), sqe + 4, AU_SQE_SIZE - 4);           /* the first word is the header of the file */
	au_flush(AU_GL1, AU_ZAP - AU_GL1);
	return AU_RUN("CP sin arrancar", off) && au_bank(0, AU_GL1, 0x1167) && au_stream(0x84010000u, 0x84017fffu, 0) && au_cp_start();
}

static bool
au_secure_and_write(void)
{
	static const uint32_t secure[] = { 0x70e60001, 0 };
	static const uint32_t write[] = { 0x703d8003, AU_VA_DATA, 0, 0xcafe0640 };
	*(volatile uint32_t *)au_ram(AU_DATA) = 0;
	au_flush(AU_DATA, 0x40);
	if (!au_submit("CP_SET_SECURE_MODE", secure, 2) || !au_submit("CP_MEM_WRITE", write, 4)) {
		return false;
	}
	au_flush(AU_DATA, 0x40);
	uint32_t v = *(volatile uint32_t *)au_ram(AU_DATA);
	printf("CEPHEUS GPU: auto: la GPU ha escrito %08x\n", v);
	return v == 0xcafe0640u;
}

static bool
au_secure_and_test(const uint8_t *zap)
{
	memcpy(au_ram(AU_ZAP), zap, AU_ZAP_SIZE);
	return gpu_cmd_zap("9c000") && au_secure_and_write();
}

static bool job_ready;
static bool job_irq_enabled;

static void
gpu_cmd_auto_locked(void)
{
	static bool tried;
	if (tried) {
		printf("CEPHEUS GPU: auto: ya se ha intentado en este arranque\n");
		return;
	}
	tried = true;
	printf("CEPHEUS GPU: auto: === encendido de la GPU ===\n");
	gpu_cmd_ram("400");
	const uint8_t *fw = gpu_ram_size >= AU_END ? au_firmware() : NULL;
	bool ok = fw && gpu_g1() && au_rpmh() && au_gmu(fw + AU_GMU_OFF) && au_gx() && au_cp(fw + AU_SQE_OFF) &&
	    au_secure_and_test(fw + AU_ZAP_OFF);
	job_ready = ok;
	printf("CEPHEUS GPU: auto: === %s ===\n", ok ? "D1 SUPERADA: la GPU esta lista" : "NO SE HA ENCENDIDO: iOS sigue dibujando con la CPU");
}

static void
gpu_cmd_auto(void)
{
	gpu_cmd_auto_locked();
}

/*
 * D2: one job after another, each with a fence in RAM, a time limit and (optional) the interrupt of the GPU, SPI 300.
 * g gic           state of the three interrupts in the GIC, read only
 * g run N [irq]   N jobs in a row, by polling or by sleeping until the interrupt
 * g bad WHAT      mem: a write to an address that is not mapped; op: an opcode that does not exist; reg: a write to a protected
 *                 register (the value it already has); hang: a wait that never ends
 *
 * D3: a job that does not finish, or an error of the CP, resets the GPU (g reset does it by hand): everything on the GX side except
 * the GMU, the SMMU and the zap, which stays loaded. If the reset fails nothing else is sent until the next boot.
 */
#define GIC_PA          0x17a00000u
#define GIC_GPU         (32 + 300)
#define JOB_FENCE       (AU_DATA + 0x40)
#define JOB_INTS        0x03d0e242u         /* A6XX_INT_MASK of Linux */
#define JOB_ERRORS      0x03c002c2u         /* the same without the ones that a job may raise on purpose */
#define JOB_RING        0x2000u             /* words */
#define JOB_US          1000000u

static vm_offset_t gic;
static bool job_dead;
static uint32_t job_fsr;                        /* of the last job: not 0 if it touched memory that is not mapped */
static uint32_t job_seq;
static volatile uint32_t job_irqs;
static int job_event;

static volatile uint32_t *
gic_reg(uint32_t off)
{
	if (!gic) {
		gic = ml_io_map(GIC_PA, 0x10000);
	}
	return (volatile uint32_t *)(gic + off);
}

static void
gpu_cmd_gic(void)
{
	static const struct { const char *name; uint32_t id; } spi[] = { { "gpu", GIC_GPU }, { "hfi", 32 + 304 }, { "gmu", 32 + 305 } };
	printf("CEPHEUS GPU: gic: ctlr %08x typer %08x\n", *gic_reg(0), *gic_reg(4));
	for (unsigned i = 0; i < 3; ++i) {
		uint32_t n = spi[i].id, w = n / 32 * 4, b = n % 32;
		printf("CEPHEUS GPU: gic: %s %u: grupo %u activada %u pendiente %u en curso %u prioridad %02x cfg %u cpu %08x\n", spi[i].name, n,
		    *gic_reg(0x80 + w) >> b & 1, *gic_reg(0x100 + w) >> b & 1, *gic_reg(0x200 + w) >> b & 1, *gic_reg(0x300 + w) >> b & 1,
		    *gic_reg(0x400 + n / 4 * 4) >> (8 * (n % 4)) & 0xff, *gic_reg(0xc00 + n / 16 * 4) >> (2 * (n % 16)) & 3,
		    *gic_reg(0x6000 + 8 * n));
	}
}

/* Called by sleh_irq. It only turns the interrupt off in the GIC, so a level that nobody clears cannot freeze the phone. */
bool
cepheus_gpu_irq(uint32_t intid)
{
	if (intid != GIC_GPU || !gic) {
		return false;
	}
	*gic_reg(0x180 + GIC_GPU / 32 * 4) = 1u << (GIC_GPU % 32);
	for (unsigned i = 0; i < 1000 && *gic_reg(0) >> 31; ++i) {
	}
	job_irqs++;
	thread_wakeup((event_t)&job_event);
	return true;
}

static bool
job_irq_setup(void)
{
	volatile uint32_t *prio = gic_reg(0x400 + GIC_GPU / 4 * 4), *cfg = gic_reg(0xc00 + GIC_GPU / 16 * 4);
	const uint32_t s = 8 * (GIC_GPU % 4);
	*gic_reg(0x180 + GIC_GPU / 32 * 4) = 1u << (GIC_GPU % 32);
	*prio = (*prio & ~(0xffu << s)) | 0xa0u << s;
	*(volatile uint64_t *)(gic + 0x6000 + 8 * GIC_GPU) = 0;             /* CPU 0 */
	__asm__ volatile ("dsb sy" ::: "memory");
	/* TrustZone's interrupts read as priority 0 and ignore writes */
	if ((*prio >> s & 0xffu) != 0xa0u || (*cfg >> (2 * (GIC_GPU % 16)) & 2u)) {
		printf("CEPHEUS GPU: la interrupcion %u no es nuestra o no es de nivel: no se usa\n", (uint32_t)GIC_GPU);
		return false;
	}
	return true;
}

static uint32_t
job_reg(uint32_t w)
{
	volatile uint32_t *p = gpu_ptr(AU_CORE(w), false, false, 0);
	return p ? *p : 0xffffffffu;
}

static bool
job_wr(uint32_t a, uint32_t v)
{
	volatile uint32_t *p = gpu_ptr(a, true, false, 0xffffffffu);
	if (p) {
		*p = v;
		__asm__ volatile ("dsb sy" ::: "memory");
	}
	return p != NULL;
}

static bool
job_done(void)
{
	au_flush(JOB_FENCE, 0x40);
	return *(volatile uint32_t *)au_ram(JOB_FENCE) == job_seq;
}

/* Which table the GPU works with: root | ASID << 48. Only with the GPU idle, or stopped by job_reset(). */
static bool
gpu_table(uint64_t ttbr0)
{
	volatile uint64_t *p = (volatile uint64_t *)(gpu_smmu + 0x8020);        /* in one write: never half of each */
	*p = ttbr0;
	__asm__ volatile ("dsb sy" ::: "memory");
	return *p == ttbr0;
}

static bool
job_reset(void)
{
	static const struct au_step halt[] = {
		AU_WO(AU_CORE(0x808), 3), AU_WO(AU_CORE(0x38), 0),                                              /* CP */
		AU_WO(AU_CORE(0x16), 1), AU_P(AU_CORE(0x17), 1, 1, 100000),                                     /* bus, GX side */
		AU_WO(AU_CORE(0x3c45), 1), AU_P(AU_CORE(0x3c46), 1, 1, 100000),                                 /* new requests */
		AU_WO(AU_CORE(0x3c45), 2), AU_P(AU_CORE(0x3c46), 2, 2, 100000), AU_WO(AU_CORE(0x3c45), 0),      /* the rest */
		AU_WO(AU_CORE(0x43), 1),
	};
	static const struct au_step up[] = {
		AU_WO(AU_CORE(0x43), 0), AU_P(AU_CORE(0x210), 0xfffffffe, 0, 1000),
		AU_P(AU_CORE(0x806), 0xffffffff, 0, 1), AU_P(AU_CORE(0x807), 0xffffffff, 0, 1),                 /* the reset did happen */
	};
	if (!AU_RUN("reinicio: GPU parada", halt)) {
		return false;
	}
	delay(100);
	gpu_table(gpu_ram_pa + AU_GL1);         /* the job may have been a process's */
	return AU_RUN("reinicio: GPU de vuelta", up) && au_cp_start() && au_secure_and_write();
}

/* Sends n words plus the fence and waits. The caller is the only one that uses the GPU (the console thread). */
static bool
job_run(const uint32_t *pkt, uint32_t n, bool irq)
{
	uint32_t at = job_reg(0x807), end, ints, fsr, seen = job_irqs, cp = 0;
	const uint32_t fence[5] = {
		0x70460004, 4u | (irq ? 1u << 31 : 0), AU_VA_DATA + (JOB_FENCE - AU_DATA), 0, ++job_seq,       /* CP_EVENT_WRITE, CACHE_FLUSH_TS */
	};
	if (at >= JOB_RING || n + 5 >= JOB_RING || !job_wr(AU_CORE(0x37), 0xffffffffu)) {
		job_dead = true;
		return false;
	}
	for (uint32_t i = 0; i < n + 5; ++i) {
		au_ram(AU_RING)[(at + i) % JOB_RING] = i < n ? pkt[i] : fence[i - n];
	}
	end = (at + n + 5) % JOB_RING;
	au_flush(AU_RING + 4 * at, 4 * ((end > at ? end : JOB_RING) - at));
	if (end < at) {
		au_flush(AU_RING, 4 * end + 4);
	}
	if (irq) {
		*gic_reg(0x100 + GIC_GPU / 32 * 4) = 1u << (GIC_GPU % 32);
	}
	(void)job_wr(AU_CORE(0x807), end);
	uint64_t limit, now;
	clock_interval_to_deadline(JOB_US, NSEC_PER_USEC, &limit);
	do {
		if (irq) {                      /* sleep first, so that the test really depends on the interrupt */
			assert_wait_timeout((event_t)&job_event, THREAD_UNINT, 10, NSEC_PER_MSEC);
			if (job_irqs != seen) {
				clear_wait(current_thread(), THREAD_AWAKENED);
				delay(1);
			} else {
				thread_block(THREAD_CONTINUE_NULL);
			}
		} else {
			delay(5);
		}
		if (job_done() || (job_reg(0x201) & JOB_ERRORS) || (cp |= job_reg(0x823))) {      /* errors of the CP: not in 0x201 (measured) */
			break;
		}
		now = mach_absolute_time();
	} while (now < limit);
	bool done = job_done();
	cp |= job_reg(0x823);
	ints = job_reg(0x201);
	fsr = gpu_rd(gpu_smmu, 0x8058);
	job_fsr = fsr & 0xfffff9ffu;
	if (irq) {
		*gic_reg(0x180 + GIC_GPU / 32 * 4) = 1u << (GIC_GPU % 32);
	}
	(void)job_wr(AU_CORE(0x37), ints);
	if (done && !cp && !(ints & JOB_ERRORS) && !(fsr & 0xfffff9ffu)) {
		return true;
	}
	printf("CEPHEUS GPU: orden %u: %s; int %08x cp_int %08x fallo_cp %08x estado %08x/%08x rptr %x wptr %x smmu %08x en %08x%08x\n", job_seq,
	    done ? "ha acabado con errores" : "NO HA ACABADO", ints, cp, job_reg(0x821), job_reg(0x210), job_reg(0x213),
	    job_reg(0x806), job_reg(0x807), fsr, gpu_rd(gpu_smmu, 0x8064), gpu_rd(gpu_smmu, 0x8060));
	(void)job_wr(0x2ca8058, 0xffffffffu);
	if (!done || cp || (ints & JOB_ERRORS)) {
		job_dead = !job_reset();
		printf("CEPHEUS GPU: %s\n", job_dead ? "la GPU no recibe mas ordenes hasta el proximo arranque; iOS sigue con la CPU" :
		    "=== GPU RECUPERADA ===");
	}
	return false;
}

static bool
job_ok(void)
{
	if (!job_ready || job_dead) {
		printf("CEPHEUS GPU: la GPU %s\n", job_dead ? "esta parada por un fallo anterior" : "no esta encendida (g auto antes)");
		return false;
	}
	return true;
}

static uint32_t
gpu_pm4_odd(uint32_t v)
{
	uint32_t p = 1;
	while (v) {
		p ^= v & 1u;
		v >>= 1;
	}
	return p;
}

static uint32_t
gpu_pm4_type7(uint32_t opcode, uint32_t count)
{
	return 0x70000000u | count | (gpu_pm4_odd(count) << 15) | (opcode << 16) | (gpu_pm4_odd(opcode) << 23);
}

static bool
job_ensure_irq_locked(void)
{
	if (!job_irq_enabled) {
		if (!job_irq_setup() || !job_wr(AU_CORE(0x38), JOB_INTS)) {
			return false;
		}
		job_irq_enabled = true;
	}
	return true;
}

bool
cepheus_gpu_ensure_ready(void)
{
	gpu_lock();
	if (!gpu_map()) {
		gpu_unlock();
		return false;
	}
	if (!job_ready && !job_dead) {
		gpu_cmd_auto_locked();
	}
	bool ok = job_ready && !job_dead;
	if (ok) {
		(void)job_ensure_irq_locked();
	}
	gpu_unlock();
	return ok;
}

uint64_t
cepheus_gpu_kernel_entry(void)
{
	gpu_lock();
	uint64_t e = job_ok() ? (gpu_ram_pa + AU_GL2) | 3 : 0;
	gpu_unlock();
	return e;
}

bool
cepheus_gpu_forget(uint32_t asid)
{
	gpu_lock();
	if (!gpu_smmu) {
		gpu_unlock();
		return false;
	}
	*(volatile uint32_t *)(gpu_smmu + 0x8610) = asid;               /* TLBIASID, TLBSYNC, TLBSTATUS of bank 0 */
	__asm__ volatile ("dsb sy" ::: "memory");
	*(volatile uint32_t *)(gpu_smmu + 0x87f0) = 0;
	__asm__ volatile ("dsb sy" ::: "memory");
	bool ok = false;
	for (unsigned t = 0; t < 1000; ++t) {
		if (!(gpu_rd(gpu_smmu, 0x87f4) & 1)) {
			ok = true;
			break;
		}
		delay(10);
	}
	if (!ok) {
		printf("CEPHEUS GPU: la SMMU no confirma que ha olvidado la memoria %u\n", asid);
	}
	gpu_unlock();
	return ok;
}

/* The fence alone is not enough to change tables: a process can write it. The GPU itself has to say that it is idle. */
static bool
job_idle(void)
{
	for (unsigned t = 0; t < 1000; ++t) {
		if (job_reg(0x806) == job_reg(0x807) && !(job_reg(0x210) & 0xfffffffeu)) {
			return true;
		}
		delay(10);
	}
	return false;
}

static enum gpu_job_result
cepheus_gpu_submit_locked(uint64_t root, uint32_t asid, const uint32_t *pkt, uint32_t n, bool use_irq, uint32_t *out_fence)
{
	uint32_t ring[264];
	if (!job_ok() || n == 0 || n > 256 || !job_idle()) {
		return GPU_JOB_LOST;
	}
	if (use_irq && !job_ensure_irq_locked()) {
		use_irq = false;
	}
	if (!gpu_table(root | (uint64_t)asid << 48)) {
		return GPU_JOB_LOST;
	}
	ring[0] = 0x70460001u;  /* CP_EVENT_WRITE CACHE_INVALIDATE */
	ring[1] = 49u;
	ring[2] = 0x70268000u;  /* CP_WAIT_FOR_IDLE */
	memcpy(ring + 3, pkt, 4 * n);
	ring[3 + n] = 0x70268000u;  /* CP_WAIT_FOR_IDLE */
	const bool good = job_run(ring, n + 4, use_irq);
	if (out_fence) {
		*out_fence = job_seq;
	}
	if (!good && (job_dead || !job_fsr)) {
		job_irq_enabled = false;
		return GPU_JOB_LOST;                                    /* job_reset() has put the kernel's table back */
	}
	if (!job_idle()) {
		printf("CEPHEUS GPU: orden %u: el aviso ha llegado, pero la GPU sigue trabajando\n", job_seq);
		job_dead = !job_reset();
		job_irq_enabled = false;
		return GPU_JOB_LOST;
	}
	if (!gpu_table(gpu_ram_pa + AU_GL1)) {
		job_dead = true;
		return GPU_JOB_LOST;
	}
	return good ? GPU_JOB_OK : GPU_JOB_FAULT;
}

enum gpu_job_result
cepheus_gpu_job(uint64_t root, uint32_t asid, const uint32_t *pkt, uint32_t n)
{
	gpu_lock();
	enum gpu_job_result r = cepheus_gpu_submit_locked(root, asid, pkt, n, false, NULL);
	gpu_unlock();
	return r;
}

enum gpu_job_result
cepheus_gpu_submit_ib(uint64_t root, uint32_t asid, uint64_t ib_gpu_va, uint32_t ib_dwords, uint32_t *out_fence)
{
	uint32_t ib_pkt[4] = {
		gpu_pm4_type7(0x3fu, 3u),
		(uint32_t)ib_gpu_va,
		(uint32_t)(ib_gpu_va >> 32),
		ib_dwords & 0xfffffu,
	};
	gpu_lock();
	enum gpu_job_result r = cepheus_gpu_submit_locked(root, asid, ib_pkt, 4, true, out_fence);
	gpu_unlock();
	return r;
}

enum gpu_job_result
cepheus_gpu_submit_pm4(uint64_t root, uint32_t asid, const uint32_t *pkt, uint32_t n, uint32_t *out_fence)
{
	gpu_lock();
	enum gpu_job_result r = cepheus_gpu_submit_locked(root, asid, pkt, n, true, out_fence);
	gpu_unlock();
	return r;
}

static void
gpu_cmd_run(const char *args)
{
	uint32_t n = 0, i = 0;
	while (*args == ' ') {
		++args;
	}
	for (; *args >= '0' && *args <= '9' && n < 1000000; ++args) {
		n = 10 * n + (uint32_t)(*args - '0');
	}
	const bool irq = gpu_cmd(args, " irq") != NULL;
	if (n == 0 || n > 100000 || (*args && !irq)) {
		printf("CEPHEUS GPU: uso: g run N [irq], N de 1 a 100000\n");
		return;
	}
	if (!job_ok() || (irq && !job_irq_setup()) || !job_wr(AU_CORE(0x38), irq ? JOB_INTS : 0)) {
		return;
	}
	uint64_t total = 0, worst = 0, ns;
	const uint32_t before = job_irqs;
	for (; i < n; ++i) {
		const uint32_t pkt[4] = { 0x703d8003, AU_VA_DATA, 0, job_seq + 1 };         /* CP_MEM_WRITE */
		uint64_t t = mach_absolute_time();
		if (!job_run(pkt, 4, irq)) {
			break;
		}
		absolutetime_to_nanoseconds(mach_absolute_time() - t, &ns);
		total += ns;
		worst = ns > worst ? ns : worst;
		au_flush(AU_DATA, 0x40);
		if (*(volatile uint32_t *)au_ram(AU_DATA) != job_seq) {
			printf("CEPHEUS GPU: orden %u: el aviso ha llegado antes que el dato\n", job_seq);
			break;
		}
	}
	if (!job_dead) {
		(void)job_wr(AU_CORE(0x38), 0);
	}
	printf("CEPHEUS GPU: run: %u de %u ordenes%s; media %llu ns, peor %llu ns, interrupciones %u\n", i, n, i < n ? ": PARADA" : irq && job_irqs - before != n ? ": acaban, pero faltan interrupciones" : ": SUPERADA",
	    i ? total / i : 0, worst, job_irqs - before);
}

static void
gpu_cmd_bad(const char *args)
{
	static const uint32_t mem[4] = { 0x703d8003, 0x20000000, 0, 0xbad };
	static const uint32_t op[1] = { 0x707f0000 | 1u << 15 };          /* opcode 0x7f, no words */
	static const uint32_t reg[2] = { 0x400e0001, 1 };                 /* 0xe00 = 1 */
	static const uint32_t hang[7] = { 0x70bc8006, 3 | 1u << 4, AU_VA_DATA + 0x80, 0, 1, 0xffffffff, 16 };     /* CP_WAIT_REG_MEM */
	static const struct { const char *name; const uint32_t *pkt; uint32_t n; } bad[] = {
		{ " mem", mem, 4 }, { " op", op, 1 }, { " reg", reg, 2 }, { " hang", hang, 7 },
	};
	unsigned i = 0;
	while (i < 4 && !gpu_cmd(args, bad[i].name)) {
		++i;
	}
	if (i == 4) {
		printf("CEPHEUS GPU: uso: g bad mem | op | reg | hang\n");
		return;
	}
	if (job_ok()) {
		bool passed = job_run(bad[i].pkt, bad[i].n, false);
		printf("CEPHEUS GPU: bad: %s\n", passed ? "la GPU no ha avisado del fallo" : "fallo detectado, el kernel sigue");
	}
}

static void
gpu_cmd_fastboot(const char *args)
{
	bool warm = gpu_cmd(args, " warm") != NULL;
	vm_offset_t spmi_core = ml_io_map(0x0c440000u, 0x2000u);
	vm_offset_t spmi_cnfg = ml_io_map(0x0c40a000u, 0x1000u);
	vm_offset_t spmi_obs = ml_io_map(0x0e600000u, 0x10000u);
	uint16_t apid = 0xffffu;
	uint32_t owner = 0xffu;
	uint8_t old_spare = 0, new_spare = 0, rb_spare = 0;
	bool wr_ok = false;

	if (spmi_core && spmi_cnfg && spmi_obs) {
		uint32_t count = gpu_rd(spmi_core, 4) & 0x7ffu;
		if (count > 0 && count <= 512) {
			for (uint32_t i = 0; i < count; ++i) {
				uint32_t map = gpu_rd(spmi_core, 0x900u + 4u * i);
				if (map == 0 || ((map >> 8) & 0xfffu) != 0x008u) {
					continue;
				}
				uint32_t own = gpu_rd(spmi_cnfg, 0x700u + 4u * i) & 7u;
				if (apid == 0xffffu || own == 0) {
					apid = (uint16_t)i;
					owner = own;
				}
			}
		}
		if (apid != 0xffffu) {
			uint32_t off = 0x80u * apid;
			uint32_t status = 0;
			bool rd_ok = false;
			__asm__ volatile ("dmb oshst" ::: "memory");
			*(volatile uint32_t *)(spmi_obs + off) = (1u << 27) | (0x8fu << 4);
			__asm__ volatile ("dsb osh" ::: "memory");
			for (unsigned i = 0; i < 1000; ++i) {
				status = gpu_rd(spmi_obs, off + 0x08u);
				if (status & 1u) {
					if (!(status & 0x0eu)) {
						old_spare = (uint8_t)gpu_rd(spmi_obs, off + 0x18u);
						rd_ok = true;
					}
					break;
				}
				delay(1);
			}
			new_spare = (uint8_t)((old_spare & 0x01u) | (0x2u << 1));
			if (rd_ok && owner == 0) {
				vm_offset_t spmi_chnl = ml_io_map(0x0c600000u + 0x10000u * apid, 0x1000u);
				if (spmi_chnl) {
					*(volatile uint32_t *)(spmi_chnl + 0x10u) = new_spare;
					__asm__ volatile ("dmb oshst" ::: "memory");
					*(volatile uint32_t *)(spmi_chnl + 0x00u) = (0u << 27) | (0x8fu << 4);
					__asm__ volatile ("dsb osh" ::: "memory");
					for (unsigned i = 0; i < 1000; ++i) {
						status = gpu_rd(spmi_chnl, 0x08u);
						if (status & 1u) {
							if (!(status & 0x0eu)) {
								wr_ok = true;
							}
							break;
						}
						delay(1);
					}
				}
			}
			if (wr_ok) {
				__asm__ volatile ("dmb oshst" ::: "memory");
				*(volatile uint32_t *)(spmi_obs + off) = (1u << 27) | (0x8fu << 4);
				__asm__ volatile ("dsb osh" ::: "memory");
				for (unsigned i = 0; i < 1000; ++i) {
					status = gpu_rd(spmi_obs, off + 0x08u);
					if (status & 1u) {
						if (!(status & 0x0eu)) {
							rb_spare = (uint8_t)gpu_rd(spmi_obs, off + 0x18u);
						}
						break;
					}
					delay(1);
				}
			}
		}
	}

	uint32_t rb_imem = 0;
	vm_offset_t imem = ml_io_map(0x146bf000u, 0x1000u);
	if (imem) {
		*(volatile uint32_t *)(imem + 0x65cu) = 0x77665500u;
		__asm__ volatile ("dmb oshst; dsb sy" ::: "memory");
		rb_imem = *(volatile uint32_t *)(imem + 0x65cu);
		__asm__ volatile ("dmb oshld" ::: "memory");
	}

	printf("CEPHEUS GPU: fastboot: pon apid=%u owner=%u spare %#x->%#x (rb=%#x ok=%d) imem=%#x warm=%d\n",
	    apid, owner, old_spare, new_spare, rb_spare, wr_ok, rb_imem, warm);
	delay(200000);

	if (!warm) {
		uint64_t r[4] = { 0x84000009ULL, 0, 0, 0 };
		gpu_smc(r);
		printf("CEPHEUS GPU: fastboot: PSCI_SYSTEM_RESET returned %#llx\n", (unsigned long long)r[0]);
		delay(100000);
		uint64_t r2[4] = { 0xc4000012ULL, 0, 0, 0 };
		gpu_smc(r2);
		printf("CEPHEUS GPU: fastboot: PSCI_SYSTEM_RESET2 returned %#llx\n", (unsigned long long)r2[0]);
	} else {
		uint64_t r2[4] = { 0xc4000012ULL, 0, 0, 0 };
		gpu_smc(r2);
		printf("CEPHEUS GPU: fastboot: PSCI_SYSTEM_RESET2 returned %#llx\n", (unsigned long long)r2[0]);
		delay(100000);
		uint64_t r[4] = { 0x84000009ULL, 0, 0, 0 };
		gpu_smc(r);
		printf("CEPHEUS GPU: fastboot: PSCI_SYSTEM_RESET returned %#llx\n", (unsigned long long)r[0]);
	}
}

void
cepheus_gpu_console(const char *line)
{
	while (*line == ' ') {
		++line;
	}
	if (gpu_cmd(line, "fastboot")) {
		gpu_cmd_fastboot(gpu_cmd(line, "fastboot"));
		return;
	}
	if (gpu_cmd(line, "vm")) {
		uint32_t n = 0;
		if (gpu_words(gpu_cmd(line, "vm"), &n, 1) >= 0 && n <= 0x10000) {
			gpu_lock();
			bool ok = job_ok();
			gpu_unlock();
			if (ok) {
				cepheus_gpu_vm_test(n);
			}
		}
		return;
	}
	gpu_lock();
	if (!gpu_map()) {
		gpu_unlock();
		printf("CEPHEUS GPU: no se pudieron mapear las ventanas del GCC o del gpucc\n");
		return;
	}
	if (!strncmp(line, "survey", 6) && (line[6] == 0 || line[6] == ' ')) {
		gpu_survey();
	} else if (!strncmp(line, "g1", 2) && (line[2] == 0 || line[2] == ' ')) {
		(void)gpu_g1();
	} else if (!strncmp(line, "smmu", 4) && (line[4] == 0 || line[4] == ' ')) {
		gpu_smmu_cmd(line + 4);
	} else if (gpu_cmd(line, "w")) {
		gpu_cmd_w(gpu_cmd(line, "w"), false);
	} else if (gpu_cmd(line, "wq")) {
		gpu_cmd_w(gpu_cmd(line, "wq"), true);
	} else if (gpu_cmd(line, "wm")) {
		gpu_cmd_wm(gpu_cmd(line, "wm"));
	} else if (gpu_cmd(line, "poll")) {
		gpu_cmd_poll(gpu_cmd(line, "poll"));
	} else if (gpu_cmd(line, "ram")) {
		gpu_cmd_ram(gpu_cmd(line, "ram"));
	} else if (gpu_cmd(line, "rr")) {
		gpu_cmd_rr(gpu_cmd(line, "rr"));
	} else if (gpu_cmd(line, "rw")) {
		gpu_cmd_rw(gpu_cmd(line, "rw"));
	} else if (gpu_cmd(line, "el")) {
		gpu_cmd_el();
	} else if (gpu_cmd(line, "zap")) {
		(void)gpu_cmd_zap(gpu_cmd(line, "zap"));
	} else if (gpu_cmd(line, "auto")) {
		gpu_cmd_auto();
	} else if (gpu_cmd(line, "gic")) {
		gpu_cmd_gic();
	} else if (gpu_cmd(line, "run")) {
		gpu_cmd_run(gpu_cmd(line, "run"));
	} else if (gpu_cmd(line, "reset")) {
		if (job_ok()) {
			job_dead = !job_reset();
			job_irq_enabled = false;
			printf("CEPHEUS GPU: %s\n", job_dead ? "reinicio FALLIDO: la GPU queda parada hasta el proximo arranque" : "=== GPU RECUPERADA ===");
		}
	} else if (gpu_cmd(line, "bad")) {
		gpu_cmd_bad(gpu_cmd(line, "bad"));
	} else if (gpu_cmd(line, "scm")) {
		gpu_cmd_scm(gpu_cmd(line, "scm"));
	} else if (line[0] == 'r' && (line[1] == 0 || line[1] == ' ')) {
		gpu_read(line + 1);
	} else {
		printf("CEPHEUS GPU: comandos: survey | g1 | smmu [map|cb N|wtest|gtest] | r | w | wq | wm | poll | ram | rr | rw | el | scm | zap | auto | gic | run N [irq] | reset | vm [N] | bad mem/op/reg/hang | fastboot [warm]\n");
	}
	gpu_unlock();
}

/* Called over and over by the thread that also runs the console, so the two never touch the GPU at the same time. */
void
cepheus_gpu_tick(void)
{
	static int enabled = -1;
	clock_sec_t secs;
	clock_usec_t usecs;
	if (enabled < 0) {
		enabled = 0;
		PE_parse_boot_argn("cepheusgpu", &enabled, sizeof(enabled));
	}
	if (enabled != 1) {
		return;
	}
	clock_get_system_microtime(&secs, &usecs);
	if (secs >= 60) {
		enabled = 0;
		cepheus_gpu_console("auto");
	}
}
#endif /* ARM64_BOARD_CONFIG_SWEET */
