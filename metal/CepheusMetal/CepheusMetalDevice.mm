/*
 * Native iOS 16 Metal plugin bundle for Adreno 640 (CepheusMetal.bundle).
 *
 * Stage 2:
 *   - Loaded by Metal.framework via IOAcceleratorES MetalPluginName/MetalPluginClassName.
 *   - Opens CepheusGPUUserClient, triggers automatic Adreno 640 bring-up from /Developer/fw.
 *   - Runs once-per-process end-to-end hardware verification:
 *       Test A: Userspace BO allocation + CPU map + CP_INDIRECT_BUFFER (CP_MEM_WRITE + CP_MEM_TO_MEM).
 *       Test B: Zero-copy IOSurface import (64x64 BGRA8) + real Adreno 640 2D hardware solid fill.
 *   - When boot-arg cepheusmetal=2, closes and returns nil so CoreAnimation continues on CPU.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/sysctl.h>
#include "cepheus_gpu_abi.h"
#include "CepheusA640PM4.h"

@interface _MTLDevice : NSObject
@end

typedef mach_port_t io_object_t;
typedef io_object_t io_service_t;
typedef io_object_t io_connect_t;
typedef kern_return_t IOReturn;

typedef kern_return_t (*fn_IOServiceOpen)(io_service_t, task_port_t, uint32_t, io_connect_t *);
typedef kern_return_t (*fn_IOServiceClose)(io_connect_t);
typedef kern_return_t (*fn_IOConnectCallStructMethod)(mach_port_t, uint32_t, const void *, size_t, void *, size_t *);
typedef kern_return_t (*fn_IOConnectCallScalarMethod)(mach_port_t, uint32_t, const uint64_t *, uint32_t, uint64_t *, uint32_t *);
typedef kern_return_t (*fn_IOConnectMapMemory64)(io_connect_t, uint32_t, task_port_t, mach_vm_address_t *, mach_vm_size_t *, uint32_t);
typedef kern_return_t (*fn_IOConnectUnmapMemory64)(io_connect_t, uint32_t, task_port_t, mach_vm_address_t);

struct CepheusIOKit {
    fn_IOServiceOpen open;
    fn_IOServiceClose close;
    fn_IOConnectCallStructMethod callStruct;
    fn_IOConnectCallScalarMethod callScalar;
    fn_IOConnectMapMemory64 mapMem;
    fn_IOConnectUnmapMemory64 unmapMem;
};

static bool loadIOKit(struct CepheusIOKit *ik) {
    void *h = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW | RTLD_LOCAL);
    if (!h) return false;
    ik->open = (fn_IOServiceOpen)dlsym(h, "IOServiceOpen");
    ik->close = (fn_IOServiceClose)dlsym(h, "IOServiceClose");
    ik->callStruct = (fn_IOConnectCallStructMethod)dlsym(h, "IOConnectCallStructMethod");
    ik->callScalar = (fn_IOConnectCallScalarMethod)dlsym(h, "IOConnectCallScalarMethod");
    ik->mapMem = (fn_IOConnectMapMemory64)dlsym(h, "IOConnectMapMemory64");
    ik->unmapMem = (fn_IOConnectUnmapMemory64)dlsym(h, "IOConnectUnmapMemory64");
    return ik->open && ik->close && ik->callStruct && ik->callScalar && ik->mapMem && ik->unmapMem;
}

static void klogf(const struct CepheusIOKit *ik, io_connect_t conn, const char *fmt, ...) {
    char buf[CEPHEUS_GPU_MAX_LOG_BYTES];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((size_t)n >= sizeof(buf)) n = (int)sizeof(buf) - 1;
    ik->callStruct(conn, kCepheusGpuLog, buf, (size_t)n + 1, NULL, NULL);
}

static uint64_t nowMicros(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (mach_absolute_time() * tb.numer) / (tb.denom * 1000ULL);
}

static int getMetalMode(void) {
    char args[1024] = {};
    size_t len = sizeof(args) - 1;
    if (sysctlbyname("kern.bootargs", args, &len, NULL, 0) != 0) return 0;
    const char *p = strstr(args, "cepheusmetal=");
    if (!p) return 0;
    return atoi(p + strlen("cepheusmetal="));
}

static void runStage2SelfTest(const struct CepheusIOKit *ik, io_connect_t conn) {
    struct cepheus_gpu_info info = {};
    size_t infoLen = sizeof(info);
    IOReturn kr = ik->callStruct(conn, kCepheusGpuGetInfo, NULL, 0, &info, &infoLen);
    if (kr != KERN_SUCCESS || !info.gpu_ready) {
        klogf(ik, conn, "GetInfo failed kr=0x%x ready=%u", kr, info.gpu_ready);
        return;
    }
    klogf(ik, conn, "GetInfo OK gpu_id=0x%x ready=%u gmem=0x%x asid=%u va_start=0x%llx",
          info.gpu_id, info.gpu_ready, info.gmem_size, info.asid,
          (unsigned long long)info.va_start);

    /* Allocate 16 KiB IB BO and 16 KiB data BO */
    struct cepheus_gpu_alloc_in ain = { .size = 16384, .flags = 0, .reserved = 0 };
    struct cepheus_gpu_alloc_out ib = {}, data = {};
    size_t outLen = sizeof(ib);
    if (ik->callStruct(conn, kCepheusGpuAllocBO, &ain, sizeof(ain), &ib, &outLen) != KERN_SUCCESS) {
        klogf(ik, conn, "AllocBO ib failed");
        return;
    }
    outLen = sizeof(data);
    if (ik->callStruct(conn, kCepheusGpuAllocBO, &ain, sizeof(ain), &data, &outLen) != KERN_SUCCESS) {
        klogf(ik, conn, "AllocBO data failed");
        uint64_t h = ib.handle;
        ik->callScalar(conn, kCepheusGpuFreeBO, &h, 1, NULL, NULL);
        return;
    }

    mach_vm_address_t ibCPU = 0, dataCPU = 0;
    mach_vm_size_t ibSize = 0, dataSize = 0;
    kr = ik->mapMem(conn, ib.handle, mach_task_self(), &ibCPU, &ibSize, 1 /* kIOMapAnywhere */);
    if (kr != KERN_SUCCESS || !ibCPU) {
        klogf(ik, conn, "mapMem ib failed kr=0x%x", kr);
        goto cleanup_bos;
    }
    kr = ik->mapMem(conn, data.handle, mach_task_self(), &dataCPU, &dataSize, 1 /* kIOMapAnywhere */);
    if (kr != KERN_SUCCESS || !dataCPU) {
        klogf(ik, conn, "mapMem data failed kr=0x%x", kr);
        goto cleanup_maps;
    }

    /* ---------------- Test A: Userspace BO + CP_INDIRECT_BUFFER ---------------- */
    {
        volatile uint32_t *d = (volatile uint32_t *)dataCPU;
        uint32_t *cmd = (uint32_t *)ibCPU;
        d[0] = 0;
        d[1] = 0;
        d[2] = 0xdeadbeefu;

        uint32_t dw = 0;
        dw += a640_emit_mem_write32(cmd + dw, data.gpu_va + 0, 0x54454d43u); /* "CMET" */
        dw += a640_emit_mem_to_mem32(cmd + dw, data.gpu_va + 4, data.gpu_va + 8);

        struct cepheus_gpu_submit_ib_in sin = {
            .ib_handle = ib.handle,
            .ib_offset = 0,
            .ib_dwords = dw,
            .flags = 0,
        };
        struct cepheus_gpu_submit_out sout = {};
        size_t slen = sizeof(sout);
        uint64_t t0 = nowMicros();
        kr = ik->callStruct(conn, kCepheusGpuSubmitIB, &sin, sizeof(sin), &sout, &slen);
        uint64_t dt = nowMicros() - t0;

        bool passA = (kr == KERN_SUCCESS && sout.status == kCepheusGpuStatusOK &&
                      d[0] == 0x54454d43u && d[1] == 0xdeadbeefu);
        klogf(ik, conn, "Test A (BO+IB): %s kr=0x%x st=%u fence=%u d0=0x%08x d1=0x%08x %lluus",
              passA ? "PASS" : "FAIL", kr, sout.status, sout.fence_seq, d[0], d[1],
              (unsigned long long)dt);
    }

    /* ---- Test B: Zero-copy IOSurface + Adreno 640 2D hardware solid fill ---- */
    {
        const uint32_t W = 64, H = 64, BPR = 256;
        NSDictionary *props = @{
            (__bridge NSString *)kIOSurfaceWidth: @(W),
            (__bridge NSString *)kIOSurfaceHeight: @(H),
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @(BPR),
            (__bridge NSString *)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        };
        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!surf) {
            klogf(ik, conn, "Test B: IOSurfaceCreate failed");
            goto cleanup_maps;
        }
        uint32_t sid = IOSurfaceGetID(surf);
        IOSurfaceLock(surf, 0, NULL);
        memset(IOSurfaceGetBaseAddress(surf), 0x11, (size_t)BPR * H);
        IOSurfaceUnlock(surf, 0, NULL);

        struct cepheus_gpu_import_in iin = { .surface_id = sid, .flags = 0 };
        struct cepheus_gpu_import_out iout = {};
        size_t ilen = sizeof(iout);
        kr = ik->callStruct(conn, kCepheusGpuImportIOSurface, &iin, sizeof(iin), &iout, &ilen);
        if (kr != KERN_SUCCESS) {
            klogf(ik, conn, "Test B: ImportIOSurface(id=%u) failed kr=0x%x", sid, kr);
            CFRelease(surf);
            goto cleanup_maps;
        }

        volatile uint32_t *flushPtr = (volatile uint32_t *)(dataCPU + 0x100);
        *flushPtr = 0;

        uint32_t *cmd = (uint32_t *)ibCPU;
        const uint32_t sentinel = 0x12345678u;
        uint32_t dw = a640_emit_2d_solid_fill(
            cmd, iout.gpu_va, W, H, iout.bytes_per_row,
            0x99, 0x66, 0x33, 0xff,
            data.gpu_va + 0x100, sentinel);

        struct cepheus_gpu_submit_ib_in sin = {
            .ib_handle = ib.handle,
            .ib_offset = 0,
            .ib_dwords = dw,
            .flags = 0,
        };
        struct cepheus_gpu_submit_out sout = {};
        size_t slen = sizeof(sout);
        uint64_t t0 = nowMicros();
        kr = ik->callStruct(conn, kCepheusGpuSubmitIB, &sin, sizeof(sin), &sout, &slen);
        uint64_t dt = nowMicros() - t0;

        IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
        const uint8_t *base = (const uint8_t *)IOSurfaceGetBaseAddress(surf);
        uint32_t actualBPR = (uint32_t)IOSurfaceGetBytesPerRow(surf);
        uint32_t good = 0, firstBad = 0;
        uint32_t want = 0xff336699u;
        for (uint32_t y = 0; y < H; ++y) {
            const uint32_t *row = (const uint32_t *)(base + (size_t)y * actualBPR);
            for (uint32_t x = 0; x < W; ++x) {
                uint32_t px = row[x];
                if (px == want) {
                    good++;
                } else if (firstBad == 0) {
                    firstBad = px;
                }
            }
        }
        IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);

        bool passB = (kr == KERN_SUCCESS && sout.status == kCepheusGpuStatusOK &&
                      good == W * H && *flushPtr == sentinel);
        klogf(ik, conn, "Test B (IOSurface 2D blit): %s id=%u st=%u fence=%u px=%u/%u want=0x%08x bad=0x%08x ts=0x%08x %lluus",
              passB ? "PASS" : "FAIL", sid, sout.status, sout.fence_seq, good, W * H,
              want, firstBad, *flushPtr, (unsigned long long)dt);

        uint64_t sh = iout.handle;
        ik->callScalar(conn, kCepheusGpuFreeBO, &sh, 1, NULL, NULL);
        CFRelease(surf);
    }

cleanup_maps:
    if (dataCPU) ik->unmapMem(conn, data.handle, mach_task_self(), dataCPU);
    if (ibCPU) ik->unmapMem(conn, ib.handle, mach_task_self(), ibCPU);
cleanup_bos:
    {
        uint64_t h1 = data.handle, h2 = ib.handle;
        ik->callScalar(conn, kCepheusGpuFreeBO, &h1, 1, NULL, NULL);
        ik->callScalar(conn, kCepheusGpuFreeBO, &h2, 1, NULL, NULL);
    }
}

@interface CepheusMetalDevice : _MTLDevice
- (instancetype)initWithAcceleratorPort:(unsigned)port;
@end

@implementation CepheusMetalDevice
- (instancetype)initWithAcceleratorPort:(unsigned)port {
    static int s_tested = 0;
    struct CepheusIOKit ik = {};
    if (loadIOKit(&ik)) {
        io_connect_t conn = 0;
        IOReturn kr = ik.open(port, mach_task_self(), 0, &conn);
        if (kr == KERN_SUCCESS && conn) {
            klogf(&ik, conn, "entered initWithAcceleratorPort port=0x%x mode=%d",
                  port, getMetalMode());
            if (__sync_bool_compare_and_swap(&s_tested, 0, 1)) {
                runStage2SelfTest(&ik, conn);
            }
            ik.close(conn);
        }
    }
    /* Stage 2 keeps CoreAnimation on CPU while verifying kernel ABI + 2D blit. */
    return nil;
}
@end
