/*
 * Native iOS 16 Metal plugin bundle for Qualcomm Adreno 640 (CepheusMetal.bundle).
 *
 * Stage 3:
 *   - Fixes _MTLDevice init/dealloc lifecycle (`self = [super init]`).
 *   - Implements native Metal object stack backed by CepheusGPUUserClient + Adreno 640 PM4:
 *       CepheusMetalDevice, CepheusMetalCommandQueue, CepheusMetalCommandBuffer,
 *       CepheusMetalBlitCommandEncoder, CepheusMetalBuffer, CepheusMetalTexture.
 *   - Runs once-per-boot 5-part hardware acceptance suite inside backboardd:
 *       Test A: Low-level BO + CP_INDIRECT_BUFFER (CP_MEM_WRITE + CP_MEM_TO_MEM)
 *       Test B: Zero-copy IOSurface 64x64 BGRA8 2D hardware solid fill
 *       Test C: Metal API MTLTexture/IOSurface -> IOSurface 128x128 2D hardware copy
 *       Test D: Full-screen Mi 9 (1080x2340) BGRA8 IOSurface 2D hardware blit benchmark
 *       Test E: Metal API MTLBuffer 256 KiB hardware fill + copy
 *   - When boot-arg cepheusmetal=2: returns nil cleanly after acceptance so SpringBoard
 *     runs on CPU without crashing backboardd. When cepheusmetal=3: returns self.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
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

@class CepheusMetalDevice;
@class CepheusMetalCommandQueue;
@class CepheusMetalCommandBuffer;
@class CepheusMetalBuffer;
@class CepheusMetalTexture;

@interface CepheusMetalDevice : _MTLDevice {
@public
    struct CepheusIOKit _ik;
    io_connect_t _conn;
    struct cepheus_gpu_info _info;
    BOOL _ready;
    BOOL _connClosed;
    uint64_t _registryID;
}
- (instancetype)initWithAcceleratorPort:(unsigned)port;
- (void)klogf:(const char *)fmt, ... __attribute__((format(printf, 1, 2)));
- (BOOL)allocBO:(NSUInteger)size handle:(uint32_t *)outHandle gpuVA:(uint64_t *)outVA alignedSize:(uint64_t *)outAligned;
- (BOOL)mapBO:(uint32_t)handle cpuVA:(void **)outCPU size:(uint64_t *)outSize;
- (void)unmapAndFreeBO:(uint32_t)handle cpuVA:(void *)cpuVA;
- (void)freeBO:(uint32_t)handle;
- (BOOL)importIOSurface:(IOSurfaceRef)surf handle:(uint32_t *)outHandle gpuVA:(uint64_t *)outVA bpr:(uint32_t *)outBPR alignedSize:(uint64_t *)outAligned;
- (BOOL)submitIB:(uint32_t)ibHandle offset:(uint32_t)offset dwords:(uint32_t)dwords outFence:(uint32_t *)outFence outStatus:(uint32_t *)outStatus;
- (void)closeConnection;

/* MTLDevice subset */
- (NSString *)name;
- (uint64_t)registryID;
- (BOOL)hasUnifiedMemory;
- (uint64_t)recommendedMaxWorkingSetSize;
- (NSUInteger)maxBufferLength;
- (MTLSize)maxThreadsPerThreadgroup;
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily;
- (id)newCommandQueue;
- (id)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount;
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (id)newBufferWithBytes:(const void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options;
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor;
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor iosurface:(IOSurfaceRef)iosurface plane:(NSUInteger)plane;
@end

/* ----------------------------- CepheusMetalBuffer ----------------------------- */
@interface CepheusMetalBuffer : NSObject
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly) NSUInteger length;
@property (nonatomic, readonly) uint64_t alignedSize;
@property (nonatomic, readonly) uint32_t boHandle;
@property (nonatomic, readonly) uint64_t gpuAddress;
@property (nonatomic, readonly) void *contents;
@property (nonatomic, readonly) MTLResourceOptions resourceOptions;
@property (nonatomic, readonly) MTLStorageMode storageMode;
@property (nonatomic, readonly) MTLCPUCacheMode cpuCacheMode;
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device length:(NSUInteger)length options:(MTLResourceOptions)options;
- (void)didModifyRange:(NSRange)range;
@end

@implementation CepheusMetalBuffer
- (instancetype)initWithDevice:(CepheusMetalDevice *)device length:(NSUInteger)length options:(MTLResourceOptions)options {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _length = length;
    _resourceOptions = options;
    _storageMode = (MTLStorageMode)((options >> MTLResourceStorageModeShift) & 0xf);
    _cpuCacheMode = (MTLCPUCacheMode)(options & 0xf);
    uint64_t mapSize = 0;
    if (![device allocBO:length handle:&_boHandle gpuVA:&_gpuAddress alignedSize:&_alignedSize]) {
        return nil;
    }
    if (![device mapBO:_boHandle cpuVA:&_contents size:&mapSize]) {
        [device freeBO:_boHandle];
        _boHandle = 0;
        return nil;
    }
    return self;
}
- (void)didModifyRange:(NSRange)range {
    (void)range;
    if (_device && _boHandle) {
        uint64_t args[2] = { _boHandle, kCepheusGpuSyncCpuToGpu };
        _device->_ik.callScalar(_device->_conn, kCepheusGpuSyncBO, args, 2, NULL, NULL);
    }
}
- (void)dealloc {
    if (_device && _boHandle) {
        [_device unmapAndFreeBO:_boHandle cpuVA:_contents];
        _boHandle = 0;
        _contents = NULL;
    }
}
@end

/* ----------------------------- CepheusMetalTexture ----------------------------- */
@interface CepheusMetalTexture : NSObject
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly) MTLTextureType textureType;
@property (nonatomic, readonly) MTLPixelFormat pixelFormat;
@property (nonatomic, readonly) NSUInteger width;
@property (nonatomic, readonly) NSUInteger height;
@property (nonatomic, readonly) NSUInteger depth;
@property (nonatomic, readonly) NSUInteger mipmapLevelCount;
@property (nonatomic, readonly) NSUInteger arrayLength;
@property (nonatomic, readonly) NSUInteger sampleCount;
@property (nonatomic, readonly) MTLTextureUsage usage;
@property (nonatomic, readonly) MTLStorageMode storageMode;
@property (nonatomic, readonly) uint32_t boHandle;
@property (nonatomic, readonly) uint64_t gpuAddress;
@property (nonatomic, readonly) uint32_t bytesPerRow;
@property (nonatomic, readonly) uint64_t alignedSize;
@property (nonatomic, readonly) IOSurfaceRef iosurface;
@property (nonatomic, readonly) NSUInteger iosurfacePlane;
@property (nonatomic, readonly) void *cpuBase;
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLTextureDescriptor *)desc;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLTextureDescriptor *)desc iosurface:(IOSurfaceRef)surf plane:(NSUInteger)plane;
- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level withBytes:(const void *)bytes bytesPerRow:(NSUInteger)bpr;
- (void)getBytes:(void *)bytes bytesPerRow:(NSUInteger)bpr fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level;
@end

@implementation CepheusMetalTexture
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLTextureDescriptor *)desc {
    self = [super init];
    if (!self || !desc) return nil;
    _device = device;
    _textureType = desc.textureType;
    _pixelFormat = desc.pixelFormat;
    _width = desc.width;
    _height = desc.height;
    _depth = desc.depth;
    _mipmapLevelCount = desc.mipmapLevelCount;
    _arrayLength = desc.arrayLength;
    _sampleCount = desc.sampleCount;
    _usage = desc.usage;
    _storageMode = desc.storageMode;
    _bytesPerRow = (uint32_t)(((_width * 4u) + 63u) & ~63u);
    uint64_t need = (uint64_t)_bytesPerRow * (uint64_t)_height;
    if (need == 0) need = 16384;
    if (![device allocBO:need handle:&_boHandle gpuVA:&_gpuAddress alignedSize:&_alignedSize]) {
        return nil;
    }
    uint64_t mapSize = 0;
    if (![device mapBO:_boHandle cpuVA:&_cpuBase size:&mapSize]) {
        [device freeBO:_boHandle];
        _boHandle = 0;
        return nil;
    }
    return self;
}
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLTextureDescriptor *)desc iosurface:(IOSurfaceRef)surf plane:(NSUInteger)plane {
    self = [super init];
    if (!self || !desc || !surf) return nil;
    _device = device;
    _textureType = desc.textureType;
    _pixelFormat = desc.pixelFormat;
    _width = desc.width;
    _height = desc.height;
    _depth = desc.depth;
    _mipmapLevelCount = desc.mipmapLevelCount;
    _arrayLength = desc.arrayLength;
    _sampleCount = desc.sampleCount;
    _usage = desc.usage;
    _storageMode = desc.storageMode;
    _iosurface = (IOSurfaceRef)CFRetain(surf);
    _iosurfacePlane = plane;
    if (![device importIOSurface:surf handle:&_boHandle gpuVA:&_gpuAddress bpr:&_bytesPerRow alignedSize:&_alignedSize]) {
        CFRelease(_iosurface);
        _iosurface = NULL;
        return nil;
    }
    return self;
}
- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level withBytes:(const void *)bytes bytesPerRow:(NSUInteger)bpr {
    (void)level;
    uint8_t *dst = NULL;
    if (_iosurface) {
        IOSurfaceLock(_iosurface, 0, NULL);
        dst = (uint8_t *)IOSurfaceGetBaseAddress(_iosurface);
    } else {
        dst = (uint8_t *)_cpuBase;
    }
    if (dst && bytes) {
        for (NSUInteger y = 0; y < region.size.height; ++y) {
            memcpy(dst + (region.origin.y + y) * _bytesPerRow + region.origin.x * 4,
                   (const uint8_t *)bytes + y * bpr,
                   region.size.width * 4);
        }
    }
    if (_iosurface) IOSurfaceUnlock(_iosurface, 0, NULL);
}
- (void)getBytes:(void *)bytes bytesPerRow:(NSUInteger)bpr fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level {
    (void)level;
    const uint8_t *src = NULL;
    if (_iosurface) {
        IOSurfaceLock(_iosurface, kIOSurfaceLockReadOnly, NULL);
        src = (const uint8_t *)IOSurfaceGetBaseAddress(_iosurface);
    } else {
        src = (const uint8_t *)_cpuBase;
    }
    if (src && bytes) {
        for (NSUInteger y = 0; y < region.size.height; ++y) {
            memcpy((uint8_t *)bytes + y * bpr,
                   src + (region.origin.y + y) * _bytesPerRow + region.origin.x * 4,
                   region.size.width * 4);
        }
    }
    if (_iosurface) IOSurfaceUnlock(_iosurface, kIOSurfaceLockReadOnly, NULL);
}
- (void)dealloc {
    if (_device && _boHandle) {
        if (_iosurface) {
            [_device freeBO:_boHandle];
        } else {
            [_device unmapAndFreeBO:_boHandle cpuVA:_cpuBase];
        }
        _boHandle = 0;
        _cpuBase = NULL;
    }
    if (_iosurface) {
        CFRelease(_iosurface);
        _iosurface = NULL;
    }
}
@end

/* ----------------------------- CepheusMetalCommandBuffer ----------------------------- */
@interface CepheusMetalBlitCommandEncoder : NSObject
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithCommandBuffer:(CepheusMetalCommandBuffer *)cb;
- (void)fillBuffer:(CepheusMetalBuffer *)buffer range:(NSRange)range value:(uint8_t)value;
- (void)copyFromBuffer:(CepheusMetalBuffer *)sourceBuffer sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(CepheusMetalBuffer *)destinationBuffer destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size;
- (void)copyFromTexture:(CepheusMetalTexture *)sourceTexture sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize
              toTexture:(CepheusMetalTexture *)destinationTexture destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin;
- (void)endEncoding;
@end

#define CEPHEUS_IB_MAX_DWORDS ((16384u - 64u) / 4u)
#define CEPHEUS_IB_TS_OFFSET  (16384u - 64u)

@interface CepheusMetalCommandBuffer : NSObject {
@public
    CepheusMetalBuffer *_ibBO;
    uint32_t _ibDwords;
    NSMutableArray<id> *_retained;
    NSMutableArray<void (^)(id)> *_handlers;
}
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly, strong) CepheusMetalCommandQueue *commandQueue;
@property (nonatomic, readonly) MTLCommandBufferStatus status;
@property (nonatomic, readonly, strong) NSError *error;
@property (nonatomic, readonly) uint32_t lastFence;
@property (nonatomic, readonly) uint32_t lastStatus;
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithQueue:(CepheusMetalCommandQueue *)queue;
- (CepheusMetalBlitCommandEncoder *)blitCommandEncoder;
- (void)enqueue;
- (void)commit;
- (void)waitUntilScheduled;
- (void)waitUntilCompleted;
- (void)addCompletedHandler:(void (^)(id))block;
- (uint32_t *)ibWritePtr:(uint32_t *)outRemaining;
- (void)ibAdvance:(uint32_t)dwords;
- (void)keepAlive:(id)obj;
@end

@interface CepheusMetalCommandQueue : NSObject
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device;
- (CepheusMetalCommandBuffer *)commandBuffer;
- (CepheusMetalCommandBuffer *)commandBufferWithUnretainedReferences;
@end

@implementation CepheusMetalBlitCommandEncoder {
    CepheusMetalCommandBuffer *_cb;
    BOOL _ended;
}
- (instancetype)initWithCommandBuffer:(CepheusMetalCommandBuffer *)cb {
    self = [super init];
    if (!self) return nil;
    _cb = cb;
    return self;
}
- (void)fillBuffer:(CepheusMetalBuffer *)buffer range:(NSRange)range value:(uint8_t)value {
    if (_ended || !buffer || range.length == 0) return;
    [_cb keepAlive:buffer];
    uint64_t off = range.location;
    uint64_t len = range.length;
    if ((off & 63u) == 0 && (len & 63u) == 0) {
        uint32_t rem = 0;
        uint32_t *p = [_cb ibWritePtr:&rem];
        uint64_t tsVA = _cb->_ibBO.gpuAddress + CEPHEUS_IB_TS_OFFSET;
        uint32_t dw = a640_emit_2d_linear_fill(p, rem, buffer.gpuAddress + off, len, value, tsVA, 0x12345678u);
        [_cb ibAdvance:dw];
    } else if (buffer.contents) {
        memset((uint8_t *)buffer.contents + off, value, (size_t)len);
    }
}
- (void)copyFromBuffer:(CepheusMetalBuffer *)sourceBuffer sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(CepheusMetalBuffer *)destinationBuffer destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    if (_ended || !sourceBuffer || !destinationBuffer || size == 0) return;
    [_cb keepAlive:sourceBuffer];
    [_cb keepAlive:destinationBuffer];
    if ((sourceOffset & 63u) == 0 && (destinationOffset & 63u) == 0 && (size & 63u) == 0) {
        uint32_t rem = 0;
        uint32_t *p = [_cb ibWritePtr:&rem];
        uint64_t tsVA = _cb->_ibBO.gpuAddress + CEPHEUS_IB_TS_OFFSET;
        uint32_t dw = a640_emit_2d_linear_copy(
            p, rem, sourceBuffer.gpuAddress + sourceOffset,
            destinationBuffer.gpuAddress + destinationOffset, size, tsVA, 0x12345678u);
        [_cb ibAdvance:dw];
    } else if (sourceBuffer.contents && destinationBuffer.contents) {
        memcpy((uint8_t *)destinationBuffer.contents + destinationOffset,
               (const uint8_t *)sourceBuffer.contents + sourceOffset, size);
    }
}
- (void)copyFromTexture:(CepheusMetalTexture *)sourceTexture sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize
              toTexture:(CepheusMetalTexture *)destinationTexture destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin {
    (void)sourceSlice; (void)sourceLevel; (void)destinationSlice; (void)destinationLevel;
    if (_ended || !sourceTexture || !destinationTexture || sourceSize.width == 0 || sourceSize.height == 0) return;
    [_cb keepAlive:sourceTexture];
    [_cb keepAlive:destinationTexture];
    uint32_t rem = 0;
    uint32_t *p = [_cb ibWritePtr:&rem];
    if (rem >= 56u) {
        uint64_t tsVA = _cb->_ibBO.gpuAddress + CEPHEUS_IB_TS_OFFSET;
        uint32_t dw = a640_emit_2d_tex_copy(
            p,
            sourceTexture.gpuAddress, (uint32_t)sourceTexture.width, (uint32_t)sourceTexture.height, sourceTexture.bytesPerRow,
            (uint32_t)sourceOrigin.x, (uint32_t)sourceOrigin.y,
            destinationTexture.gpuAddress, destinationTexture.bytesPerRow,
            (uint32_t)destinationOrigin.x, (uint32_t)destinationOrigin.y,
            (uint32_t)sourceSize.width, (uint32_t)sourceSize.height,
            tsVA, 0x12345678u);
        [_cb ibAdvance:dw];
    }
}
- (void)endEncoding {
    _ended = YES;
}
@end

@implementation CepheusMetalCommandBuffer
- (instancetype)initWithQueue:(CepheusMetalCommandQueue *)queue {
    self = [super init];
    if (!self) return nil;
    _commandQueue = queue;
    _device = queue.device;
    _status = MTLCommandBufferStatusNotEnqueued;
    _retained = [NSMutableArray array];
    _handlers = [NSMutableArray array];
    _ibBO = [[CepheusMetalBuffer alloc] initWithDevice:_device length:16384 options:MTLResourceStorageModeShared];
    if (!_ibBO) return nil;
    return self;
}
- (uint32_t *)ibWritePtr:(uint32_t *)outRemaining {
    if (outRemaining) {
        *outRemaining = (_ibDwords < CEPHEUS_IB_MAX_DWORDS) ? (CEPHEUS_IB_MAX_DWORDS - _ibDwords) : 0;
    }
    return ((uint32_t *)_ibBO.contents) + _ibDwords;
}
- (void)ibAdvance:(uint32_t)dwords {
    _ibDwords += dwords;
}
- (void)keepAlive:(id)obj {
    if (obj) [_retained addObject:obj];
}
- (CepheusMetalBlitCommandEncoder *)blitCommandEncoder {
    return [[CepheusMetalBlitCommandEncoder alloc] initWithCommandBuffer:self];
}
- (void)enqueue {
    if (_status == MTLCommandBufferStatusNotEnqueued) {
        _status = MTLCommandBufferStatusEnqueued;
    }
}
- (void)commit {
    if (_status >= MTLCommandBufferStatusCommitted) return;
    _status = MTLCommandBufferStatusCommitted;
    BOOL ok = YES;
    if (_ibDwords > 0) {
        ok = [_device submitIB:_ibBO.boHandle offset:0 dwords:_ibDwords
                      outFence:&_lastFence outStatus:&_lastStatus] &&
             (_lastStatus == kCepheusGpuStatusOK);
    }
    _status = ok ? MTLCommandBufferStatusCompleted : MTLCommandBufferStatusError;
    [_retained removeAllObjects];
    for (void (^block)(id) in _handlers) {
        block(self);
    }
    [_handlers removeAllObjects];
}
- (void)waitUntilScheduled {
    if (_status < MTLCommandBufferStatusScheduled) [self commit];
}
- (void)waitUntilCompleted {
    if (_status < MTLCommandBufferStatusCompleted) [self commit];
}
- (void)addCompletedHandler:(void (^)(id))block {
    if (!block) return;
    if (_status >= MTLCommandBufferStatusCompleted) {
        block(self);
    } else {
        [_handlers addObject:[block copy]];
    }
}
@end

@implementation CepheusMetalCommandQueue
- (instancetype)initWithDevice:(CepheusMetalDevice *)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    return self;
}
- (CepheusMetalCommandBuffer *)commandBuffer {
    return [[CepheusMetalCommandBuffer alloc] initWithQueue:self];
}
- (CepheusMetalCommandBuffer *)commandBufferWithUnretainedReferences {
    return [[CepheusMetalCommandBuffer alloc] initWithQueue:self];
}
@end

/* ----------------------------- Stage 3 Acceptance Suite ----------------------------- */
static void runStage3Acceptance(CepheusMetalDevice *dev) {
    int passed = 0;

    [dev klogf:"GetInfo OK gpu_id=0x%x ready=%u gmem=0x%x asid=%u va_start=0x%llx",
     dev->_info.gpu_id, dev->_info.gpu_ready, dev->_info.gmem_size, dev->_info.asid,
     (unsigned long long)dev->_info.va_start];

    /* ---------------- Test A: Userspace BO + CP_INDIRECT_BUFFER ---------------- */
    {
        CepheusMetalBuffer *ib = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        CepheusMetalBuffer *data = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        bool ok = false;
        if (ib && data) {
            volatile uint32_t *d = (volatile uint32_t *)data.contents;
            uint32_t *cmd = (uint32_t *)ib.contents;
            d[0] = 0; d[1] = 0; d[2] = 0xdeadbeefu;
            uint32_t dw = 0;
            dw += a640_emit_mem_write32(cmd + dw, data.gpuAddress + 0, 0x54454d43u);
            dw += a640_emit_mem_to_mem32(cmd + dw, data.gpuAddress + 4, data.gpuAddress + 8);
            uint32_t fence = 0, st = 99;
            uint64_t t0 = nowMicros();
            BOOL sub = [dev submitIB:ib.boHandle offset:0 dwords:dw outFence:&fence outStatus:&st];
            uint64_t dt = nowMicros() - t0;
            ok = sub && st == kCepheusGpuStatusOK && d[0] == 0x54454d43u && d[1] == 0xdeadbeefu;
            [dev klogf:"Test A (BO+IB): %s st=%u fence=%u d0=0x%08x d1=0x%08x %lluus",
             ok ? "PASS" : "FAIL", st, fence, d[0], d[1], (unsigned long long)dt];
        } else {
            [dev klogf:"Test A (BO+IB): FAIL alloc"];
        }
        if (ok) passed++;
    }

    /* ---- Test B: Zero-copy IOSurface 64x64 BGRA8 2D hardware solid fill ---- */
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
        CepheusMetalBuffer *ib = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        CepheusMetalBuffer *ts = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        bool ok = false;
        if (surf && ib && ts) {
            IOSurfaceLock(surf, 0, NULL);
            memset(IOSurfaceGetBaseAddress(surf), 0x11, (size_t)BPR * H);
            IOSurfaceUnlock(surf, 0, NULL);

            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
            CepheusMetalTexture *tex = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
            if (tex) {
                volatile uint32_t *flushPtr = (volatile uint32_t *)ts.contents;
                *flushPtr = 0;
                const uint32_t sentinel = 0x12345678u;
                uint32_t dw = a640_emit_2d_solid_fill(
                    (uint32_t *)ib.contents, tex.gpuAddress, W, H, tex.bytesPerRow,
                    0x99, 0x66, 0x33, 0xff, ts.gpuAddress, sentinel);
                uint32_t fence = 0, st = 99;
                uint64_t t0 = nowMicros();
                BOOL sub = [dev submitIB:ib.boHandle offset:0 dwords:dw outFence:&fence outStatus:&st];
                uint64_t dt = nowMicros() - t0;

                IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
                const uint8_t *base = (const uint8_t *)IOSurfaceGetBaseAddress(surf);
                uint32_t actualBPR = (uint32_t)IOSurfaceGetBytesPerRow(surf);
                uint32_t good = 0, bad = 0, want = 0xff336699u;
                for (uint32_t y = 0; y < H; ++y) {
                    const uint32_t *row = (const uint32_t *)(base + (size_t)y * actualBPR);
                    for (uint32_t x = 0; x < W; ++x) {
                        if (row[x] == want) good++;
                        else if (bad == 0) bad = row[x];
                    }
                }
                IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
                ok = sub && st == kCepheusGpuStatusOK && good == W * H && *flushPtr == sentinel;
                [dev klogf:"Test B (IOSurface 64x64 fill): %s st=%u fence=%u px=%u/%u bad=0x%08x ts=0x%08x %lluus",
                 ok ? "PASS" : "FAIL", st, fence, good, W * H, bad, *flushPtr, (unsigned long long)dt];
            } else {
                [dev klogf:"Test B: FAIL import"];
            }
        }
        if (surf) CFRelease(surf);
        if (ok) passed++;
    }

    /* ---- Test C: Metal API 128x128 IOSurface -> IOSurface 2D hardware copy ---- */
    {
        const uint32_t W = 128, H = 128, BPR = 512;
        NSDictionary *props = @{
            (__bridge NSString *)kIOSurfaceWidth: @(W),
            (__bridge NSString *)kIOSurfaceHeight: @(H),
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @(BPR),
            (__bridge NSString *)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        };
        IOSurfaceRef sSrc = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        IOSurfaceRef sDst = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        bool ok = false;
        if (sSrc && sDst) {
            IOSurfaceLock(sSrc, 0, NULL);
            uint8_t *sp = (uint8_t *)IOSurfaceGetBaseAddress(sSrc);
            for (uint32_t y = 0; y < H; ++y) {
                uint32_t *row = (uint32_t *)(sp + (size_t)y * BPR);
                for (uint32_t x = 0; x < W; ++x) {
                    row[x] = 0xff000000u | (y << 16) | (x << 8) | ((x ^ y) & 0xffu);
                }
            }
            IOSurfaceUnlock(sSrc, 0, NULL);

            IOSurfaceLock(sDst, 0, NULL);
            memset(IOSurfaceGetBaseAddress(sDst), 0x00, (size_t)BPR * H);
            IOSurfaceUnlock(sDst, 0, NULL);

            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
            CepheusMetalTexture *tSrc = [dev newTextureWithDescriptor:td iosurface:sSrc plane:0];
            CepheusMetalTexture *tDst = [dev newTextureWithDescriptor:td iosurface:sDst plane:0];
            CepheusMetalCommandQueue *q = [dev newCommandQueue];
            CepheusMetalCommandBuffer *cb = [q commandBuffer];
            CepheusMetalBlitCommandEncoder *enc = [cb blitCommandEncoder];

            if (tSrc && tDst && q && cb && enc) {
                uint64_t t0 = nowMicros();
                [enc copyFromTexture:tSrc sourceSlice:0 sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1)
                           toTexture:tDst destinationSlice:0 destinationLevel:0
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                uint64_t dt = nowMicros() - t0;

                IOSurfaceLock(sDst, kIOSurfaceLockReadOnly, NULL);
                const uint8_t *dp = (const uint8_t *)IOSurfaceGetBaseAddress(sDst);
                uint32_t good = 0, bad = 0, badWant = 0;
                for (uint32_t y = 0; y < H; ++y) {
                    const uint32_t *row = (const uint32_t *)(dp + (size_t)y * BPR);
                    for (uint32_t x = 0; x < W; ++x) {
                        uint32_t want = 0xff000000u | (y << 16) | (x << 8) | ((x ^ y) & 0xffu);
                        if (row[x] == want) good++;
                        else if (bad == 0 && badWant == 0) { bad = row[x]; badWant = want; }
                    }
                }
                IOSurfaceUnlock(sDst, kIOSurfaceLockReadOnly, NULL);
                ok = (cb.status == MTLCommandBufferStatusCompleted && good == W * H);
                [dev klogf:"Test C (MTLTexture 128x128 copy): %s st=%u fence=%u px=%u/%u bad=0x%08x want=0x%08x %lluus",
                 ok ? "PASS" : "FAIL", cb.lastStatus, cb.lastFence, good, W * H, bad, badWant, (unsigned long long)dt];
            } else {
                [dev klogf:"Test C: FAIL setup"];
            }
        }
        if (sSrc) CFRelease(sSrc);
        if (sDst) CFRelease(sDst);
        if (ok) passed++;
    }

    /* ---- Test D: Full-screen Mi 9 (1080x2340) IOSurface 2D hardware blit ---- */
    {
        const uint32_t W = 1080, H = 2340, BPR = 4352;
        NSDictionary *props = @{
            (__bridge NSString *)kIOSurfaceWidth: @(W),
            (__bridge NSString *)kIOSurfaceHeight: @(H),
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @(BPR),
            (__bridge NSString *)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        };
        IOSurfaceRef sSrc = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        IOSurfaceRef sDst = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        bool ok = false;
        if (sSrc && sDst) {
            IOSurfaceLock(sSrc, 0, NULL);
            uint8_t *sp = (uint8_t *)IOSurfaceGetBaseAddress(sSrc);
            uint32_t sbpr = (uint32_t)IOSurfaceGetBytesPerRow(sSrc);
            for (uint32_t y = 0; y < H; ++y) {
                uint32_t *row = (uint32_t *)(sp + (size_t)y * sbpr);
                for (uint32_t x = 0; x < W; ++x) {
                    row[x] = 0xff000000u | ((y & 0xffu) << 16) | ((x & 0xffu) << 8) | (((x * 3u) ^ (y * 5u)) & 0xffu);
                }
            }
            IOSurfaceUnlock(sSrc, 0, NULL);

            IOSurfaceLock(sDst, 0, NULL);
            memset(IOSurfaceGetBaseAddress(sDst), 0x00, (size_t)IOSurfaceGetBytesPerRow(sDst) * H);
            IOSurfaceUnlock(sDst, 0, NULL);

            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
            CepheusMetalTexture *tSrc = [dev newTextureWithDescriptor:td iosurface:sSrc plane:0];
            CepheusMetalTexture *tDst = [dev newTextureWithDescriptor:td iosurface:sDst plane:0];
            CepheusMetalCommandQueue *q = [dev newCommandQueue];
            CepheusMetalCommandBuffer *cb = [q commandBuffer];
            CepheusMetalBlitCommandEncoder *enc = [cb blitCommandEncoder];

            if (tSrc && tDst && q && cb && enc) {
                uint64_t t0 = nowMicros();
                [enc copyFromTexture:tSrc sourceSlice:0 sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1)
                           toTexture:tDst destinationSlice:0 destinationLevel:0
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                uint64_t dt = nowMicros() - t0;

                IOSurfaceLock(sDst, kIOSurfaceLockReadOnly, NULL);
                const uint8_t *dp = (const uint8_t *)IOSurfaceGetBaseAddress(sDst);
                uint32_t dbpr = (uint32_t)IOSurfaceGetBytesPerRow(sDst);
                uint32_t good = 0, bad = 0, badWant = 0;
                for (uint32_t y = 0; y < H; ++y) {
                    const uint32_t *row = (const uint32_t *)(dp + (size_t)y * dbpr);
                    for (uint32_t x = 0; x < W; ++x) {
                        uint32_t want = 0xff000000u | ((y & 0xffu) << 16) | ((x & 0xffu) << 8) | (((x * 3u) ^ (y * 5u)) & 0xffu);
                        if (row[x] == want) good++;
                        else if (bad == 0 && badWant == 0) { bad = row[x]; badWant = want; }
                    }
                }
                IOSurfaceUnlock(sDst, kIOSurfaceLockReadOnly, NULL);
                uint64_t bytes = (uint64_t)W * H * 4u;
                uint64_t mbps = dt ? (bytes * 1000000ULL) / (dt * 1024ULL * 1024ULL) : 0;
                ok = (cb.status == MTLCommandBufferStatusCompleted && good == W * H);
                [dev klogf:"Test D (1080x2340 blit): %s st=%u fence=%u px=%u/%u bad=0x%08x %lluus (%llu MiB/s)",
                 ok ? "PASS" : "FAIL", cb.lastStatus, cb.lastFence, good, W * H, bad,
                 (unsigned long long)dt, (unsigned long long)mbps];
            } else {
                [dev klogf:"Test D: FAIL setup"];
            }
        }
        if (sSrc) CFRelease(sSrc);
        if (sDst) CFRelease(sDst);
        if (ok) passed++;
    }

    /* ---- Test E: Metal API MTLBuffer 256 KiB hardware fill + copy ---- */
    {
        const NSUInteger LEN = 262144;
        CepheusMetalBuffer *bufA = [dev newBufferWithLength:LEN options:MTLResourceStorageModeShared];
        CepheusMetalBuffer *bufB = [dev newBufferWithLength:LEN options:MTLResourceStorageModeShared];
        CepheusMetalCommandQueue *q = [dev newCommandQueue];
        bool ok = false;
        if (bufA && bufB && q) {
            memset(bufA.contents, 0x00, LEN);
            memset(bufB.contents, 0xaa, LEN);

            /* E1: fillBuffer */
            CepheusMetalCommandBuffer *cb1 = [q commandBuffer];
            CepheusMetalBlitCommandEncoder *e1 = [cb1 blitCommandEncoder];
            uint64_t t0 = nowMicros();
            [e1 fillBuffer:bufA range:NSMakeRange(0, LEN) value:0x5a];
            [e1 endEncoding];
            [cb1 commit];
            [cb1 waitUntilCompleted];
            uint64_t dt1 = nowMicros() - t0;
            NSUInteger goodA = 0;
            for (NSUInteger i = 0; i < LEN; ++i) {
                if (((const uint8_t *)bufA.contents)[i] == 0x5a) goodA++;
            }
            [dev klogf:"Test E1 (fill 256K): %s st=%u fence=%u bytes=%lu/%lu %lluus",
             (cb1.status == MTLCommandBufferStatusCompleted && goodA == LEN) ? "PASS" : "FAIL",
             cb1.lastStatus, cb1.lastFence, (unsigned long)goodA, (unsigned long)LEN, (unsigned long long)dt1];

            /* E2: copyFromBuffer */
            CepheusMetalCommandBuffer *cb2 = [q commandBuffer];
            CepheusMetalBlitCommandEncoder *e2 = [cb2 blitCommandEncoder];
            t0 = nowMicros();
            [e2 copyFromBuffer:bufA sourceOffset:0 toBuffer:bufB destinationOffset:0 size:LEN];
            [e2 endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];
            uint64_t dt2 = nowMicros() - t0;
            const uint8_t *p = (const uint8_t *)bufB.contents;
            NSUInteger good = 0;
            uint8_t firstBad = 0;
            for (NSUInteger i = 0; i < LEN; ++i) {
                if (p[i] == 0x5a) good++;
                else if (firstBad == 0) firstBad = p[i];
            }
            ok = (cb1.status == MTLCommandBufferStatusCompleted && goodA == LEN &&
                  cb2.status == MTLCommandBufferStatusCompleted && good == LEN);
            [dev klogf:"Test E (MTLBuffer 256K fill+copy): %s st=%u fence=%u bytes=%lu/%lu bad=0x%02x %lluus",
             ok ? "PASS" : "FAIL", cb2.lastStatus, cb2.lastFence,
             (unsigned long)good, (unsigned long)LEN, firstBad, (unsigned long long)(dt1 + dt2)];
        } else {
            [dev klogf:"Test E: FAIL setup"];
        }
        if (ok) passed++;
    }

    [dev klogf:"=== STAGE 3 METAL ACCEPTANCE: %d/5 PASS ===", passed];
}

/* ----------------------------- CepheusMetalDevice ----------------------------- */
@implementation CepheusMetalDevice

- (instancetype)initWithAcceleratorPort:(unsigned)port {
    self = [super init];
    if (!self || !port) return nil;

    if (!loadIOKit(&_ik)) return nil;
    IOReturn kr = _ik.open(port, mach_task_self(), 0, &_conn);
    if (kr != KERN_SUCCESS || !_conn) return nil;

    int mode = getMetalMode();
    [self klogf:"entered initWithAcceleratorPort port=0x%x mode=%d", port, mode];

    size_t infoLen = sizeof(_info);
    kr = _ik.callStruct(_conn, kCepheusGpuGetInfo, NULL, 0, &_info, &infoLen);
    _ready = (kr == KERN_SUCCESS && _info.gpu_ready != 0);
    _registryID = 0x6040001000000000ULL | _info.asid;

    static int s_tested = 0;
    if (_ready && __sync_bool_compare_and_swap(&s_tested, 0, 1)) {
        runStage3Acceptance(self);
    }

    if (mode >= 3 && _ready) {
        return self;
    }
    [self closeConnection];
    return nil;
}

- (void)closeConnection {
    if (!_connClosed && _conn && _ik.close) {
        _ik.close(_conn);
        _conn = 0;
        _connClosed = YES;
    }
}

- (void)dealloc {
    [self closeConnection];
}

- (void)klogf:(const char *)fmt, ... {
    if (!_conn || !_ik.callStruct) return;
    char buf[CEPHEUS_GPU_MAX_LOG_BYTES];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((size_t)n >= sizeof(buf)) n = (int)sizeof(buf) - 1;
    _ik.callStruct(_conn, kCepheusGpuLog, buf, (size_t)n + 1, NULL, NULL);
}

- (BOOL)allocBO:(NSUInteger)size handle:(uint32_t *)outHandle gpuVA:(uint64_t *)outVA alignedSize:(uint64_t *)outAligned {
    struct cepheus_gpu_alloc_in ain = { .size = size, .flags = 0, .reserved = 0 };
    struct cepheus_gpu_alloc_out aout = {};
    size_t outLen = sizeof(aout);
    if (_ik.callStruct(_conn, kCepheusGpuAllocBO, &ain, sizeof(ain), &aout, &outLen) != KERN_SUCCESS) return NO;
    if (outHandle) *outHandle = aout.handle;
    if (outVA) *outVA = aout.gpu_va;
    if (outAligned) *outAligned = aout.aligned_size;
    return YES;
}

- (BOOL)mapBO:(uint32_t)handle cpuVA:(void **)outCPU size:(uint64_t *)outSize {
    mach_vm_address_t addr = 0;
    mach_vm_size_t sz = 0;
    if (_ik.mapMem(_conn, handle, mach_task_self(), &addr, &sz, 1 /* kIOMapAnywhere */) != KERN_SUCCESS || !addr) {
        return NO;
    }
    if (outCPU) *outCPU = (void *)addr;
    if (outSize) *outSize = sz;
    return YES;
}

- (void)unmapAndFreeBO:(uint32_t)handle cpuVA:(void *)cpuVA {
    if (cpuVA && _ik.unmapMem && _conn) {
        _ik.unmapMem(_conn, handle, mach_task_self(), (mach_vm_address_t)cpuVA);
    }
    [self freeBO:handle];
}

- (void)freeBO:(uint32_t)handle {
    if (handle && _ik.callScalar && _conn) {
        uint64_t h = handle;
        _ik.callScalar(_conn, kCepheusGpuFreeBO, &h, 1, NULL, NULL);
    }
}

- (BOOL)importIOSurface:(IOSurfaceRef)surf handle:(uint32_t *)outHandle gpuVA:(uint64_t *)outVA bpr:(uint32_t *)outBPR alignedSize:(uint64_t *)outAligned {
    struct cepheus_gpu_import_in iin = { .surface_id = IOSurfaceGetID(surf), .flags = 0 };
    struct cepheus_gpu_import_out iout = {};
    size_t ilen = sizeof(iout);
    if (_ik.callStruct(_conn, kCepheusGpuImportIOSurface, &iin, sizeof(iin), &iout, &ilen) != KERN_SUCCESS) return NO;
    if (outHandle) *outHandle = iout.handle;
    if (outVA) *outVA = iout.gpu_va;
    if (outBPR) *outBPR = iout.bytes_per_row;
    if (outAligned) *outAligned = iout.alloc_size;
    return YES;
}

- (BOOL)submitIB:(uint32_t)ibHandle offset:(uint32_t)offset dwords:(uint32_t)dwords outFence:(uint32_t *)outFence outStatus:(uint32_t *)outStatus {
    struct cepheus_gpu_submit_ib_in sin = {
        .ib_handle = ibHandle,
        .ib_offset = offset,
        .ib_dwords = dwords,
        .flags = 0,
    };
    struct cepheus_gpu_submit_out sout = {};
    size_t slen = sizeof(sout);
    IOReturn kr = _ik.callStruct(_conn, kCepheusGpuSubmitIB, &sin, sizeof(sin), &sout, &slen);
    if (outFence) *outFence = sout.fence_seq;
    if (outStatus) *outStatus = sout.status;
    return kr == KERN_SUCCESS;
}

/* MTLDevice properties & factory methods */
- (NSString *)name { return @"Qualcomm Adreno 640 (Cepheus)"; }
- (uint64_t)registryID { return _registryID; }
- (BOOL)hasUnifiedMemory { return YES; }
- (uint64_t)recommendedMaxWorkingSetSize { return 1024ULL * 1024ULL * 1024ULL; }
- (NSUInteger)maxBufferLength { return 128ULL * 1024ULL * 1024ULL; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 64); }
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
    return gpuFamily == MTLGPUFamilyCommon1 || gpuFamily == MTLGPUFamilyApple1;
}
- (id)newCommandQueue {
    return [[CepheusMetalCommandQueue alloc] initWithDevice:self];
}
- (id)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    (void)maxCommandBufferCount;
    return [[CepheusMetalCommandQueue alloc] initWithDevice:self];
}
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    return [[CepheusMetalBuffer alloc] initWithDevice:self length:length options:options];
}
- (id)newBufferWithBytes:(const void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options {
    CepheusMetalBuffer *buf = [[CepheusMetalBuffer alloc] initWithDevice:self length:length options:options];
    if (buf && pointer && length > 0 && buf.contents) {
        memcpy(buf.contents, pointer, length);
    }
    return buf;
}
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    return [[CepheusMetalTexture alloc] initWithDevice:self descriptor:descriptor];
}
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor iosurface:(IOSurfaceRef)iosurface plane:(NSUInteger)plane {
    return [[CepheusMetalTexture alloc] initWithDevice:self descriptor:descriptor iosurface:iosurface plane:plane];
}

@end
