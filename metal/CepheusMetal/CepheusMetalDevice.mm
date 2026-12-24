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
#include <objc/message.h>
#include <objc/runtime.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <map>
#include <vector>
#include "cepheus_gpu_abi.h"
#include "CepheusA640PM4.h"
#include "air_to_nir_cabi.h"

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
@class CepheusMetalLibrary;
@class CepheusMetalFunction;
@class CepheusMetalComputePipelineState;
@class CepheusMetalComputeCommandEncoder;
@class CepheusMetalRenderPipelineState;
@class CepheusMetalRenderCommandEncoder;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wprotocol"
#pragma clang diagnostic ignored "-Wobjc-protocol-property-synthesis"
#pragma clang diagnostic ignored "-Wproperty-attribute-mismatch"
#pragma clang diagnostic ignored "-Wmismatched-parameter-types"

@interface CepheusMetalDevice : _MTLDevice <MTLDevice> {
@public
    struct CepheusIOKit _ik;
    io_connect_t _conn;
    struct cepheus_gpu_info _info;
    BOOL _ready;
    BOOL _connClosed;
    BOOL _liveMode;
    uint64_t _registryID;
    NmAirCompiler *_airCompiler;
}
- (instancetype)initWithAcceleratorPort:(unsigned)port;
- (void)klogf:(const char *)fmt, ... __attribute__((format(printf, 1, 2)));
- (void)logUnimp:(Class)cls sel:(SEL)sel;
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
- (id)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error;
- (id)newLibraryWithNSData:(NSData *)data error:(NSError **)error;
- (id)newComputePipelineStateWithFunction:(CepheusMetalFunction *)computeFunction error:(NSError **)error;
- (id)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor error:(NSError **)error;
@end

/* --------------- Lightweight State/Sync Stubs + Safe Forwarding --------------- */
static void cepheusLogUnimpOnce(CepheusMetalDevice *dev, Class cls, SEL sel) {
    if (!dev || !sel) return;
    static NSMutableSet<NSString *> *s_seen;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ s_seen = [NSMutableSet set]; });
    NSString *key = [NSString stringWithFormat:@"%s -%s", class_getName(cls), sel_getName(sel)];
    @synchronized(s_seen) {
        if (s_seen.count >= 160 || [s_seen containsObject:key]) return;
        [s_seen addObject:key];
    }
    [dev klogf:"UNIMP %s", key.UTF8String];
}

static NSMethodSignature *cepheusFallbackSig(SEL sel) {
    const char *name = sel_getName(sel);
    size_t colons = 0;
    for (const char *p = name; *p; ++p) if (*p == ':') colons++;
    char enc[64];
    size_t n = 0;
    enc[n++] = 'q'; /* 64-bit integer/ptr zero return */
    enc[n++] = '@';
    enc[n++] = ':';
    for (size_t i = 0; i < colons && n < sizeof(enc) - 1; ++i) enc[n++] = '@';
    enc[n] = '\0';
    return [NSMethodSignature signatureWithObjCTypes:enc];
}

#define CEPHEUS_SAFE_FORWARD(DEV_EXPR) \
- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector { \
    NSMethodSignature *sig = [super methodSignatureForSelector:aSelector]; \
    return sig ?: cepheusFallbackSig(aSelector); \
} \
- (void)forwardInvocation:(NSInvocation *)anInvocation { \
    CepheusMetalDevice *_fd = (DEV_EXPR); \
    if (_fd && _fd->_liveMode) cepheusLogUnimpOnce(_fd, [self class], anInvocation.selector); \
    uint64_t zero = 0; \
    if (anInvocation.methodSignature.methodReturnLength > 0 && \
        anInvocation.methodSignature.methodReturnLength <= sizeof(zero)) { \
        [anInvocation setReturnValue:&zero]; \
    } \
}

@interface CepheusMetalSamplerState : NSObject <MTLSamplerState>
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly, copy) NSString *label;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLSamplerDescriptor *)desc;
@end
@implementation CepheusMetalSamplerState
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLSamplerDescriptor *)desc {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = [desc.label copy];
    return self;
}
CEPHEUS_SAFE_FORWARD(_device)
@end

@interface CepheusMetalDepthStencilState : NSObject <MTLDepthStencilState>
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly, copy) NSString *label;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLDepthStencilDescriptor *)desc;
@end
@implementation CepheusMetalDepthStencilState
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLDepthStencilDescriptor *)desc {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = [desc.label copy];
    return self;
}
CEPHEUS_SAFE_FORWARD(_device)
@end

@interface CepheusMetalFence : NSObject <MTLFence>
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device;
@end
@implementation CepheusMetalFence
- (instancetype)initWithDevice:(CepheusMetalDevice *)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    return self;
}
CEPHEUS_SAFE_FORWARD(_device)
@end

@interface CepheusMetalEvent : NSObject <MTLEvent>
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device;
@end
@implementation CepheusMetalEvent
- (instancetype)initWithDevice:(CepheusMetalDevice *)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    return self;
}
CEPHEUS_SAFE_FORWARD(_device)
@end

@interface CepheusMetalSharedEvent : CepheusMetalEvent <MTLSharedEvent>
@property (nonatomic) uint64_t signaledValue;
@end
@implementation CepheusMetalSharedEvent
@end

/* ----------------------------- CepheusMetalBuffer ----------------------------- */
@interface CepheusMetalBuffer : NSObject <MTLBuffer>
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
CEPHEUS_SAFE_FORWARD(_device)
@end

/* ----------------------------- CepheusMetalTexture ----------------------------- */
@interface CepheusMetalTexture : NSObject <MTLTexture>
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

static NSUInteger cepheusBytesPerPixel(MTLPixelFormat fmt) {
    switch ((NSUInteger)fmt) {
        case 1: case 10: case 11: case 12: case 13: case 14: return 1;
        case 20: case 22: case 23: case 24: case 25:
        case 30: case 31: case 32: case 33: case 34:
        case 40: case 41: case 42: case 43: return 2;
        case 110: case 111: case 112: case 113: case 114: case 115:
        case 554: case 555: return 8;
        case 123: case 124: case 125: return 16;
        default: return 4;
    }
}

static BOOL cepheusMapMtlFcType(MTLDataType dt, uint32_t *outType, uint32_t *outSize) {
    uint32_t base = 0, comps = 1, esz = 0;
    switch (dt) {
        case MTLDataTypeBool:   base = NM_AIR_FC_BOOL;   esz = 1; break;
        case MTLDataTypeBool2:  base = NM_AIR_FC_BOOL;   esz = 1; comps = 2; break;
        case MTLDataTypeBool3:  base = NM_AIR_FC_BOOL;   esz = 1; comps = 3; break;
        case MTLDataTypeBool4:  base = NM_AIR_FC_BOOL;   esz = 1; comps = 4; break;
        case MTLDataTypeChar:   base = NM_AIR_FC_INT8;   esz = 1; break;
        case MTLDataTypeChar2:  base = NM_AIR_FC_INT8;   esz = 1; comps = 2; break;
        case MTLDataTypeChar3:  base = NM_AIR_FC_INT8;   esz = 1; comps = 3; break;
        case MTLDataTypeChar4:  base = NM_AIR_FC_INT8;   esz = 1; comps = 4; break;
        case MTLDataTypeUChar:  base = NM_AIR_FC_UINT8;  esz = 1; break;
        case MTLDataTypeUChar2: base = NM_AIR_FC_UINT8;  esz = 1; comps = 2; break;
        case MTLDataTypeUChar3: base = NM_AIR_FC_UINT8;  esz = 1; comps = 3; break;
        case MTLDataTypeUChar4: base = NM_AIR_FC_UINT8;  esz = 1; comps = 4; break;
        case MTLDataTypeShort:  base = NM_AIR_FC_INT16;  esz = 2; break;
        case MTLDataTypeShort2: base = NM_AIR_FC_INT16;  esz = 2; comps = 2; break;
        case MTLDataTypeShort3: base = NM_AIR_FC_INT16;  esz = 2; comps = 3; break;
        case MTLDataTypeShort4: base = NM_AIR_FC_INT16;  esz = 2; comps = 4; break;
        case MTLDataTypeUShort: base = NM_AIR_FC_UINT16; esz = 2; break;
        case MTLDataTypeUShort2:base = NM_AIR_FC_UINT16; esz = 2; comps = 2; break;
        case MTLDataTypeUShort3:base = NM_AIR_FC_UINT16; esz = 2; comps = 3; break;
        case MTLDataTypeUShort4:base = NM_AIR_FC_UINT16; esz = 2; comps = 4; break;
        case MTLDataTypeInt:    base = NM_AIR_FC_INT32;  esz = 4; break;
        case MTLDataTypeInt2:   base = NM_AIR_FC_INT32;  esz = 4; comps = 2; break;
        case MTLDataTypeInt3:   base = NM_AIR_FC_INT32;  esz = 4; comps = 3; break;
        case MTLDataTypeInt4:   base = NM_AIR_FC_INT32;  esz = 4; comps = 4; break;
        case MTLDataTypeUInt:   base = NM_AIR_FC_UINT32; esz = 4; break;
        case MTLDataTypeUInt2:  base = NM_AIR_FC_UINT32; esz = 4; comps = 2; break;
        case MTLDataTypeUInt3:  base = NM_AIR_FC_UINT32; esz = 4; comps = 3; break;
        case MTLDataTypeUInt4:  base = NM_AIR_FC_UINT32; esz = 4; comps = 4; break;
        case MTLDataTypeFloat:  base = NM_AIR_FC_FLOAT;  esz = 4; break;
        case MTLDataTypeFloat2: base = NM_AIR_FC_FLOAT;  esz = 4; comps = 2; break;
        case MTLDataTypeFloat3: base = NM_AIR_FC_FLOAT;  esz = 4; comps = 3; break;
        case MTLDataTypeFloat4: base = NM_AIR_FC_FLOAT;  esz = 4; comps = 4; break;
        case MTLDataTypeHalf:   base = NM_AIR_FC_HALF;   esz = 2; break;
        case MTLDataTypeHalf2:  base = NM_AIR_FC_HALF;   esz = 2; comps = 2; break;
        case MTLDataTypeHalf3:  base = NM_AIR_FC_HALF;   esz = 2; comps = 3; break;
        case MTLDataTypeHalf4:  base = NM_AIR_FC_HALF;   esz = 2; comps = 4; break;
        default: return NO;
    }
    *outType = NM_AIR_FC_MAKE_TYPE(base, comps);
    *outSize = esz * comps;
    return YES;
}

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
    NSUInteger bpp = cepheusBytesPerPixel(_pixelFormat);
    _bytesPerRow = (uint32_t)(((_width * bpp) + 63u) & ~63u);
    uint64_t need = (uint64_t)_bytesPerRow * (uint64_t)(_height ? _height : 1u) * (uint64_t)(_depth ? _depth : 1u);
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
    if (dst && bytes && _bytesPerRow > 0) {
        NSUInteger bpp = cepheusBytesPerPixel(_pixelFormat);
        size_t maxBytes = _alignedSize ? (size_t)_alignedSize : (size_t)_bytesPerRow * (_height ? _height : 1u);
        for (NSUInteger y = 0; y < region.size.height; ++y) {
            size_t dstOff = (region.origin.y + y) * _bytesPerRow + region.origin.x * bpp;
            size_t rowBytes = region.size.width * bpp;
            if (dstOff + rowBytes > maxBytes) break;
            memcpy(dst + dstOff, (const uint8_t *)bytes + y * bpr, rowBytes);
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
    if (src && bytes && _bytesPerRow > 0) {
        NSUInteger bpp = cepheusBytesPerPixel(_pixelFormat);
        size_t maxBytes = _alignedSize ? (size_t)_alignedSize : (size_t)_bytesPerRow * (_height ? _height : 1u);
        for (NSUInteger y = 0; y < region.size.height; ++y) {
            size_t srcOff = (region.origin.y + y) * _bytesPerRow + region.origin.x * bpp;
            size_t rowBytes = region.size.width * bpp;
            if (srcOff + rowBytes > maxBytes) break;
            memcpy((uint8_t *)bytes + y * bpr, src + srcOff, rowBytes);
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
CEPHEUS_SAFE_FORWARD(_device)
@end

/* ----------------------- CepheusMetalLibrary / Function ----------------------- */
@interface CepheusMetalFunction : NSObject <MTLFunction>
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly, strong) NSData *metallibData;
@property (nonatomic, readonly, copy) NSString *name;
@property (nonatomic, readonly) MTLFunctionType functionType;
@property (nonatomic, readonly, strong) MTLFunctionConstantValues *constantValues;
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device metallib:(NSData *)data name:(NSString *)name stage:(uint32_t)stage constantValues:(MTLFunctionConstantValues *)cv;
@end

@implementation CepheusMetalFunction
- (instancetype)initWithDevice:(CepheusMetalDevice *)device metallib:(NSData *)data name:(NSString *)name stage:(uint32_t)stage constantValues:(MTLFunctionConstantValues *)cv {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _metallibData = data;
    _name = [name copy];
    _constantValues = cv ? [cv copy] : nil;
    switch (stage) {
        case NM_AIR_STAGE_VERTEX:   _functionType = MTLFunctionTypeVertex; break;
        case NM_AIR_STAGE_FRAGMENT: _functionType = MTLFunctionTypeFragment; break;
        case NM_AIR_STAGE_COMPUTE:  _functionType = MTLFunctionTypeKernel; break;
        default:                    _functionType = MTLFunctionTypeKernel; break;
    }
    return self;
}
CEPHEUS_SAFE_FORWARD(_device)
@end

static void cepheusExtractFuncConstants(CepheusMetalFunction *fn, std::vector<NmAirFuncConstValue> &out) {
    out.clear();
    MTLFunctionConstantValues *cv = fn ? fn.constantValues : nil;
    if (!cv || !fn.metallibData || !fn.name) return;

    NSMutableDictionary<NSString *, NSNumber *> *nameToIdx = [NSMutableDictionary dictionary];
    NSMutableSet<NSNumber *> *declIdx = [NSMutableSet set];
    NmAirFuncConstInfo *fcs = NULL;
    uint32_t fcCount = 0;
    if (nm_air_metallib_list_function_constants((const uint8_t *)fn.metallibData.bytes,
                                                fn.metallibData.length,
                                                fn.name.UTF8String, &fcs, &fcCount) == NM_AIR_OK && fcs) {
        for (uint32_t i = 0; i < fcCount; ++i) {
            [declIdx addObject:@(fcs[i].index)];
            if (fcs[i].name[0]) {
                NSString *nm = [NSString stringWithUTF8String:fcs[i].name];
                if (nm) nameToIdx[nm] = @(fcs[i].index);
            }
        }
        nm_air_metallib_free_function_constants(fcs);
    }

    std::map<uint32_t, NmAirFuncConstValue> byIdx;
    SEL sIdx = NSSelectorFromString(@"index");
    SEL sName = NSSelectorFromString(@"name");
    SEL sType = NSSelectorFromString(@"dataType");
    SEL sData = NSSelectorFromString(@"data");
    auto record = [&](uint32_t idx, MTLDataType dt, const void *ptr) {
        uint32_t airType = 0, airSize = 0;
        if (!ptr || !cepheusMapMtlFcType(dt, &airType, &airSize) || airSize > sizeof(NmAirFuncConstValue::data)) return;
        NmAirFuncConstValue e = {};
        e.index = idx;
        e.type = airType;
        e.size = airSize;
        memcpy(e.data, ptr, airSize);
        byIdx[idx] = e;
    };

    SEL namSel = NSSelectorFromString(@"newNamedConstantArray");
    if ([cv respondsToSelector:namSel]) {
        NSArray *arr = CFBridgingRelease(((void *(*)(id, SEL))objc_msgSend)(cv, namSel));
        for (id item in arr) {
            if (![item respondsToSelector:sName] || ![item respondsToSelector:sType] || ![item respondsToSelector:sData]) continue;
            NSString *nm = ((NSString *(*)(id, SEL))objc_msgSend)(item, sName);
            NSNumber *idxNum = nm ? nameToIdx[nm] : nil;
            if (!idxNum) continue;
            record(idxNum.unsignedIntValue,
                   ((MTLDataType (*)(id, SEL))objc_msgSend)(item, sType),
                   ((const void *(*)(id, SEL))objc_msgSend)(item, sData));
        }
    }
    SEL idxSel = NSSelectorFromString(@"newIndexedConstantArray");
    if ([cv respondsToSelector:idxSel]) {
        NSArray *arr = CFBridgingRelease(((void *(*)(id, SEL))objc_msgSend)(cv, idxSel));
        for (id item in arr) {
            if (![item respondsToSelector:sIdx] || ![item respondsToSelector:sType] || ![item respondsToSelector:sData]) continue;
            NSUInteger idx = ((NSUInteger (*)(id, SEL))objc_msgSend)(item, sIdx);
            if (declIdx.count > 0 && ![declIdx containsObject:@(idx)]) continue;
            record((uint32_t)idx,
                   ((MTLDataType (*)(id, SEL))objc_msgSend)(item, sType),
                   ((const void *(*)(id, SEL))objc_msgSend)(item, sData));
        }
    }
    out.reserve(byIdx.size());
    for (const auto &kv : byIdx) out.push_back(kv.second);
}

@interface CepheusMetalLibrary : NSObject <MTLLibrary>
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly, strong) NSData *metallibData;
@property (nonatomic, readonly, copy) NSArray<NSString *> *functionNames;
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device data:(NSData *)data error:(NSError **)error;
- (CepheusMetalFunction *)newFunctionWithName:(NSString *)functionName;
@end

@implementation CepheusMetalLibrary {
    NSMutableDictionary<NSString *, NSNumber *> *_stages;
}
- (instancetype)initWithDevice:(CepheusMetalDevice *)device data:(NSData *)data error:(NSError **)error {
    self = [super init];
    if (!self || !device || !data || data.length == 0) {
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_INVALID_MTLB userInfo:@{NSLocalizedDescriptionKey: @"Empty metallib data"}];
        return nil;
    }
    NmAirFunctionDesc *funcs = NULL;
    uint32_t count = 0;
    NmAirStatus st = nm_air_metallib_list_functions((const uint8_t *)data.bytes, data.length, 0, &funcs, &count);
    if (st != NM_AIR_OK || count == 0) {
        if (funcs) nm_air_metallib_free_functions(funcs);
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:st userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Invalid metallib (status=%d)", st]}];
        return nil;
    }
    _device = device;
    _metallibData = [data copy];
    _stages = [NSMutableDictionary dictionaryWithCapacity:count];
    NSMutableArray<NSString *> *names = [NSMutableArray arrayWithCapacity:count];
    for (uint32_t i = 0; i < count; ++i) {
        if (funcs[i].name) {
            NSString *n = [NSString stringWithUTF8String:funcs[i].name];
            if (n) {
                [names addObject:n];
                _stages[n] = @(funcs[i].stage);
            }
        }
    }
    nm_air_metallib_free_functions(funcs);
    _functionNames = [names copy];
    return self;
}
- (CepheusMetalFunction *)newFunctionWithName:(NSString *)functionName {
    if (!functionName) return nil;
    NSNumber *stage = _stages[functionName];
    if (!stage) return nil;
    if (_device->_liveMode) {
        [_device klogf:"newFunction %s stage=%u", functionName.UTF8String, stage.unsignedIntValue];
    }
    return [[CepheusMetalFunction alloc] initWithDevice:_device metallib:_metallibData name:functionName stage:stage.unsignedIntValue constantValues:nil];
}
- (CepheusMetalFunction *)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)constantValues error:(NSError **)error {
    if (!name) {
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_FUNCTION_NOT_FOUND userInfo:nil];
        return nil;
    }
    NSNumber *stage = _stages[name];
    if (!stage) {
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_FUNCTION_NOT_FOUND userInfo:@{NSLocalizedDescriptionKey: name}];
        return nil;
    }
    if (_device->_liveMode) {
        [_device klogf:"newFunction %s stage=%u fc=%d", name.UTF8String, stage.unsignedIntValue, constantValues ? 1 : 0];
    }
    return [[CepheusMetalFunction alloc] initWithDevice:_device metallib:_metallibData name:name stage:stage.unsignedIntValue constantValues:constantValues];
}
- (void)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)constantValues completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler {
    NSError *err = nil;
    id<MTLFunction> fn = [self newFunctionWithName:name constantValues:constantValues error:&err];
    if (completionHandler) completionHandler(fn, err);
}
- (CepheusMetalFunction *)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor error:(NSError **)error {
    if (!descriptor || !descriptor.name) {
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_FUNCTION_NOT_FOUND userInfo:@{NSLocalizedDescriptionKey: @"MTLFunctionDescriptor missing name"}];
        return nil;
    }
    if (descriptor.constantValues) {
        return [self newFunctionWithName:descriptor.name constantValues:descriptor.constantValues error:error];
    }
    CepheusMetalFunction *fn = [self newFunctionWithName:descriptor.name];
    if (!fn && error) {
        *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_FUNCTION_NOT_FOUND userInfo:@{NSLocalizedDescriptionKey: descriptor.name}];
    }
    return fn;
}
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler {
    NSError *err = nil;
    id<MTLFunction> fn = [self newFunctionWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(fn, err);
}
CEPHEUS_SAFE_FORWARD(_device)
@end

/* ------------------- CepheusMetalComputePipelineState ------------------- */
@interface CepheusMetalComputePipelineState : NSObject <MTLComputePipelineState> {
@public
    CepheusMetalBuffer *_shaderBO;
    uint32_t _instrlenBlocks;
    uint32_t _fullRegFP;
    uint32_t _halfRegFP;
    uint32_t _branchstack;
    uint32_t _constlenVec4s;
    uint32_t _wgidConstID;
    uint32_t _localIdRegID;
    uint32_t _mergedRegs;
    uint32_t _doubleThreadsize;
    uint32_t _localSize[3];
    uint32_t _immConstOffVec4;
    NSData *_immWordsData;
    uint32_t _immWordCount;
    uint32_t _bufSlotMap[32];
}
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly, copy) NSString *label;
@property (nonatomic, readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@property (nonatomic, readonly) NSUInteger threadExecutionWidth;
@property (nonatomic, readonly) uint64_t compileMicros;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device function:(CepheusMetalFunction *)fn localSizeOverride:(const uint32_t[3])ls error:(NSError **)error;
@end

@implementation CepheusMetalComputePipelineState
- (instancetype)initWithDevice:(CepheusMetalDevice *)device function:(CepheusMetalFunction *)fn localSizeOverride:(const uint32_t[3])ls error:(NSError **)error {
    self = [super init];
    if (!self || !device || !fn || !device->_airCompiler) {
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_BACKEND_UNAVAILABLE userInfo:@{NSLocalizedDescriptionKey: @"AIR compiler unavailable"}];
        return nil;
    }
    for (int k = 0; k < 32; ++k) _bufSlotMap[k] = (uint32_t)k;

    std::vector<NmAirFuncConstValue> fcVals;
    cepheusExtractFuncConstants(fn, fcVals);

    NmAirCompileRequest req = {};
    req.metallib_bytes = (const uint8_t *)fn.metallibData.bytes;
    req.metallib_size = fn.metallibData.length;
    req.function_name = fn.name.UTF8String;
    req.flags = NM_AIR_FLAG_BINDLESS;
    req.func_constants = fcVals.empty() ? NULL : fcVals.data();
    req.func_constant_count = (uint32_t)fcVals.size();
    if (ls && ls[0] && ls[1] && ls[2]) {
        req.local_size_override[0] = ls[0];
        req.local_size_override[1] = ls[1];
        req.local_size_override[2] = ls[2];
    } else {
        req.local_size_override[0] = 64;
        req.local_size_override[1] = 1;
        req.local_size_override[2] = 1;
    }

    NmAirCompiledShader sh = {};
    uint64_t t0 = nowMicros();
    NmAirStatus st = nm_air_compile(device->_airCompiler, &req, &sh);
    _compileMicros = nowMicros() - t0;
    if (st != NM_AIR_OK || !sh.ir3_bytes || sh.ir3_byte_count == 0) {
        NSString *msg = sh.error_detail_utf8
            ? [NSString stringWithUTF8String:sh.error_detail_utf8]
            : [NSString stringWithFormat:@"AIR->IR3 compile failed (status=%d)", st];
        nm_air_shader_free(&sh);
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:st userInfo:@{NSLocalizedDescriptionKey: msg ?: @"compile error"}];
        return nil;
    }

    _device = device;
    _label = [fn.name copy];
    NSUInteger boLen = sh.ir3_byte_count < 16384 ? 16384 : ((sh.ir3_byte_count + 4095u) & ~4095u);
    _shaderBO = [[CepheusMetalBuffer alloc] initWithDevice:device length:boLen options:MTLResourceStorageModeShared];
    if (!_shaderBO || !_shaderBO.contents) {
        nm_air_shader_free(&sh);
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_OUT_OF_MEMORY userInfo:@{NSLocalizedDescriptionKey: @"Failed to allocate shader BO"}];
        return nil;
    }
    memset(_shaderBO.contents, 0, boLen);
    memcpy(_shaderBO.contents, sh.ir3_bytes, sh.ir3_byte_count);

    const NmAirReflection *r = &sh.reflection;
    _instrlenBlocks = r->instrlen_blocks ? r->instrlen_blocks : (uint32_t)((sh.ir3_byte_count + 127u) / 128u);
    _fullRegFP = r->full_reg_footprint;
    _halfRegFP = r->half_reg_footprint;
    _branchstack = r->branchstack;
    _constlenVec4s = r->constlen_vec4s;
    _wgidConstID = r->cs_wgid_constid;
    _localIdRegID = r->cs_local_id_regid;
    _mergedRegs = (r->flags & NM_AIR_REFL_MERGED_REGS) ? 1u : 0u;
    _doubleThreadsize = (r->flags & NM_AIR_REFL_DOUBLE_THREADSIZE) ? 1u : 0u;
    _localSize[0] = r->local_size[0] ? r->local_size[0] : req.local_size_override[0];
    _localSize[1] = r->local_size[1] ? r->local_size[1] : req.local_size_override[1];
    _localSize[2] = r->local_size[2] ? r->local_size[2] : req.local_size_override[2];
    _immConstOffVec4 = r->imm_const_offset_vec4;
    if (r->imm_words && r->imm_word_count > 0) {
        _immWordCount = r->imm_word_count;
        _immWordsData = [NSData dataWithBytes:r->imm_words length:(NSUInteger)r->imm_word_count * sizeof(uint32_t)];
    }
    for (uint32_t i = 0; i < r->binding_count; ++i) {
        const NmAirBinding *b = &r->bindings[i];
        if ((b->kind == NM_AIR_BIND_BUFFER_DEVICE || b->kind == NM_AIR_BIND_BUFFER_CONSTANT) &&
            b->metal_index < 32u && b->desc_slot < 32u) {
            _bufSlotMap[b->metal_index] = b->desc_slot;
        }
    }
    _maxTotalThreadsPerThreadgroup = 1024;
    _threadExecutionWidth = _doubleThreadsize ? 128 : 64;

    nm_air_shader_free(&sh);
    return self;
}
CEPHEUS_SAFE_FORWARD(_device)
@end

/* ------------------- CepheusMetalRenderPipelineState ------------------- */
@interface CepheusMetalRenderPipelineState : NSObject <MTLRenderPipelineState> {
@public
    CepheusMetalBuffer *_vsBO;
    CepheusMetalBuffer *_fsBO;
    uint32_t _vsInstrlen, _vsFullFP, _vsHalfFP, _vsBranchstack, _vsConstlen, _vsMerged;
    uint32_t _vsVtxIdReg, _vsInstIdReg, _vsImmConstOff, _vsImmWordCount;
    NSData *_vsImmWords;
    uint32_t _fsInstrlen, _fsFullFP, _fsHalfFP, _fsBranchstack, _fsConstlen, _fsMerged, _fsDoubleThreadsize;
    uint32_t _fsIjPerspPixReg, _fsMrt0Reg, _fsMrt0Half, _fsImmConstOff, _fsImmWordCount;
    NSData *_fsImmWords;
    NmAirVsFsLinkage _link;
}
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly, copy) NSString *label;
@property (nonatomic, readonly) uint64_t compileMicros;
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLRenderPipelineDescriptor *)desc error:(NSError **)error;
@end

@implementation CepheusMetalRenderPipelineState
- (instancetype)initWithDevice:(CepheusMetalDevice *)device descriptor:(MTLRenderPipelineDescriptor *)desc error:(NSError **)error {
    self = [super init];
    if (!self || !device || !desc || !device->_airCompiler) {
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_BACKEND_UNAVAILABLE userInfo:@{NSLocalizedDescriptionKey: @"Render pipeline prerequisites missing"}];
        return nil;
    }
    CepheusMetalFunction *vsFn = (CepheusMetalFunction *)desc.vertexFunction;
    CepheusMetalFunction *fsFn = (CepheusMetalFunction *)desc.fragmentFunction;
    if (!vsFn || !fsFn) {
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_INVALID_ARGUMENT userInfo:@{NSLocalizedDescriptionKey: @"Missing VS or FS function"}];
        return nil;
    }

    std::vector<NmAirFuncConstValue> vsFc, fsFc;
    cepheusExtractFuncConstants(vsFn, vsFc);
    cepheusExtractFuncConstants(fsFn, fsFc);

    NmAirCompileRequest vsReq = {};
    vsReq.metallib_bytes = (const uint8_t *)vsFn.metallibData.bytes;
    vsReq.metallib_size = vsFn.metallibData.length;
    vsReq.function_name = vsFn.name.UTF8String;
    vsReq.flags = NM_AIR_FLAG_BINDLESS;
    vsReq.func_constants = vsFc.empty() ? NULL : vsFc.data();
    vsReq.func_constant_count = (uint32_t)vsFc.size();

    NmAirCompileRequest fsReq = {};
    fsReq.metallib_bytes = (const uint8_t *)fsFn.metallibData.bytes;
    fsReq.metallib_size = fsFn.metallibData.length;
    fsReq.function_name = fsFn.name.UTF8String;
    fsReq.flags = NM_AIR_FLAG_BINDLESS;
    fsReq.func_constants = fsFc.empty() ? NULL : fsFc.data();
    fsReq.func_constant_count = (uint32_t)fsFc.size();

    NmAirCompiledShader vsSh = {}, fsSh = {};
    uint64_t t0 = nowMicros();
    NmAirStatus st = nm_air_compile(device->_airCompiler, &vsReq, &vsSh);
    if (st == NM_AIR_OK) {
        st = nm_air_compile(device->_airCompiler, &fsReq, &fsSh);
    }
    if (st == NM_AIR_OK) {
        st = nm_air_link_vs_fs(&vsSh.reflection, &fsSh.reflection, &_link);
    }
    _compileMicros = nowMicros() - t0;

    if (st != NM_AIR_OK || !vsSh.ir3_bytes || !fsSh.ir3_bytes) {
        const char *detail = vsSh.error_detail_utf8 ? vsSh.error_detail_utf8 :
                             (fsSh.error_detail_utf8 ? fsSh.error_detail_utf8 : "");
        NSString *msg = [NSString stringWithFormat:@"VS/FS compile/link failed status=%d (%s)", st, detail];
        nm_air_shader_free(&vsSh);
        nm_air_shader_free(&fsSh);
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:st userInfo:@{NSLocalizedDescriptionKey: msg}];
        return nil;
    }

    _device = device;
    _label = [desc.label copy];
    NSUInteger vsLen = vsSh.ir3_byte_count < 16384 ? 16384 : ((vsSh.ir3_byte_count + 4095u) & ~4095u);
    NSUInteger fsLen = fsSh.ir3_byte_count < 16384 ? 16384 : ((fsSh.ir3_byte_count + 4095u) & ~4095u);
    _vsBO = [[CepheusMetalBuffer alloc] initWithDevice:device length:vsLen options:MTLResourceStorageModeShared];
    _fsBO = [[CepheusMetalBuffer alloc] initWithDevice:device length:fsLen options:MTLResourceStorageModeShared];
    if (!_vsBO || !_vsBO.contents || !_fsBO || !_fsBO.contents) {
        nm_air_shader_free(&vsSh);
        nm_air_shader_free(&fsSh);
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_OUT_OF_MEMORY userInfo:@{NSLocalizedDescriptionKey: @"Failed to allocate VS/FS shader BO"}];
        return nil;
    }
    memset(_vsBO.contents, 0, vsLen);
    memcpy(_vsBO.contents, vsSh.ir3_bytes, vsSh.ir3_byte_count);
    memset(_fsBO.contents, 0, fsLen);
    memcpy(_fsBO.contents, fsSh.ir3_bytes, fsSh.ir3_byte_count);

    const NmAirReflection *vr = &vsSh.reflection;
    _vsInstrlen = vr->instrlen_blocks ? vr->instrlen_blocks : (uint32_t)((vsSh.ir3_byte_count + 127u) / 128u);
    _vsFullFP = vr->full_reg_footprint;
    _vsHalfFP = vr->half_reg_footprint;
    _vsBranchstack = vr->branchstack;
    _vsConstlen = vr->constlen_vec4s;
    _vsMerged = (vr->flags & NM_AIR_REFL_MERGED_REGS) ? 1u : 0u;
    _vsVtxIdReg = vr->vs_vertex_id_regid;
    _vsInstIdReg = vr->vs_instance_id_regid;
    _vsImmConstOff = vr->imm_const_offset_vec4;
    if (vr->imm_words && vr->imm_word_count > 0) {
        _vsImmWordCount = vr->imm_word_count;
        _vsImmWords = [NSData dataWithBytes:vr->imm_words length:(NSUInteger)vr->imm_word_count * sizeof(uint32_t)];
    }

    const NmAirReflection *fr = &fsSh.reflection;
    _fsInstrlen = fr->instrlen_blocks ? fr->instrlen_blocks : (uint32_t)((fsSh.ir3_byte_count + 127u) / 128u);
    _fsFullFP = fr->full_reg_footprint;
    _fsHalfFP = fr->half_reg_footprint;
    _fsBranchstack = fr->branchstack;
    _fsConstlen = fr->constlen_vec4s;
    _fsMerged = (fr->flags & NM_AIR_REFL_MERGED_REGS) ? 1u : 0u;
    _fsDoubleThreadsize = (fr->flags & NM_AIR_REFL_DOUBLE_THREADSIZE) ? 1u : 0u;
    _fsIjPerspPixReg = fr->fs_ij_regid[0];
    _fsMrt0Reg = fr->fs_mrt_regid[0] & 0xffu;
    _fsMrt0Half = ((fr->fs_mrt_half_mask & 1u) || (fr->fs_mrt_regid[0] & 0x100u)) ? 1u : 0u;
    _fsImmConstOff = fr->imm_const_offset_vec4;
    if (fr->imm_words && fr->imm_word_count > 0) {
        _fsImmWordCount = fr->imm_word_count;
        _fsImmWords = [NSData dataWithBytes:fr->imm_words length:(NSUInteger)fr->imm_word_count * sizeof(uint32_t)];
    }

    nm_air_shader_free(&vsSh);
    nm_air_shader_free(&fsSh);
    return self;
}
CEPHEUS_SAFE_FORWARD(_device)
@end

/* ----------------------------- CepheusMetalCommandBuffer ----------------------------- */
@interface CepheusMetalBlitCommandEncoder : NSObject <MTLBlitCommandEncoder>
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

@interface CepheusMetalComputeCommandEncoder : NSObject <MTLComputeCommandEncoder>
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithCommandBuffer:(CepheusMetalCommandBuffer *)cb;
- (void)setComputePipelineState:(CepheusMetalComputePipelineState *)state;
- (void)setBuffer:(CepheusMetalBuffer *)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)endEncoding;
@end

@interface CepheusMetalRenderCommandEncoder : NSObject <MTLRenderCommandEncoder>
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithCommandBuffer:(CepheusMetalCommandBuffer *)cb descriptor:(MTLRenderPassDescriptor *)desc;
- (void)setRenderPipelineState:(CepheusMetalRenderPipelineState *)state;
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount;
- (void)endEncoding;
@end

#define CEPHEUS_IB_MAX_DWORDS ((16384u - 64u) / 4u)
#define CEPHEUS_IB_TS_OFFSET  (16384u - 64u)

@interface CepheusMetalCommandBuffer : NSObject <MTLCommandBuffer> {
@public
    CepheusMetalBuffer *_ibBO;
    uint32_t _ibDwords;
    NSMutableArray<id> *_retained;
    NSMutableArray<void (^)(id)> *_handlers;
}
@property (nonatomic, readonly, strong) CepheusMetalDevice *device;
@property (nonatomic, readonly, strong) id<MTLCommandQueue> commandQueue;
@property (nonatomic, readonly) MTLCommandBufferStatus status;
@property (nonatomic, readonly, strong) NSError *error;
@property (nonatomic, readonly) uint32_t lastFence;
@property (nonatomic, readonly) uint32_t lastStatus;
@property (nonatomic, copy) NSString *label;
- (instancetype)initWithQueue:(CepheusMetalCommandQueue *)queue;
- (CepheusMetalBlitCommandEncoder *)blitCommandEncoder;
- (CepheusMetalComputeCommandEncoder *)computeCommandEncoder;
- (CepheusMetalRenderCommandEncoder *)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor;
- (void)enqueue;
- (void)commit;
- (void)waitUntilScheduled;
- (void)waitUntilCompleted;
- (void)addCompletedHandler:(void (^)(id))block;
- (uint32_t *)ibWritePtr:(uint32_t *)outRemaining;
- (void)ibAdvance:(uint32_t)dwords;
- (void)keepAlive:(id)obj;
@end

@interface CepheusMetalCommandQueue : NSObject <MTLCommandQueue>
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
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    (void)texture;
}
- (void)endEncoding {
    _ended = YES;
}
CEPHEUS_SAFE_FORWARD(_cb.device)
@end

@implementation CepheusMetalComputeCommandEncoder {
    CepheusMetalCommandBuffer *_cb;
    CepheusMetalComputePipelineState *_pso;
    CepheusMetalBuffer *_buffers[32];
    NSUInteger _offsets[32];
    BOOL _ended;
}
- (instancetype)initWithCommandBuffer:(CepheusMetalCommandBuffer *)cb {
    self = [super init];
    if (!self) return nil;
    _cb = cb;
    return self;
}
- (void)setComputePipelineState:(CepheusMetalComputePipelineState *)state {
    if (_ended) return;
    _pso = state;
    [_cb keepAlive:state];
}
- (void)setBuffer:(CepheusMetalBuffer *)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_ended || index >= 32) return;
    _buffers[index] = buffer;
    _offsets[index] = offset;
    if (buffer) [_cb keepAlive:buffer];
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_ended || !_pso || !_pso->_shaderBO) return;
    /* 32 slots * 64 bytes = 2048 bytes (allocate 16 KiB BO for page/GPU VA alignment) */
    CepheusMetalBuffer *descBO = [[CepheusMetalBuffer alloc] initWithDevice:_cb.device length:16384 options:MTLResourceStorageModeShared];
    if (!descBO || !descBO.contents) return;
    [_cb keepAlive:descBO];
    uint32_t *table = (uint32_t *)descBO.contents;
    memset(table, 0, 32u * 64u);
    for (uint32_t idx = 0; idx < 32u; ++idx) {
        CepheusMetalBuffer *b = _buffers[idx];
        if (!b) continue;
        uint32_t slot = _pso->_bufSlotMap[idx];
        if (slot >= 32u) continue;
        uint64_t off = _offsets[idx];
        uint64_t avail = (b.alignedSize > off) ? (b.alignedSize - off) : 0;
        if (avail > 0) {
            a640_pack_ssbo_desc(b.gpuAddress + off, avail, table + slot * 16u);
        }
    }

    struct a640_compute_params cp = {};
    cp.shader_gpu_va = _pso->_shaderBO.gpuAddress;
    cp.instrlen_blocks = _pso->_instrlenBlocks;
    cp.full_reg_fp = _pso->_fullRegFP;
    cp.half_reg_fp = _pso->_halfRegFP;
    cp.branchstack = _pso->_branchstack;
    cp.constlen_vec4s = _pso->_constlenVec4s;
    cp.wgid_constid = _pso->_wgidConstID;
    cp.local_id_regid = _pso->_localIdRegID;
    cp.merged_regs = _pso->_mergedRegs;
    cp.double_threadsize = _pso->_doubleThreadsize;
    cp.desc_table_gpu_va = descBO.gpuAddress;
    cp.imm_words = _pso->_immWordsData ? (const uint32_t *)_pso->_immWordsData.bytes : NULL;
    cp.imm_word_count = _pso->_immWordCount;
    cp.imm_const_off_vec4 = _pso->_immConstOffVec4;
    cp.local_size[0] = threadsPerThreadgroup.width ? (uint32_t)threadsPerThreadgroup.width : _pso->_localSize[0];
    cp.local_size[1] = threadsPerThreadgroup.height ? (uint32_t)threadsPerThreadgroup.height : _pso->_localSize[1];
    cp.local_size[2] = threadsPerThreadgroup.depth ? (uint32_t)threadsPerThreadgroup.depth : _pso->_localSize[2];
    cp.num_groups[0] = threadgroupsPerGrid.width ? (uint32_t)threadgroupsPerGrid.width : 1u;
    cp.num_groups[1] = threadgroupsPerGrid.height ? (uint32_t)threadgroupsPerGrid.height : 1u;
    cp.num_groups[2] = threadgroupsPerGrid.depth ? (uint32_t)threadgroupsPerGrid.depth : 1u;
    cp.ts_gpu_va = _cb->_ibBO.gpuAddress + CEPHEUS_IB_TS_OFFSET;
    cp.ts_val = 0x54454d43u;

    uint32_t rem = 0;
    uint32_t *p = [_cb ibWritePtr:&rem];
    uint32_t dw = a640_emit_compute_dispatch(p, rem, &cp);
    [_cb ibAdvance:dw];
}
- (void)endEncoding {
    _ended = YES;
}
CEPHEUS_SAFE_FORWARD(_cb.device)
@end

@implementation CepheusMetalRenderCommandEncoder {
    CepheusMetalCommandBuffer *_cb;
    CepheusMetalTexture *_rt0;
    CepheusMetalRenderPipelineState *_pso;
    BOOL _ended;
}
- (instancetype)initWithCommandBuffer:(CepheusMetalCommandBuffer *)cb descriptor:(MTLRenderPassDescriptor *)desc {
    self = [super init];
    if (!self || !cb || !desc) return nil;
    _cb = cb;
    MTLRenderPassColorAttachmentDescriptor *att0 = desc.colorAttachments[0];
    _rt0 = (CepheusMetalTexture *)att0.texture;
    if (_rt0) {
        [_cb keepAlive:_rt0];
        if (att0.loadAction == MTLLoadActionClear) {
            uint32_t rem = 0;
            uint32_t *p = [_cb ibWritePtr:&rem];
            if (rem >= 48u) {
                auto clampU8 = [](double v) -> uint8_t {
                    if (v <= 0.0) return 0u;
                    if (v >= 1.0) return 255u;
                    return (uint8_t)(v * 255.0 + 0.5);
                };
                MTLClearColor cc = att0.clearColor;
                uint64_t tsVA = _cb->_ibBO.gpuAddress + CEPHEUS_IB_TS_OFFSET;
                uint32_t dw = a640_emit_2d_solid_fill(
                    p, _rt0.gpuAddress, (uint32_t)_rt0.width, (uint32_t)_rt0.height, _rt0.bytesPerRow,
                    clampU8(cc.blue), clampU8(cc.green), clampU8(cc.red), clampU8(cc.alpha),
                    tsVA, 0x52454e44u);
                [_cb ibAdvance:dw];
            }
        }
    }
    return self;
}
- (void)setRenderPipelineState:(CepheusMetalRenderPipelineState *)state {
    if (_ended) return;
    _pso = state;
    if (state) [_cb keepAlive:state];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    if (_ended || !_pso || !_rt0 || primitiveType != MTLPrimitiveTypeTriangle || vertexCount == 0) return;
    struct a640_draw_params dp = {};
    dp.dst_gpu_va = _rt0.gpuAddress;
    dp.width = (uint32_t)_rt0.width;
    dp.height = (uint32_t)_rt0.height;
    dp.bytes_per_row = _rt0.bytesPerRow;
    dp.color_swap = (_rt0.pixelFormat == MTLPixelFormatBGRA8Unorm || _rt0.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB) ? 1u : 0u;

    dp.vs_gpu_va = _pso->_vsBO.gpuAddress;
    dp.vs_instrlen = _pso->_vsInstrlen;
    dp.vs_full_fp = _pso->_vsFullFP;
    dp.vs_half_fp = _pso->_vsHalfFP;
    dp.vs_branchstack = _pso->_vsBranchstack;
    dp.vs_constlen_vec4s = _pso->_vsConstlen;
    dp.vs_merged_regs = _pso->_vsMerged;
    dp.vs_vtx_id_regid = _pso->_vsVtxIdReg;
    dp.vs_inst_id_regid = _pso->_vsInstIdReg;
    dp.vs_imm_words = _pso->_vsImmWords ? (const uint32_t *)_pso->_vsImmWords.bytes : NULL;
    dp.vs_imm_word_count = _pso->_vsImmWordCount;
    dp.vs_imm_const_off_vec4 = _pso->_vsImmConstOff;

    dp.fs_gpu_va = _pso->_fsBO.gpuAddress;
    dp.fs_instrlen = _pso->_fsInstrlen;
    dp.fs_full_fp = _pso->_fsFullFP;
    dp.fs_half_fp = _pso->_fsHalfFP;
    dp.fs_branchstack = _pso->_fsBranchstack;
    dp.fs_constlen_vec4s = _pso->_fsConstlen;
    dp.fs_merged_regs = _pso->_fsMerged;
    dp.fs_double_threadsize = _pso->_fsDoubleThreadsize;
    dp.fs_ij_persp_pix_regid = _pso->_fsIjPerspPixReg;
    dp.fs_mrt0_regid = _pso->_fsMrt0Reg;
    dp.fs_mrt0_half = _pso->_fsMrt0Half;
    dp.fs_imm_words = _pso->_fsImmWords ? (const uint32_t *)_pso->_fsImmWords.bytes : NULL;
    dp.fs_imm_word_count = _pso->_fsImmWordCount;
    dp.fs_imm_const_off_vec4 = _pso->_fsImmConstOff;

    const NmAirVsFsLinkage *lnk = &_pso->_link;
    dp.stride_in_vpc = lnk->stride_in_vpc;
    dp.num_nonpos_var = lnk->num_nonpos_var;
    dp.pos_loc = lnk->pos_loc;
    dp.psize_loc = lnk->psize_loc;
    dp.primid_loc = lnk->primid_loc;
    dp.viewid_loc = lnk->viewid_loc;
    dp.vs_out_count = lnk->vs_out_count;
    dp.sp_out_reg_count = lnk->sp_out_reg_count;
    dp.sp_vpc_dst_count = lnk->sp_vpc_dst_count;
    memcpy(dp.vs_out_reg, lnk->vs_out_reg, sizeof(dp.vs_out_reg));
    memcpy(dp.vs_vpc_dst, lnk->vs_vpc_dst, sizeof(dp.vs_vpc_dst));
    memcpy(dp.vpc_interp_mode, lnk->vpc_interp_mode, sizeof(dp.vpc_interp_mode));
    memcpy(dp.vpc_ps_repl_mode, lnk->vpc_ps_repl_mode, sizeof(dp.vpc_ps_repl_mode));
    memcpy(dp.varmask, lnk->varmask, sizeof(dp.varmask));

    dp.first_vertex = (uint32_t)vertexStart;
    dp.vertex_count = (uint32_t)vertexCount;
    dp.instance_count = 1u;
    dp.ts_gpu_va = _cb->_ibBO.gpuAddress + CEPHEUS_IB_TS_OFFSET;
    dp.ts_val = 0x33445447u;

    uint32_t rem = 0;
    uint32_t *p = [_cb ibWritePtr:&rem];
    uint32_t dw = a640_emit_3d_draw_simple(p, rem, &dp);
    [_cb ibAdvance:dw];
}
- (void)endEncoding {
    _ended = YES;
}
CEPHEUS_SAFE_FORWARD(_cb.device)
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
- (CepheusMetalComputeCommandEncoder *)computeCommandEncoder {
    return [[CepheusMetalComputeCommandEncoder alloc] initWithCommandBuffer:self];
}
- (CepheusMetalRenderCommandEncoder *)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor {
    return [[CepheusMetalRenderCommandEncoder alloc] initWithCommandBuffer:self descriptor:renderPassDescriptor];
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
CEPHEUS_SAFE_FORWARD(_device)
@end

@implementation CepheusMetalCommandQueue {
    dispatch_queue_t _submissionQueue;
    dispatch_queue_t _completionQueue;
    NSUInteger _gpuPriority;
}
- (instancetype)initWithDevice:(CepheusMetalDevice *)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    return self;
}
- (BOOL)setGPUPriority:(NSUInteger)priority { _gpuPriority = priority; return YES; }
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(unsigned short)offset { (void)offset; _gpuPriority = priority; return YES; }
- (NSUInteger)getGPUPriority { return _gpuPriority; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority { (void)priority; return YES; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(unsigned short)offset { (void)priority; (void)offset; return YES; }
- (void)setSubmissionQueue:(dispatch_queue_t)queue { _submissionQueue = queue; }
- (dispatch_queue_t)submissionQueue { return _submissionQueue; }
- (dispatch_queue_t)commitQueue { return _submissionQueue; }
- (void)setCompletionQueue:(dispatch_queue_t)queue { _completionQueue = queue; }
- (dispatch_queue_t)completionQueue { return _completionQueue; }
- (CepheusMetalCommandBuffer *)commandBuffer {
    return [[CepheusMetalCommandBuffer alloc] initWithQueue:self];
}
- (CepheusMetalCommandBuffer *)commandBufferWithUnretainedReferences {
    return [[CepheusMetalCommandBuffer alloc] initWithQueue:self];
}
CEPHEUS_SAFE_FORWARD(_device)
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

    /* ---- Test F: Native Apple AIR -> Mesa NIR -> Adreno 640 IR3 Compute ---- */
    {
        bool ok = false;
        NSString *mtlbPath = @"/Developer/test-shaders.metallib";
        NSData *mtlbData = [NSData dataWithContentsOfFile:mtlbPath];
        if (!mtlbData) {
            [dev klogf:"Test F (AIR->IR3 compute): FAIL missing %s", mtlbPath.UTF8String];
        } else if (!dev->_airCompiler) {
            [dev klogf:"Test F (AIR->IR3 compute): FAIL no _airCompiler"];
        } else {
            NSError *err = nil;
            CepheusMetalLibrary *lib = [dev newLibraryWithNSData:mtlbData error:&err];
            CepheusMetalFunction *fn = lib ? [lib newFunctionWithName:@"cepheus_compute_scale"] : nil;
            CepheusMetalComputePipelineState *pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!pso) {
                [dev klogf:"Test F (AIR->IR3 compute): FAIL compile err=%s",
                 err ? err.localizedDescription.UTF8String : "null"];
            } else {
                const uint32_t N = 1024u;
                const NSUInteger bytes = N * sizeof(uint32_t);
                CepheusMetalBuffer *inBuf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                CepheusMetalBuffer *outBuf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                CepheusMetalCommandQueue *q = [dev newCommandQueue];
                CepheusMetalCommandBuffer *cb = [q commandBuffer];
                CepheusMetalComputeCommandEncoder *enc = [cb computeCommandEncoder];
                if (inBuf && outBuf && q && cb && enc) {
                    uint32_t *ip = (uint32_t *)inBuf.contents;
                    uint32_t *op = (uint32_t *)outBuf.contents;
                    for (uint32_t i = 0; i < N; ++i) {
                        ip[i] = i + 1u;
                        op[i] = 0u;
                    }
                    uint64_t t0 = nowMicros();
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:inBuf offset:0 atIndex:0];
                    [enc setBuffer:outBuf offset:0 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    uint64_t dt = nowMicros() - t0;

                    uint32_t good = 0, badIdx = 0, badVal = 0, badWant = 0;
                    for (uint32_t i = 0; i < N; ++i) {
                        uint32_t want = (i + 1u) * 3u + 7u;
                        if (op[i] == want) good++;
                        else if (good == i) { badIdx = i; badVal = op[i]; badWant = want; }
                    }
                    volatile uint32_t *tsPtr = (volatile uint32_t *)((uint8_t *)cb->_ibBO.contents + CEPHEUS_IB_TS_OFFSET);
                    ok = (cb.status == MTLCommandBufferStatusCompleted && good == N);
                    [dev klogf:"Test F (AIR->IR3 compute): %s st=%u fence=%u ok=%u/%u bad[%u]=0x%x want=0x%x ts=0x%08x compile=%lluus dispatch=%lluus",
                     ok ? "PASS" : "FAIL", cb.lastStatus, cb.lastFence, good, N,
                     badIdx, badVal, badWant, *tsPtr,
                     (unsigned long long)pso.compileMicros, (unsigned long long)dt];
                } else {
                    [dev klogf:"Test F (AIR->IR3 compute): FAIL setup"];
                }
            }
        }
        if (ok) passed++;
    }

    /* ---- Test G: Native Apple AIR -> Mesa NIR -> Adreno 640 IR3 3D Triangle Render ---- */
    {
        bool ok = false;
        NSString *mtlbPath = @"/Developer/test-shaders.metallib";
        NSData *mtlbData = [NSData dataWithContentsOfFile:mtlbPath];
        if (!mtlbData || !dev->_airCompiler) {
            [dev klogf:"Test G (AIR->IR3 3D tri): FAIL missing metallib or compiler"];
        } else {
            NSError *err = nil;
            CepheusMetalLibrary *lib = [dev newLibraryWithNSData:mtlbData error:&err];
            CepheusMetalFunction *vsFn = lib ? [lib newFunctionWithName:@"cepheus_tri_vs"] : nil;
            CepheusMetalFunction *fsFn = lib ? [lib newFunctionWithName:@"cepheus_tri_fs"] : nil;
            MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
            rpd.vertexFunction = (id<MTLFunction>)vsFn;
            rpd.fragmentFunction = (id<MTLFunction>)fsFn;
            rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            CepheusMetalRenderPipelineState *pso = (vsFn && fsFn) ? [dev newRenderPipelineStateWithDescriptor:rpd error:&err] : nil;
            if (!pso) {
                [dev klogf:"Test G (AIR->IR3 3D tri): FAIL compile err=%s",
                 err ? err.localizedDescription.UTF8String : "null"];
            } else {
                const uint32_t W = 256, H = 256, BPR = 1024;
                NSDictionary *props = @{
                    (__bridge NSString *)kIOSurfaceWidth: @(W),
                    (__bridge NSString *)kIOSurfaceHeight: @(H),
                    (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
                    (__bridge NSString *)kIOSurfaceBytesPerRow: @(BPR),
                    (__bridge NSString *)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
                };
                IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
                CepheusMetalTexture *rt = surf ? [dev newTextureWithDescriptor:td iosurface:surf plane:0] : nil;
                CepheusMetalCommandQueue *q = [dev newCommandQueue];
                CepheusMetalCommandBuffer *cb = [q commandBuffer];
                if (surf && rt && q && cb) {
                    IOSurfaceLock(surf, 0, NULL);
                    memset(IOSurfaceGetBaseAddress(surf), 0x00, (size_t)BPR * H);
                    IOSurfaceUnlock(surf, 0, NULL);

                    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                    pass.colorAttachments[0].texture = (id<MTLTexture>)rt;
                    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                    pass.colorAttachments[0].clearColor = MTLClearColorMake(0.05, 0.1, 0.2, 1.0);

                    uint64_t t0 = nowMicros();
                    CepheusMetalRenderCommandEncoder *enc = [cb renderCommandEncoderWithDescriptor:pass];
                    [enc setRenderPipelineState:pso];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    uint64_t dt = nowMicros() - t0;

                    IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
                    const uint8_t *base = (const uint8_t *)IOSurfaceGetBaseAddress(surf);
                    uint32_t actualBPR = (uint32_t)IOSurfaceGetBytesPerRow(surf);
                    const uint32_t clearPx = 0xff0d1a33u; /* R=13 G=26 B=51 A=255 in BGRA8 LE */
                    uint32_t corner = *(const uint32_t *)(base + 4u * actualBPR + 4u * 4u);
                    uint32_t center = *(const uint32_t *)(base + 128u * actualBPR + 128u * 4u);
                    uint32_t triPx = 0;
                    for (uint32_t y = 0; y < H; ++y) {
                        const uint32_t *row = (const uint32_t *)(base + (size_t)y * actualBPR);
                        for (uint32_t x = 0; x < W; ++x) {
                            if (row[x] != clearPx && row[x] != 0u) triPx++;
                        }
                    }
                    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);

                    uint32_t cA = (center >> 24) & 0xffu;
                    uint32_t cR = (center >> 16) & 0xffu;
                    uint32_t cG = (center >> 8) & 0xffu;
                    uint32_t cB = center & 0xffu;
                    volatile uint32_t *tsPtr = (volatile uint32_t *)((uint8_t *)cb->_ibBO.contents + CEPHEUS_IB_TS_OFFSET);
                    BOOL centerOK = (cA == 255u && cR >= 80u && cR <= 125u && cG >= 105u && cG <= 150u && cB >= 130u && cB <= 180u);
                    ok = (cb.status == MTLCommandBufferStatusCompleted &&
                          corner == clearPx && centerOK && triPx > 10000u);
                    [dev klogf:"Test G (AIR->IR3 3D tri): %s st=%u fence=%u corner=0x%08x center=0x%08x triPx=%u ts=0x%08x compile=%lluus draw=%lluus",
                     ok ? "PASS" : "FAIL", cb.lastStatus, cb.lastFence,
                     corner, center, triPx, *tsPtr,
                     (unsigned long long)pso.compileMicros, (unsigned long long)dt];
                } else {
                    [dev klogf:"Test G (AIR->IR3 3D tri): FAIL setup"];
                }
                if (surf) CFRelease(surf);
            }
        }
        if (ok) passed++;
    }

    [dev klogf:"=== STAGE 4B METAL ACCEPTANCE: %d/7 PASS ===", passed];
}

/* ----------------------------- CepheusMetalDevice ----------------------------- */
static CepheusMetalDevice *g_liveDev = nil;
static void cepheusFmtAddr(char *out, size_t cap, uint64_t addr) {
    Dl_info d = {};
    if (addr && dladdr((const void *)addr, &d) && d.dli_fname) {
        const char *img = strrchr(d.dli_fname, '/');
        img = img ? img + 1 : d.dli_fname;
        snprintf(out, cap, "%s:%s+0x%lx", img, d.dli_sname ?: "?",
                 d.dli_saddr ? (unsigned long)(addr - (uint64_t)d.dli_saddr) : 0ul);
    } else {
        snprintf(out, cap, "0x%llx", (unsigned long long)addr);
    }
}
static void cepheusCrashHandler(int sig, siginfo_t *info, void *uctx) {
    ucontext_t *uc = (ucontext_t *)uctx;
    uint64_t pc = 0, lr = 0, x0 = 0, x1 = 0, x2 = 0, x3 = 0, fp = 0;
    if (uc && uc->uc_mcontext) {
        const auto &ss = uc->uc_mcontext->__ss;
        pc = ss.__pc; lr = ss.__lr; fp = ss.__fp;
        x0 = ss.__x[0]; x1 = ss.__x[1]; x2 = ss.__x[2]; x3 = ss.__x[3];
    }
    if (g_liveDev) {
        char bpc[96], blr[96];
        cepheusFmtAddr(bpc, sizeof(bpc), pc);
        cepheusFmtAddr(blr, sizeof(blr), lr);
        [g_liveDev klogf:"SIG%d far=%p pc=%s lr=%s", sig, info ? info->si_addr : NULL, bpc, blr];
        [g_liveDev klogf:"  x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx fp=0x%llx",
         (unsigned long long)x0, (unsigned long long)x1,
         (unsigned long long)x2, (unsigned long long)x3, (unsigned long long)fp];
        if (x0 > 0x100000000ULL && x1 > 0x100000000ULL) {
            const char *cname = object_getClassName((__bridge id)(void *)x0);
            const char *sname = sel_getName((SEL)(void *)x1);
            [g_liveDev klogf:"  cls(x0)=%.48s sel(x1)=%.64s", cname ?: "?", sname ?: "?"];
        }
        /* Walk 5 stack frames safely (within 1 MiB above fp) */
        uint64_t cur = fp;
        for (int f = 0; f < 5 && cur && (cur & 0x7) == 0 && cur >= fp && cur < fp + 0x100000; ++f) {
            const uint64_t *fr = (const uint64_t *)cur;
            uint64_t next = fr[0], ret = fr[1];
            char br[96];
            cepheusFmtAddr(br, sizeof(br), ret);
            [g_liveDev klogf:"  bt[%d]=%s (0x%llx)", f, br, (unsigned long long)ret];
            if (next <= cur) break;
            cur = next;
        }
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

@implementation CepheusMetalDevice

+ (void)initialize {
    if (self != [CepheusMetalDevice class]) return;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        struct Entry { const char *cls; const char *proto; };
        const Entry entries[] = {
            {"CepheusMetalDevice", "MTLDeviceSPI"},
            {"CepheusMetalCommandQueue", "MTLCommandQueueSPI"},
            {"CepheusMetalCommandBuffer", "MTLCommandBufferSPI"},
            {"CepheusMetalBuffer", "MTLResourceSPI"},
            {"CepheusMetalBuffer", "MTLBufferSPI"},
            {"CepheusMetalTexture", "MTLResourceSPI"},
            {"CepheusMetalTexture", "MTLTextureSPI"},
            {"CepheusMetalRenderCommandEncoder", "MTLRenderCommandEncoderSPI"},
            {"CepheusMetalComputeCommandEncoder", "MTLComputeCommandEncoderSPI"},
            {"CepheusMetalBlitCommandEncoder", "MTLBlitCommandEncoderSPI"},
            {"CepheusMetalRenderPipelineState", "MTLRenderPipelineStateSPI"},
            {"CepheusMetalComputePipelineState", "MTLComputePipelineStateSPI"},
            {"CepheusMetalSamplerState", "MTLSamplerStateSPI"},
            {"CepheusMetalDepthStencilState", "MTLDepthStencilStateSPI"},
            {"CepheusMetalFence", "MTLFenceSPI"},
            {"CepheusMetalEvent", "MTLEventSPI"},
            {"CepheusMetalSharedEvent", "MTLEventSPI"},
            {"CepheusMetalSharedEvent", "MTLSharedEventSPI"},
            {"CepheusMetalLibrary", "MTLLibrarySPI"},
            {"CepheusMetalFunction", "MTLFunctionSPI"},
        };
        for (const Entry &e : entries) {
            Class c = objc_getClass(e.cls);
            Protocol *p = objc_getProtocol(e.proto);
            if (c && p) class_addProtocol(c, p);
        }
    });
}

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

    NmAirStatus cst = nm_air_compiler_create(NM_AIR_CHIP_ADRENO_640, &_airCompiler);
    [self klogf:"air_compiler create status=%d has_mesa=%d",
     cst, _airCompiler ? nm_air_compiler_has_mesa_backend(_airCompiler) : 0];
    _liveMode = (mode >= 3);

    static int s_tested = 0;

    if (_ready && !_liveMode && __sync_bool_compare_and_swap(&s_tested, 0, 1)) {
        runStage3Acceptance(self);
    }

    if (mode >= 3 && _ready) {
        g_liveDev = self;
        struct sigaction sa = {};
        sa.sa_sigaction = cepheusCrashHandler;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGSEGV, &sa, NULL);
        sigaction(SIGBUS, &sa, NULL);
        sigaction(SIGABRT, &sa, NULL);
        [self klogf:"LIVE cepheusmetal=3 returning CepheusMetalDevice"];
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
    if (_airCompiler) {
        nm_air_compiler_destroy(_airCompiler);
        _airCompiler = NULL;
    }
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

- (void)logUnimp:(Class)cls sel:(SEL)sel {
    cepheusLogUnimpOnce(self, cls, sel);
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector {
    NSMethodSignature *sig = [super methodSignatureForSelector:aSelector];
    return sig ?: cepheusFallbackSig(aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation {
    if (_liveMode) {
        [self logUnimp:[self class] sel:anInvocation.selector];
    }
    uint64_t zero = 0;
    if (anInvocation.methodSignature.methodReturnLength > 0 &&
        anInvocation.methodSignature.methodReturnLength <= sizeof(zero)) {
        [anInvocation setReturnValue:&zero];
    }
}

/* MTLDevice properties & factory methods */
- (uint64_t)featureProfile { return 10002; }
- (void)initLimits {
    /* Populated via explicit max* getters below; avoid _MTLDevice base assertion. */
}
- (void)initFeatureQueries {}
- (void)initGPUFamilySupport {}
- (void)initWorkarounds {}
- (NSUInteger)maxColorAttachments { return 8; }
- (NSUInteger)maxVertexAttributes { return 31; }
- (NSUInteger)maxVertexBuffers { return 31; }
- (NSUInteger)maxFragmentBuffers { return 31; }
- (NSUInteger)maxComputeBuffers { return 31; }
- (NSUInteger)maxVertexTextures { return 31; }
- (NSUInteger)maxFragmentTextures { return 128; }
- (NSUInteger)maxComputeTextures { return 128; }
- (NSUInteger)maxVertexSamplers { return 16; }
- (NSUInteger)maxFragmentSamplers { return 16; }
- (NSUInteger)maxComputeSamplers { return 16; }
- (NSUInteger)maxComputeThreadgroupMemory { return 32768; }
- (NSUInteger)maxThreadgroupMemoryLength { return 32768; }
- (NSUInteger)maxArgumentBufferSamplerCount { return 16; }
- (NSUInteger)maxComputeLocalMemorySizes { return 32768; }
- (NSUInteger)maxInterpolants { return 32; }
- (NSUInteger)maxPointSize { return 511; }
- (NSUInteger)maxLineWidth { return 1; }
- (NSUInteger)maxVisibilityQueryOffset { return 0; }
- (NSUInteger)maxTotalComputeThreadsPerThreadgroup { return 1024; }
- (NSString *)name { return @"Qualcomm Adreno 640 (Cepheus)"; }
- (uint64_t)registryID { return _registryID; }
- (BOOL)hasUnifiedMemory { return YES; }
- (BOOL)isBuiltIn { return YES; }
- (BOOL)isSystemDefaultDevice { return YES; }
- (uint64_t)cmdBufArgsSize { return 48; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }
- (BOOL)isDepth24Stencil8PixelFormatSupported { return NO; }
- (uint64_t)recommendedMaxWorkingSetSize { return 1024ULL * 1024ULL * 1024ULL; }
- (NSUInteger)currentAllocatedSize { return 0; }
- (NSUInteger)maxBufferLength { return 128ULL * 1024ULL * 1024ULL; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 64); }
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes { return 16; }
- (NSUInteger)iosurfaceTextureAlignmentBytes { return 16; }
- (NSUInteger)deviceLinearTextureAlignmentBytes { return 64; }
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes { return 64; }
- (NSUInteger)minBufferNoCopyAlignmentBytes { return 4096; }
- (NSUInteger)minConstantBufferAlignmentBytes { return 64; }
- (NSUInteger)minLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format { (void)format; return 64; }
- (NSUInteger)linearTextureAlignmentBytes { return 64; }
- (NSUInteger)linearTextureArrayAlignmentBytes { return 64; }
- (NSUInteger)linearTextureArrayAlignmentSlice { return 64; }
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format { (void)format; return 64; }
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format { (void)format; return 64; }
- (NSUInteger)maxTextureWidth1D { return 16384; }
- (NSUInteger)maxTextureWidth2D { return 16384; }
- (NSUInteger)maxTextureHeight2D { return 16384; }
- (NSUInteger)maxTextureDimensionCube { return 16384; }
- (NSUInteger)maxTextureWidth3D { return 2048; }
- (NSUInteger)maxTextureHeight3D { return 2048; }
- (NSUInteger)maxTextureDepth3D { return 2048; }
- (NSUInteger)maxTextureLayers { return 2048; }
- (NSUInteger)maxTextureBufferWidth { return 65536; }
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier1; }
- (BOOL)areRasterOrderGroupsSupported { return NO; }
- (BOOL)areBarycentricCoordsSupported { return YES; }
- (BOOL)supportsShaderBarycentricCoordinates { return YES; }
- (BOOL)supports32BitFloatFiltering { return YES; }
- (BOOL)supports32BitMSAA { return YES; }
- (BOOL)supportsQueryTextureLOD { return YES; }
- (BOOL)supportsBCTextureCompression { return NO; }
- (BOOL)supportsDynamicLibraries { return NO; }
- (BOOL)supportsBinaryLibraries { return NO; }
- (BOOL)supportsStatefulDynamicLibraries { return NO; }
- (BOOL)supportsRaytracing { return NO; }
- (BOOL)supportsFunctionPointers { return NO; }
- (BOOL)supportsPrimitiveMotionBlur { return NO; }
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count { return count == 1; }
- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount { return sampleCount == 1; }
- (BOOL)supportsSampleCount:(NSUInteger)sampleCount { return sampleCount == 1; }
- (BOOL)supportsPrimitiveType:(MTLPrimitiveType)primitiveType { return primitiveType == MTLPrimitiveTypeTriangle; }
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint { (void)samplingPoint; return NO; }
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)layerCount { (void)layerCount; return NO; }
- (BOOL)supportsFeatureSet:(NSUInteger)featureSet {
    return featureSet <= 17;
}
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
    return gpuFamily == MTLGPUFamilyCommon1 || gpuFamily == MTLGPUFamilyApple1 || gpuFamily == MTLGPUFamilyApple2;
}
- (id)newCommandQueue {
    id q = [[CepheusMetalCommandQueue alloc] initWithDevice:self];
    if (_liveMode) [self klogf:"newCommandQueue -> %p (dev=%p)", q, self];
    return q;
}
- (id)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    if (_liveMode) [self klogf:"newCommandQueueWithMaxCommandBufferCount:%lu", (unsigned long)maxCommandBufferCount];
    return [[CepheusMetalCommandQueue alloc] initWithDevice:self];
}
- (id)newCommandQueueWithDescriptor:(id)descriptor {
    (void)descriptor;
    return [self newCommandQueue];
}
- (id)newPipelineLibraryWithFilePath:(NSString *)filepath error:(NSError **)error {
    if (_liveMode) [self klogf:"newPipelineLibraryWithFilePath:%s", filepath.UTF8String ?: "null"];
    if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:-1 userInfo:@{NSLocalizedDescriptionKey: @"pipeline library unsupported"}];
    return nil;
}
- (id)newBinaryArchiveWithDescriptor:(id)descriptor error:(NSError **)error {
    (void)descriptor;
    if (_liveMode) [self klogf:"newBinaryArchiveWithDescriptor"];
    if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:-1 userInfo:@{NSLocalizedDescriptionKey: @"binary archive unsupported"}];
    return nil;
}
- (id)newLibraryWithDescriptor:(id)descriptor error:(NSError **)error {
    (void)descriptor;
    if (_liveMode) [self klogf:"newLibraryWithDescriptor"];
    if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:-1 userInfo:@{NSLocalizedDescriptionKey: @"library descriptor unsupported"}];
    return nil;
}
- (id)newLibraryWithDescriptorSPI:(id)descriptor error:(NSError **)error {
    return [self newLibraryWithDescriptor:descriptor error:error];
}
- (id)newLibraryWithSource:(NSString *)source options:(id)options error:(NSError **)error {
    (void)source; (void)options;
    if (_liveMode) [self klogf:"newLibraryWithSource len=%lu", (unsigned long)source.length];
    if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:-1 userInfo:@{NSLocalizedDescriptionKey: @"source compilation unsupported"}];
    return nil;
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
    if (_liveMode && descriptor) {
        [self klogf:"newTexture %lux%lu fmt=%lu usage=0x%lx",
         (unsigned long)descriptor.width, (unsigned long)descriptor.height,
         (unsigned long)descriptor.pixelFormat, (unsigned long)descriptor.usage];
    }
    return [[CepheusMetalTexture alloc] initWithDevice:self descriptor:descriptor];
}
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor iosurface:(IOSurfaceRef)iosurface plane:(NSUInteger)plane {
    if (_liveMode && descriptor) {
        [self klogf:"newTextureIOSurf %lux%lu fmt=%lu id=%u plane=%lu",
         (unsigned long)descriptor.width, (unsigned long)descriptor.height,
         (unsigned long)descriptor.pixelFormat, iosurface ? IOSurfaceGetID(iosurface) : 0u,
         (unsigned long)plane];
    }
    return [[CepheusMetalTexture alloc] initWithDevice:self descriptor:descriptor iosurface:iosurface plane:plane];
}
- (id)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor {
    return [[CepheusMetalSamplerState alloc] initWithDevice:self descriptor:descriptor];
}
- (id)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor {
    return [[CepheusMetalDepthStencilState alloc] initWithDevice:self descriptor:descriptor];
}
- (id)newFence {
    return [[CepheusMetalFence alloc] initWithDevice:self];
}
- (id)newEvent {
    return [[CepheusMetalEvent alloc] initWithDevice:self];
}
- (id)newEventWithOptions:(NSInteger)options {
    (void)options;
    return [self newEvent];
}
- (id)newSharedEvent {
    return [[CepheusMetalSharedEvent alloc] initWithDevice:self];
}
- (id)newSharedEventWithOptions:(NSInteger)options {
    (void)options;
    return [self newSharedEvent];
}
- (id)newDefaultLibrary {
    if (_liveMode) [self klogf:"newDefaultLibrary"];
    return nil;
}
- (id)newDefaultLibraryWithBundle:(NSBundle *)bundle error:(NSError **)error {
    if (_liveMode) [self klogf:"newDefaultLibraryWithBundle:%s", bundle.bundleIdentifier.UTF8String ?: "null"];
    NSURL *url = [bundle URLForResource:@"default" withExtension:@"metallib"];
    return url ? [self newLibraryWithURL:url error:error] : nil;
}
- (id)newLibraryWithFile:(NSString *)filepath error:(NSError **)error {
    if (_liveMode) [self klogf:"newLibraryWithFile:%s", filepath.UTF8String ?: "null"];
    NSData *d = filepath ? [NSData dataWithContentsOfFile:filepath] : nil;
    return [self newLibraryWithNSData:d error:error];
}
- (id)newLibraryWithURL:(NSURL *)url error:(NSError **)error {
    if (_liveMode) [self klogf:"newLibraryWithURL:%s", url.path.UTF8String ?: "null"];
    NSData *d = url ? [NSData dataWithContentsOfURL:url] : nil;
    return [self newLibraryWithNSData:d error:error];
}
- (id)newLibraryWithNSData:(NSData *)data error:(NSError **)error {
    CepheusMetalLibrary *lib = [[CepheusMetalLibrary alloc] initWithDevice:self data:data error:error];
    if (_liveMode) {
        [self klogf:"newLibraryWithNSData len=%lu -> %p funcs=%lu",
         (unsigned long)data.length, lib, (unsigned long)lib.functionNames.count];
    }
    return lib;
}
- (id)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
    if (!data) {
        if (error) *error = [NSError errorWithDomain:@"CepheusMetal" code:NM_AIR_ERR_INVALID_MTLB userInfo:nil];
        return nil;
    }
    const void *buf = NULL;
    size_t sz = 0;
    dispatch_data_t contig = dispatch_data_create_map(data, &buf, &sz);
    NSData *ns = (contig && buf && sz) ? [NSData dataWithBytes:buf length:sz] : nil;
    return [self newLibraryWithNSData:ns error:error];
}
- (id)newComputePipelineStateWithFunction:(CepheusMetalFunction *)computeFunction error:(NSError **)error {
    CepheusMetalComputePipelineState *pso = [[CepheusMetalComputePipelineState alloc] initWithDevice:self function:computeFunction localSizeOverride:NULL error:error];
    if (_liveMode) {
        [self klogf:"newComputePSO %s -> %s",
         computeFunction.name.UTF8String ?: "null", pso ? "OK" : (error && *error ? (*error).localizedDescription.UTF8String : "FAIL")];
    }
    return pso;
}
- (id)newComputePipelineStateWithFunction:(CepheusMetalFunction *)computeFunction
                                  options:(MTLPipelineOption)options
                               reflection:(MTLComputePipelineReflection **)reflection
                                    error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    return [self newComputePipelineStateWithFunction:computeFunction error:error];
}
- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                    options:(MTLPipelineOption)options
                                 reflection:(MTLComputePipelineReflection **)reflection
                                      error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    return [self newComputePipelineStateWithFunction:(CepheusMetalFunction *)descriptor.computeFunction error:error];
}
- (void)newComputePipelineStateWithFunction:(CepheusMetalFunction *)computeFunction completionHandler:(void (^)(id<MTLComputePipelineState>, NSError *))completionHandler {
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction error:&err];
    if (completionHandler) completionHandler(pso, err);
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor options:(MTLPipelineOption)options completionHandler:(void (^)(id<MTLComputePipelineState>, MTLComputePipelineReflection *, NSError *))completionHandler {
    MTLComputePipelineReflection *refl = nil;
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descriptor options:options reflection:&refl error:&err];
    if (completionHandler) completionHandler(pso, refl, err);
}
- (id)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor error:(NSError **)error {
    CepheusMetalRenderPipelineState *pso = [[CepheusMetalRenderPipelineState alloc] initWithDevice:self descriptor:descriptor error:error];
    if (_liveMode) {
        if (pso) {
            [self klogf:"newRenderPSO vs=%s fs=%s -> OK (%lluus)",
             descriptor.vertexFunction.name.UTF8String ?: "null",
             descriptor.fragmentFunction.name.UTF8String ?: "null",
             (unsigned long long)pso.compileMicros];
        } else {
            [self klogf:"newRenderPSO vs=%s fs=%s -> FAIL (%s)",
             descriptor.vertexFunction.name.UTF8String ?: "null",
             descriptor.fragmentFunction.name.UTF8String ?: "null",
             (error && *error ? (*error).localizedDescription.UTF8String : "null")];
        }
    }
    return pso;
}
- (id)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                   options:(MTLPipelineOption)options
                                reflection:(MTLRenderPipelineReflection **)reflection
                                     error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    return [self newRenderPipelineStateWithDescriptor:descriptor error:error];
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor completionHandler:(void (^)(id<MTLRenderPipelineState>, NSError *))completionHandler {
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(pso, err);
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor options:(MTLPipelineOption)options completionHandler:(void (^)(id<MTLRenderPipelineState>, MTLRenderPipelineReflection *, NSError *))completionHandler {
    MTLRenderPipelineReflection *refl = nil;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor options:options reflection:&refl error:&err];
    if (completionHandler) completionHandler(pso, refl, err);
}

@end
#pragma clang diagnostic pop
