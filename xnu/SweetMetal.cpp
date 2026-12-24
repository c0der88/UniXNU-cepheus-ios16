/*
 * M2: the service that Metal (iOS 16.7) looks for to find the GPU driver, IOServiceMatching("IOAcceleratorES").
 *
 * CoreAnimation asks for it 300 times, every 100 ms, before it gives up and draws with the CPU: backboardd loses 30 s in every
 * boot (measured: 300 searches). The loop ends as soon as the service exists.
 *
 * boot-arg cepheusmetal: 0 (default) nothing; 1 the service alone: Metal finds no plugin and the CPU keeps drawing; 2 also the
 * name of the plugin, which Metal loads from /System/Library/Extensions/<MetalPluginName>.bundle. Here it is in the volume that
 * bsd_init mounts on /Developer, so the root volume is not touched.
 */
#include <pexpert/arm64/board_config.h>

#if defined(SWEET)
#include <IOKit/IOService.h>
#include <IOKit/IOLib.h>
#include <pexpert/pexpert.h>

class IOAcceleratorES : public IOService {
	OSDeclareDefaultStructors(IOAcceleratorES);
public:
	bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
};

OSDefineMetaClassAndStructors(IOAcceleratorES, IOService);

bool
IOAcceleratorES::start(IOService *provider)
{
	uint32_t mode = 0;
	PE_parse_boot_argn("cepheusmetal", &mode, sizeof(mode));
	if (mode == 0 || !IOService::start(provider)) {
		return false;
	}
	if (mode == 2) {
		setProperty("MetalPluginName", "../../../Developer/CepheusMetal");
		setProperty("MetalPluginClassName", "CepheusMetalDevice");
	}
	registerService();
	IOLog("CEPHEUS METAL: IOAcceleratorES published, plugin %s\n", mode == 2 ? "CepheusMetal" : "none");
	return true;
}
#endif /* CEPHEUS */
