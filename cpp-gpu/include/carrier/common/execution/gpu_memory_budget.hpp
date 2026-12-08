#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#if defined(__linux__)
#include <dlfcn.h>
#endif
namespace carrier {
struct GpuMemoryBudget {
    std::uint64_t total=0,free=0,usable=0;
    const char* source="binding-limit";
    static std::uint64_t explicit_bytes(const char* setting) {
        if(!setting)return 0;
        const std::string_view text(setting);std::uint64_t mib=0;
        const auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),mib);
        if(error!=std::errc{} || end!=text.data()+text.size() || !mib || mib>std::numeric_limits<std::uint64_t>::max()/(1024*1024))return 0;
        return mib*1024*1024;
    }
    static GpuMemoryBudget detect(std::string_view adapter) {
        GpuMemoryBudget result;
        const auto normalized=[](std::string_view name){return name.starts_with("NVIDIA ")?name.substr(7):name;};
#if defined(__linux__)
        // NVML is optional and read-only. Match the WebGPU adapter by name;
        // for indistinguishable devices use the smallest free-memory report.
        if(void* library=dlopen("libnvidia-ml.so.1",RTLD_LAZY|RTLD_LOCAL)) {
            const auto init=reinterpret_cast<int(*)()>(dlsym(library,"nvmlInit_v2"));
            const auto shutdown=reinterpret_cast<int(*)()>(dlsym(library,"nvmlShutdown"));
            const auto count=reinterpret_cast<int(*)(unsigned*)>(dlsym(library,"nvmlDeviceGetCount_v2"));
            const auto handle=reinterpret_cast<int(*)(unsigned,void**)>(dlsym(library,"nvmlDeviceGetHandleByIndex_v2"));
            const auto name=reinterpret_cast<int(*)(void*,char*,unsigned)>(dlsym(library,"nvmlDeviceGetName"));
            struct Memory {unsigned long long total,free,used;};
            const auto memory=reinterpret_cast<int(*)(void*,Memory*)>(dlsym(library,"nvmlDeviceGetMemoryInfo"));
            if(init && shutdown && count && handle && name && memory && init()==0) {
                unsigned devices=0;
                if(count(&devices)==0)for(unsigned i=0;i<devices;++i) {
                    void* device=nullptr;char label[256]{};Memory info{};
                    if(handle(i,&device)==0 && name(device,label,sizeof(label))==0 && normalized(adapter)==normalized(label) && memory(device,&info)==0) {
                        if(!result.total || info.free<result.free){result.total=info.total;result.free=info.free;result.source="nvml";}
                    }
                }
                shutdown();
            }
            dlclose(library);
        }
#endif
        // Leave space for driver allocations and other users of the device.
        if(result.total)result.usable=result.free-result.free/10;
        if(const auto bytes=explicit_bytes(std::getenv("CARRIER_GPU_MEMORY_MIB"))) {
            result.usable=result.total?std::min(bytes,result.usable):bytes;
            result.source=result.total?"nvml+override":"override";
        }
        return result;
    }
};
}
