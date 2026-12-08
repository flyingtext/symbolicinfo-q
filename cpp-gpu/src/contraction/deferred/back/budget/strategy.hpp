#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <optional>
#include <fstream>
#include <string>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <filesystem>
#ifdef __linux__
#include <sys/resource.h>
#include <unistd.h>
#endif
namespace carrier::optimization {
class WorkspaceAllowance final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
static std::optional<std::size_t> available() {
#ifdef __linux__
    std::ifstream memory("/proc/meminfo");std::string name,unit;std::size_t value;
    while(memory>>name>>value>>unit) if(name=="MemAvailable:") {
        if(value>std::numeric_limits<std::size_t>::max()/1024) return {};
        std::size_t bytes=value*1024;
        auto apply=[&](const std::filesystem::path& path) {
            std::ifstream limit_file(path/"memory.max"),used_file(path/"memory.current");
            std::size_t limit,used;
            if(limit_file>>limit && used_file>>used) bytes=std::min(bytes,limit>used?limit-used:0);
        };
        const std::filesystem::path root("/sys/fs/cgroup");apply(root);
        std::ifstream groups("/proc/self/cgroup");std::string line;
        while(std::getline(groups,line)) if(line.starts_with("0::/")) {
            auto relative=std::filesystem::path(line.substr(4)).lexically_normal();
            if(!relative.empty() && *relative.begin()!="..") {
                auto path=root/relative;
                while(path!=root && path.has_relative_path()) {apply(path);path=path.parent_path();}
            }
        }
        // Virtual address reservations (including thread stacks and GPU maps)
        // count against RLIMIT_AS even when they are not resident in RAM.
        struct rlimit address{};
        if(getrlimit(RLIMIT_AS,&address)==0 && address.rlim_cur!=RLIM_INFINITY) {
            std::ifstream statm("/proc/self/statm");std::size_t pages=0;
            const auto page_size=sysconf(_SC_PAGESIZE);
            if(page_size>0 && statm>>pages && pages<=std::numeric_limits<std::size_t>::max()/std::size_t(page_size)) {
                const auto used=pages*std::size_t(page_size);
                bytes=std::min<std::size_t>(bytes,address.rlim_cur>used?address.rlim_cur-used:0);
            }
        }
        return bytes;
    }
#endif
    return {};
}
static std::size_t choose(const char* text, std::optional<std::size_t> available_bytes, bool adaptive=true) {
    if(text) {
        std::string input(text);std::size_t pos=0;const auto mib=std::stoull(input,&pos);
        if(pos!=input.size() || !mib || input[0]=='-' || mib>std::numeric_limits<std::size_t>::max()/(1ULL<<20)) throw std::invalid_argument("invalid CARRIER_WORKSPACE_MIB");
        return std::size_t(mib)<<20;
    }
    return adaptive ? available_bytes.value_or(1536ULL<<20)/2 : (768ULL<<20);
}
};
}
