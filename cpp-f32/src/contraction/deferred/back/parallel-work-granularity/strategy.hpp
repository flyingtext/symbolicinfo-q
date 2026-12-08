#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <cstddef>
namespace carrier::optimization {
class WorkGranularity final : public StageAction<Semantic::deferred,Engine::contraction> {
    bool enabled_;
public:
    explicit WorkGranularity(const Policy& policy):enabled_(policy.enabled("0023")) {}
    static std::size_t grain(std::size_t requested){return std::max(std::size_t(1),requested);}
    bool inline_work(std::size_t count,std::size_t grain)const{return !enabled_ || count<=grain;}
    static bool saturated(bool worker,std::size_t busy,std::size_t size){return worker && busy>=size;}
    static std::size_t helpers(bool worker,bool owner,std::size_t size,std::size_t busy,std::size_t count,std::size_t grain){
        const auto available=worker?(busy<size?size-busy:0):(owner?size-1:size);
        return count?std::min(available,1+(count-1)/grain):0;
    }
};
}
