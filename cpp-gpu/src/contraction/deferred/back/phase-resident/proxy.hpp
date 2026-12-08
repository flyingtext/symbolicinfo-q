#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <limits>
#include <list>
#include <numeric>
namespace carrier::optimization {
using ResidentStrategy=Strategy<Semantic::deferred,Engine::contraction,bool,bool>;
class RetainPhaseState final:public ResidentStrategy {public:bool execute(bool streaming) const override{return !streaming;}};
class TransientPhaseState final:public ResidentStrategy {public:bool execute(bool) const override{return false;}};
inline const ResidentStrategy& phase_resident(const Policy& p){static const RetainPhaseState retain;static const TransientPhaseState transient;return p.enabled("0115")?static_cast<const ResidentStrategy&>(retain):transient;}
inline std::size_t phase_resident_budget(std::size_t storage_limit){
    std::size_t budget=std::size_t(std::bit_ceil(storage_limit))*3;
    if(const char* value=std::getenv("CARRIER_PHASE_CACHE_MIB")){
        char* end=nullptr;const auto mib=std::strtoull(value,&end,10);
        if(end!=value && !*end && mib<=std::numeric_limits<std::size_t>::max()/(1024*1024))budget=mib*1024*1024;
    }
    return budget;
}
template<class Snapshot> class PhaseResidentCache {
    std::list<Snapshot> entries_;
public:
    struct Result {Snapshot& snapshot;bool cached;};
    template<class Matches,class Supersedes> Result acquire(Snapshot& fallback,bool use_cache,std::size_t bytes,std::size_t budget,Matches matches,Supersedes supersedes){
        if(!use_cache)return {fallback,false};
        auto found=std::find_if(entries_.begin(),entries_.end(),matches);
        if(found!=entries_.end()){entries_.splice(entries_.begin(),entries_,found);return {entries_.front(),true};}
        entries_.remove_if(supersedes);
        auto retained=std::accumulate(entries_.begin(),entries_.end(),std::size_t(0),[](auto total,const auto& entry){return total+entry.bytes;});
        while(!entries_.empty() && (entries_.size()>=4 || bytes>budget || retained>budget-bytes)){retained-=entries_.back().bytes;entries_.pop_back();}
        entries_.emplace_front();return {entries_.front(),false};
    }
};
}
