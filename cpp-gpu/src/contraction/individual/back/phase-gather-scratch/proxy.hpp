#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
namespace carrier::optimization {
struct GatherScratchRequest {std::size_t bytes,capacity;};
using GatherScratchStrategy=Strategy<Semantic::individual,Engine::contraction,GatherScratchRequest,bool>;
class ReuseGatherScratch final:public GatherScratchStrategy {public:bool execute(GatherScratchRequest r) const override{return r.bytes>r.capacity;}};
class FreshGatherScratch final:public GatherScratchStrategy {public:bool execute(GatherScratchRequest) const override{return true;}};
inline const GatherScratchStrategy& gather_scratch_strategy(const Policy& p,bool inherited){static const ReuseGatherScratch reuse;static const FreshGatherScratch fresh;return p.enabled("0123",inherited)?static_cast<const GatherScratchStrategy&>(reuse):fresh;}
template<class Buffer> class PhaseGatherScratch {
    std::array<Buffer,5> buffers_{};
    std::array<std::size_t,5> capacities_{};
public:
    Buffer& resource(std::size_t index){return buffers_.at(index);}
    template<class Allocate> Buffer& acquire(std::size_t index,std::size_t bytes,std::size_t limit,const Policy& policy,bool inherited,Allocate&& allocate){
        auto& buffer=buffers_.at(index);auto& capacity=capacities_.at(index);
        if(gather_scratch_strategy(policy,inherited).execute({bytes,capacity})){
            buffer={};capacity=0;
            const auto allocated=std::min<std::size_t>(std::bit_ceil(bytes),limit);
            buffer=allocate(allocated);capacity=allocated;
        }
        return buffer;
    }
};
}
