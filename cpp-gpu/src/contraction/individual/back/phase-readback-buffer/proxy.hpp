#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
namespace carrier::optimization {
struct ReadbackRequest {std::size_t bytes,capacity;};
using ReadbackStrategy=Strategy<Semantic::individual,Engine::contraction,ReadbackRequest,bool>;
class ReuseReadback final:public ReadbackStrategy {public:bool execute(ReadbackRequest r) const override{return r.bytes>r.capacity;}};
class FreshReadback final:public ReadbackStrategy {public:bool execute(ReadbackRequest) const override{return true;}};
inline const ReadbackStrategy& readback_strategy(const Policy& p){static const ReuseReadback reuse;static const FreshReadback fresh;return p.enabled("0146")?static_cast<const ReadbackStrategy&>(reuse):fresh;}
template<class Buffer> class PhaseReadbackBuffer {
    Buffer buffer_{};
    std::size_t capacity_=0;
public:
    template<class Allocate> Buffer& acquire(std::size_t bytes,const Policy& policy,Allocate&& allocate){
        if(readback_strategy(policy).execute({bytes,capacity_})){
            buffer_={};capacity_=0;
            buffer_=allocate(bytes);capacity_=bytes;
        }
        return buffer_;
    }
};
}
