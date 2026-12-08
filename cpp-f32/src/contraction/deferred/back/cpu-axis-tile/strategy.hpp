#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <vector>
namespace carrier::optimization {
template<class Operation> struct AxisRequest {
    std::vector<Complex>& state;
    std::size_t width;
    Operation operation;
    Policy policy;
};
template<class Operation>
using AxisStrategy=Strategy<Semantic::deferred,Engine::contraction,AxisRequest<Operation>,void>;
template<class Operation>
class SequentialAxes final : public AxisStrategy<Operation> {
public:
    void execute(AxisRequest<Operation> request) const override {
        // Reference schedule: every axis traverses the full array; no tiling.
        for(std::size_t q=0;q<request.width;++q) {
            const auto stride=std::size_t(1)<<q;
            Parallel::for_each_cooperative(request.state.size()/2,4096,[&](std::size_t pair) {
                const auto lo=(pair/stride)*(2*stride)+pair%stride;
                request.operation(q,request.state[lo],request.state[lo+stride]);
            },request.policy);
        }
    }
};
template<class Operation>
class TiledAxes final : public AxisStrategy<Operation> {
public:
    void execute(AxisRequest<Operation> request) const override {
        auto& state=request.state;auto& operation=request.operation;
        const auto low=std::min<std::size_t>(10,request.width),tile=std::size_t(1)<<low;
        Parallel::for_each_cooperative(state.size()/tile,1,[&](std::size_t block) {
            const auto base=block*tile;
            for(std::size_t q=0;q<low;++q) {
                const auto stride=std::size_t(1)<<q;
                for(std::size_t first=base;first<base+tile;first+=2*stride)
                    for(std::size_t j=0;j<stride;++j) operation(q,state[first+j],state[first+j+stride]);
            }
        },request.policy);
        for(std::size_t q=low;q<request.width;++q) {
            const auto stride=std::size_t(1)<<q;
            Parallel::for_each_cooperative(state.size()/2,4096,[&](std::size_t pair) {
                const auto lo=(pair/stride)*(2*stride)+pair%stride;
                operation(q,state[lo],state[lo+stride]);
            },request.policy);
        }
    }
};
template<class Operation>
void transform_axes(std::vector<Complex>& state,std::size_t width,Operation operation,const Policy& policy) {
    static const TiledAxes<Operation> optimized;
    static const SequentialAxes<Operation> reference;
    const AxisStrategy<Operation>& strategy=policy.enabled("0143")?static_cast<const AxisStrategy<Operation>&>(optimized):reference;
    strategy.execute({state,width,std::move(operation),policy});
}
}
