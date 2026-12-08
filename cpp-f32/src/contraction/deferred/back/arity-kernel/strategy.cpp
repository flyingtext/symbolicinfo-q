#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/contraction/deferred/back/output-facts/proxy.hpp"
#include "carrier/contraction/deferred/back/dense_kernel.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier {
template<std::size_t Arity> TensorFacts DenseKernel::run(std::span<const std::span<const Number>> inputs,std::span<Number> output,std::span<const TensorFacts> facts,bool fused,optimization::Policy policy) const {
    const optimization::OutputFacts collector(fused);
    const optimization::NumberProduct product(policy);
    const auto count=Arity?Arity:inputs.size();
    const auto mask=(std::size_t(1)<<axis_)-1;
    constexpr std::size_t tile=128;
    std::vector<TensorFacts> summaries((output.size()+tile-1)/tile);
    Parallel::for_each(summaries.size(), std::max(std::size_t(1),std::size_t(2048)/(tile*count)),[&](std::size_t t) {
        for(std::size_t out=t*tile;out<std::min(output.size(),(t+1)*tile);++out) {
            const auto key=(out&mask)|((out&~mask)<<1);
            Number low=1,high=1;
            for(std::size_t i=0;i<count;++i) {
                if(!low.is_zero()) low=facts.empty()?product(low,inputs[i][projection_.at(i,key)]):facts[i].multiply(low,inputs[i][projection_.at(i,key)],product.structural_identities());
                if(!high.is_zero()) high=facts.empty()?product(high,inputs[i][projection_.at(i,key+(std::size_t(1)<<axis_))]):facts[i].multiply(high,inputs[i][projection_.at(i,key+(std::size_t(1)<<axis_))],product.structural_identities());
            }
            output[out]=low+high;collector.write(summaries[t],output[out]);
        }
    },policy);
    for(std::size_t t=0;t<summaries.size();++t)collector.finish(summaries[t],output.subspan(t*tile,std::min(tile,output.size()-t*tile)));
    TensorFacts result;for(const auto& summary:summaries) result.merge(summary);return result;
}
template TensorFacts DenseKernel::run<0>(std::span<const std::span<const Number>>,std::span<Number>,std::span<const TensorFacts>,bool,optimization::Policy) const;
template TensorFacts DenseKernel::run<1>(std::span<const std::span<const Number>>,std::span<Number>,std::span<const TensorFacts>,bool,optimization::Policy) const;
template TensorFacts DenseKernel::run<2>(std::span<const std::span<const Number>>,std::span<Number>,std::span<const TensorFacts>,bool,optimization::Policy) const;
template TensorFacts DenseKernel::run<3>(std::span<const std::span<const Number>>,std::span<Number>,std::span<const TensorFacts>,bool,optimization::Policy) const;
template TensorFacts DenseKernel::run<4>(std::span<const std::span<const Number>>,std::span<Number>,std::span<const TensorFacts>,bool,optimization::Policy) const;
}
