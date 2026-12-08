#include "carrier/common/execution/progress.hpp"
#include "contraction/deferred/middle/refine-loop/command.hpp"
namespace carrier {
std::vector<AdaptiveFactor> ContractionPlan::refine_impl(std::vector<AdaptiveFactor> factors,
    const std::set<Integer>& retained,const RepresentationPolicy& policy,std::size_t max_scope) {
    ProgressScope refinement("cpu.refinement");
    for(;;) {
        std::vector<AdaptiveFactor> parts;
        {
            ProgressScope decomposition("cpu.refinement.decompose",factors.size());
            for(const auto& factor:factors) {
                if(factor.zero()) return {AdaptiveFactor(Factor{{},{}},policy.optimizations)};
                auto children=factor.decomposed(policy);
                parts.insert(parts.end(),std::make_move_iterator(children.begin()),std::make_move_iterator(children.end()));
                decomposition.completed();
            }
        }
        Scopes scopes;for(const auto& f:parts) scopes.push_back(f.variables());
        const auto plan=ProgressScope::run("cpu.refinement.preview",[&] {
            return preview(scopes,retained,std::min(max_scope,std::size_t(4)),policy.optimizations);
        });
        if(plan.steps_.empty()) {
            // Dense width is not the cost of a sparse Walsh bucket. Contract
            // wide compressed buckets when their coefficient-product work fits
            // the same bounded trial budget, then re-enter DD/factor refinement.
            std::map<Integer,std::vector<std::size_t>> buckets;
            for(std::size_t i=0;i<parts.size();++i) for(const auto& v:parts[i].variables())
                if(!retained.contains(v)) buckets[v].push_back(i);
            std::optional<Integer> chosen;
            std::size_t best=policy.trial_work;
            for(const auto& [variable,indices]:buckets) {
                std::size_t terms=1,work=0;bool fits=policy.walsh && best>0;
                for(auto i:indices) {
                    if(!fits || parts[i].backend()!=TensorBackend::walsh ||
                       parts[i].units()>best/terms) {fits=false;break;}
                    terms*=parts[i].units();
                    if(terms>best-work) {fits=false;break;}
                    work+=terms;
                }
                if(fits && (!chosen || work<best)) {chosen=variable;best=work;}
            }
            if(!chosen) return parts;
            ProgressScope contract("cpu.refinement.walsh_bucket");
            const auto& indices=buckets.at(*chosen);
            AdaptiveFactor product=parts[indices.front()];
            // Keep intermediates in frequency space until the variable sum;
            // converting first would invalidate the coefficient-work bound.
            const RepresentationPolicy frequency_only{false,false,0,4,policy.optimizations};
            for(std::size_t j=1;j<indices.size();++j)
                product=product.multiplied(parts[indices[j]],frequency_only);
            factors.clear();
            for(std::size_t i=0;i<parts.size();++i)
                if(!std::binary_search(indices.begin(),indices.end(),i)) factors.push_back(std::move(parts[i]));
            factors.push_back(product.summed(*chosen,policy));
            continue;
        }
        // Replan after the bounded contraction: DD/Walsh cancellations and
        // independent factors change the graph used by the next iteration.
        factors=ProgressScope::run("cpu.refinement.contract",[&]{return plan.execute(parts,policy,false);});
    }
}
}
namespace carrier::optimization {
std::vector<AdaptiveFactor> FixedPointRefinement::execute(RefinementRequest request) const {
    return ContractionPlan::refine_impl(std::move(request.factors),request.retained,request.policy,request.max_scope);
}
}
