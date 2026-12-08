#include "carrier/contraction/deferred/middle/lowering/product_update.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
namespace carrier {
CarrierSlice product_update_slice(const CarrierSlice& source,const ProductUpdate& update,std::size_t cells) {
    const auto n=source.boundary().inputs.size();
    if(!source.boundary().parameters.empty() || update.factors.size()!=n)throw std::invalid_argument("product update boundary");
    Integer bond=0;for(const auto& p:source.boundary().ports())if(p.variable>=bond)bond=p.variable+1;
    std::vector<Factor> factors;std::size_t used=0;
    auto append=[&](Factor f){if(f.entries.size()>cells-used)throw std::length_error("product update factor budget");used+=f.entries.size();factors.push_back(std::move(f));};
    Factor weights{{bond},{}};if(!(update.identity==Number(0)))weights.entries.emplace(0,update.identity);if(!(update.product==Number(0)))weights.entries.emplace(1,update.product);append(std::move(weights));
    for(std::size_t q=0;q<n;++q) {
        Factor factor{{source.boundary().inputs[q].variable,source.boundary().outputs[q].variable,bond},{{0,1},{3,1}}};
        for(unsigned y=0;y<2;++y)for(unsigned x=0;x<2;++x){const auto& v=update.factors[q][2*y+x];if(!(v==Number(0)))factor.entries.emplace(Integer(x+2*y+4),v);}
        append(std::move(factor));
    }
    if(!n)throw std::invalid_argument("product update requires at least one wire");
    return CarrierSlice::factorized(source.boundary(),std::move(factors),source.context(),source.scale(),source.residual(),source.origin());
}
circuit::Rewrite lower_product_update(const CarrierSlice& source,std::size_t cells) {
    circuit::Rewrite result;if(!source.context().policy.enabled("0076") || !source.boundary().parameters.empty())return result;
    const auto& ops=std::get<OperationSlicePayload>(source.payload()).operations;
    if(!product_update_pattern(ops))return result;
    if(source.boundary().inputs.size()>cells/4){result.outcome=circuit::Outcome::cell_budget;return result;}
    const auto update=product_update(ops,source.boundary().inputs.size());if(!update)return result;
    try {
        auto next=product_update_slice(source,*update,cells);
        // A tiny dense open tensor can cost less than the shared selector bond.
        const auto n=source.boundary().inputs.size();
        if(n<=2) {
            const auto d=std::size_t(1)<<n;Factor tensor;
            for(const auto& p:source.boundary().ports())tensor.variables.push_back(p.variable);
            for(std::size_t y=0;y<d;++y)for(std::size_t x=0;x<d;++x) {
                Number v=update->product;
                for(std::size_t q=0;q<n;++q)v=v*update->factors[q][2*((y>>q)&1)+((x>>q)&1)];
                if(x==y)v=v+update->identity;
                if(!(v==Number(0)))tensor.entries.emplace(Integer(x)|(Integer(y)<<n),v);
            }
            if(tensor.entries.size()<=cells) {
                auto small=CarrierSlice::tensor(source.boundary(),std::move(tensor),source.context(),source.scale(),source.residual(),source.origin());
                if(local_slice_cost(small)<local_slice_cost(next))next=std::move(small);
            }
        }
        result.before=local_slice_cost(source);result.after=local_slice_cost(next);
        if(result.after>=result.before){result.outcome=circuit::Outcome::non_improving;return result;}
        result.replacement=std::move(next);result.outcome=circuit::Outcome::applied;
    }catch(const std::length_error&){result.outcome=circuit::Outcome::cell_budget;}
    return result;
}
}
