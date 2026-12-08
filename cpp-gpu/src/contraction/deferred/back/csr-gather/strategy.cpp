#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/deferred/back/csr-gather/strategy.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier::optimization {
namespace {
Factor evaluate(GatherRequest request,bool csr) {
    const NumberProduct product(request.policy);
    const NumericBitOperations bits(request.policy);
    const auto& site=request.site;const auto& scope=request.scope;
    const auto& output=request.output;const auto& factors=request.factors;
    if(request.used_csr)*request.used_csr=false;
        auto project=[&bits](std::size_t key,const std::vector<Integer>& from,const std::vector<Integer>& to) {
            Integer result=0;
            for(std::size_t p=0;p<to.size();++p) {
                auto it=std::lower_bound(from.begin(),from.end(),to[p]);
                if(it!=from.end() && *it==to[p] && ((key>>(it-from.begin()))&1)) bits.set(result,p);
            }
            return result;
        };
        Factor result{output,{}};
        const auto count=std::size_t(1)<<scope.size();
        const auto output_count=std::size_t(1)<<output.size();
        // CSR keeps each output's original increasing-key sum order. The bound
        // includes offsets, routing and sources; larger requests retain scatter.
        if(csr && count<=65536 && output_count+1+2*count<=262144) {
            const auto missing=std::numeric_limits<std::size_t>::max();
            std::vector<std::size_t> route(count,missing),weights(count),offsets(output_count+1);
            for(std::size_t key=0;key<count;++key) {
                const auto bond=project(key,scope,site.input);
                const auto bit=project(key,scope,{site.wire}).convert_to<unsigned>();
                const Integer cell=bond*2+bit;
                if(cell>=Integer(site.next.size())) continue;
                const auto index=detail::index(cell);if(site.weights[index].is_zero()) continue;
                const auto& target=site.next[index];bool consistent=true;
                for(std::size_t j=0;j<site.output.size();++j) {
                    auto it=std::lower_bound(scope.begin(),scope.end(),site.output[j]);
                    if(it!=scope.end() && *it==site.output[j] && bool((key>>(it-scope.begin()))&1)!=bits.test(target,j)) {consistent=false;break;}
                }
                if(!consistent) continue;
                auto out=project(key,scope,output);
                for(std::size_t j=0;j<site.output.size();++j) {
                    const auto pos=std::lower_bound(output.begin(),output.end(),site.output[j])-output.begin();
                    if(bits.test(target,j)) bits.set(out,pos);
                    else bits.unset(out,pos);
                }
                route[key]=detail::index(out);weights[key]=index;++offsets[route[key]+1];
            }
            for(std::size_t i=1;i<offsets.size();++i) offsets[i]+=offsets[i-1];
            std::vector<std::size_t> sources(offsets.back()),next=offsets;
            for(std::size_t key=0;key<count;++key) if(route[key]!=missing) sources[next[route[key]]++]=key;
            std::vector<Number> values(output_count);
            Parallel::for_each(output_count,count>=4096?32:output_count,[&](std::size_t out) {
                Number sum=0;
                for(std::size_t i=offsets[out];i<offsets[out+1];++i) {
                    const auto key=sources[i];Number value=site.weights[weights[key]];
                    for(const auto& f:factors) {value=product(value,f.at(project(key,scope,f.variables())));if(value.is_zero()) break;}
                    if(!value.is_zero()) sum=sum+value;
                }
                values[out]=std::move(sum);
            },request.policy);
            for(std::size_t out=0;out<output_count;++out) if(!values[out].is_zero())
                result.entries.emplace(Integer(out),std::move(values[out]));
            if(request.used_csr) *request.used_csr=true;
        } else {
        for(std::size_t key=0;key<count;++key) {
            const auto bond=project(key,scope,site.input);
            const auto bit=project(key,scope,{site.wire}).convert_to<unsigned>();
            const Integer cell=bond*2+bit;
            if(cell>=Integer(site.next.size())) continue;
            const auto index=detail::index(cell);Number value=site.weights[index];
            if(value.is_zero()) continue;
            const auto& target=site.next[index];bool consistent=true;
            for(std::size_t j=0;j<site.output.size();++j) {
                auto it=std::lower_bound(scope.begin(),scope.end(),site.output[j]);
                if(it!=scope.end() && *it==site.output[j] && bool((key>>(it-scope.begin()))&1)!=bits.test(target,j)) {consistent=false;break;}
            }
            if(!consistent) continue;
            for(const auto& f:factors) {value=product(value,f.at(project(key,scope,f.variables())));if(value.is_zero()) break;}
            if(value.is_zero()) continue;
            auto out=project(key,scope,output);
            for(std::size_t j=0;j<site.output.size();++j) {
                const auto pos=std::lower_bound(output.begin(),output.end(),site.output[j])-output.begin();
                if(bits.test(target,j)) bits.set(out,pos);
                else bits.unset(out,pos);
            }
            result.entries[out]=result.entries[out]+value;
        }
        }
    return result;
}
}
Factor CsrGather::execute(GatherRequest request) const {return evaluate(request,true);}
Factor ScatterGather::execute(GatherRequest request) const {return evaluate(request,false);}
}
