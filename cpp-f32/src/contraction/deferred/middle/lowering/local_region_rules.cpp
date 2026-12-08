#include "carrier/contraction/deferred/middle/lowering/local_region_rules.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include "carrier/representation/deferred/front/local_region_recognition.hpp"
#include <array>
namespace carrier {
namespace {
using M=std::array<Number,4>;
M product(const M& a,const M& b){M c{};for(std::size_t r=0;r<2;++r)for(std::size_t k=0;k<2;++k)for(std::size_t x=0;x<2;++x)c[r*2+x]=c[r*2+x]+a[r*2+k]*b[k*2+x];return c;}
}
circuit::Rewrite lower_low_rank_pair(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;
    if(!s.context().policy.enabled("0076") || s.boundary().inputs.size()!=2 || !s.boundary().parameters.empty())return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;
    if(ops.size()<3)return r;
    std::size_t center=ops.size(),singles=0;
    for(std::size_t i=0;i<ops.size();++i) {
        auto support=operation_support(ops[i]);if(!support || support->empty())return r;
        if(support->size()==2){if(center!=ops.size())return r;center=i;}else ++singles;
    }
    if(center==ops.size() || singles<2)return r;
    if(cells<16){r.outcome=circuit::Outcome::cell_budget;return r;}
    const auto gate=local_operation_matrix(ops[center],2,s.context().policy);
    std::size_t control=2;
    for(std::size_t q=0;q<2;++q) {
        bool controlled=true;
        for(std::size_t y=0;y<4;++y)for(std::size_t x=0;x<4;++x)
            if(((x>>q)&1)!=((y>>q)&1) && !(gate[y*4+x]==Number(0)))controlled=false;
        if(controlled){control=q;break;}
    }
    if(control==2)return r; // Analytic exact split only; no tolerance-based SVD truncation.
    const auto other=1-control;
    std::array<M,2> pre{M{1,0,0,1},M{1,0,0,1}},post=pre;
    for(std::size_t i=0;i<ops.size();++i)if(i!=center) {
        const auto q=detail::index(operation_support(ops[i])->front());
        const auto full=local_operation_matrix(ops[i],2,s.context().policy);M local;
        for(std::size_t y=0;y<2;++y)for(std::size_t x=0;x<2;++x)local[y*2+x]=full[(y<<q)*4+(x<<q)];
        auto& side=i<center?pre[q]:post[q];side=product(local,side);
    }
    Integer bond=0;for(const auto& p:s.boundary().ports())if(p.variable>=bond)bond=p.variable+1;
    std::vector<Factor> factors;
    for(std::size_t q=0;q<2;++q) {
        Factor f{{s.boundary().inputs[q].variable,s.boundary().outputs[q].variable,bond},{}};
        for(std::size_t term=0;term<2;++term) {
            M middle{};
            if(q==control)middle[term*2+term]=1;
            else for(std::size_t y=0;y<2;++y)for(std::size_t x=0;x<2;++x)
                middle[y*2+x]=gate[((term<<control)|(y<<other))*4+((term<<control)|(x<<other))];
            const auto m=product(post[q],product(middle,pre[q]));
            for(std::size_t y=0;y<2;++y)for(std::size_t x=0;x<2;++x)if(!(m[y*2+x]==Number(0)))f.entries.emplace(Integer(x+2*y+4*term),m[y*2+x]);
        }
        factors.push_back(std::move(f));
    }
    auto candidate=CarrierSlice::factorized(s.boundary(),std::move(factors),s.context(),s.scale(),s.residual(),s.origin());
    r.before=local_slice_cost(s);r.after=local_slice_cost(candidate);
    if(r.after>=r.before){r.outcome=circuit::Outcome::non_improving;return r;}
    r.replacement=std::move(candidate);r.outcome=circuit::Outcome::applied;return r;
}
}
