#include "carrier/contraction/deferred/middle/lowering/component_algebra.hpp"
#include "carrier/representation/deferred/middle/component_algebra.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include <set>
#include "carrier/common/execution/ordered_trials.hpp"
namespace carrier {
namespace {
using Matrix=std::vector<Number>;
Matrix identity(std::size_t d){Matrix m(d*d);for(std::size_t i=0;i<d;++i)m[i*(d+1)]=1;return m;}
Matrix multiply(const Matrix& a,const Matrix& b,std::size_t d){Matrix c(d*d);for(std::size_t y=0;y<d;++y)for(std::size_t k=0;k<d;++k)if(!(a[y*d+k]==Number(0)))for(std::size_t x=0;x<d;++x)if(!(b[k*d+x]==Number(0)))c[y*d+x]=c[y*d+x]+a[y*d+k]*b[k*d+x];return c;}
QuantumOperation localize(const QuantumOperation& op,const std::vector<Integer>& wires,optimization::Policy policy) {
    std::map<Integer,Integer> indices;for(std::size_t q=0;q<wires.size();++q)indices.emplace(wires[q],Integer(q));
    auto mask=[&](Integer m){Integer out=0;while(m!=0){const Integer q=boost::multiprecision::lsb(m);out|=Integer(1)<<detail::index(indices.at(q));m&=m-1;}return out;};
    if(const auto* g=std::get_if<Gate>(&op)){std::vector<Integer> targets;for(const auto& q:g->targets())targets.push_back(indices.at(q));return Gate(std::move(targets),g->matrix(),policy);}
    if(const auto* p=std::get_if<PhasePolynomial>(&op)){PhasePolynomial out;for(const auto& [m,v]:p->angles)out.angles.emplace(mask(m),v);for(const auto& [m,v]:p->exact_angles)out.exact_angles.emplace(mask(m),v);return out;}
    WalshDiagonal out;for(const auto& [m,v]:std::get<WalshDiagonal>(op).coefficients)out.coefficients.emplace(mask(m),v);return out;
}
}
circuit::Rewrite lower_component_algebra(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;if(!s.context().policy.enabled("0076") || !s.boundary().parameters.empty())return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;
    if(ops.size()<2 || algebra_clifford(ops))return r;
    auto components=operator_components(ops);if(!components || (components->size()<2 && ops.size()<16))return r;
    std::size_t required=0;
    for(const auto& c:*components){const auto size=std::size_t(1)<<(2*c.wires.size());if(size>cells-required){r.outcome=circuit::Outcome::cell_budget;return r;}required+=size;}
    std::set<Integer> active;
    for(const auto& c:*components) {
        const auto d=std::size_t(1)<<c.wires.size();
        if(d*d>cells/3){r.outcome=circuit::Outcome::cell_budget;return r;}
        active.insert(c.wires.begin(),c.wires.end());
    }
    for(std::size_t q=0;q<s.boundary().inputs.size();++q)if(!active.count(Integer(q))){
        if(cells-required<2){r.outcome=circuit::Outcome::cell_budget;return r;}required+=2;
    }
    try {
    std::vector<Factor> factors;factors.reserve(components->size()+s.boundary().inputs.size()-active.size());
    ordered_trials(components->size(),compile_parallel_width(s.context().policy,ops.size()>=64),s.context().policy,[&](std::size_t index) {
        const auto& c=(*components)[index];
        const auto n=c.wires.size(),d=std::size_t(1)<<n;
        const auto period=operator_period(ops,c.operations);Matrix block=identity(d);
        for(std::size_t i=0;i<period;++i)block=multiply(local_operation_matrix(localize(ops[c.operations[i]],c.wires,s.context().policy),n,s.context().policy),block,d);
        Matrix result=identity(d);auto power=c.operations.size()/period;
        while(power){if(power&1)result=multiply(block,result,d);power>>=1;if(power)block=multiply(block,block,d);}
        Factor f;
        for(const auto& q:c.wires){f.variables.push_back(s.boundary().inputs.at(detail::index(q)).variable);}
        for(const auto& q:c.wires)f.variables.push_back(s.boundary().outputs.at(detail::index(q)).variable);
        for(std::size_t y=0;y<d;++y)for(std::size_t x=0;x<d;++x)if(!(result[y*d+x]==Number(0)))f.entries.emplace(Integer(x)|(Integer(y)<<n),result[y*d+x]);
        return f;
    },[&](std::size_t,auto take){factors.push_back(take());return false;});
    for(std::size_t q=0;q<s.boundary().inputs.size();++q)if(!active.count(Integer(q))){factors.push_back({{s.boundary().inputs[q].variable,s.boundary().outputs[q].variable},{{0,1},{3,1}}});}
    auto next=CarrierSlice::factorized(s.boundary(),std::move(factors),s.context(),s.scale(),s.residual(),s.origin());r.before=local_slice_cost(s);r.after=local_slice_cost(next);
    if(r.after>=r.before){r.outcome=circuit::Outcome::non_improving;return r;}
    r.replacement=std::move(next);r.outcome=circuit::Outcome::applied;return r;
    } catch(const std::domain_error&) {r.outcome=circuit::Outcome::non_improving;return r;}
      catch(const std::overflow_error&) {r.outcome=circuit::Outcome::non_improving;return r;}
}
}
