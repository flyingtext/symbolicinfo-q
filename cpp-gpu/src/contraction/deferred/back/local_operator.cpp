#include <set>
#include "carrier/contraction/deferred/back/boundary_phase.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
namespace carrier {
namespace {
using Matrix=std::vector<Number>;
std::size_t dim(std::size_t width) {
    if(width>3)throw std::length_error("local operator boundary exceeds three wires");
    return std::size_t(1)<<width;
}
Matrix identity(std::size_t n){Matrix m(n*n);for(std::size_t i=0;i<n;++i)m[i*n+i]=1;return m;}
Matrix multiply(const Matrix& a,const Matrix& b,std::size_t n) {
    Matrix out(n*n);
    for(std::size_t r=0;r<n;++r)for(std::size_t k=0;k<n;++k)if(!(a[r*n+k]==Number(0)))
        for(std::size_t c=0;c<n;++c)if(!(b[k*n+c]==Number(0)))out[r*n+c]=out[r*n+c]+a[r*n+k]*b[k*n+c];
    return out;
}
bool odd(Integer x){bool o=false;while(x!=0){o=!o;x&=x-1;}return o;}
Matrix embed(const Matrix& local,const std::vector<std::size_t>& targets,std::size_t n) {
    const auto d=std::size_t(1)<<targets.size();Matrix result(n*n);
    for(std::size_t x=0;x<n;++x) {
        std::size_t base=x,col=0;
        for(std::size_t i=0;i<targets.size();++i){col|=((x>>targets[i])&1)<<i;base&=~(std::size_t(1)<<targets[i]);}
        for(std::size_t row=0;row<d;++row){auto y=base;for(std::size_t i=0;i<targets.size();++i)y|=((row>>i)&1)<<targets[i];result[y*n+x]=local[row*d+col];}
    }
    return result;
}
Number entry(const Factor& f,const std::map<Integer,bool>& a) {
    Integer k=0;for(std::size_t i=0;i<f.variables.size();++i)if(a.at(f.variables[i]))k|=Integer(1)<<i;
    auto it=f.entries.find(k);return it==f.entries.end()?Number(0):it->second;
}
Matrix network_matrix(const CarrierSlice& s,const std::vector<Factor>& factors,std::size_t cells) {
    const auto n=dim(s.boundary().inputs.size());
    std::set<Integer> external;for(const auto& p:s.boundary().ports())external.insert(p.variable);
    std::set<Integer> internal;for(const auto& f:factors)for(const auto& v:f.variables)if(!external.count(v))internal.insert(v);
    if(internal.size()>3 || n*n*(std::size_t(1)<<internal.size())>cells)throw std::length_error("local factor work budget");
    std::vector<Integer> bonds(internal.begin(),internal.end());Matrix result(n*n);
    for(std::size_t x=0;x<n;++x)for(std::size_t y=0;y<n;++y) {
        std::map<Integer,bool> values;
        for(std::size_t q=0;q<s.boundary().inputs.size();++q) {
            values[s.boundary().inputs[q].variable]=((x>>q)&1)!=0;
            values[s.boundary().outputs[q].variable]=((y>>q)&1)!=0;
        }
        for(std::size_t z=0;z<(std::size_t(1)<<bonds.size());++z) {
            for(std::size_t q=0;q<bonds.size();++q)values[bonds[q]]=((z>>q)&1)!=0;
            Number v=1;for(const auto& f:factors)v=v*entry(f,values);
            result[y*n+x]=result[y*n+x]+v;
        }
    }
    return result;
}
}
std::vector<Number> local_operation_matrix(const QuantumOperation& op,std::size_t width,optimization::Policy policy) {
    const auto n=dim(width);
    if(const auto* c=std::get_if<ControlledGate>(&op)) {
        for(const auto& q:c->support())if(q>=Integer(width))throw std::out_of_range("local controlled gate target");
        std::vector<std::size_t> targets;for(const auto& q:c->kernel().targets())targets.push_back(detail::index(q));
        auto result=embed(c->kernel().matrix(),targets,n);
        for(std::size_t x=0;x<n;++x) {
            Integer pattern=0;for(std::size_t j=0;j<c->controls().size();++j)if((Integer(x)&detail::bit(c->controls()[j]))!=0)pattern|=Integer(1)<<j;
            if(pattern!=c->pattern())for(std::size_t y=0;y<n;++y)result[y*n+x]=Number(x==y?1:0);
        }
        return result;
    }
    if(const auto* g=std::get_if<Gate>(&op)) {
        std::vector<std::size_t> targets;for(const auto& q:g->targets()){auto i=detail::index(q);if(i>=width)throw std::out_of_range("local gate target");targets.push_back(i);}
        return embed(g->matrix(),targets,n);
    }
    Matrix result(n*n);
    std::vector<std::pair<Integer,Complex>> terms;
    if(const auto* p=std::get_if<PhasePolynomial>(&op))terms=p->trigonometric_terms(policy);
    for(std::size_t x=0;x<n;++x) {
        Number v=1;
        if(const auto* f=std::get_if<QuantumFilter>(&op))v=f->event.matches(Integer(x),policy)?Number(1):Number(0);
        else if(std::holds_alternative<PhasePolynomial>(op)) {
            for(const auto& [m,z]:terms)v=v*Number(odd(Integer(x)&m)?Complex{z.real,Real(-z.imag)}:z);
        } else {v=0;for(const auto& [m,z]:std::get<WalshDiagonal>(op).coefficients)v=v+(odd(Integer(x)&m)?-z:z);}
        result[x*n+x]=v;
    }
    return result;
}
std::vector<Number> local_slice_matrix(const CarrierSlice& s,std::size_t cells) {
    if(!s.boundary().parameters.empty())throw std::invalid_argument("local operator parameters unsupported");
    const auto n=dim(s.boundary().inputs.size());if(n*n>cells)throw std::length_error("local operator cell budget");
    Matrix result;
    if(const auto* ops=std::get_if<OperationSlicePayload>(&s.payload())) {
        result=identity(n);for(const auto& op:ops->operations)result=multiply(local_operation_matrix(op,s.boundary().inputs.size(),s.context().policy),result,n);
    } else if(const auto* phase=std::get_if<PhaseSlicePayload>(&s.payload()))result=local_operation_matrix(phase->phase,s.boundary().inputs.size(),s.context().policy);
    else if(const auto* f=std::get_if<Factor>(&s.payload()))result=network_matrix(s,{*f},cells);
    else if(std::holds_alternative<BoundaryPhaseSlicePayload>(s.payload()))result=network_matrix(s,boundary_phase_factors(s),cells);
    else if(const auto* fs=std::get_if<FactorizedSlicePayload>(&s.payload()))result=network_matrix(s,fs->factors,cells);
    else if(const auto* d=std::get_if<DiagonalSlicePayload>(&s.payload())) {
        result=Matrix(n*n);for(std::size_t x=0;x<n;++x){std::map<Integer,bool> a;for(std::size_t q=0;q<s.boundary().inputs.size();++q)a[s.boundary().inputs[q].variable]=((x>>q)&1)!=0;result[x*n+x]=entry(d->factor,a);}
    } else if(const auto* mixer=std::get_if<DiagonalMixerSlicePayload>(&s.payload())) {
        result=identity(n);for(const auto& op:*mixer->fallback)result=multiply(local_operation_matrix(op,s.boundary().inputs.size(),s.context().policy),result,n);
    } else {
        const auto& graph=*std::get<std::shared_ptr<const SliceGraph>>(s.payload());
        std::map<Integer,std::size_t> lanes;for(std::size_t q=0;q<s.boundary().inputs.size();++q)lanes.emplace(s.boundary().inputs[q].variable,q);
        result=identity(n);
        for(const auto& node:graph.nodes()) {
            const auto& b=node.slice.boundary();std::vector<std::size_t> targets;
            for(const auto& p:b.inputs)targets.push_back(lanes.at(p.variable));
            for(const auto& p:b.inputs)lanes.erase(p.variable);
            for(std::size_t q=0;q<b.outputs.size();++q)lanes.emplace(b.outputs[q].variable,targets[q]);
            result=multiply(embed(local_slice_matrix(node.slice,cells),targets,n),result,n);
        }
        Matrix ordered(n*n);
        for(std::size_t y=0;y<n;++y){std::size_t row=0;for(std::size_t q=0;q<s.boundary().outputs.size();++q)row|=((y>>lanes.at(s.boundary().outputs[q].variable))&1)<<q;
            for(std::size_t x=0;x<n;++x)ordered[row*n+x]=result[y*n+x];}
        result=std::move(ordered);
    }
    for(const auto& op:s.residual())result=multiply(local_operation_matrix(op,s.boundary().outputs.size(),s.context().policy),result,n);
    for(auto& v:result)v=v*s.scale();return result;
}
Integer local_slice_cost(const CarrierSlice& s) {
    Integer cost=0;
    auto operations=[&](const auto& ops){for(const auto& op:ops) {
        if(const auto* g=std::get_if<Gate>(&op)) {
            for(const auto& v:g->matrix())if(!(v==Number(0)))++cost;
            if(!g->diagonal())cost+=4*g->targets().size();
        } else if(const auto* p=std::get_if<PhasePolynomial>(&op))cost+=4*(p->angles.size()+p->exact_angles.size());
        else if(const auto* w=std::get_if<WalshDiagonal>(&op))cost+=4*w->coefficients.size();
        else cost+=1;
    }};
    if(const auto* o=std::get_if<OperationSlicePayload>(&s.payload()))operations(o->operations);
    else if(const auto* f=std::get_if<Factor>(&s.payload()))cost=f->entries.size()+4*s.boundary().outputs.size();
    else if(const auto* p=std::get_if<BoundaryPhaseSlicePayload>(&s.payload()))cost=p->unary.size()+p->binary.size()+4*s.boundary().outputs.size();
    else if(const auto* fs=std::get_if<FactorizedSlicePayload>(&s.payload())){
        std::set<Integer> ids;for(const auto& f:fs->factors){cost+=f.entries.size();ids.insert(f.variables.begin(),f.variables.end());}
        cost+=4*(ids.size()-s.boundary().inputs.size());
    } else if(const auto* d=std::get_if<DiagonalSlicePayload>(&s.payload()))cost=d->factor.entries.size();
    else if(const auto* p=std::get_if<PhaseSlicePayload>(&s.payload()))cost=4*(p->phase.angles.size()+p->phase.exact_angles.size());
    else if(const auto* mixer=std::get_if<DiagonalMixerSlicePayload>(&s.payload()))cost=mixer->phase_work+4*mixer->input.size();
    else for(const auto& node:(*std::get<std::shared_ptr<const SliceGraph>>(s.payload())).nodes())cost+=local_slice_cost(node.slice);
    operations(s.residual());return cost;
}
}
