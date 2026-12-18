#include "contraction/distribution/back/scalar_product.hpp"
#include "representation/deferred/middle/product-sum/strategy.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include "contraction/deferred/middle/product-and-component-paths/strategy.hpp"
namespace carrier {
std::optional<ProductStateSum> ProductStateSum::compile_product(const QuantumCircuit& circuit,std::size_t max_terms,optimization::Policy policy) {
    if(has_controlled(circuit.operations()))return {};
    if(circuit.initial_state()) return {};
    if(max_terms==0 || max_terms>std::numeric_limits<std::size_t>::max()/2) return {};
    const optimization::NumberProduct product(policy);
    const optimization::NumericBitOperations bits(policy);
    ProductStateSum result; result.optimizations_=policy; result.qubits_=detail::index(circuit.qubits());
    Term initial; initial.wires.resize(result.qubits_);
    for(std::size_t q=0;q<result.qubits_;++q) initial.wires[q][bits.test(circuit.basis(),q)]=1;
    result.terms_.push_back(std::move(initial));
    const auto& merger=optimization::product_merger(policy);
    auto merge=[&](std::vector<Term> terms) {return merger.execute({result,std::move(terms),max_terms});};
    auto diagonal=[&](const std::map<Integer,Number>& coefficients) {
        std::vector<Term> out;
        for(const auto& term:result.terms_) for(const auto& [mask,value]:coefficients) if(!value.is_zero()) {
            auto next=term; next.scale=product(next.scale,value);
            for(std::size_t q=0;q<result.qubits_;++q) if(bits.test(mask,q)) next.wires[q][1]=-next.wires[q][1];
            out.push_back(std::move(next));
            if(out.size()>max_terms*2) return false;
        }
        return merge(std::move(out));
    };
    for(const auto& operation:circuit.operations()) {
        if(const auto* gate=std::get_if<Gate>(&operation)) {
            const auto n=gate->targets().size(),dim=std::size_t(1)<<n;
            if(n==0) {for(auto& term:result.terms_) term.scale=product(term.scale,gate->matrix()[0]);continue;}
            if(n==1) {
                const auto q=detail::index(gate->targets()[0]);
                for(auto& term:result.terms_) {
                    auto pair=term.wires[q];
                    term.wires[q][0]=product(gate->matrix()[0],pair[0])+product(gate->matrix()[1],pair[1]);
                    term.wires[q][1]=product(gate->matrix()[2],pair[0])+product(gate->matrix()[3],pair[1]);
                }
                if(!merge(std::move(result.terms_))) return {};
                continue;
            }
            // Dense local action only. Never enumerate the global register.
            std::vector<Term> out;
            for(const auto& term:result.terms_) {
                std::vector<Number> local(dim,Number(1));
                for(std::size_t in=0;in<dim;++in) for(std::size_t q=0;q<n;++q)
                    local[in]=product(local[in],term.wires[detail::index(gate->targets()[q])][(in>>q)&1]);
                for(std::size_t row=0;row<dim;++row) {
                    Number value=0;
                    for(std::size_t in=0;in<dim;++in) value=value+product(gate->matrix()[row*dim+in],local[in]);
                    if(value.is_zero()) continue;
                    auto next=term; next.scale=product(next.scale,value);
                    for(std::size_t q=0;q<n;++q) {
                        auto& pair=next.wires[detail::index(gate->targets()[q])];
                        pair={Number(0),Number(0)};pair[(row>>q)&1]=1;
                    }
                    out.push_back(std::move(next));
                    if(out.size()>max_terms*2) return {};
                }
            }
            if(!merge(std::move(out))) return {};
        } else if(const auto* phase=std::get_if<PhasePolynomial>(&operation)) {
            for(const auto& [mask,value]:phase->trigonometric_terms(policy)) {
                if(mask==0) {for(auto& term:result.terms_) term.scale=product(term.scale,Number(value));}
                else if(!diagonal({{0,Number(value.real)},{mask,Number(Complex{0,value.imag})}})) return {};
            }
        } else if(const auto* walsh=std::get_if<WalshDiagonal>(&operation)) {
            if(!diagonal(walsh->coefficients)) return {};
        } else {
            const auto& event=std::get<QuantumFilter>(operation).event;
            if(event.is_all()) continue;
            if(event.is_empty()) {result.terms_.clear();continue;}
            if(const auto* cube=std::get_if<Subcube>(&event.data())) {
                if((cube->pattern>>result.qubits_)!=0) {result.terms_.clear();continue;}
                for(auto& term:result.terms_) for(std::size_t q=0;q<result.qubits_;++q)
                    if(bits.test(cube->mask,q)) term.wires[q][!bits.test(cube->pattern,q)]=0;
                if(!merge(std::move(result.terms_))) return {};
            } else if(const auto* parity=std::get_if<Parity>(&event.data())) {
                const Integer mask=parity->mask&((Integer(1)<<result.qubits_)-1);
                if(mask==0) {if(parity->odd) result.terms_.clear();}
                else if(!diagonal({{0,Number::decimal("0.5")},{mask,Number::decimal(parity->odd?"-0.5":"0.5")}})) return {};
            } else return {};
        }
    }
    return result;
}

std::optional<Number> FactorContraction::product_mass_impl(const std::vector<Integer>& outputs,const Integer& mask,const Integer& pattern) const {
    const optimization::NumberProduct product(policy_.optimizations);
    const optimization::NumericBitOperations bits(policy_.optimizations);
    if(mask<0 || pattern<0) throw std::invalid_argument("negative subcube");
    if((pattern&mask)!=pattern || (pattern>>outputs.size())!=0) return Number(0);
    std::map<Integer,std::size_t> positions;
    for(std::size_t i=0;i<outputs.size();++i) positions.emplace(outputs[i],i);
    std::set<Integer> seen;
    for(const auto& factor:factors_) for(const auto& v:factor.variables())
        if(!positions.contains(v) || !seen.insert(v).second) return {};
    detail::ScalarProduct result;
    for(const auto& factor:factors_) {
        Integer local_mask=0,local_pattern=0;
        for(std::size_t i=0;i<factor.variables().size();++i) {
            const auto p=positions.at(factor.variables()[i]);
            if(bits.test(mask,p)) bits.set(local_mask,i);
            if(bits.test(pattern,p)) bits.set(local_pattern,i);
        }
        result.multiply(factor.contract(local_mask,local_pattern,policy_.optimizations),product);
    }
    // A zero factor can erase the entire graph; otherwise absent axes are free.
    for(std::size_t i=0;i<outputs.size();++i)
        if(!seen.contains(outputs[i]) && !bits.test(mask,i)) result.multiply(Number(2),product);
    return result.absolute();
}
std::optional<FactorContraction> FactorContraction::contract_components(const std::set<Integer>& retained,std::size_t max_scope,std::size_t memo_units,const Integer& workspace_bytes) const {
        std::vector<std::size_t> parent(factors_.size());
        for(std::size_t i=0;i<parent.size();++i) parent[i]=i;
        auto root=[&](std::size_t i) {while(parent[i]!=i) {parent[i]=parent[parent[i]];i=parent[i];}return i;};
        std::map<Integer,std::size_t> owner;
        for(std::size_t i=0;i<factors_.size();++i) for(const auto& v:factors_[i].variables()) {
            auto [it,inserted]=owner.emplace(v,i);
            if(!inserted) parent[root(i)]=root(it->second);
        }
        std::map<std::size_t,std::vector<AdaptiveFactor>> components;
        for(std::size_t i=0;i<factors_.size();++i) components[root(i)].push_back(factors_[i]);
        if(components.size()>1) {
            auto result=*this;result.factors_.clear();
            for(auto& [id,factors]:components) {
                (void)id;auto component=*this;component.factors_=std::move(factors);
                auto reduced=component.contracted(retained,max_scope,memo_units,workspace_bytes);
                result.factors_.insert(result.factors_.end(),reduced.factors_.begin(),reduced.factors_.end());
            }
            std::set<Integer> eliminated;for(const auto& f:factors_) eliminated.insert(f.variables().begin(),f.variables().end());
            for(const auto& v:retained) eliminated.erase(v);
            result.eliminated_+=eliminated.size();
            return result;
        }
    return {};
}
}
namespace carrier::optimization {
std::optional<Number> IndependentComponents::mass(const FactorContraction& c,const std::vector<Integer>& o,const Integer& m,const Integer& p) const {return c.product_mass_impl(o,m,p);}
std::optional<FactorContraction> IndependentComponents::contract(const FactorContraction& c,const std::set<Integer>& r,std::size_t s,std::size_t m,const Integer& w) const {return c.contract_components(r,s,m,w);}
}

namespace carrier::optimization {
std::optional<ProductStateSum> IndependentComponents::product(const QuantumCircuit& c,std::size_t n,Policy p) const {return ProductStateSum::compile_product(c,n,p);}
}
