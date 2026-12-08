#include "carrier/contraction/distribution/back/phase_mass_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier {
std::shared_ptr<const PhaseMassPlan> PhaseMassPlan::compile_impl(
    const QuantumCircuit& circuit,const std::vector<Predicate>& conditions,optimization::Policy policy) {
    // Reserve the mass tree plus a possible sampling table alongside the two
    // amplitude arrays. No dense keys, Number arrays, maps, or DD conversion.
    auto phase=compile_slice_execution(circuit,3*sizeof(Real)+sizeof(unsigned char),false,policy);
    if(!phase) return {};
    const auto& amplitudes=phase->amplitudes();
    auto result=std::make_shared<PhaseMassPlan>();
    result->optimizations_=policy;
    result->width_=detail::index(circuit.qubits());
    const auto size=amplitudes.size();result->masses_.resize(size*2);
    Parallel::for_each_cooperative(size,4096,[&](std::size_t key) {
        for(const auto& condition:conditions) if(!condition.matches(Integer(key),policy)) return;
        const auto& z=amplitudes[key];
        const Real weight=z.real*z.real+z.imag*z.imag;
        (void)Number(weight);result->masses_[size+key]=weight;
    },policy);
    for(std::size_t begin=size/2;begin;begin/=2)
        Parallel::for_each_cooperative(begin,4096,[&](std::size_t offset) {
            const auto node=begin+offset;
            result->masses_[node]=result->masses_[node*2]+result->masses_[node*2+1];
        },policy);
    (void)Number(result->masses_[1]);
    return result;
}
Real PhaseMassPlan::subcube(const Integer& mask,const Integer& pattern) const {
    if(mask<0 || pattern<0) throw std::invalid_argument("negative assignment");
    if((pattern&mask)!=pattern || (pattern>>width_)!=0) return 0;
    const auto size=masses_.size()/2;
    const auto fixed=detail::index(Integer(mask&Integer(size-1))),value=detail::index(pattern);
    const auto visit=[&](auto&& self,std::size_t node,std::size_t flag,std::size_t remaining)->Real {
        if(!remaining) return masses_[node];
        if(remaining&flag) return self(self,node*2+bool(value&flag),flag/2,remaining^flag);
        return Real(self(self,node*2,flag/2,remaining)+self(self,node*2+1,flag/2,remaining));
    };
    return visit(visit,1,size/2,fixed);
}
Real PhaseMassPlan::mass(const Predicate& event) const {
    if(event.is_all()) return masses_[1];
    if(event.is_empty()) return 0;
    if(const auto* cube=std::get_if<Subcube>(&event.data())) return subcube(cube->mask,cube->pattern);
    const auto size=masses_.size()/2;
    Real total=0;
    for(std::size_t key=0;key<size;++key) if(event.matches(Integer(key),optimizations_)) total+=masses_[size+key];
    return total;
}
std::array<Real,2> PhaseMassPlan::split(const Predicate& parent,const Integer& bit) const {
    if(bit<0 || bit>=Integer(width_)) throw std::out_of_range("split bit outside quantum register");
    const Integer flag=detail::bit(bit);
    if(parent.is_all()) return {subcube(flag,0),subcube(flag,flag)};
    if(const auto* cube=std::get_if<Subcube>(&parent.data())) {
        if((cube->mask&flag)!=0) {
            const auto value=subcube(cube->mask,cube->pattern);
            return (cube->pattern&flag)==0?std::array<Real,2>{value,0}:std::array<Real,2>{0,value};
        }
        return {subcube(cube->mask|flag,cube->pattern),subcube(cube->mask|flag,cube->pattern|flag)};
    }
    std::array<Real,2> result{0,0};const auto size=masses_.size()/2,shift=detail::index(bit);
    for(std::size_t key=0;key<size;++key) if(parent.matches(Integer(key),optimizations_)) result[(key>>shift)&1]+=masses_[size+key];
    return result;
}
}
