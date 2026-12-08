#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/individual/back/reverse-suffix-cache/strategy.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include <set>
namespace carrier {
void ReverseSuffixCache::prepare(std::size_t max_wires,std::size_t max_operations) {
    max_wires=std::min(max_wires,std::size_t(8));std::set<Integer> active;
    for(std::size_t i=start_;i>0 && source_.operations().size()-i<max_operations;) {
        --i;const auto* gate=std::get_if<Gate>(&source_.operations()[i]);if(!gate) break;
        auto candidate=active;candidate.insert(gate->targets().begin(),gate->targets().end());
        if(candidate.size()>max_wires) break;
        active=std::move(candidate);start_=i;
        // start_ changes as we scan; count explicitly against the original size.
        if(source_.operations().size()-start_>=max_operations) break;
    }
    if(max_operations==0 || active.empty()) start_=source_.operations().size();
    wires_.assign(active.begin(),active.end());
}
QuantumCircuit ReverseSuffixCache::prefix() const {
    auto result=source_.with_operations({source_.operations().begin(),source_.operations().begin()+start_});
    if(!source_.layer_ends().empty()) {auto ends=source_.layer_ends();for(auto& end:ends) end=std::min(end,start_);result=result.with_layer_ends(std::move(ends));}
    return result;
}
std::shared_ptr<const ReverseSuffixCache::Boundary> ReverseSuffixCache::boundary(const Integer& pattern) const {
    const optimization::NumberProduct product(optimizations_);
    {
        std::lock_guard lock(mutex_);
        if(auto it=entries_.find(pattern);it!=entries_.end()) {++hits_;return it->second;}
    }
    ++misses_;const auto dimension=std::size_t(1)<<wires_.size();
    auto value=std::make_shared<Boundary>(dimension);(*value)[detail::index(pattern)]=1;
    for(std::size_t i=source_.operations().size();i-->start_;) {
        const auto& gate=std::get<Gate>(source_.operations()[i]);
        std::vector<std::size_t> positions;std::size_t mask=0;
        for(const auto& wire:gate.targets()) {auto pos=std::lower_bound(wires_.begin(),wires_.end(),wire)-wires_.begin();positions.push_back(pos);mask|=std::size_t(1)<<pos;}
        const auto dim=std::size_t(1)<<positions.size();Boundary next(dimension);
        for(std::size_t out=0;out<dimension;++out) if(!(*value)[out].is_zero()) {
            std::size_t row=0;for(std::size_t j=0;j<positions.size();++j) row|=((out>>positions[j])&1)<<j;
            for(std::size_t column=0;column<dim;++column) {
                auto in=out&~mask;for(std::size_t j=0;j<positions.size();++j) in|=((column>>j)&1)<<positions[j];
                // Row propagation <output|U: no accidental complex conjugation.
                next[in]=next[in]+product((*value)[out],gate.matrix()[row*dim+column]);
            }
        }
        *value=std::move(next);
    }
    if(dimension<=max_cells_) {
        std::lock_guard lock(mutex_);
        if(auto it=entries_.find(pattern);it!=entries_.end()) return it->second;
        while(cells_+dimension>max_cells_ && !order_.empty()) {
            cells_-=entries_.at(order_.front())->size();entries_.erase(order_.front());order_.pop_front();++evictions_;
        }
        entries_.emplace(pattern,value);order_.push_back(pattern);cells_+=dimension;
    }
    return value;
}
FactorGraph ReverseSuffixCache::observations(const FactorGraph& prefix,const Integer& key) const {
    const optimization::NumericBitOperations bits(optimizations_);
    Integer pattern=0,mask=(Integer(1)<<detail::index(source_.qubits()))-1;
    for(std::size_t j=0;j<wires_.size();++j) {
        const auto bit=detail::index(wires_[j]);bits.unset(mask,bit);
        if(bits.test(key,bit)) bits.set(pattern,j);
    }
    auto factors=prefix.observations({Predicate::subcube(mask,Integer(key&mask))}).factors();
    Factor suffix;
    for(const auto& wire:wires_) suffix.variables.push_back(prefix.outputs()[detail::index(wire)]);
    const auto values=boundary(pattern);
    for(std::size_t i=0;i<values->size();++i) if(!(*values)[i].is_zero()) suffix.entries.emplace(Integer(i),(*values)[i]);
    factors.push_back(std::move(suffix));return FactorGraph::from_factors(std::move(factors),{},optimizations_);
}
ReverseSuffixCache::Stats ReverseSuffixCache::stats() const {
    std::lock_guard lock(mutex_);return {Integer(hits_.load()),Integer(misses_.load()),Integer(evictions_.load()),Integer(entries_.size()),Integer(cells_),Integer(source_.operations().size()-start_)};
}
}

namespace carrier::optimization {
void PrepareReverseSuffix::execute(SuffixRequest r) const {r.cache.prepare(r.max_wires,r.max_operations);}
}
