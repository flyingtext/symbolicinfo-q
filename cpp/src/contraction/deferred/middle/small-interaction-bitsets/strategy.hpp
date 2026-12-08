#pragma once
#include "contraction/deferred/back/limb-popcount/strategy.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include <map>
#include <memory>
#include <set>
#include <vector>
namespace carrier::optimization {
using NeighborScopes=std::vector<std::vector<Integer>>;
class NeighborGraph : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    virtual std::pair<std::size_t,std::size_t> score(const Integer&) const=0;
    virtual void eliminate(const Integer&,const std::set<Integer>&)=0;
};
class BitsetNeighbors final : public NeighborGraph {
    std::map<Integer,std::size_t> ordinal_;
    std::vector<Integer> adjacency_;
    const PopulationStrategy& population_;
    const NumericBitOperations bits_;
public:
    BitsetNeighbors(const NeighborScopes& source,const Policy& policy):population_(population(policy)),bits_(policy) {
        std::set<Integer> unique;for(const auto& scope:source)unique.insert(scope.begin(),scope.end());
        for(const auto& v:unique)ordinal_.emplace(v,ordinal_.size());
        adjacency_.resize(unique.size());
        std::vector<Integer> previous;
        for(const auto& scope:source){if(scope==previous)continue;previous=scope;Integer mask=0;
            for(const auto& v:scope)bits_.set(mask,ordinal_.at(v));
            for(const auto& v:scope){auto& neighbors=adjacency_[ordinal_.at(v)];neighbors|=mask;bits_.unset(neighbors,ordinal_.at(v));}
        }
    }
    std::pair<std::size_t,std::size_t> score(const Integer& candidate) const override {
        Integer remaining=adjacency_[ordinal_.at(candidate)];std::size_t missing=0,degree=0;
        while(remaining!=0){const auto bit=boost::multiprecision::lsb(remaining);remaining&=remaining-1;++degree;
            const Integer absent=remaining&~adjacency_[bit];missing+=population_.execute(absent);}
        return {missing,degree};
    }
    void eliminate(const Integer& v,const std::set<Integer>& scope) override {
        Integer clique=0;for(const auto& u:scope)bits_.set(clique,ordinal_.at(u));
        for(const auto& u:scope){auto& neighbors=adjacency_[ordinal_.at(u)];neighbors|=clique;
            bits_.unset(neighbors,ordinal_.at(u));bits_.unset(neighbors,ordinal_.at(v));}
        adjacency_[ordinal_.at(v)]=0;
    }
};
class SetNeighbors final : public NeighborGraph {
    std::map<Integer,std::set<Integer>> adjacency_;
public:
    explicit SetNeighbors(const NeighborScopes& source) {
        for(const auto& scope:source)for(const auto& v:scope){auto& neighbors=adjacency_[v];for(const auto& u:scope)if(u!=v)neighbors.insert(u);}
    }
    std::pair<std::size_t,std::size_t> score(const Integer& candidate) const override {
        const auto& neighbors=adjacency_.at(candidate);std::size_t missing=0;
        for(auto a=neighbors.begin();a!=neighbors.end();++a)for(auto b=std::next(a);b!=neighbors.end();++b)if(!adjacency_.at(*a).contains(*b))++missing;
        return {missing,neighbors.size()};
    }
    void eliminate(const Integer& v,const std::set<Integer>& scope) override {
        for(const auto& u:scope){auto& neighbors=adjacency_.at(u);neighbors.insert(scope.begin(),scope.end());neighbors.erase(u);neighbors.erase(v);}
        adjacency_.at(v).clear();
    }
};
inline std::unique_ptr<NeighborGraph> neighbor_graph(const NeighborScopes& source,const Policy& policy) {
    if(policy.enabled("0037"))return std::make_unique<BitsetNeighbors>(source,policy);
    return std::make_unique<SetNeighbors>(source);
}
}
