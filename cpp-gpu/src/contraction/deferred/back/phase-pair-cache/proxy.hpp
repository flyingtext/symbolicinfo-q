#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>
namespace carrier::optimization {
using PairCacheStrategy=Strategy<Semantic::deferred,Engine::contraction,bool,bool>;
class ReusePairTables final:public PairCacheStrategy {public:bool execute(bool matches) const override{return matches;}};
class RebuildPairTables final:public PairCacheStrategy {public:bool execute(bool) const override{return false;}};
inline const PairCacheStrategy& pair_cache_strategy(const Policy& p){static const ReusePairTables reuse;static const RebuildPairTables rebuild;return p.enabled("0127")?static_cast<const PairCacheStrategy&>(reuse):rebuild;}
template<class Value> class PhasePairCache {
    std::vector<Value> coefficients_,tables_;
    std::size_t width_=0,tile_=0;
    bool has_tables_=false;
public:
    bool restore(std::vector<Value>& local,std::size_t pairs,std::size_t table,std::size_t width,std::size_t tile,bool tables,const Policy& policy) const {
        const bool matches=width_==width && tile_==tile && has_tables_==tables && tables_.size()==local.size()-table &&
            std::equal(local.begin()+pairs,local.begin()+table,coefficients_.begin(),coefficients_.end());
        if(!pair_cache_strategy(policy).execute(matches))return false;
        std::copy(tables_.begin(),tables_.end(),local.begin()+table);return true;
    }
    void remember(const std::vector<Value>& local,std::size_t pairs,std::size_t table,std::size_t width,std::size_t tile,bool tables,const Policy& policy){
        if(!policy.enabled("0127"))return;
        // Construct both before changing the cache key so allocation failure cannot publish a partial entry.
        std::vector<Value> coefficients(local.begin()+pairs,local.begin()+table),values(local.begin()+table,local.end());
        coefficients_.swap(coefficients);tables_.swap(values);width_=width;tile_=tile;has_tables_=tables;
    }
};
}
