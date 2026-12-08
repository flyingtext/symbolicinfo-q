#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <map>
namespace carrier::optimization {
// One group and one bit own this cache; prefix equality is exact Boost integer equality.
template<class Branch> class PrefixRequests final : public StageAction<Semantic::distribution,Engine::sampling> {
    bool grouped_;
    std::map<Integer,Branch> rows_;
public:
    explicit PrefixRequests(const Policy& policy):grouped_(policy.enabled("0060")) {}
    template<class Query> Branch get(const Integer& prefix,Query query) {
        if(!grouped_)return query(prefix);
        if(auto found=rows_.find(prefix);found!=rows_.end())return found->second;
        return rows_.emplace(prefix,query(prefix)).first->second;
    }
    std::size_t size() const {return rows_.size();}
};
}
