#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <vector>
namespace carrier::optimization {
struct MemoChoice {std::size_t node,slots,bytes;Integer saved;};
struct MemoChoices {std::vector<MemoChoice> choices;std::size_t available;};
using CompleteMemoStrategy=Strategy<Semantic::deferred,Engine::contraction,MemoChoices,std::vector<MemoChoice>>;
class CompleteMemo final : public CompleteMemoStrategy {
public: std::vector<MemoChoice> execute(MemoChoices r) const override {
 std::stable_sort(r.choices.begin(),r.choices.end(),[](const auto& a,const auto& b){return a.saved*b.bytes>b.saved*a.bytes;});
 std::vector<MemoChoice> selected;for(const auto& c:r.choices)if(c.bytes<=r.available){selected.push_back(c);r.available-=c.bytes;}return selected;
}
};
class LastRowMemo final : public CompleteMemoStrategy {public: std::vector<MemoChoice> execute(MemoChoices) const override{return {};}};
inline const CompleteMemoStrategy& complete_memo(const Policy& policy){static const CompleteMemo full;static const LastRowMemo last;return policy.enabled("0083")?static_cast<const CompleteMemoStrategy&>(full):last;}
}
