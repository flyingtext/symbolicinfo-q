#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/individual/back/reverse_suffix_cache.hpp"
namespace carrier::optimization {
struct SuffixRequest {ReverseSuffixCache& cache;std::size_t max_wires,max_operations;};
using SuffixStrategy=Strategy<Semantic::individual,Engine::contraction,SuffixRequest,void>;
class PrepareReverseSuffix final : public SuffixStrategy {
public: void execute(SuffixRequest) const override;
};
class KeepFullCircuit final : public SuffixStrategy {
public: void execute(SuffixRequest) const override {}
};
inline const SuffixStrategy& reverse_suffix(const Policy& policy) {
 static const PrepareReverseSuffix cached;static const KeepFullCircuit full;
 return policy.enabled("0032")?static_cast<const SuffixStrategy&>(cached):full;
}
}
