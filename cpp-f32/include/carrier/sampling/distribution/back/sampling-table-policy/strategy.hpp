#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
namespace carrier::optimization {
struct SamplingTableRequest {std::size_t qubits;const Integer& remaining;bool callback;};
using SamplingTableStrategy=Strategy<Semantic::distribution,Engine::sampling,SamplingTableRequest,bool>;
class ShotCountTable final : public SamplingTableStrategy {
public: bool execute(SamplingTableRequest r) const override {return r.qubits>64 || (!r.callback && r.remaining>=256);}
};
class UnconditionalTable final : public SamplingTableStrategy {
public: bool execute(SamplingTableRequest) const override {return true;}
};
inline const SamplingTableStrategy& sampling_table_policy(const Policy& policy) {
    static const ShotCountTable counted;static const UnconditionalTable unconditional;
    return policy.enabled("0061")?static_cast<const SamplingTableStrategy&>(counted):unconditional;
}
}
