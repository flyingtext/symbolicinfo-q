#pragma once
#include <array>
#include "carrier/representation/distribution/middle/decision_sampling_table.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier::optimization {class PreparedBornDag;}
namespace carrier {
// Bounded, immutable DDs ordered in sampling order (highest physical bit first).
class DecisionMassPlan final {
public:
    static std::optional<DecisionMassPlan> compile(const std::vector<AdaptiveFactor>&,
                                                  const std::vector<Integer>& outputs,std::size_t budget=16384,optimization::Policy policy = {});
    Number mass(const Integer& mask,const Integer& pattern) const;
    std::array<Number,2> conditional_split(const Integer& mask,const Integer& pattern,std::size_t bit) const;
    std::size_t nodes() const;
    const std::shared_ptr<const DecisionSamplingTable>& sampling_table() const {return sampling_table_;}
private:
    friend class optimization::PreparedBornDag;
    static std::optional<DecisionMassPlan> compile_dag(const std::vector<AdaptiveFactor>&,const std::vector<Integer>&,std::size_t,optimization::Policy);
    struct Component {AdaptiveFactor factor;std::vector<std::size_t> bits;};
    std::vector<Component> components_;
    optimization::Policy optimizations_;
    std::size_t qubits_=0;
    std::shared_ptr<const DecisionSamplingTable> sampling_table_;
};
}
