#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/distribution/middle/distribution.hpp"
#include <string_view>

namespace carrier {
class ContractionEngine final {
public:
    explicit ContractionEngine(optimization::Policy policy={}) : optimizations_(std::move(policy)) {}
    Number amplitude(const QuantumCircuit& source, const Integer& key) const;
    Number amplitude(const QuantumCircuit& source, std::string_view bits) const;
    Real mass(const QuantumCircuit& source, const std::vector<Predicate>& conditions = {}) const;
    Distribution distribution(const QuantumCircuit& source, std::vector<Predicate> conditions = {}) const;
    Number sum(const CarrierMap& source, const Predicate& filter = Predicate::every()) const;
    Real mass(const CarrierMap& source, WeightSemantics semantics,
              const std::vector<Predicate>& conditions = {}) const;
    Distribution distribution(const CarrierMap& source, WeightSemantics semantics,
                              std::vector<Predicate> conditions = {}) const;
    static Real weight(const Number&, WeightSemantics);
    static bool matches(const Integer& key, const std::vector<Predicate>&, optimization::Policy policy = {});
private:
    optimization::Policy optimizations_;
};
} // namespace carrier
