#pragma once
#include "carrier/representation/deferred/middle/walsh_spectrum.hpp"
#include <memory>
#include <limits>
namespace carrier {
namespace detail { class DDBuilder; }
class TensorTrain; class Gate;
// Reduced ordered algebraic DD: immutable DAG, exact terminal interning.
class DecisionDiagram final {
public:
    static DecisionDiagram from_sparse(const Factor&,std::size_t budget=std::numeric_limits<std::size_t>::max(),optimization::Policy policy={});
    static DecisionDiagram from_walsh(const WalshSpectrum&,std::size_t budget=std::numeric_limits<std::size_t>::max(),optimization::Policy policy={});
    static DecisionDiagram from_train(const TensorTrain&,std::size_t budget=262144,optimization::Policy policy={});
    DecisionDiagram detached() const;
    DecisionDiagram acted(const Gate&,std::size_t budget=262144) const;
    DecisionDiagram acted_independent(const std::vector<Gate>&,std::size_t budget=262144) const;
    // Mask/pattern bits index variables(), just like at(assignment).
    DecisionDiagram modulated(const Integer& mask,const Integer& pattern,const Number& scale,std::size_t budget=262144) const;
    const std::vector<Integer>& variables() const;
    std::size_t nodes() const;
    Integer storage_bytes() const;
    DecisionDiagram with_optimizations(optimization::Policy policy) const {return DecisionDiagram(data_,policy);}
    const optimization::Policy& optimizations() const {return policy_;}
    Number at(const Integer& assignment) const;
    DecisionDiagram rescaled() const;
    Number contract(const Integer& mask,const Integer& pattern) const;
    DecisionDiagram conditioned(const Integer& variable,bool value) const;
    DecisionDiagram added(const DecisionDiagram&) const;
    DecisionDiagram multiplied(const DecisionDiagram&,std::size_t budget=std::numeric_limits<std::size_t>::max()) const;
    DecisionDiagram summed(const Integer& variable) const;
    WalshSpectrum walsh(std::size_t work_budget) const;
    Factor sparse(std::size_t work_budget,optimization::Policy policy={}) const;
private:
    struct Data;
    std::shared_ptr<const Data> data_;
    optimization::Policy policy_;
    explicit DecisionDiagram(std::shared_ptr<const Data> data,optimization::Policy policy={}) : data_(std::move(data)),policy_(policy) {}
    friend class detail::DDBuilder;
    friend class TensorTrain;
    friend class DecisionSamplingDag;
};
} // namespace carrier
