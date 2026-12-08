#pragma once
#include "carrier/common/numeric/number.hpp"
#include <memory>
#include "carrier/common/optimization/policy.hpp"
namespace carrier::optimization { class OrderedBornDag; }
#include <vector>
namespace carrier {
class DecisionDiagram;
// Immutable Born-weight DAG. Queries average free variables, avoiding an
// exponentially large normalization and preserving either sampling bit order.
class DecisionSamplingDag final {
  public:
    static std::shared_ptr<const DecisionSamplingDag> compile(const DecisionDiagram &,
                                                              std::size_t order_budget = 65536, optimization::Policy policy = {});
    struct Step {
        Real probability;
        std::size_t low, high;
    };
    bool ordered() const { return !ordered_.empty(); }
    std::size_t root() const { return ordered_root_; }
    Step step(std::size_t bit, std::size_t node) const;
    Real probability_zero(std::size_t bit, const Integer &mask, const Integer &pattern) const;

  private:
    friend class optimization::OrderedBornDag;
    struct Node {
        std::size_t level, low, high;
        Real weight;
        int exponent;
    };
    struct Ordered {
        std::size_t level, low, high;
        Real probability;
    };
    optimization::Policy optimizations_;
    std::vector<Ordered> ordered_;
    std::size_t ordered_root_ = 0;
    void prepare_ordered(std::size_t budget);
    std::vector<Node> nodes_;
    std::size_t root_ = 0, qubits_ = 0;
};
} // namespace carrier
