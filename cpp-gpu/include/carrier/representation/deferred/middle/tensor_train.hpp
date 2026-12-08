#pragma once
#include "carrier/common/numeric/number.hpp"
#include <vector>
#include "carrier/common/optimization/policy.hpp"
#include <variant>
namespace carrier {
class DecisionDiagram;
// Exact core chain. Gather cores encode a functional bond transition without
// allocating the mostly-zero left x physical x right tensor.
class TensorTrain final {
public:
    struct DenseCore {Integer left,right;std::vector<Number> values;};
    struct GatherCore {Integer left,right;std::vector<Integer> next;std::vector<Number> weights;};
    using Core=std::variant<DenseCore,GatherCore>;
    explicit TensorTrain(std::vector<Core> cores);
    static TensorTrain basis(Integer qubits,Integer key=0, optimization::Policy policy = {});
    static TensorTrain from_diagram(const DecisionDiagram&);
    const std::vector<Core>& cores() const {return cores_;}
    Integer qubits() const {return Integer(cores_.size());}
    Integer stored_entries() const;
    Number amplitude(const Integer& key, optimization::Policy policy = {}) const;
    Number mass(Integer mask,Integer pattern, optimization::Policy policy = {}) const;
    static Integer left(const Core&);
    static Integer right(const Core&);
private:
    std::vector<Core> cores_;
};
}
