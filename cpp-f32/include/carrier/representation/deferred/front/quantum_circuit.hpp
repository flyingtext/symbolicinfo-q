#pragma once
#include <algorithm>
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/operations.hpp"
#include "carrier/representation/deferred/back/local_matrix.hpp"
#include "carrier/representation/deferred/middle/tensor_train.hpp"
#include "carrier/representation/deferred/middle/symbolic_real.hpp"

namespace carrier::optimization {class FuseLocalGates;}
namespace carrier {
class SymbolicGateMatrix;
struct CircuitSliceProgram;
struct CircuitSliceMemo;
struct CircuitSliceSlot { std::shared_ptr<const CircuitSliceMemo> value; };
// Local basis bit i corresponds to targets()[i]; matrix is row-major (output,input).
class Gate final {
public:
    Gate(std::vector<Integer> targets, std::vector<Number> matrix, optimization::Policy policy = {});
    static Gate h(Integer target, optimization::Policy policy = {});
    static Gate x(Integer target, optimization::Policy policy = {});
    static Gate y(Integer target, optimization::Policy policy = {});
    static Gate z(Integer target, optimization::Policy policy = {});
    static Gate phase(Integer target, Real angle, optimization::Policy policy = {});
    static Gate phase(Integer target, SymbolicReal angle, optimization::Policy policy = {});
    static Gate cx(Integer control, Integer target, optimization::Policy policy = {});
    static Gate swap(Integer first, Integer second, optimization::Policy policy = {});
    static Gate controlled(Integer control, const Gate& single, optimization::Policy policy = {});
    Gate adjoint(optimization::Policy policy = {}) const;
    Gate remapped(std::vector<Integer> targets) const;
    Gate with_matrix_sharing(bool enabled) const;
    bool matrix_sharing() const {return matrix_.sharing();}
    bool diagonal() const { return diagonal_; }
    bool monomial() const { return monomial_; }
    const std::vector<Integer>& targets() const { return targets_; }
    const std::vector<Number>& matrix() const { return matrix_; }
    bool operator==(const Gate& b) const {return targets_==b.targets_ && matrix_==b.matrix_ && symbolic_phase_==b.symbolic_phase_ && hadamard_==b.hadamard_;}
    const std::shared_ptr<const SymbolicGateMatrix>& symbolic_matrix() const {return symbolic_matrix_;}
    const std::optional<SymbolicReal>& symbolic_phase() const {return symbolic_phase_;}
private:
    std::vector<Integer> targets_;
    LocalMatrix matrix_;
    std::optional<SymbolicReal> symbolic_phase_;
    std::shared_ptr<const SymbolicGateMatrix> symbolic_matrix_;
    bool hadamard_ = false, diagonal_=false, monomial_=false;
    void refresh_structure();
    friend class GateLibrary;
    friend class CompiledIteration;
    friend class CircuitCompiler;
    friend class CircuitCompileCheckpoint;
    friend class optimization::FuseLocalGates;
};
struct QuantumFilter { Predicate event; bool operator==(const QuantumFilter&) const = default; };
// chi_mask(x)=(-1)^parity(mask & x). Phases are exp(i sum angle*chi).
struct PhasePolynomial {
    std::map<Integer,Real> angles;
    std::map<Integer,SymbolicReal> exact_angles = {};
    std::vector<std::pair<Integer,Complex>> trigonometric_terms(optimization::Policy policy = {}) const;
    bool operator==(const PhasePolynomial&) const = default;
};
// General diagonal multiplier (not necessarily a projector or unitary).
struct WalshDiagonal { std::map<Integer,Number> coefficients; bool operator==(const WalshDiagonal&) const = default; };
// Controls are ordered; pattern bit i selects the required value of controls[i].
// Only the target kernel owns a matrix, independently of the control count.
class ControlledGate {
public:
    ControlledGate(std::vector<Integer> controls, Gate kernel, std::optional<Integer> pattern = {});
    const std::vector<Integer>& controls() const {return controls_;}
    const Gate& kernel() const {return kernel_;}
    const Integer& pattern() const {return pattern_;}
    std::vector<Integer> support() const;
    bool operator==(const ControlledGate&) const = default;
private:
    std::vector<Integer> controls_;
    Gate kernel_;
    Integer pattern_;
};
using QuantumOperation = std::variant<Gate, QuantumFilter, PhasePolynomial, WalshDiagonal, ControlledGate>;
inline bool has_controlled(const std::vector<QuantumOperation>& ops) {
    return std::any_of(ops.begin(),ops.end(),[](const auto& op){return std::holds_alternative<ControlledGate>(op);});
}

// Immutable symbolic circuit rooted in a computational-basis product state.
class QuantumCircuit final {
public:
    explicit QuantumCircuit(Integer qubits, Integer basis = 0);
    explicit QuantumCircuit(TensorTrain initial);
    const std::shared_ptr<const TensorTrain>& initial_state() const { return initial_; }
    QuantumCircuit with_operations(std::vector<QuantumOperation> operations) const;
    const Integer& qubits() const { return qubits_; }
    const Integer& basis() const { return basis_; }
    const std::vector<QuantumOperation>& operations() const { return operations_; }
    QuantumCircuit appended(QuantumOperation operation) const;
    QuantumCircuit appended_many(std::vector<QuantumOperation> operations) const;
    QuantumCircuit appended_layers(std::vector<QuantumOperation>,std::vector<std::size_t>) const;
    QuantumCircuit compile(optimization::Policy policy = {}) const;
    QuantumCircuit with_matrix_sharing(bool enabled) const;
    bool matrix_sharing() const {return matrix_sharing_;}
    QuantumCircuit end_layer() const;
    QuantumCircuit with_layer_ends(std::vector<std::size_t> ends) const;
    const std::vector<std::size_t>& layer_ends() const {return layer_ends_;}
    const QuantumCircuit& layer_source() const {return layered_source_?*layered_source_:*this;}
    std::size_t input_layer_count() const {return layer_source().layer_ends_.size();}
private:
    void validate_operation(const QuantumOperation&) const;
    std::shared_ptr<const TensorTrain> initial_;
    std::shared_ptr<const QuantumCircuit> layered_source_;
    std::vector<std::size_t> layer_ends_;
    bool matrix_sharing_=true;
    bool compiled_=false;
    std::shared_ptr<CircuitSliceSlot> slice_slot_=std::make_shared<CircuitSliceSlot>();
    friend CircuitSliceProgram compile_slice_program(const QuantumCircuit&,optimization::Policy);
    Integer qubits_, basis_;
    std::vector<QuantumOperation> operations_;
    friend class CircuitCompiler;
    friend class CircuitCompileCheckpoint;
    friend class PrefixAbsorber;
};
Number conjugate(const Number& value);
} // namespace carrier
