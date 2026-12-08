#include "representation/deferred/middle/local-gate-and-symbolic-cache/proxy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include "carrier/contraction/deferred/middle/circuit_compiler.hpp"
#include <set>
#include "carrier/representation/deferred/middle/symbolic_gate.hpp"
#include <limits>

namespace carrier {
Number conjugate(const Number& value) {
    if (!std::holds_alternative<Complex>(value.value())) return value;
    auto c = value.complex(); return Complex{c.real, -c.imag};
}
Gate Gate::with_matrix_sharing(bool enabled) const {
    auto result=*this;
    if(result.matrix_.sharing()!=enabled) result.matrix_=result.matrix_.with_sharing(enabled);
    return result;
}
QuantumCircuit QuantumCircuit::with_matrix_sharing(bool enabled) const {
    auto result=*this;result.matrix_sharing_=enabled;
    for(auto& op:result.operations_) if(auto* gate=std::get_if<Gate>(&op))
        if(gate->matrix_sharing()!=enabled) *gate=gate->with_matrix_sharing(enabled);
    if(layered_source_) result.layered_source_=std::make_shared<const QuantumCircuit>(layered_source_->with_matrix_sharing(enabled));
    return result;
}
Gate Gate::remapped(std::vector<Integer> targets) const {
    if(targets.size()!=targets_.size())throw std::invalid_argument("gate remap changes dimension");
    std::set<Integer> unique;
    for(const auto& q:targets)if(q<0 || !unique.insert(q).second)throw std::invalid_argument("invalid gate remap");
    auto result=*this;result.targets_=std::move(targets);return result;
}
void Gate::refresh_structure() {
    const std::size_t dim=std::size_t(1)<<targets_.size();
    diagonal_=true; monomial_=true;
    std::vector<std::size_t> columns(dim,0);
    for(std::size_t row=0;row<dim;++row) {
        std::size_t count=0;
        for(std::size_t col=0;col<dim;++col) if(!matrix_[row*dim+col].is_zero()) {
            ++count; ++columns[col]; if(row!=col) diagonal_=false;
        }
        if(count!=1) monomial_=false;
    }
    for(auto count:columns) if(count!=1) monomial_=false;
}
Gate::Gate(std::vector<Integer> targets, std::vector<Number> matrix, optimization::Policy policy)
    : targets_(std::move(targets)), matrix_(std::move(matrix)) {
    const optimization::NumberProduct product(policy);
    if (targets_.size() >= std::numeric_limits<std::size_t>::digits/2)
        throw std::invalid_argument("invalid local gate dimension");
    std::set<Integer> unique;
    for (const auto& q : targets_) {
        if (q < 0 || !unique.insert(q).second) throw std::invalid_argument("invalid or repeated gate target");
    }
    const std::size_t dim = std::size_t(1) << targets_.size();
    if (matrix_.size() != dim*dim) throw std::invalid_argument("gate matrix dimension mismatch");
    refresh_structure();
    symbolic_matrix_=SymbolicGateMatrix::simple(matrix_);
    if(monomial_) {
        for(const auto& entry:matrix_) if(!entry.is_zero()) {
            const auto error=(product(conjugate(entry),entry)-Number(1)).complex();
            if(abs(error.real)>(64*std::numeric_limits<Real>::epsilon()) || abs(error.imag)>(64*std::numeric_limits<Real>::epsilon()))
                throw std::invalid_argument("gate must be unitary");
        }
        return;
    }
    // Input precision is fixed at 100 digits. This validates, never rounds entries.
    for (std::size_t a = 0; a < dim; ++a) for (std::size_t b = 0; b < dim; ++b) {
        Number inner;
        for (std::size_t r = 0; r < dim; ++r)
            inner = inner + product(conjugate(matrix_[r*dim+a]),matrix_[r*dim+b]);
        auto error = (inner-Number(a == b ? 1 : 0)).complex();
        if (abs(error.real) > (64*std::numeric_limits<Real>::epsilon()) || abs(error.imag) > (64*std::numeric_limits<Real>::epsilon()))
            throw std::invalid_argument("gate must be unitary");
    }
}
Gate Gate::h(Integer target, optimization::Policy policy) {
    const Number s=optimization::LocalGateConstant<Number>::get(policy.enabled("0011"),[]{return Number(Real(1/sqrt(Real(2))));});
    Gate g({std::move(target)}, {s,s,s,-s},policy); g.hadamard_ = true;
    const auto exact=optimization::LocalGateConstant<std::shared_ptr<const SymbolicGateMatrix>>::get(policy.enabled("0011"),[] {
        auto matrix=std::make_shared<SymbolicGateMatrix>();
        const auto halfroot=SymbolicReal::root(2)*SymbolicReal::rational(Rational(1)/2);
        auto h=SymbolicGateScalar::radical(halfroot);
        matrix->cells={h,h,h,SymbolicGateScalar::radical(-halfroot)};return std::shared_ptr<const SymbolicGateMatrix>(matrix);
    });
    g.symbolic_matrix_=exact;return g;
}
Gate Gate::x(Integer target, optimization::Policy policy) { return Gate({std::move(target)}, {0,1,1,0},policy); }
Gate Gate::y(Integer target, optimization::Policy policy) { return Gate({std::move(target)}, {0,Complex{0,-1},Complex{0,1},0},policy); }
Gate Gate::z(Integer target, optimization::Policy policy) { return Gate({std::move(target)}, {1,0,0,-1},policy); }
Gate Gate::phase(Integer target, Real angle, optimization::Policy policy) {
    (void)Number(angle);
    return Gate({std::move(target)}, {1,0,0,Complex{Real(cos(angle)),Real(sin(angle))}},policy);
}
Gate Gate::phase(Integer target,SymbolicReal angle, optimization::Policy policy) {
    auto reduced=angle.phase_reduced(policy);Gate result({std::move(target)},{1,0,0,Number(reduced.cis(policy))},policy);
    auto exact=std::make_shared<SymbolicGateMatrix>();exact->cells={SymbolicGateScalar(1),{}, {},SymbolicGateScalar::phase(reduced,policy)};
    result.symbolic_matrix_=std::move(exact);result.symbolic_phase_=std::move(reduced);return result;
}
std::vector<std::pair<Integer,Complex>> PhasePolynomial::trigonometric_terms(optimization::Policy policy) const {
    std::vector<std::pair<Integer,Complex>> result;
    auto numeric=angles;
    for(const auto& [mask,angle]:exact_angles) {
        auto phase=angle.phase_reduced(policy);
        if(auto it=numeric.find(mask);it!=numeric.end()) {
            if(auto exact=exact_decimal(it->second)) phase=phase+SymbolicReal::rational(*exact);
            else {
                const auto value=phase.evaluate(policy)+it->second;result.emplace_back(mask,Complex{Real(cos(value)),Real(sin(value))});
                numeric.erase(it);continue;
            }
            numeric.erase(it);
        }
        result.emplace_back(mask,phase.cis(policy));
    }
    for(const auto& [mask,angle]:numeric) result.emplace_back(mask,Complex{Real(cos(angle)),Real(sin(angle))});
    return result;
}
Gate Gate::controlled(Integer control, const Gate& single, optimization::Policy policy) {
    if (single.targets().size()+1 >= std::numeric_limits<std::size_t>::digits/2)
        throw std::invalid_argument("controlled gate dimension too large");
    const std::size_t dim=std::size_t(1)<<single.targets().size(), enlarged=dim*2;
    std::vector<Number> m(enlarged*enlarged);
    for(std::size_t i=0;i<dim;++i) m[(2*i)*enlarged+2*i]=1;
    for(std::size_t out=0;out<dim;++out) for(std::size_t in=0;in<dim;++in)
        m[(1+2*out)*enlarged+1+2*in]=single.matrix()[out*dim+in];
    auto targets=single.targets(); targets.insert(targets.begin(),std::move(control));
    Gate result(std::move(targets),std::move(m),policy);
    if(single.symbolic_matrix_ && enlarged*enlarged<=256) {
        auto exact=std::make_shared<SymbolicGateMatrix>();exact->cells.resize(enlarged*enlarged);
        for(std::size_t i=0;i<dim;++i) exact->cells[(2*i)*enlarged+2*i]=SymbolicGateScalar(1);
        for(std::size_t out=0;out<dim;++out) for(std::size_t in=0;in<dim;++in)
            exact->cells[(1+2*out)*enlarged+1+2*in]=single.symbolic_matrix_->cells[out*dim+in];
        result.symbolic_matrix_=std::move(exact);
    }
    return result.with_matrix_sharing(single.matrix_sharing());
}
Gate Gate::cx(Integer control, Integer target, optimization::Policy policy) { return controlled(std::move(control), x(std::move(target),policy),policy); }
Gate Gate::swap(Integer first, Integer second, optimization::Policy policy) {
    std::vector<Number> m(16); m[0]=1; m[6]=1; m[9]=1; m[15]=1;
    return Gate({std::move(first),std::move(second)}, std::move(m),policy);
}
Gate Gate::adjoint(optimization::Policy policy) const {
    auto g = *this;
    if(symbolic_matrix_) g.symbolic_matrix_=symbolic_matrix_->adjoint(policy);
    if(symbolic_phase_) g.symbolic_phase_=(-*symbolic_phase_).phase_reduced(policy);
    const std::size_t dim = std::size_t(1) << targets_.size();
    for (std::size_t r = 0; r < dim; ++r) for (std::size_t c = 0; c < dim; ++c)
        g.matrix_[r*dim+c] = conjugate(matrix_[c*dim+r]);
    return g;
}
QuantumCircuit::QuantumCircuit(Integer qubits, Integer basis) : qubits_(std::move(qubits)), basis_(std::move(basis)) {
    if (qubits_ <= 0 || basis_ < 0) throw std::invalid_argument("invalid quantum register");
    // Validate the register size without constructing a full basis vector.
    const auto count = detail::index(qubits_);
    if (basis_ != 0 && boost::multiprecision::msb(basis_) >= count)
        throw std::out_of_range("basis outside quantum register");
}
QuantumCircuit::QuantumCircuit(TensorTrain initial)
    :initial_(std::make_shared<const TensorTrain>(std::move(initial))),qubits_(initial_->qubits()),basis_(0) {}
QuantumCircuit QuantumCircuit::with_operations(std::vector<QuantumOperation> operations) const {
    QuantumCircuit result(qubits_,basis_);result.initial_=initial_;result.matrix_sharing_=matrix_sharing_;
    for(auto& operation:operations) {
        result.validate_operation(operation);
        if(auto* gate=std::get_if<Gate>(&operation))*gate=gate->with_matrix_sharing(matrix_sharing_);
    }
    result.operations_=std::move(operations);return result;
}
void QuantumCircuit::validate_operation(const QuantumOperation& op) const {
    if(const auto* controlled=std::get_if<ControlledGate>(&op))
        for(const auto& q:controlled->support())if(q>=qubits_)throw std::out_of_range("controlled gate outside register");
    if (const auto* gate = std::get_if<Gate>(&op))
        for (const auto& q : gate->targets()) if (q >= qubits_) throw std::out_of_range("gate target outside register");
    std::visit([&](const auto& item) {
        using T=std::decay_t<decltype(item)>;
        auto validate=[&](const auto& coefficients) {
            for(const auto& [mask,value]:coefficients) {
                if(mask<0 || (mask>>detail::index(qubits_))!=0) throw std::out_of_range("Fourier mask outside register");
                (void)Number(value);
            }
        };
        if constexpr(std::is_same_v<T,PhasePolynomial>) {
            validate(item.angles);
            for(const auto& [mask,value]:item.exact_angles) {
                (void)value;if(mask<0 || (mask>>detail::index(qubits_))!=0) throw std::out_of_range("symbolic mask outside register");
            }
        }
        else if constexpr(std::is_same_v<T,WalshDiagonal>) validate(item.coefficients);
    },op);
}
QuantumCircuit QuantumCircuit::appended(QuantumOperation op) const {
    if(layered_source_) return layered_source_->appended(std::move(op));
    validate_operation(op);
    if(auto* gate=std::get_if<Gate>(&op)) *gate=gate->with_matrix_sharing(matrix_sharing_);
    auto next=*this; next.compiled_=false; next.operations_.push_back(std::move(op)); return next;
}
QuantumCircuit QuantumCircuit::end_layer() const {
    if(layered_source_) return layered_source_->end_layer();
    auto result=*this;result.layer_ends_.push_back(operations_.size());result.compiled_=false;return result;
}
QuantumCircuit QuantumCircuit::with_layer_ends(std::vector<std::size_t> ends) const {
    if(layered_source_) return layered_source_->with_layer_ends(std::move(ends));
    if(!std::is_sorted(ends.begin(),ends.end()) || (!ends.empty() && ends.back()>operations_.size()))
        throw std::invalid_argument("invalid layer boundaries");
    auto result=*this;result.layer_ends_=std::move(ends);result.compiled_=false;return result;
}
QuantumCircuit QuantumCircuit::compile(optimization::Policy policy) const {
    const bool sharing=policy.enabled("0162",matrix_sharing_);
    auto source=with_matrix_sharing(sharing);
    if(compiled_) return source;
    return CircuitCompiler::compile(source,policy).with_matrix_sharing(sharing);
}
} // namespace carrier
