#pragma once
#include "carrier/carrier.hpp"
#include "carrier/representation/deferred/front/session_operation.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <stdexcept>
#include "carrier/contraction/deferred/middle/compiled_iteration.hpp"

namespace carrier {
namespace detail { struct SessionCore; }

// One command vocabulary for an independent session and an isolated batch.
template<class Derived> class SessionCommands {
public:
    Derived& end_layer() {return enqueue(LayerBoundary{});}
    Derived& gate(Gate gate) { return enqueue(std::move(gate)); }
    Derived& gate(ControlledGate gate) {return enqueue(std::move(gate));}
    Derived& gate(std::string_view name, std::vector<Integer> qubits, std::vector<Real> parameters = {}) {
        if((name=="cx" || name=="CX") && self().optimization_policy().enabled("0174")) {
            GateLibrary::validate_deferred(name,qubits,parameters);
            return enqueue(DeferredCX{qubits[0],qubits[1]});
        }
        auto operation=GateLibrary::deferred(name,std::move(qubits),std::move(parameters),self().optimization_policy());
        return std::visit([&](auto&& item)->Derived& { return enqueue(std::move(item)); },std::move(operation));
    }
    Derived& repeat(const std::vector<Gate>& block,Integer repetitions) {
        if(repetitions<0) throw std::invalid_argument("negative block repetition count");
        if(repetitions==0 || block.empty()) return self();
        auto kernel=CompiledIteration::compile(block,4,self().optimization_policy());
        if(!kernel) throw std::length_error("repeated block exceeds local kernel budget");
        const auto powered=kernel->power(std::move(repetitions));
        for(const auto& gate:powered.gates()) enqueue(gate);
        return self();
    }
    Derived& filter(Predicate event) { return enqueue(QuantumFilter{std::move(event)}); }
    Derived& walsh_phase(std::map<Integer,Real> angles) { return enqueue(PhasePolynomial{std::move(angles)}); }
    Derived& symbolic_walsh_phase(std::map<Integer,SymbolicReal> angles) { return enqueue(PhasePolynomial{{},std::move(angles)}); }
    Derived& z_rotation(Integer mask,SymbolicReal angle) { return symbolic_walsh_phase({{std::move(mask),angle*SymbolicReal::rational(Rational(-1)/2)}}); }
    Derived& walsh_filter(std::map<Integer,Number> coefficients) { return enqueue(WalshDiagonal{std::move(coefficients)}); }
    Derived& parity_phase(Integer mask,Real angle) {
        if(mask<0) throw std::invalid_argument("negative parity mask");
        (void)Number(angle);
        if(mask==0) return self();
        return walsh_phase({{0,Real(angle/2)},{std::move(mask),Real(-angle/2)}});
    }
    Derived& z_rotation(Integer mask,Real angle) {
        (void)Number(angle);
        return walsh_phase({{std::move(mask),Real(-angle/2)}});
    }
    Derived& fourier_evolve(Real duration,std::map<Integer,Real> energies) {
        (void)Number(duration);
        for(auto& [mask,energy]:energies) { (void)mask; energy=-duration*energy; (void)Number(energy); }
        return walsh_phase(std::move(energies)); // exp(-i duration H), hbar=1; no cycle counter update.
    }
    Derived& walsh_transform(Integer mask) {
        if(mask<0) throw std::invalid_argument("negative Walsh transform mask");
        while(mask!=0) {
            Integer q=boost::multiprecision::lsb(mask);
            gate(Gate::h(std::move(q),self().optimization_policy())); mask &= mask-1;
        }
        return self();
    }
    Derived& phase_gate(Integer target, Real multiplier = 1, Real offset = 0) {
        if(target < 0) throw std::invalid_argument("negative gate target");
        (void)Number(multiplier); (void)Number(offset);
        return enqueue(PhaseGate{std::move(target),std::move(multiplier),std::move(offset)});
    }
    Derived& evolve(Integer cycles = 1, bool iterate = false) {
        if (cycles < 0) throw std::invalid_argument("cycle count must be nonnegative");
        if (cycles == 0) return self();
        return enqueue(Evolve{std::move(cycles), iterate});
    }
    Derived& step(Integer cycles = 1, bool iterate = false) { return evolve(std::move(cycles), iterate); }
    Derived& write(Real phase) { (void)Number(phase); return enqueue(WritePhase{std::move(phase)}); }
    Derived& tag(Number value) { return enqueue(SetRegister{std::move(value)}); }
    Derived& write_register(Number value) { return enqueue(AddRegister{std::move(value)}); }
    Derived& set(Integer key, Number value) { return enqueue(SetValue{std::move(key), std::move(value)}); }
    Derived& update(CarrierMap::Items values) { return enqueue(UpdateValues{std::move(values)}); }
    Derived& erase(Integer key) { return enqueue(EraseValue{std::move(key)}); }
    Derived& clear() { return enqueue(ClearValues{}); }
    Derived& base(std::optional<Number> value) { return enqueue(SetBase{std::move(value)}); }
    Derived& clear_operations() { return enqueue(ClearOperations{}); }
    Derived& index() { return enqueue(IndexValues{true}); }
    Derived& compact() { return enqueue(IndexValues{false}); }
    Derived& modulate(Predicate where, Number operand, Arithmetic arithmetic = Arithmetic::add) {
        return enqueue(Operation(detail::modulation(std::move(where), std::move(operand), arithmetic)));
    }
    Derived& flip(Integer target, Integer control = 0) {
        return enqueue(Operation(detail::flip(std::move(target), std::move(control))));
    }
    Derived& swap(Integer first, Integer second, Integer control = 0) {
        return enqueue(Operation(detail::swap(std::move(first), std::move(second), std::move(control))));
    }
    Derived& modulate_phase(Predicate where = Predicate::every(), Real multiplier = 1) {
        (void)Number(multiplier); return enqueue(PhaseModulation{std::move(where), std::move(multiplier)});
    }
    Derived& observe(Predicate event, WeightSemantics semantics = WeightSemantics::squared_magnitude) {
        return enqueue(ObservationRequest{std::move(event), semantics});
    }
    Derived& close(CloseOptions options = {}) { return enqueue(CloseDynamics{std::move(options)}); }
private:
    Derived& self() { return static_cast<Derived&>(*this); }
    Derived& enqueue(SessionOperation operation) { self().enqueue(std::move(operation)); return self(); }
};

class SessionBatch;
class CarrierSession final : public SessionCommands<CarrierSession> {
public:
    explicit CarrierSession(const Carrier& source);
    CarrierSession(const CarrierSession&) = delete;
    CarrierSession& operator=(const CarrierSession&) = delete;
    Carrier snapshot() const;
    std::vector<SessionOperation> pending() const;
    Carrier compile();
    Number amplitude(const Integer& key);
    template<std::integral T> Number amplitude(T key) { return amplitude(Integer(key)); }
    Number amplitude(std::string_view bits);
    SampleResult sample(Integer shots, std::optional<Integer> seed = {},
                        WeightSemantics semantics = WeightSemantics::squared_magnitude);
    Carrier commit() { return compile(); }
    CarrierSession& rollback();
    CarrierSession fork() const;
    SessionBatch batch();
private:
    std::shared_ptr<detail::SessionCore> core_;
    optimization::Policy optimization_policy() const;
    void enqueue(SessionOperation operation);
    friend class SessionCommands<CarrierSession>;
};

// Worker-owned transaction; destructor discards unpublished work, never commits.
// publish() appends the whole batch; commit() applies only this batch atomically.
class SessionBatch final : public SessionCommands<SessionBatch> {
public:
    SessionBatch(const SessionBatch&) = delete;
    SessionBatch& operator=(const SessionBatch&) = delete;
    SessionBatch(SessionBatch&&) noexcept = default;
    SessionBatch& operator=(SessionBatch&&) noexcept = default;
    void publish();
    Carrier compile();
    Carrier commit() { return compile(); }
    SessionBatch& rollback();
    std::vector<SessionOperation> pending() const;
private:
    explicit SessionBatch(std::shared_ptr<detail::SessionCore> core) : core_(std::move(core)) {}
    std::shared_ptr<detail::SessionCore> core_;
    std::vector<SessionOperation> pending_;
    optimization::Policy optimization_policy() const;
    void enqueue(SessionOperation operation);
    void active() const;
    friend class CarrierSession;
    friend class SessionCommands<SessionBatch>;
};
} // namespace carrier
