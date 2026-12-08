#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <string_view>
namespace carrier {
struct GateSignature {
    std::string_view name;
    Integer qubits;
    Integer parameters;
};
// 53 named gates (OpenQASM standard + documented Qiskit extensions).
// Additional aliases: CX, phase, cphase; built-ins U (QASM3), gphase.
class GateLibrary final {
public:
    static const std::vector<GateSignature>& catalog();
    static void validate_deferred(std::string_view,const std::vector<Integer>&,const std::vector<Real>&);
    static Gate make(std::string_view name, std::vector<Integer> qubits, std::vector<Real> parameters = {}, optimization::Policy policy = {});
    static QuantumOperation deferred(std::string_view name, std::vector<Integer> qubits, std::vector<Real> parameters = {}, optimization::Policy policy = {});
private:
    static Gate make_uncached(std::string_view,std::vector<Integer>,std::vector<Real>,optimization::Policy);
};
} // namespace carrier
