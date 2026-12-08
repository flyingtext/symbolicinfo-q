#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <array>
#include <span>
namespace carrier::structure {
enum class Clifford { none, x, y, z, h, s, sdg, cx, cz, swap };
struct Pauli { Integer x=0,z=0; Number a=0,b=0; };
using Matrix2=std::array<Number,4>;
Matrix2 multiply(const Matrix2&,const Matrix2&);
Number imaginary_power(unsigned);
unsigned parity(Integer);
unsigned weight_mod4(Integer);
Clifford clifford(const Gate&);
bool inverse_pair(const Gate&,const Gate&);
std::size_t conjugation_depth(std::span<const QuantumOperation>);
std::optional<Pauli> pauli(const Gate&);
bool commutes(const Pauli&,const Pauli&);
void conjugate_pauli(Clifford,const std::vector<Integer>&,Integer&,Integer&,unsigned& phase,bool inverse=false);
bool conserves(const Gate&,bool number);
struct ControlRun { Integer control; std::size_t count; };
std::optional<ControlRun> control_run(std::span<const QuantumOperation>);
bool controlled_on(const Gate&,const Integer&);
}
