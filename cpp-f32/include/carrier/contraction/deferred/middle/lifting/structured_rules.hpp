#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier {
circuit::Rewrite lift_clifford_frame(const CarrierSlice&,std::size_t);
circuit::Rewrite lift_commuting_pauli(const CarrierSlice&,std::size_t);
circuit::Rewrite lift_conjugation_shell(const CarrierSlice&,std::size_t);
circuit::Rewrite lift_conserved_sector(const CarrierSlice&,std::size_t);
}
