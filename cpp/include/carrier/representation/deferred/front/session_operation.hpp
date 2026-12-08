#pragma once
#include "carrier/dynamics/dynamics/front/dynamics_engine.hpp"
#include "carrier/sampling/deferred/back/sampling_engine.hpp"

namespace carrier {
struct LayerBoundary {};
struct DeferredCX {Integer control,target;};
struct Evolve { Integer cycles; bool iterate = false; };
struct WritePhase { Real phase; };
struct SetRegister { Number value; };
struct AddRegister { Number value; };
struct SetValue { Integer key; Number value; };
struct UpdateValues { CarrierMap::Items values; };
struct EraseValue { Integer key; };
struct ClearValues {};
struct SetBase { std::optional<Number> value; };
struct ClearOperations {};
struct IndexValues { bool enabled; };
struct CloseDynamics { CloseOptions options; };
// Coefficient is evaluated at this point in the dynamics timeline, at compile time.
struct PhaseModulation { Predicate where; Real multiplier; };
struct PhaseGate { Integer target; Real multiplier, offset; };
using SessionOperation = std::variant<Evolve, WritePhase, SetRegister, AddRegister,
    Operation, SetValue, UpdateValues, EraseValue, ClearValues, SetBase,
    ClearOperations, IndexValues, CloseDynamics, PhaseModulation, ObservationRequest, Gate, QuantumFilter, PhaseGate,
    PhasePolynomial, WalshDiagonal, LayerBoundary, DeferredCX, ControlledGate>;
} // namespace carrier
