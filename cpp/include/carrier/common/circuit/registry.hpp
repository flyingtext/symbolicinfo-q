#pragma once
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
#include "carrier/contraction/deferred/back/slice_binding.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/factor_slice_binding.hpp"
#include <span>
#include <string_view>
namespace carrier { class DiagonalMixerKernel; struct CircuitSliceProgram; }
namespace carrier::circuit {
using Engine = optimization::Engine;
using Semantic = optimization::Semantic;
enum class Stage { front, middle, back };
enum class Direction { none, lowering, lifting };
enum class Payload { boundary_phase, diagonal_mixer, operations, phase, diagonal, tensor, factorized, composite };
enum class Outcome { applied, unmatched, empty, partial, cell_budget, terminal, no_rule, non_improving };
struct Candidate { std::size_t consumed; std::vector<Integer> wires; std::vector<std::size_t> selected = {}; std::string_view family = {}; };
struct Rewrite {
    Outcome outcome=Outcome::unmatched;
    std::optional<CarrierSlice> replacement;
    // Rule-local progress measure, not a universal execution-time estimate.
    Integer before=0, after=0;
    Direction direction=Direction::none;
    std::string_view rule;
};
using Recognize = std::optional<Candidate>(*)(std::span<const QuantumOperation>, const Integer&, optimization::Policy, std::size_t*);
using Transform = Rewrite(*)(const CarrierSlice&, std::size_t);
using Bind = DiagonalSliceBinding(*)(const CarrierSlice&, const std::vector<Integer>&, bool);
using NetworkBind = FactorSliceBinding(*)(const CarrierSlice&, const std::vector<Integer>&, bool, const std::function<Integer()>&);
using Execute = std::shared_ptr<DiagonalMixerKernel>(*)(const CircuitSliceProgram&,std::size_t,bool);
struct Rule {
    std::string_view id, family;
    Engine engine;
    Semantic semantic;
    Stage stage;
    Direction direction;
    Payload input;
    Recognize recognize=nullptr;
    Transform transform=nullptr;
    Bind bind=nullptr;
    NetworkBind network_bind=nullptr;
    Execute execute=nullptr;
};
struct RuleStatistics { std::string_view id; std::size_t attempts=0, applied=0, rejected=0, errors=0; };
class Registry final {
public:
    static std::span<const Rule> rules();
    static std::shared_ptr<DiagonalMixerKernel> execution(const CircuitSliceProgram&,std::size_t,bool);
    static std::vector<RuleStatistics> statistics();
    static std::optional<Candidate> recognize(std::span<const QuantumOperation>, const Integer&, optimization::Policy, std::size_t*, Engine = Engine::representation, Semantic = Semantic::deferred);
    static Rewrite rewrite(const CarrierSlice&, std::size_t cells, Engine = Engine::contraction, Semantic = Semantic::deferred);
    static FactorSliceBinding bind_network(const CarrierSlice&, const std::vector<Integer>&, bool, const std::function<Integer()>&);
    static DiagonalSliceBinding bind(const CarrierSlice&, const std::vector<Integer>&, bool, Engine = Engine::contraction, Semantic = Semantic::deferred);
};
}
