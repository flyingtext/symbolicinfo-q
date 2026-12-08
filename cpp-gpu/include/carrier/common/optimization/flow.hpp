#pragma once
namespace carrier::optimization {
enum class Semantic { dynamics, deferred, distribution, individual };
enum class Engine { dynamics, representation, contraction, sampling };
// Vertical axis: semantic interfaces. Inheritance never says that a sampled
// individual is substitutable for a distribution; each stage is a sibling.
class SemanticAction {
public:
    virtual ~SemanticAction() = default;
    virtual Semantic semantic() const noexcept = 0;
    virtual Engine engine() const noexcept = 0;
};
template<Semantic Stage, Engine Implementation>
class StageAction : public SemanticAction {
public:
    Semantic semantic() const noexcept final { return Stage; }
    Engine engine() const noexcept final { return Implementation; }
};
// Horizontal axis: interchangeable behavior with the same semantic contract.
// Dispatch is at a plan/kernel boundary, never once per numeric cell.
template<Semantic Stage, Engine Implementation, class Request, class Result>
class Strategy : public StageAction<Stage, Implementation> {
public:
    virtual Result execute(Request request) const = 0;
};
}
