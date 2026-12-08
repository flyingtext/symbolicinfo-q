#include "carrier/dynamics/deferred/front/factor_network_session.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/deferred/middle/lifting/factor_network_compiler.hpp"
#include <cstdlib>
#include <string_view>
namespace carrier {
FactorNetworkMode FactorNetworkOptions::configured_mode() {
    const auto *text = std::getenv("CARRIER_GRANULAR");
    if (!text || std::string_view(text) == "auto")
        return FactorNetworkMode::automatic;
    if (std::string_view(text) == "off")
        return FactorNetworkMode::disabled;
    if (std::string_view(text) == "on")
        return FactorNetworkMode::enabled;
    throw std::invalid_argument("CARRIER_GRANULAR must be auto, off or on");
}
FactorNetworkSession::FactorNetworkSession(FactorNetwork source, FactorNetworkOptions options, RepresentationPolicy policy)
    : source_(std::move(source)), options_(options), policy_(policy) { policy_.optimizations=policy_.optimizations.with_defaults(source_.optimizations()); }
FactorNetworkSession::FactorNetworkSession(FactorNetwork source, FactorNetworkOptions options, RepresentationPolicy policy,
                           std::map<Integer, bool> conditions)
    : source_(std::move(source)), options_(options), policy_(policy), conditions_(std::move(conditions)) { policy_.optimizations=policy_.optimizations.with_defaults(source_.optimizations()); }
FactorNetworkSession &FactorNetworkSession::condition(Integer variable, bool value) {
    if (variable < 0 || source_.boundary().contains(variable))
        throw std::invalid_argument("cannot condition a retained or negative slice variable");
    bool found = false;
    for (const auto &factor : source_.factors())
        found |= std::binary_search(factor.variables().begin(), factor.variables().end(), variable);
    if (!found)
        throw std::invalid_argument("unknown slice variable");
    std::lock_guard lock(mutex_);
    conditions_[std::move(variable)] = value;
    compiled_.reset();
    partial_.clear();
    return *this;
}
FactorNetworkSession FactorNetworkSession::fork() const {
    std::lock_guard lock(mutex_);
    return FactorNetworkSession(source_, options_, policy_, conditions_);
}
FactorNetworkResult FactorNetworkSession::compile(std::size_t scope) {
    if (scope == 0)
        throw std::invalid_argument("partial compilation scope must be positive");
    std::map<Integer, bool> snapshot;
    {
        std::lock_guard lock(mutex_);
        if (auto found = partial_.find(scope); found != partial_.end()) {
            auto result = found->second;
            ++result.report.cache_hits;
            return result;
        }
        snapshot = conditions_;
    }
    auto factors = source_.factors();
    for (auto &factor : factors)
        for (const auto &[v, bit] : snapshot)
            factor = factor.conditioned(v, bit,policy_.optimizations);
    ContractionPlan::Scopes shapes;
    for (const auto &factor : factors)
        shapes.push_back(factor.variables());
    const ContractionPlan::Topology topology(std::move(shapes));
    auto plan = ContractionPlan::preview(topology, source_.boundary(), scope,policy_.optimizations);
    auto fitting_scope = scope;
    while (plan.workspace_bytes() > options_.workspace_bytes) {
        fitting_scope = std::min(fitting_scope, plan.width());
        if (fitting_scope <= 1)
            break;
        plan = ContractionPlan::preview(topology, source_.boundary(), --fitting_scope,policy_.optimizations);
    }
    FactorNetworkResult result;
    result.optimizations=policy_.optimizations;
    result.report.leaves = 1;
    // Only the requested scope and workspace budget constrain partial compilation.
    // There is no fixed scope ceiling or work-count cap.
    if (plan.workspace_bytes() <= options_.workspace_bytes) {
        result.factors = plan.execute(factors, policy_, false);
        result.report.leaf_work = plan.work();
        result.report.width = plan.width();
    } else
        result.factors = std::move(factors);
    {
        std::lock_guard lock(mutex_);
        if (conditions_ == snapshot)
            partial_[scope] = result;
    }
    return result;
}
FactorNetworkResult FactorNetworkSession::compile() {
    std::map<Integer, bool> snapshot;
    {
        std::lock_guard lock(mutex_);
        if (compiled_) {
            auto result = *compiled_;
            ++result.report.cache_hits;
            return result;
        }
        snapshot = conditions_;
    }
    // No session lock crosses parallel contraction; concurrent calls evaluate
    // immutable snapshots and only publish if their conditions are still current.
    auto result = FactorNetworkCompiler::compile(source_, snapshot, options_, policy_);
    {
        std::lock_guard lock(mutex_);
        if (conditions_ == snapshot)
            compiled_ = result;
    }
    return result;
}
FactorNetworkSession &FactorNetworkSession::rollback() {
    std::lock_guard lock(mutex_);
    conditions_.clear();
    compiled_.reset();
    partial_.clear();
    return *this;
}
} // namespace carrier
