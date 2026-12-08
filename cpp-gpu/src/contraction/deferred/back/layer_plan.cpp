#include "carrier/common/execution/progress.hpp"
#include "contraction/deferred/middle/incremental-region-scopes/strategy.hpp"
#include "contraction/deferred/middle/parallel-region-compile/command.hpp"
#include "contraction/deferred/back/boundary-route-cost/strategy.hpp"
#include "carrier/contraction/deferred/back/layer_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
namespace carrier {
namespace {
using Factors = std::vector<AdaptiveFactor>;
std::set<Integer> variables(const Factors &fs) {
    std::set<Integer> result;
    for (const auto &f : fs)
        result.insert(f.variables().begin(), f.variables().end());
    return result;
}
} // namespace
LayerPlan::LayerPlan(FactorGraph graph, std::size_t scope, bool defer_merges, optimization::Policy optimizations) : graph_(std::move(graph)) {
    ProgressScope progress("cpu.layer.prepare");
    if (scope == 0)
        throw std::invalid_argument("layer scope must be positive");
    if (FactorNetworkOptions::configured_mode() == FactorNetworkMode::disabled || graph_.layers_.empty())
        return;
    // FactorGraph transports sparse/Walsh tensors. The representation flags
    // disable optional trials, not DDs required by mixed-basis multiplication.
    // Export transactionally without an unbounded computational-basis expansion.
    auto graph_message = [&](Factors candidate, const Factors& source) {
        const auto diagrams = std::count_if(candidate.begin(), candidate.end(),
            [](const auto& f) { return f.backend() == TensorBackend::dd; });
        if (!diagrams) return candidate;
        // Bound total conversion work per region, independent of register width.
        const std::size_t budget = 4096 / static_cast<std::size_t>(diagrams);
        try {
            for (auto& factor : candidate)
                if (const auto* dd = std::get_if<DecisionDiagram>(factor.value_.get()))
                    factor = AdaptiveFactor(dd->with_optimizations(optimizations).walsh(budget), optimizations);
        } catch (const ConversionLimit&) {
            // Keep the complete original region, including its internal axes.
            // Other regions can still contract and the layer boundaries survive.
            return source;
        }
        return candidate;
    };
    std::vector<Factors> groups;
    for (const auto &ids : graph_.layers_) {
        Factors group;
        for (auto id : ids)
            group.emplace_back(graph_.factors_.at(id),optimizations);
        groups.push_back(std::move(group));
    }
    std::set<std::size_t> assigned;
    for (const auto &ids : graph_.layers_)
        assigned.insert(ids.begin(), ids.end());
    Factors observations;
    for (std::size_t i = 0; i < graph_.factors_.size(); ++i)
        if (!assigned.contains(i))
            observations.emplace_back(graph_.factors_[i],optimizations);
    if (!observations.empty())
        groups.push_back(std::move(observations));
    if (groups.empty())
        return;
    // Query pins are deliberately absent: compiled layer messages are shared by all keys.
    const std::set<Integer> outputs(graph_.outputs_.begin(), graph_.outputs_.end());
    stats_.layers = groups.size();
    const auto& scope_strategy=optimization::region_scopes(optimizations);
    std::vector<std::set<Integer>> scopes;
    std::map<Integer, std::size_t> incidence;
    auto rebuild = [&] {
        scopes.clear();
        incidence.clear();
        for (const auto &group : groups) {
            scopes.push_back(variables(group));
            for (const auto &v : scopes.back())
                ++incidence[v];
        }
    };
    auto external = [&](std::size_t first, std::size_t last) {
        std::map<Integer, std::size_t> local;
        for (auto i = first; i < last; ++i)
            for (const auto &v : scopes[i])
                ++local[v];
        std::set<Integer> retained;
        for (const auto &[v, count] : local)
            if (outputs.contains(v) || incidence.at(v) > count)
                retained.insert(v);
        return retained;
    };
    if (defer_merges) {
        rebuild();
        for (std::size_t i = 0; i < groups.size(); ++i)
            sessions_.push_back(std::make_shared<FactorNetworkSession>(FactorNetwork(groups[i], external(i, i + 1),optimizations),
                                                               FactorNetworkOptions{},
                                                               RepresentationPolicy{false, false, 0, 4, optimizations}));
        ProgressScope regions("cpu.layer.compile_regions",groups.size());
        std::vector<FactorNetworkResult> messages(groups.size());
        optimization::region_compile(optimizations).execute({groups.size(),
                           [&](std::size_t i) { messages[i] = sessions_[i]->compile(scope);
                               messages[i].factors = graph_message(std::move(messages[i].factors), groups[i]); regions.completed(); }});
        graph_.factors_.clear();
        graph_.gathers_.clear();
        graph_.layers_.clear();
        for (std::size_t i = 0; i < groups.size(); ++i) {
            stats_.eliminated += variables(groups[i]).size() - variables(messages[i].factors).size();
            graph_.layers_.emplace_back();
            for (const auto &f : messages[i].factors) {
                graph_.layers_.back().push_back(graph_.factors_.size());
                if (const auto *raw = std::get_if<Factor>(f.value_.get()))
                    graph_.factors_.push_back(*raw);
                else if (const auto *spectrum = std::get_if<WalshSpectrum>(f.value_.get()))
                    graph_.factors_.push_back(Factor{f.variables(), {}, spectrum->coefficients()});
                else
                    throw std::logic_error("unexpected DD in partial layer compilation");
                stats_.message_units += f.units();
            }
        }
        stats_.compiled_carriers = stats_.layers;
        stats_.carriers = stats_.layers;
        stats_.regions = stats_.layers;
        return;
    }
    const RepresentationPolicy policy{false, false, 0, 4, optimizations};
    struct Message {
        Factors factors;
        std::shared_ptr<FactorNetworkSession> session;
        std::size_t removed = 0;
    };
    auto compile = [&](const Factors &factors, const std::set<Integer> &retained, bool own_carrier) {
        ContractionPlan::Scopes shapes;
        for (const auto &f : factors)
            shapes.push_back(f.variables());
        const auto plan = ContractionPlan::preview(shapes, retained, scope,optimizations);
        std::set<Integer> boundary;
        for (const auto &shape : plan.output_scopes())
            boundary.insert(shape.begin(), shape.end());
        // Uncontracted internal axes become exposed boundary axes, not fixed values.
        // This bounds work without ever materializing a whole-register tensor.
        FactorNetworkOptions options;
        options.mode = FactorNetworkMode::disabled;
        std::shared_ptr<FactorNetworkSession> session;
        if (own_carrier)
            session = std::make_shared<FactorNetworkSession>(FactorNetwork(factors, boundary,policy.optimizations), options, policy);
        FactorNetworkResult result;
    result.optimizations=optimizations;
        result.factors = graph_message(plan.execute(factors, policy, false), factors);
        result.report.leaves = 1;
        result.report.leaf_work = plan.work();
        result.report.width = plan.width();
        if (session)
            session->compiled_ = result;
        const auto removed = variables(factors).size() - variables(result.factors).size();
        return Message{std::move(result.factors), std::move(session), removed};
    };
    rebuild();
    std::vector<Message> messages(groups.size());
    optimization::region_compile(optimizations).execute({groups.size(),
                       [&](std::size_t i) { messages[i] = compile(groups[i], external(i, i + 1), true); }});
    for (std::size_t i = 0; i < groups.size(); ++i) {
        groups[i] = std::move(messages[i].factors);
        sessions_.push_back(std::move(messages[i].session));
        stats_.eliminated += messages[i].removed;
    }
    rebuild();
    // Adjacent pairs only. Each accepted merge removes internal axes; the
    // number of live regions strictly decreases, so compilation terminates.
    for (;;) {
        std::vector<Factors> next;
        std::vector<std::set<Integer>> next_scopes;
        bool changed = false;
        struct Merge {std::size_t first;Factors pair;std::set<Integer> retained;};
        std::vector<Merge> jobs;
        std::vector<std::optional<std::size_t>> selected(groups.size());
        for(std::size_t i=0;i<groups.size();) {
            bool accepted=false;
            if(i+1<groups.size()) {
                Factors pair=groups[i];pair.insert(pair.end(),groups[i+1].begin(),groups[i+1].end());
                auto retained=external(i,i+2);ContractionPlan::Scopes shapes;
                for(const auto& f:pair)shapes.push_back(f.variables());
                const auto preview=ContractionPlan::preview(shapes,retained,scope,optimizations);
                std::set<Integer> remaining;
                for(const auto& shape:preview.output_scopes())remaining.insert(shape.begin(),shape.end());
                if(remaining.size()<variables(pair).size()&&preview.workspace_bytes()<=FactorNetworkOptions{}.workspace_bytes) {
                    selected[i]=jobs.size();jobs.push_back({i,std::move(pair),std::move(retained)});accepted=true;
                }
            }
            i+=accepted?2:1;
        }
        std::vector<Message> merged(jobs.size());
        optimization::region_compile(optimizations).execute({jobs.size(),[&](std::size_t i){merged[i]=compile(jobs[i].pair,jobs[i].retained,false);}});
        for(std::size_t i=0;i<groups.size();) {
            if(selected[i] && merged[*selected[i]].removed) {
                auto& message=merged[*selected[i]];
                auto scope_next=variables(message.factors);
                scope_strategy.replace(incidence,scopes[i],scopes[i+1],scope_next);
                next_scopes.push_back(std::move(scope_next));next.push_back(std::move(message.factors));
                stats_.eliminated+=message.removed;++stats_.merges;i+=2;changed=true;
            }else {next_scopes.push_back(std::move(scopes[i]));next.push_back(std::move(groups[i++]));}
        }
        groups = std::move(next);scopes=std::move(next_scopes);
        if(scope_strategy.rebuild_after_merge()) rebuild();
        if (!changed)
            break;
    }
    stats_.compiled_carriers = stats_.layers;
    stats_.carriers = stats_.layers;
    stats_.regions = groups.size();
    graph_.factors_.clear();
    graph_.layers_.clear();
    graph_.gathers_.clear();
    for (const auto &group : groups) {
        graph_.layers_.emplace_back();
        for (const auto &f : group) {
            graph_.layers_.back().push_back(graph_.factors_.size());
            if (const auto *raw = std::get_if<Factor>(f.value_.get()))
                graph_.factors_.push_back(*raw);
            else if (const auto *spectrum = std::get_if<WalshSpectrum>(f.value_.get()))
                graph_.factors_.push_back(Factor{f.variables(), {}, spectrum->coefficients()});
            else
                throw std::logic_error("unexpected DD in exact layer preparation");
            stats_.message_units += f.units();
        }
    }
}
std::tuple<std::size_t, Integer, Integer> LayerPlan::score(const FactorGraph &graph,optimization::Policy optimizations) {
    return optimization::boundary_route_score(graph,optimizations);
}
} // namespace carrier
