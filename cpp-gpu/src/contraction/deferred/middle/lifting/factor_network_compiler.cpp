#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/contraction/deferred/middle/lifting/factor_network_compiler.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/numeric/binary_scale.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/deferred/middle/equivalence_reducer.hpp"
#include "carrier/contraction/deferred/middle/functional_reducer.hpp"
#include "carrier/contraction/deferred/middle/support_reducer.hpp"
#include "carrier/dynamics/deferred/front/factor_network_session.hpp"
#include <array>
namespace carrier {
namespace {
ContractionPlan plan_for(const std::vector<AdaptiveFactor> &factors, const std::set<Integer> &boundary,const RepresentationPolicy& policy) {
    ContractionPlan::Scopes shapes;
    for (const auto &f : factors)
        shapes.push_back(f.variables());
    return ContractionPlan::compile(shapes, boundary,policy.optimizations);
}
bool zero(const std::vector<AdaptiveFactor> &factors) {
    return std::any_of(factors.begin(), factors.end(), [](const auto &f) { return f.zero(); });
}
AdaptiveFactor product(const std::vector<AdaptiveFactor> &factors, const RepresentationPolicy &policy) {
    AdaptiveFactor result(Factor{{}, {{0, 1}}},policy.optimizations);
    for (const auto &f : factors)
        result = result.multiplied(f, policy);
    return result;
}
void accumulate(FactorNetworkReport &a, const FactorNetworkReport &b) {
    a.regions += b.regions;
    a.max_boundary = std::max(a.max_boundary, b.max_boundary);
    a.message_units += b.message_units;
    a.leaf_work += b.leaf_work;
    a.assignments += b.assignments;
    a.evaluated_nodes += b.evaluated_nodes;
    a.width = std::max(a.width, b.width);
    a.cuts = std::max(a.cuts, b.cuts);
    a.carriers += b.carriers;
    a.splits += b.splits;
    a.shared_children += b.shared_children;
    a.zero_children += b.zero_children;
    a.leaves += b.leaves;
    a.walsh_factors += b.walsh_factors;
    a.dd_factors += b.dd_factors;
    a.depth = std::max(a.depth, b.depth);
}
} // namespace
bool FactorNetworkCompiler::eligible(const std::vector<AdaptiveFactor> &factors, FactorNetworkMode mode) {
    if (mode == FactorNetworkMode::disabled)
        return false;
    if (mode == FactorNetworkMode::enabled)
        return true;
    // Cheap rejection keeps small gate networks on their existing numeric executor.
    return std::any_of(factors.begin(), factors.end(),
                       [](const auto &f) { return f.units() >= 64 && f.variables().size() >= 6; });
}
std::optional<FactorNetworkResult> FactorNetworkCompiler::regions(const std::vector<AdaptiveFactor> &factors,
                                                    const std::set<Integer> &boundary, FactorNetworkOptions options,
                                                    const RepresentationPolicy &policy, const Leaf &leaf,
                                                    std::size_t depth) {
    if (options.mode == FactorNetworkMode::disabled || depth >= options.max_depth ||
        factors.size() <= options.target_factors || factors.size() < 4)
        return {};
    const auto parent = plan_for(factors, boundary,policy);
    // A subtree of the elimination graph gives a region whose exposed axes are
    // its separator, not a list of assignments to that separator.
    std::vector<Integer> descendants;
    std::vector<std::size_t> counts;
    for (std::size_t i = 0; i < factors.size(); ++i) {
        descendants.push_back(Integer(1) << i);
        counts.push_back(1);
    }
    struct Choice {
        Integer mask;
        std::size_t balance;
    };
    std::vector<Choice> choices;
    for (const auto &step : parent.steps_) {
        Integer mask = 0;
        std::size_t count = 0;
        for (auto input : step.inputs) {
            mask |= descendants[input];
            count += counts[input];
        }
        descendants.push_back(mask);
        counts.push_back(count);
        if (count >= factors.size() / 8 && count > 1 && count + 1 < factors.size())
            choices.push_back({std::move(mask), std::max(count, factors.size() - count)});
    }
    std::stable_sort(choices.begin(), choices.end(),
                     [](const auto &a, const auto &b) { return a.balance < b.balance; });
    struct Partition {
        std::array<std::vector<AdaptiveFactor>, 2> groups;
        std::array<std::set<Integer>, 2> boundaries;
        std::size_t child_budget = 0;
        Integer cost = 0;
    };
    std::optional<Partition> best;
    for (std::size_t choice = 0; choice < std::min(choices.size(), std::size_t(8)); ++choice) {
        Partition candidate;
        std::array<std::set<Integer>, 2> variables;
        for (std::size_t i = 0; i < factors.size(); ++i) {
            const unsigned side = optimization::NumericBitOperations(policy.optimizations).test(choices[choice].mask, i) ? 0 : 1;
            candidate.groups[side].push_back(factors[i]);
            variables[side].insert(factors[i].variables().begin(), factors[i].variables().end());
        }
        std::set<Integer> shared;
        std::set_intersection(variables[0].begin(), variables[0].end(), variables[1].begin(),
                              variables[1].end(), std::inserter(shared, shared.end()));
        Integer message_bytes = 0;
        for (unsigned side = 0; side < 2; ++side) {
            candidate.boundaries[side] = shared;
            std::set_intersection(
                variables[side].begin(), variables[side].end(), boundary.begin(), boundary.end(),
                std::inserter(candidate.boundaries[side], candidate.boundaries[side].end()));
            message_bytes += (Integer(1) << candidate.boundaries[side].size()) *
                             (2 * sizeof(Number) + 2 * sizeof(Integer) + 64);
        }
        if (candidate.boundaries[0].size() > options.max_boundary ||
            candidate.boundaries[1].size() > options.max_boundary ||
            message_bytes >= options.workspace_bytes / 2)
            continue;
        candidate.child_budget = (options.workspace_bytes - message_bytes.convert_to<std::size_t>()) / 2;
        if (candidate.child_budget < 1024)
            continue;
        const auto a = plan_for(candidate.groups[0], candidate.boundaries[0],policy),
                   b = plan_for(candidate.groups[1], candidate.boundaries[1],policy);
        // Don't replace one flat enumeration by two enumerations of the same separator.
        if (a.width() > options.max_scope || b.width() > options.max_scope ||
            a.workspace_bytes() > candidate.child_budget || b.workspace_bytes() > candidate.child_budget)
            continue;
        ContractionPlan::Scopes messages;
        messages.emplace_back(candidate.boundaries[0].begin(), candidate.boundaries[0].end());
        messages.emplace_back(candidate.boundaries[1].begin(), candidate.boundaries[1].end());
        const auto join = ContractionPlan::compile(messages, boundary,policy.optimizations);
        if (join.workspace_bytes() + message_bytes > options.workspace_bytes ||
            join.width() > options.max_scope)
            continue;
        candidate.cost = a.work() + b.work() + join.work();
        if (options.mode == FactorNetworkMode::automatic && candidate.cost > parent.work() * 2)
            continue;
        if (!best || candidate.cost < best->cost)
            best = std::move(candidate);
    }
    if (!best)
        return {};
    std::array<FactorNetworkResult, 2> messages;
    auto child_options = options;
    child_options.workspace_bytes = best->child_budget;
    child_options.memo_units = options.memo_units / 2;
    auto work = [&](std::size_t side) {
        FactorNetworkSession child(FactorNetwork(std::move(best->groups[side]), best->boundaries[side],policy.optimizations), child_options,
                           policy);
        bool accepted = false;
        child.compiled_ = run(child.source_.factors(), child.source_.boundary(), child_options, policy, leaf,
                              depth + 1, false, accepted);
        messages[side] = *child.compiled_;
    };
    Parallel::for_each(2, 1, work,policy.optimizations);
    std::vector<AdaptiveFactor> combined = messages[0].factors;
    combined.insert(combined.end(), messages[1].factors.begin(), messages[1].factors.end());
    // The parent contracts symbolic boundary tensors; separator assignments are
    // never generated as independent jobs or sampled by either child.
    auto join_options = options;
    join_options.mode = FactorNetworkMode::disabled;
    bool accepted = false;
    auto result = run(std::move(combined), boundary, join_options, policy, leaf, depth, false, accepted);
    result.exponent += messages[0].exponent + messages[1].exponent;
    ++result.report.regions;
    ++result.report.splits;
    for (unsigned side = 0; side < 2; ++side) {
        accumulate(result.report, messages[side].report);
        result.report.max_boundary = std::max(result.report.max_boundary, best->boundaries[side].size());
        for (const auto &f : messages[side].factors)
            result.report.message_units += f.units();
    }
    return result;
}
std::vector<AdaptiveFactor> FactorNetworkCompiler::refine(std::vector<AdaptiveFactor> factors,
                                                  const std::set<Integer> &boundary,
                                                  const RepresentationPolicy &policy) {
    // Re-run exact support/equality/functional propagation after fixing a separator.
    // Conversion is bounded; opaque large DDs retain their compressed representation.
    std::vector<Factor> raw;
    std::size_t remaining = 65536;
    for (const auto &f : factors) {
        if (f.units() > remaining)
            return factors;
        if (const auto *sparse = std::get_if<Factor>(f.value_.get()))
            raw.push_back(*sparse);
        else if (const auto *walsh = std::get_if<WalshSpectrum>(f.value_.get()))
            raw.push_back(Factor{f.variables(), {}, walsh->coefficients()});
        else {
            if (f.variables().size() > 12 || (std::size_t(1) << f.variables().size()) > remaining)
                return factors;
            try {
                raw.push_back(std::get<DecisionDiagram>(*f.value_).sparse(remaining,policy.optimizations));
            } catch (const ConversionLimit &) {
                return factors;
            }
        }
        const auto units = raw.back().spectrum ? raw.back().spectrum->size() : raw.back().entries.size();
        if (units > remaining)
            return factors;
        remaining -= units;
    }
    auto complexity = [](const std::vector<Factor> &fs) {
        std::size_t axes = 0, units = 0;
        for (const auto &f : fs) {
            axes += f.variables.size();
            units += f.spectrum ? f.spectrum->size() : f.entries.size();
        }
        return std::tuple{axes, units, fs.size()};
    };
    for (;;) {
        const auto before = complexity(raw);
        auto next = SupportReducer::reduce(
            FunctionalReducer::reduce(EquivalenceReducer::reduce(raw, boundary, policy.optimizations), boundary, policy.optimizations), policy.optimizations);
        const bool same =
            next.size() == raw.size() &&
            std::equal(next.begin(), next.end(), raw.begin(), [](const Factor &a, const Factor &b) {
                return a.variables == b.variables && a.entries == b.entries && a.spectrum == b.spectrum;
            });
        raw = std::move(next);
        if (same || complexity(raw) >= before)
            break;
    }
    factors.clear();
    for (const auto &f : raw)
        factors.push_back(AdaptiveFactor(f,policy.optimizations).optimized(policy));
    return ContractionPlan::refine(std::move(factors),boundary,policy);
}
bool FactorNetworkCompiler::equivalent(const std::vector<AdaptiveFactor> &a, const std::vector<AdaptiveFactor> &b) {
    if (a.size() != b.size())
        return false;
    std::size_t remaining = 4096;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].value_ == b[i].value_)
            continue;
        if (a[i].variables() != b[i].variables() || a[i].variables().size() > 12)
            return false;
        const auto cells = std::size_t(1) << a[i].variables().size();
        if (cells > remaining)
            return false;
        remaining -= cells;
        for (std::size_t k = 0; k < cells; ++k)
            if (a[i].at(Integer(k)) != b[i].at(Integer(k)))
                return false;
    }
    return true;
}
std::optional<FactorNetworkResult> FactorNetworkCompiler::attempt(const std::vector<AdaptiveFactor> &factors,
                                                    const std::set<Integer> &boundary, FactorNetworkOptions options,
                                                    RepresentationPolicy policy, Leaf leaf) {
    if (options.max_depth > 16)
        throw std::invalid_argument("granular recursion depth exceeds 16");
    if (!eligible(factors, options.mode) || !options.max_depth || !options.workspace_bytes)
        return {};
    bool accepted = false;
    auto result = run(factors, boundary, options, policy, leaf, 0, true, accepted);
    if (!accepted)
        return {};
    return result;
}
FactorNetworkResult FactorNetworkCompiler::compile(const FactorNetwork &source, const std::map<Integer, bool> &conditions,
                                     FactorNetworkOptions options, RepresentationPolicy policy, Leaf leaf) {
    if (!options.workspace_bytes || options.max_depth > 16)
        throw std::invalid_argument("invalid granular workspace or recursion depth");
    policy.optimizations=policy.optimizations.with_defaults(source.optimizations());
    auto factors = source.factors();
    for (auto &f : factors)
        for (const auto &[v, bit] : conditions)
            f = f.conditioned(v, bit,policy.optimizations);
    for (auto &f : factors)
        f = f.optimized(policy);
    bool accepted = false;
    return run(std::move(factors), source.boundary(), options, policy, leaf, 0, false, accepted);
}
FactorNetworkResult FactorNetworkCompiler::run(std::vector<AdaptiveFactor> factors, const std::set<Integer> &boundary,
                                 FactorNetworkOptions options, const RepresentationPolicy &policy, const Leaf &leaf,
                                 std::size_t depth, bool trial, bool &accepted) {
    if (options.workspace_bytes < 1024)
        throw std::length_error("granular leaf workspace below minimum");
    for(auto& factor:factors)factor=factor.with_optimizations(policy.optimizations);
    FactorNetworkResult result;
    result.optimizations=policy.optimizations;
    result.report.depth = depth;
    result.report.workspace_budget = options.workspace_bytes;
    for (const auto &f : factors) {
        result.report.walsh_factors += f.backend() == TensorBackend::walsh;
        result.report.dd_factors += f.backend() == TensorBackend::dd;
    }
    if (zero(factors)) {
        result.factors = {AdaptiveFactor(Factor{{}, {}},policy.optimizations)};
        result.report.zero_children = 1;
        accepted = true;
        return result;
    }
    if (auto partition = regions(factors, boundary, options, policy, leaf, depth)) {
        accepted = true;
        return *partition;
    }
    const auto plan = plan_for(factors, boundary,policy);
    std::optional<Integer> cut;
    if (options.mode != FactorNetworkMode::disabled && depth < options.max_depth &&
        (options.force_conditioning ||
         (options.mode == FactorNetworkMode::enabled && plan.work() >= options.min_work &&
          (plan.width() > options.max_scope || plan.workspace_bytes() > options.workspace_bytes)))) {
        // Prefer a separator touching a large conditional representation.
        std::size_t best = 0;
        for (const auto &v : plan.largest_scope())
            if (!boundary.contains(v)) {
                std::size_t score = 0;
                for (const auto &f : factors)
                    if (std::binary_search(f.variables().begin(), f.variables().end(), v))
                        score += std::min(f.units(), std::size_t(4096));
                if (!cut || score > best) {
                    cut = v;
                    best = score;
                }
            }
    }
    std::array<std::vector<AdaptiveFactor>, 2> branches;
    bool shared = false, split = false;
    // Reserve bounded retained-boundary storage before dividing workspace among children.
    const Integer boundary_bytes =
        (Integer(1) << boundary.size()) * (sizeof(Number) + sizeof(Integer) + 32) * 4;
    std::size_t child_budget = 0;
    if (cut && boundary_bytes < options.workspace_bytes / 2) {
        child_budget = (options.workspace_bytes - boundary_bytes.convert_to<std::size_t>()) / 2;
        if (child_budget >= 1024) {
            for (unsigned bit = 0; bit < 2; ++bit) {
                branches[bit].reserve(factors.size());
                for (const auto &f : factors)
                    branches[bit].push_back(f.conditioned(*cut, bit,policy.optimizations).optimized(policy));
            }
            for (auto &branch : branches)
                branch = refine(std::move(branch), boundary, policy);
            shared = equivalent(branches[0], branches[1]);
            split = options.force_conditioning || shared || zero(branches[0]) || zero(branches[1]);
            if (!split) {
                const auto a = plan_for(branches[0], boundary,policy), b = plan_for(branches[1], boundary,policy);
                split = (a.work() + b.work()) * 4 < plan.work() * 3;
            }
        }
    }
    if (split) {
        accepted = true;
        result.report.splits = 1;
        std::array<FactorNetworkResult, 2> children;
        auto child_options = options;
        child_options.workspace_bytes = child_budget;
        child_options.memo_units = options.memo_units / 2;
        auto work = [&](std::size_t bit) {
            FactorNetworkSession child(FactorNetwork(std::move(branches[bit]), boundary,policy.optimizations), child_options, policy);
            bool used = false;
            child.compiled_ = run(child.source_.factors(), boundary, child.options_, child.policy_, leaf,
                                  depth + 1, false, used);
            children[bit] = *child.compiled_;
        };
        if (shared) {
            work(0);
            children[1] = children[0];
            ++result.report.shared_children;
        } else
            Parallel::for_each(2, 1, work,policy.optimizations);
        accumulate(result.report, children[0].report);
        if (!shared)
            accumulate(result.report, children[1].report);

        // Coherent sum, never a sum of independently squared child amplitudes.
        std::array<AdaptiveFactor, 2> values{product(children[0].factors, policy),
                                             product(children[1].factors, policy)};
        result.exponent = values[0].zero()   ? children[1].exponent
                          : values[1].zero() ? children[0].exponent
                                             : std::max(children[0].exponent, children[1].exponent);
        for (unsigned bit = 0; bit < 2; ++bit) {
            if (values[bit].zero())
                continue;
            const auto shift = result.exponent - children[bit].exponent;
            if (shift > std::numeric_limits<int>::max())
                throw std::overflow_error("slice exponent difference out of range");
            if (shift) {
                if (!values[bit].variables().empty())
                    throw std::logic_error("scaled leaf must be scalar");
                values[bit] =
                    AdaptiveFactor(Factor{{}, {{0, BinaryScale::apply(values[bit].at(0), int(shift))}}},policy.optimizations);
            }
        }
        result.factors = {values[0].added(values[1],policy.optimizations).optimized(policy)};
        return result;
    }
    if (trial)
        return result;
    ++result.report.leaves;
    result.report.leaf_work = plan.work();
    result.report.width = plan.width();
    if (leaf) {
        auto output = leaf(factors, boundary, options.workspace_bytes);
        result.factors = std::move(output.factors);
        for(auto& factor:result.factors)factor=factor.with_optimizations(policy.optimizations);
        result.exponent = output.exponent;
        return result;
    }
    bool numeric = true;
    for (const auto &f : factors)
        if (f.variables().size() > 3 && f.backend() != TensorBackend::sparse &&
            Integer(f.units()) * 8 < (Integer(1) << f.variables().size()))
            numeric = false;
    if (boundary.empty() && numeric) {
        ContractionPlan::FloatSession numeric(policy.optimizations);
        ContractionPlan::FloatStats stats;
        std::int64_t exponent = 0;
        if (auto value = ContractionPlan::floating_sum(factors, std::min(options.max_scope, std::size_t(24)),
                                                       options.workspace_bytes, &stats, &numeric, nullptr,
                                                       false, &exponent)) {
            result.factors = {AdaptiveFactor(Factor{{}, {{0, *value}}},policy.optimizations)};
            result.exponent = exponent;
            result.report.assignments = stats.evaluated_assignments;
            result.report.evaluated_nodes = stats.evaluated_nodes;
            result.report.width = stats.width;
            result.report.cuts = stats.cuts;
            return result;
        }
    }
    if (plan.width() <= options.max_scope && plan.workspace_bytes() <= options.workspace_bytes)
        result.factors = plan.execute(factors, policy);
    else {
        auto output =
            ContractionPlan::sliced(factors, policy, boundary, options.max_scope, options.memo_units,
                                    Integer(options.workspace_bytes), nullptr, false);
        if (!output)
            throw std::length_error("granular leaf exceeds contraction workspace");
        result.factors = std::move(*output);
    }
    return result;
}
} // namespace carrier
