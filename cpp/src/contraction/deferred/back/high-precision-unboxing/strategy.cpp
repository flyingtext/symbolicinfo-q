#include "contraction/deferred/back/flat-cells-workspace-reuse/proxy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/contraction/deferred/back/dense-address-projection/strategy.hpp"
#include "contraction/deferred/back/high-precision-unboxing/strategy.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <bit>
#include <boost/math/special_functions/fpclassify.hpp>
namespace carrier {
namespace {
template <class T> struct DenseScratch {
    std::vector<T> input, output;
    std::vector<std::shared_ptr<const void>> sources;
};
} // namespace
std::optional<AdaptiveFactor> DenseContraction::apply_impl(const std::vector<AdaptiveFactor> &inputs,
                                                      const Integer &eliminated,
                                                      const RepresentationPolicy &policy,
                                                      std::size_t max_axes,bool unbox,Stats* stats) {
    const optimization::NumberProduct product(policy.optimizations);
    if(stats)*stats={};
    std::vector<Integer> scope;
    for (const auto &input : inputs)
        scope = tensor_detail::joined(scope, input.variables());
    if (scope.empty() || scope.size() > max_axes || scope.size() >= std::numeric_limits<std::size_t>::digits)
        return {};
    auto found = std::lower_bound(scope.begin(), scope.end(), eliminated);
    if (found == scope.end() || *found != eliminated)
        return {};
    if (inputs.size() < 2)
        return {};
    std::size_t cells = 0;
    for (const auto &input : inputs) {
        const auto dimension = std::size_t(1) << input.variables().size();
        // Extremely sparse constraints are better handled by sparse joins.
        if (input.units() < dimension / 2)
            return {};
        cells += dimension;
    }
    const auto dimension = std::size_t(1) << scope.size();
    if (cells > 65536 || dimension * inputs.size() > 65536)
        return {};
    struct Workspace {
        std::vector<Number> inputs, output;
        std::vector<std::vector<Integer>> shapes;
        std::vector<Integer> domain;
        std::vector<std::shared_ptr<const AdaptiveFactor::Storage>> previous;
        std::vector<std::vector<std::size_t>> positions;
        std::vector<std::size_t> offsets;
        optimization::AddressPlan projection;
    };
    optimization::WorkspaceLease<Workspace> lease(policy.optimizations);
    auto& workspace=lease.get();
    bool topology = workspace.domain == scope && workspace.shapes.size() == inputs.size();
    if (topology)
        for (std::size_t i = 0; i < inputs.size(); ++i)
            topology &= workspace.shapes[i] == inputs[i].variables();
    if (!topology) {
        workspace.previous.assign(inputs.size(), {});
        workspace.shapes.clear();
        for (const auto &input : inputs)
            workspace.shapes.push_back(input.variables());
        workspace.domain = scope;
    }
    workspace.inputs.resize(cells);
    workspace.output.assign(dimension / 2, Number(0));
    workspace.positions.resize(inputs.size());
    workspace.offsets.resize(inputs.size());
    std::size_t offset = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        workspace.offsets[i] = offset;
        auto &positions = workspace.positions[i];
        if (!topology) {
            positions.clear();
            for (const auto &v : inputs[i].variables())
                positions.push_back(std::lower_bound(scope.begin(), scope.end(), v) - scope.begin());
        }
        const auto size = std::size_t(1) << positions.size();
        if (!unbox || workspace.previous[i] != inputs[i].value_) {
            if(stats)stats->input_reads+=size;
            workspace.previous[i].reset(); // Invalid even if extraction throws.
            const auto selected=inputs[i].with_optimizations(policy.optimizations);
            for (std::size_t key = 0; key < size; ++key)
                workspace.inputs[offset + key] = selected.at(Integer(key));
            workspace.previous[i] = inputs[i].value_;
        }
        offset += size;
    }
    const bool indexed=dimension>=32 && policy.optimizations.enabled("0041");
    if(!topology || workspace.projection.indexed!=indexed)
        workspace.projection=optimization::projection_strategy(policy.optimizations).execute({scope.size(),workspace.positions,32});
    const auto erased = static_cast<std::size_t>(found - scope.begin());
    // Unbox homogeneous tensors once. Mixed numeric types keep the generic
    // Number path, including exact integer promotion and equality semantics.
    const auto kind = workspace.inputs.front().value().index();
    const bool homogeneous =
        unbox && dimension >= 16 && std::all_of(workspace.inputs.begin(), workspace.inputs.end(),
                                       [&](const auto &value) { return value.value().index() == kind; });
    auto typed = [&]<class T, std::size_t Arity>() {
        if(stats)stats->typed=true;
        const auto arity = Arity ? Arity : inputs.size();
        optimization::WorkspaceLease<DenseScratch<T>> scratch_lease(policy.optimizations);
        auto& scratch=scratch_lease.get();
        // Assignment also preserves cpp_int limb capacity across queries.
        scratch.input.resize(cells);
        if(!topology || scratch.sources.size()!=inputs.size())scratch.sources.assign(inputs.size(),{});
        for(std::size_t i=0;i<inputs.size();++i)if(scratch.sources[i]!=inputs[i].value_) {
            scratch.sources[i].reset();
            const auto offset=workspace.offsets[i],size=std::size_t(1)<<workspace.positions[i].size();
            if(stats)stats->unboxed_values+=size;
            for(std::size_t j=0;j<size;++j)scratch.input[offset+j]=std::get<T>(workspace.inputs[offset+j].value());
            scratch.sources[i]=inputs[i].value_;
        }
        scratch.output.assign(dimension / 2, T{});
        auto zero = [](const T &value) {
            if constexpr (std::is_same_v<T, Complex>)
                return value.real == 0 && value.imag == 0;
            else
                return value == 0;
        };
        auto one = [](const T &value) {
            if constexpr (std::is_same_v<T, Complex>)
                return value.real == 1 && value.imag == 0;
            else
                return value == 1;
        };
        auto finite = [](const T &value) {
            if constexpr (std::is_same_v<T, Complex>) {
                if (!boost::math::isfinite(value.real) || !boost::math::isfinite(value.imag))
                    throw std::domain_error("non-finite dense product");
            } else if constexpr (std::is_same_v<T, Real>) {
                if (!boost::math::isfinite(value))
                    throw std::domain_error("non-finite dense product");
            }
        };
        for (std::size_t key = 0; key < dimension; ++key) {
            T value{};
            if constexpr (std::is_same_v<T, Complex>)
                value.real = 1;
            else
                value = 1;
            for (std::size_t i = 0; i < arity; ++i) {
                const auto local=workspace.projection.at(i,key);
                const auto &x = scratch.input[workspace.offsets[i] + local];
                if (zero(x)) {
                    value = T{};
                    break;
                }
                if (one(value))
                    value = x;
                else if (!one(x)) {
                    if constexpr (std::is_same_v<T, Complex>)
                        value = Complex{value.real * x.real - value.imag * x.imag,
                                        value.real * x.imag + value.imag * x.real};
                    else
                        value = T(value * x);
                    finite(value);
                }
                if constexpr (!std::is_same_v<T, Integer>)
                    if (zero(value))
                        break; // Preserve the generic path's underflow/cancellation exit.
            }
            const auto out = (key & ((std::size_t(1) << erased) - 1)) | ((key >> (erased + 1)) << erased);
            auto &sum = scratch.output[out];
            if constexpr (std::is_same_v<T, Complex>)
                sum = Complex{sum.real + value.real, sum.imag + value.imag};
            else
                sum = T(sum + value);
            finite(sum);
        }
        for (std::size_t i = 0; i < scratch.output.size(); ++i)
            workspace.output[i] = Number(scratch.output[i]);
    };
    if (homogeneous) {
        auto dispatch = [&]<class T>() {
            switch (inputs.size()) {
            case 2:
                typed.template operator()<T, 2>();
                break;
            case 3:
                typed.template operator()<T, 3>();
                break;
            case 4:
                typed.template operator()<T, 4>();
                break;
            default:
                typed.template operator()<T, 0>();
                break;
            }
        };
        if (kind == 0)
            dispatch.template operator()<Integer>();
        else if (kind == 1)
            dispatch.template operator()<Real>();
        else
            dispatch.template operator()<Complex>();
    } else {
        for (std::size_t key = 0; key < dimension; ++key) {
            Number value = 1;
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const auto local=workspace.projection.at(i,key);
                value = product(value,workspace.inputs[workspace.offsets[i] + local]);
                if (value.is_zero())
                    break;
            }
            const auto out = (key & ((std::size_t(1) << erased) - 1)) | ((key >> (erased + 1)) << erased);
            workspace.output[out] = workspace.output[out] + value;
        }
    }
    scope.erase(found);
    Factor result{std::move(scope), {}};
    for (std::size_t key = 0; key < workspace.output.size(); ++key)
        if (!workspace.output[key].is_zero())
            result.entries.emplace(Integer(key), workspace.output[key]);
    // Copy out before representation selection, which may submit nested work.
    return AdaptiveFactor(result,policy.optimizations).optimized(policy);
}
} // namespace carrier

namespace carrier::optimization {
std::optional<AdaptiveFactor> CachedUnboxing::execute(DenseRequest r) const {return DenseContraction::apply_impl(r.inputs,r.eliminated,r.policy,r.max_axes,true,r.stats);}
std::optional<AdaptiveFactor> GenericNumbers::execute(DenseRequest r) const {return DenseContraction::apply_impl(r.inputs,r.eliminated,r.policy,r.max_axes,false,r.stats);}
}
