#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "representation/distribution/middle/born-dag/strategy.hpp"
#include <set>
namespace carrier {
std::optional<DecisionMassPlan> DecisionMassPlan::compile_dag(const std::vector<AdaptiveFactor>& factors,
                                                        const std::vector<Integer>& outputs,std::size_t budget,optimization::Policy policy) {
    const optimization::NumericBitOperations key_bits(policy);
    DecisionMassPlan result;result.optimizations_=policy;result.qubits_=outputs.size();
    std::map<Integer,std::size_t> positions;
    for(std::size_t i=0;i<outputs.size();++i) positions.emplace(outputs[i],i);
    std::set<Integer> seen;
    // Validate the entire product before spending work on optional conversion.
    std::size_t work=0;
    for(const auto& factor:factors) {
        if(factor.variables().size()>10) return {};
        const auto cost=(std::size_t(1)<<factor.variables().size())*(factor.variables().size()+1);
        if(cost>budget-work) return {};
        work+=cost;
        for(const auto& v:factor.variables()) if(!positions.contains(v) || !seen.insert(v).second) return {};
    }
    if(seen.size()!=outputs.size()) return {};
    std::vector<std::pair<Factor,std::vector<std::size_t>>> sampling_components;
    for(const auto& original:factors) {
        const auto factor=original.with_optimizations(policy);
        std::vector<std::size_t> order;
        for(std::size_t i=0;i<factor.variables().size();++i) order.push_back(i);
        std::sort(order.begin(),order.end(),[&](auto a,auto b){return positions.at(factor.variables()[a])>positions.at(factor.variables()[b]);});
        Factor table;std::vector<std::size_t> bits;
        for(std::size_t i=0;i<order.size();++i) {table.variables.emplace_back(i);bits.push_back(positions.at(factor.variables()[order[i]]));}
        for(Integer key=0;key<(Integer(1)<<order.size());++key) {
            Integer source=0;
            for(std::size_t i=0;i<order.size();++i) if(key_bits.test(key,i)) key_bits.set(source,order[i]);
            auto value=factor.at(source);
            if(!value.is_zero()) table.entries.emplace(key,std::move(value));
        }
        sampling_components.emplace_back(table,bits);
        try {
            auto dd=DecisionDiagram::from_sparse(table,budget*8,policy);
            if(policy.enabled("0001")) (void)dd.contract(0,0); // Publish an immutable, already prepared mass index.
            result.components_.push_back({AdaptiveFactor(std::move(dd)),std::move(bits)});
        } catch(const ConversionLimit&) {return {};}
    }
    result.sampling_table_=DecisionSamplingTable::compile(sampling_components,result.qubits_,policy);
    return result;
}
}
namespace carrier::optimization {
std::optional<DecisionMassPlan> PreparedBornDag::execute(BornDagRequest r) const {return DecisionMassPlan::compile_dag(r.factors,r.outputs,r.budget,r.policy);}
}

#include <functional>
#include <tuple>
namespace carrier {
void DecisionSamplingDag::prepare_ordered(std::size_t budget) {
    // Reversing a DD order can grow exponentially. Bound all memoized work and
    // retain the original conditional contraction when the budget is exhausted.
    struct Exhausted {};
    try {
        if (nodes_.size() > budget)
            return;
        auto nodes = nodes_;
        std::map<std::tuple<std::size_t, std::size_t, std::size_t>, std::size_t> unique, cofactor;
        auto spend = [&] {
            if (budget == 0)
                throw Exhausted{};
            --budget;
        };
        auto branch = [&](std::size_t level, std::size_t low, std::size_t high) {
            if (low == high)
                return low;
            const auto key = std::make_tuple(level, low, high);
            auto [it, inserted] = unique.try_emplace(key, nodes.size());
            if (inserted) {
                spend();
                nodes.push_back({level, low, high, 0, 0});
            }
            return it->second;
        };
        for (std::size_t id = 0; id < nodes.size(); ++id)
            if (nodes[id].level != qubits_)
                unique.emplace(std::make_tuple(nodes[id].level, nodes[id].low, nodes[id].high), id);
        std::function<std::size_t(std::size_t, std::size_t, bool)> restrict;
        restrict = [&](std::size_t id, std::size_t bit, bool high) -> std::size_t {
            spend();
            const auto node = nodes[id];
            if (node.level > bit)
                return id;
            if (node.level == bit)
                return high ? node.high : node.low;
            const auto key = std::make_tuple(id, bit, std::size_t(high));
            if (auto it = cofactor.find(key); it != cofactor.end())
                return it->second;
            const auto low = restrict(node.low, bit, high), hi = restrict(node.high, bit, high);
            const auto out = branch(node.level, low, hi);
            cofactor.emplace(key, out);
            return out;
        };
        struct Mass {
            Real value;
            int exponent;
        };
        std::vector<Mass> weights;
        std::map<std::pair<std::size_t, std::size_t>, std::size_t> reversed;
        std::map<std::size_t, std::size_t> terminals;
        std::function<std::size_t(std::size_t, std::size_t)> reverse;
        reverse = [&](std::size_t id, std::size_t remaining) -> std::size_t {
            spend();
            const auto node = nodes[id];
            if (node.level == qubits_) {
                if (auto it = terminals.find(id); it != terminals.end())
                    return it->second;
                const auto out = ordered_.size();
                ordered_.push_back({qubits_, out, out, 0});
                weights.push_back({node.weight, node.exponent});
                terminals.emplace(id, out);
                return out;
            }
            const auto key = std::make_pair(id, remaining);
            if (auto it = reversed.find(key); it != reversed.end())
                return it->second;
            if (remaining == 0)
                throw std::logic_error("invalid reordered DD");
            const auto bit = remaining - 1;
            const auto l = restrict(id, bit, false), h = restrict(id, bit, true);
            const auto low = reverse(l, bit), high = l == h ? low : reverse(h, bit);
            if (low == high) {
                reversed.emplace(key, low);
                return low;
            }
            const auto a = weights[low], b = weights[high];
            const int exponent = a.value == 0   ? b.exponent
                                 : b.value == 0 ? a.exponent
                                                : std::max(a.exponent, b.exponent);
            const Real x = std::ldexp(a.value, a.exponent - exponent),
                       y = std::ldexp(b.value, b.exponent - exponent);
            const Real sum = x + y;
            if ((a.value != 0 && x == 0) || (b.value != 0 && y == 0))
                throw Exhausted{};
            const Real probability = sum > 0 ? x / sum : 0;
            if ((x != 0 && probability == 0) || (y != 0 && probability == 1))
                throw Exhausted{};
            int shift = 0;
            const Real weight = std::frexp(sum * Real(0.5), &shift);
            const auto out = ordered_.size();
            ordered_.push_back({bit, low, high, probability});
            weights.push_back({weight, exponent + shift});
            reversed.emplace(key, out);
            return out;
        };
        ordered_root_ = reverse(root_, qubits_);
        if (weights[ordered_root_].value == 0)
            ordered_.clear();
    } catch (const Exhausted &) {
        ordered_.clear();
        ordered_root_ = 0;
    }
}

}
