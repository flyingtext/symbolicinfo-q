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
        try {
            auto dd=DecisionDiagram::from_sparse(table,budget*8,policy);
            if(policy.enabled("0001")) (void)dd.contract(0,0); // Publish an immutable, already prepared mass index.
            result.components_.push_back({AdaptiveFactor(std::move(dd)),std::move(bits)});
        } catch(const ConversionLimit&) {return {};}
    }
    return result;
}
}
namespace carrier::optimization {
std::optional<DecisionMassPlan> PreparedBornDag::execute(BornDagRequest r) const {return DecisionMassPlan::compile_dag(r.factors,r.outputs,r.budget,r.policy);}
}
