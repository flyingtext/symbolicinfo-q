#pragma once
#include "carrier/representation/deferred/middle/decision_diagram.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier::optimization {
DecisionDiagram act_controlled(const DecisionDiagram&,const ControlledGate&,std::size_t budget);
// DD algebra primitive shared by explicit DD evolution and optional prefix absorption.
template<class Builder> std::size_t act_compressed_root(Builder& builder,const std::vector<Integer>& scope,std::size_t root,const Gate& gate) {

    if(gate.targets().size()>4) throw ConversionLimit();
    for(const auto& wire:gate.targets()) if(!std::binary_search(scope.begin(),scope.end(),wire)) throw std::invalid_argument("gate outside DD scope");
    auto result=builder.terminal(0);
    const auto dim=std::size_t(1)<<gate.targets().size();
    for(std::size_t column=0;column<dim;++column) {
        auto slice=root;
        for(std::size_t q=0;q<gate.targets().size();++q) slice=builder.restrict(slice,gate.targets()[q],(column>>q)&1);
        for(std::size_t row=0;row<dim;++row) {
            const auto& weight=gate.matrix()[row*dim+column];if(weight.is_zero()) continue;
            auto term=builder.apply(true,slice,builder.terminal(weight));
            for(std::size_t q=0;q<gate.targets().size();++q) {
                auto zero=builder.terminal(0),one=builder.terminal(1);
                auto indicator=builder.branch(gate.targets()[q],((row>>q)&1)?zero:one,((row>>q)&1)?one:zero);
                term=builder.apply(true,term,indicator);
            }
            result=builder.apply(false,result,term);
        }
    }
    return result;

}
template<class Builder> DecisionDiagram act_compressed(Builder& builder,const DecisionDiagram& source,const Gate& gate) {
    auto root=builder.import(source);
    root=act_compressed_root(builder,source.variables(),root,gate);
    return builder.finish(source.variables(),root);
}
}
