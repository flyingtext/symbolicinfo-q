#include "carrier/contraction/deferred/back/slice_binding.hpp"
#include <set>
namespace carrier {
DiagonalSliceBinding bind_diagonal_slice(const CarrierSlice& slice, const std::vector<Integer>& wires, bool conjugated) {
    if (!slice.boundary().parameters.empty()) throw std::invalid_argument("unbound diagonal parameters");
    DiagonalSliceBinding result;
    result.diagonal = std::get<DiagonalSlicePayload>(slice.payload()).factor;
    std::map<Integer, Integer> variables;
    std::set<Integer> physical, bindings;
    const auto& boundary = slice.boundary();
    for (std::size_t i = 0; i < boundary.inputs.size(); ++i) {
        const auto& port = boundary.inputs[i];
        if (!port.wire || boundary.outputs[i].wire != port.wire || !physical.insert(*port.wire).second)
            throw std::invalid_argument("invalid physical slice binding");
        const auto& variable = wires.at(detail::index(*port.wire));
        if (variable < 0 || !bindings.insert(variable).second)
            throw std::invalid_argument("aliased or negative physical wire variable");
        variables.emplace(port.variable, variable);
        result.targets.push_back(*port.wire);
    }
    for (auto& id : result.diagonal.variables) id = variables.at(id);
    for (auto& [key, value] : result.diagonal.entries) {
        (void)key; value = value * slice.scale();
        if (conjugated) value = conjugate(value);
    }
    for (const auto& op : slice.residual()) {
        const auto* gate = std::get_if<Gate>(&op);
        if (!gate) throw std::invalid_argument("diagonal binding requires gate residuals");
        std::vector<Integer> targets;
        for (const auto& q : gate->targets()) targets.push_back(result.targets.at(detail::index(q)));
        result.residual.emplace_back(std::move(targets), gate->matrix(), slice.context().policy);
    }
    return result;
}
}
