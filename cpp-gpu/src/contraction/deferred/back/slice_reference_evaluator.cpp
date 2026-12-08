#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include <stdexcept>
#include <set>
namespace carrier {
namespace {
using Assignment = std::map<Integer, bool>;
struct Evaluation {
    SliceEvaluationBudget budget;
    void spend(std::size_t n = 1) {
        if (n > budget.work) throw std::length_error("slice evaluation work budget exhausted");
        budget.work -= n;
    }
    std::size_t cells(std::size_t width) {
        if (width >= std::numeric_limits<std::size_t>::digits)
            throw std::length_error("slice evaluation width exceeds address space");
        const auto n = std::size_t(1) << width;
        if (n > budget.cells || n > budget.work) throw std::length_error("slice evaluation cell budget exhausted");
        return n;
    }
};
void valid_key(const Integer& key, std::size_t width) {
    if (key < 0 || (key >> width) != 0) throw std::out_of_range("slice assignment outside boundary");
}
void bind(Assignment& values, const std::vector<SlicePort>& ports, const Integer& key) {
    for (std::size_t i = 0; i < ports.size(); ++i) values[ports[i].variable] = ((key >> i) & 1) != 0;
}
Integer project(const Assignment& values, const std::vector<SlicePort>& ports) {
    Integer key = 0;
    for (std::size_t i = 0; i < ports.size(); ++i) if (values.at(ports[i].variable)) key |= Integer(1) << i;
    return key;
}
bool odd(Integer bits) {
    bool result = false;
    while (bits != 0) { result = !result; bits &= bits - 1; }
    return result;
}
Number phase_value(const PhasePolynomial& p, const Integer& key, const optimization::Policy& policy, Evaluation& e) {
    e.spend(p.angles.size()); e.spend(p.exact_angles.size());
    Number result = 1;
    for (const auto& [mask, z] : p.trigonometric_terms(policy)) {
        e.spend(); result = result * Number(odd(key & mask) ? Complex{z.real, Real(-z.imag)} : z);
    }
    return result;
}
void evolve(std::vector<Number>& state, const std::vector<QuantumOperation>& ops,
    const optimization::Policy& policy, Evaluation& e) {
    for (const auto& op : ops) {
        const auto* control=std::get_if<ControlledGate>(&op);
        const auto* gate=control?&control->kernel():std::get_if<Gate>(&op);
        if (gate) {
            std::vector<Number> next(state.size());
            const auto dim = e.cells(gate->targets().size());
            for (std::size_t x = 0; x < state.size(); ++x) {
                if(control) {
                    Integer pattern=0;
                    for(std::size_t j=0;j<control->controls().size();++j)
                        if((Integer(x)&detail::bit(control->controls()[j]))!=0)pattern|=Integer(1)<<j;
                    if(pattern!=control->pattern()){next[x]=next[x]+state[x];continue;}
                }
                std::size_t col = 0, base = x;
                for (std::size_t j = 0; j < gate->targets().size(); ++j) {
                    const auto q = detail::index(gate->targets()[j]);
                    col |= ((x >> q) & 1) << j; base &= ~(std::size_t(1) << q);
                }
                for (std::size_t row = 0; row < dim; ++row) {
                    e.spend(); auto y = base;
                    for (std::size_t j = 0; j < gate->targets().size(); ++j)
                        y |= ((row >> j) & 1) << detail::index(gate->targets()[j]);
                    next[y] = next[y] + gate->matrix()[row*dim+col] * state[x];
                }
            }
            state = std::move(next);
        } else for (std::size_t x = 0; x < state.size(); ++x) {
            e.spend();
            if (const auto* filter = std::get_if<QuantumFilter>(&op)) {
                if (!filter->event.matches(Integer(x), policy)) state[x] = 0;
            } else if (const auto* phase = std::get_if<PhasePolynomial>(&op)) {
                state[x] = state[x] * phase_value(*phase, Integer(x), policy, e);
            } else {
                Number diagonal = 0;
                for (const auto& [mask, value] : std::get<WalshDiagonal>(op).coefficients) {
                    e.spend(); diagonal = diagonal + (odd(Integer(x) & mask) ? -value : value);
                }
                state[x] = state[x] * diagonal;
            }
        }
    }
}
Number evaluate(const CarrierSlice&, const Integer&, const Integer&, const Integer&, Evaluation&, std::size_t);
Number tensor_value(const Factor& factor, const Assignment& values) {
    Integer key = 0;
    for (std::size_t i = 0; i < factor.variables.size(); ++i)
        if (values.at(factor.variables[i])) key |= Integer(1) << i;
    const auto it = factor.entries.find(key);
    return it == factor.entries.end() ? Number(0) : it->second;
}
Number kernel(const CarrierSlice& slice, const Integer& input, const Integer& output,
    const Integer& parameters, Evaluation& e, std::size_t depth) {
    const auto& boundary = slice.boundary();
    if (const auto* sequence = std::get_if<OperationSlicePayload>(&slice.payload())) {
        auto size = e.cells(boundary.inputs.size()); e.spend(size);
        std::vector<Number> state(size); state[detail::index(input)] = 1;
        evolve(state, sequence->operations, slice.context().policy, e);
        return state[detail::index(output)];
    }
    if (const auto* phase = std::get_if<PhaseSlicePayload>(&slice.payload()))
        return input == output ? phase_value(phase->phase, input, slice.context().policy, e) : Number(0);
    if(const auto* p=std::get_if<BoundaryPhaseSlicePayload>(&slice.payload())) {
        Assignment a;bind(a,boundary.inputs,input);bind(a,boundary.outputs,output);Number v=1;
        for(const auto& [id,z]:p->unary){e.spend();if(a.at(id))v=v*z;}
        for(const auto& [pair,z]:p->binary){e.spend();if(a.at(pair.first) && a.at(pair.second))v=v*z;}
        return v;
    }
    Assignment values;
    bind(values, boundary.inputs, input); bind(values, boundary.outputs, output); bind(values, boundary.parameters, parameters);
    if (const auto* factor = std::get_if<Factor>(&slice.payload())) return tensor_value(*factor, values);
    if (const auto* diagonal = std::get_if<DiagonalSlicePayload>(&slice.payload()))
        return input == output ? tensor_value(diagonal->factor, values) : Number(0);
    if(const auto* network=std::get_if<FactorizedSlicePayload>(&slice.payload())) {
        std::set<Integer> internal;
        for(const auto& f:network->factors)for(const auto& v:f.variables)if(!values.count(v))internal.insert(v);
        const std::vector<Integer> ids(internal.begin(),internal.end());
        Number sum=0;const auto n=e.cells(ids.size());
        for(std::size_t x=0;x<n;++x) {
            e.spend();for(std::size_t i=0;i<ids.size();++i)values[ids[i]]=((x>>i)&1)!=0;
            Number product=1;for(const auto& f:network->factors){e.spend();product=product*tensor_value(f,values);}
            sum=sum+product;
        }
        return sum;
    }
    if(const auto* mixer=std::get_if<DiagonalMixerSlicePayload>(&slice.payload())) {
        std::vector<Number> state(e.cells(boundary.inputs.size()));state[detail::index(input)]=1;
        evolve(state,*mixer->fallback,slice.context().policy,e);return state[detail::index(output)];
    }
    const auto& graph = *std::get<std::shared_ptr<const SliceGraph>>(slice.payload());
    const auto internal = graph.internal_variables();
    auto size = e.cells(internal.size());
    Number sum = 0;
    for (std::size_t assignment = 0; assignment < size; ++assignment) {
        e.spend();
        for (std::size_t i = 0; i < internal.size(); ++i) values[internal[i]] = ((assignment >> i) & 1) != 0;
        Number product = 1;
        for (const auto& node : graph.nodes()) {
            const auto& b = node.slice.boundary();
            product = product * evaluate(node.slice, project(values, b.inputs), project(values, b.outputs),
                project(values, b.parameters), e, depth+1);
        }
        sum = sum + product;
    }
    return sum;
}
Number evaluate(const CarrierSlice& slice, const Integer& input, const Integer& output,
    const Integer& parameters, Evaluation& e, std::size_t depth) {
    if (depth >= e.budget.depth) throw std::length_error("slice nesting budget exhausted");
    e.spend();
    if (slice.residual().empty()) return slice.scale() * kernel(slice, input, output, parameters, e, depth);
    const auto size = e.cells(slice.boundary().outputs.size()); e.spend(size);
    std::vector<Number> state(size);
    for (std::size_t y = 0; y < size; ++y) state[y] = kernel(slice, input, Integer(y), parameters, e, depth);
    evolve(state, slice.residual(), slice.context().policy, e);
    return slice.scale() * state[detail::index(output)];
}
}
Number SliceReferenceEvaluator::value(const CarrierSlice& slice, const Integer& input, const Integer& output,
    const Integer& parameters, SliceEvaluationBudget budget) {
    valid_key(input, slice.boundary().inputs.size()); valid_key(output, slice.boundary().outputs.size());
    valid_key(parameters, slice.boundary().parameters.size());
    Evaluation evaluation{budget};
    return evaluate(slice, input, output, parameters, evaluation, 0);
}
}
