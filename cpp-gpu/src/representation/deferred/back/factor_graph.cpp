#include "carrier/common/execution/progress.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/middle/lowering/structured-control/command.hpp"
#include "carrier/common/circuit/registry.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "representation/deferred/middle/tensor-train-initial-state/strategy.hpp"
#include "representation/deferred/middle/power-of-two-modulo/strategy.hpp"
#include "representation/deferred/middle/monomial-boundary-lowering/strategy.hpp"
#include "representation/deferred/middle/walsh-character/strategy.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include "carrier/contraction/deferred/middle/born_compiler.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier {
std::vector<Integer> FactorGraph::branch(const CircuitSliceProgram& program, bool conjugated) {
    ProgressScope progress("cpu.factor_graph.bind");
    const auto& circuit=program.circuit;
    const optimization::NumericBitOperations bits(optimizations_);
    std::vector<Integer> wires(detail::index(circuit.qubits()));
    for(auto& wire:wires) wire=variable();
    if(const auto& initial=circuit.initial_state()) {
        if(auto expanded=optimization::initial_state(optimizations_).execute({*initial,wires,optimizations_})) {
            if(conjugated)for(auto& [key,value]:expanded->entries)value=conjugate(value);
            factors_.push_back(std::move(*expanded));
        } else {
            optimization::PreserveInitialBonds::lower(*initial,wires,factors_,gathers_,
                [&]{return variable();},[&](const Number& value){return conjugated?conjugate(value):value;});
        }
    } else for(std::size_t q=0;q<wires.size();++q)
        factors_.push_back({{wires[q]},{{Integer(bits.test(circuit.basis(),q)),Number(1)}}});
    layers_.resize(std::max(std::size_t(1),circuit.layer_ends().size()));
    for(std::size_t i=0;i<factors_.size();++i) layers_[0].push_back(i);
    const auto append_slice=[&](auto&& self,const CarrierSlice& input)->void {
        std::optional<CarrierSlice> prepared;
        if(const auto* p=std::get_if<OperationSlicePayload>(&input.payload());p && p->operations.size()==1 && std::holds_alternative<ControlledGate>(p->operations.front()))
            prepared=optimization::LowerControlled::execute(input);
        const auto& slice=prepared?*prepared:input;
        std::vector<Integer> targets;
        for(const auto& p:slice.boundary().inputs)targets.push_back(*p.wire);
        auto execute=[&](const QuantumOperation& op) {
            std::vector<Integer> local;
            for(const auto& q:targets)local.push_back(wires.at(detail::index(q)));
            if(const auto* c=std::get_if<ControlledGate>(&op)) {
                SliceBoundary b;
                for(std::size_t q=0;q<local.size();++q) {
                    b.inputs.push_back({local[q]});const auto out=variable();b.outputs.push_back({out});
                    wires.at(detail::index(targets[q]))=out;
                }
                auto lowered=optimization::LowerControlled::execute(CarrierSlice::operations(std::move(b),{*c},{optimizations_}));
                for(auto f:std::get<FactorizedSlicePayload>(lowered.payload()).factors) {
                    for(const auto& v:f.variables)if(v>=next_variable_)next_variable_=v+1;
                    if(conjugated)for(auto& [key,value]:f.entries)value=conjugate(value);
                    factors_.push_back(std::move(f));
                }
            } else if(const auto* gate=std::get_if<Gate>(&op)) {
                std::vector<Integer> physical;
                for(const auto& q:gate->targets())physical.push_back(targets.at(detail::index(q)));
                matrix(physical,gate->matrix(),wires,conjugated);
            } else if(const auto* filter=std::get_if<QuantumFilter>(&op))predicate(filter->event,local);
            else if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
                for(const auto& [mask,value]:phase->trigonometric_terms(optimizations_)) {
                    if(mask==0)diagonal({{0,value}},local,conjugated);
                    else diagonal({{0,Number(value.real)},{mask,Complex{0,value.imag}}},local,conjugated);
                }
            } else diagonal(std::get<WalshDiagonal>(op).coefficients,local,conjugated);
        };
        if(std::holds_alternative<BoundaryPhaseSlicePayload>(slice.payload()) || std::holds_alternative<Factor>(slice.payload()) || std::holds_alternative<FactorizedSlicePayload>(slice.payload())) {
            auto bound=circuit::Registry::bind_network(slice,wires,conjugated,[&]{return variable();});
            for(auto& f:bound.factors)factors_.push_back(std::move(f));
            for(std::size_t i=0;i<bound.outputs.size();++i)wires.at(detail::index(*slice.boundary().outputs[i].wire))=bound.outputs[i];
            // Residuals are expressed in output-port order, which may differ from inputs.
            targets.clear();for(const auto& p:slice.boundary().outputs)targets.push_back(*p.wire);
            for(const auto& op:slice.residual())execute(op);
        } else if(std::holds_alternative<DiagonalSlicePayload>(slice.payload())) {
            auto bound=circuit::Registry::bind(slice,wires,conjugated);
            factors_.push_back(std::move(bound.diagonal));
            for(const auto& gate:bound.residual)matrix(gate.targets(),gate.matrix(),wires,conjugated);
        } else {
            if(!(slice.scale()==Number(1)))diagonal({{0,slice.scale()}},wires,conjugated);
            if(const auto* ops=std::get_if<OperationSlicePayload>(&slice.payload()))for(const auto& op:ops->operations)execute(op);
            else if(const auto* phase=std::get_if<PhaseSlicePayload>(&slice.payload()))execute(phase->phase);
            else if(const auto* mixer=std::get_if<DiagonalMixerSlicePayload>(&slice.payload()))for(const auto& op:*mixer->fallback)execute(op);
            else if(const auto* graph=std::get_if<std::shared_ptr<const SliceGraph>>(&slice.payload())) {
                // Children retain physical wire metadata; the outer boundary can
                // reorder ports without introducing a SWAP or a dense operator.
                for(const auto& child:(*graph)->nodes())self(self,child.slice);
            } else throw std::invalid_argument("unsupported prepared circuit slice");
            targets.clear();for(const auto& p:slice.boundary().outputs)targets.push_back(*p.wire);
            for(const auto& op:slice.residual())execute(op);
        }
    };
    for(const auto& node:program.graph.nodes()) {
        const auto& slice=node.slice;
        if(!slice.origin().operations.empty() && !circuit.layer_ends().empty()) {
            const auto cursor=detail::index(slice.origin().operations.front());
            forced_layer_=std::upper_bound(circuit.layer_ends().begin(),circuit.layer_ends().end(),cursor)-circuit.layer_ends().begin();
        }
        const auto begin=factors_.size();
        append_slice(append_slice,slice);
        std::vector<Integer> targets;
        for(const auto& port:slice.boundary().inputs)targets.push_back(*port.wire);
        record_layer(begin,targets);
    }
    return wires;
}

void FactorGraph::record_layer(std::size_t begin,const std::vector<Integer>& targets) {
    if(begin==factors_.size()) return;
    std::size_t layer=0;
    for(const auto& q:targets) layer=std::max(layer,layer_clock_[q]);
    if(forced_layer_) layer=*forced_layer_;
    if(layers_.size()<=layer) layers_.resize(layer+1);
    for(auto i=begin;i<factors_.size();++i) layers_[layer].push_back(i);
    for(const auto& q:targets) layer_clock_[q]=layer+1;
}
void FactorGraph::matrix(const std::vector<Integer>& targets,const std::vector<Number>& values,
                         std::vector<Integer>& wires,bool conjugated) {
    factors_.push_back(optimization::lower_gate_boundary(targets,values,wires,conjugated,optimizations_,[&]{return variable();}));
}
void FactorGraph::predicate(const Predicate& event, const std::vector<Integer>& wires) {
    const optimization::NumericBitOperations bits(optimizations_);
    if (event.is_all()) return;
    if (event.is_empty()) { factors_.push_back({{}, {}}); return; }
    if (const auto* cube = std::get_if<Subcube>(&event.data())) {
        if ((cube->pattern >> wires.size()) != 0) { factors_.push_back({{}, {}}); return; }
        for (std::size_t q = 0; q < wires.size(); ++q) if (bits.test(cube->mask,q))
            factors_.push_back({{wires[q]}, {{Integer(bits.test(cube->pattern,q)), Number(1)}}});
        return;
    }
    if (const auto* parity = std::get_if<Parity>(&event.data())) {
        const Integer mask=parity->mask & ((Integer(1)<<wires.size())-1);
        if(mask==0) { if(parity->odd) factors_.push_back({{}, {}}); return; }
        diagonal({{0,Number::decimal("0.5")},{mask,Number::decimal(parity->odd?"-0.5":"0.5")}},wires,false);
        return;
    }
    const Integer end = Integer(1)<<wires.size();
    if (const auto* range = std::get_if<Range>(&event.data())) {
        // Subtraction borrow automaton, from least to most significant bit.
        auto comparison = [&](const Integer& bound, bool less) {
            if (bound <= 0 || bound >= end) {
                const bool always_less = bound >= end;
                if (always_less != less) factors_.push_back({{}, {}});
                return;
            }
            Integer previous = variable();
            factors_.push_back({{previous}, {{0,1}}});
            for (std::size_t q=0; q<wires.size(); ++q) {
                Integer next = variable();
                Factor transition{{previous,wires[q],next},{}};
                for (unsigned borrow=0; borrow<2; ++borrow) for (unsigned x=0; x<2; ++x) {
                    const bool bound_bit = bits.test(bound,q);
                    const bool next_borrow = (!x && (bound_bit || borrow)) || (bound_bit && borrow);
                    transition.entries.emplace(Integer(borrow+2*x+4*unsigned(next_borrow)),1);
                }
                factors_.push_back(std::move(transition)); previous=next;
            }
            factors_.push_back({{previous}, {{Integer(less),1}}});
        };
        if (range->lower) comparison(*range->lower,false);
        if (range->upper) comparison(*range->upper,true);
        return;
    }
    const auto& modulo = std::get<Modulo>(event.data());
    const Integer modulus = abs(modulo.modulus);
    Integer residue = modulo.remainder;
    if (modulo.modulus < 0) {
        if (residue > 0 || residue <= -modulus) { factors_.push_back({{}, {}}); return; }
        if (residue < 0) residue += modulus;
    } else if (residue < 0 || residue >= modulus) { factors_.push_back({{}, {}}); return; }
    if (modulus >= end) {
        if(residue>=end) factors_.push_back({{},{}});
        else predicate(Predicate::subcube(end-1,residue),wires);
        return;
    }
    if (modulus == 1) return;
    // A remainder automaton with Boolean-encoded state. Its size depends on
    // the modulus, not the full register's 2^n assignments.
    if (auto cube = optimization::modulo_lowering(optimizations_).execute({modulus,residue})) {
        predicate(Predicate::subcube(cube->mask,cube->pattern),wires); return;
    }
    const auto width=static_cast<std::size_t>(boost::multiprecision::msb(Integer(modulus-1)))+1;
    std::vector<Integer> previous;
    for(std::size_t j=0;j<width;++j) {
        previous.push_back(variable()); factors_.push_back({{previous.back()},{{0,1}}});
    }
    for(std::size_t q=wires.size();q>0;--q) {
        std::vector<Integer> next;
        for(std::size_t j=0;j<width;++j) next.push_back(variable());
        Factor transition{previous,{}};
        transition.variables.push_back(wires[q-1]);
        transition.variables.insert(transition.variables.end(),next.begin(),next.end());
        for(Integer r=0;r<modulus;++r) for(unsigned x=0;x<2;++x) {
            Integer after=(2*r+x)%modulus;
            transition.entries.emplace(r | (Integer(x)<<width) | (after<<(width+1)),1);
        }
        factors_.push_back(std::move(transition)); previous=std::move(next);
    }
    for(std::size_t j=0;j<width;++j)
        factors_.push_back({{previous[j]},{{Integer(bits.test(residue,j)),1}}});

}
void FactorGraph::diagonal(const std::map<Integer,Number>& coefficients,const std::vector<Integer>& wires,bool conjugated) {
    const optimization::NumericBitOperations bits(optimizations_);
    if(auto split=optimization::walsh_character(optimizations_).execute({coefficients,wires,optimizations_})) {
        for(auto& factor:split->factors)factors_.push_back(std::move(factor));
        diagonal(split->residual,wires,conjugated);return;
    }
    Integer support=0;for(const auto& [mask,value]:coefficients)if(!value.is_zero())support|=mask;
    Factor f;
    std::vector<std::size_t> positions;
    for(std::size_t q=0;q<wires.size();++q) if(bits.test(support,q)) { f.variables.push_back(wires[q]); positions.push_back(q); }
    f.spectrum.emplace();
    for(const auto& [mask,value]:coefficients) if(!value.is_zero()) {
        Integer local=0;
        for(std::size_t p=0;p<positions.size();++p) if(bits.test(mask,positions[p])) bits.set(local,p);
        (*f.spectrum)[local]=conjugated?conjugate(value):value;
    }
    factors_.push_back(std::move(f));
}
FactorGraph FactorGraph::ket_open(const QuantumCircuit& circuit,optimization::Policy policy) {
    FactorGraph graph(policy);
    graph.outputs_=graph.branch(compile_slice_program(circuit,policy),false);
    return graph;
}
FactorGraph FactorGraph::ket_front(const QuantumCircuit& circuit,optimization::Policy policy) {
    FactorGraph graph(policy);
    graph.outputs_=graph.branch(CircuitSliceFront::prepare(circuit.layer_source(),policy),false);
    return graph;
}
FactorGraph FactorGraph::ket(const QuantumCircuit& circuit, const Integer& key,optimization::Policy policy) {
    if (key < 0 || (key >> detail::index(circuit.qubits())) != 0)
        throw std::out_of_range("amplitude key outside quantum register");
    FactorGraph graph(policy);
    auto wires=graph.branch(compile_slice_program(circuit,policy),false);
    graph.outputs_=wires;
    graph.predicate(Predicate::subcube((Integer(1)<<wires.size())-1,key),wires);
    return graph;
}
FactorGraph FactorGraph::born(const QuantumCircuit& circuit, const std::vector<Predicate>& conditions,optimization::Policy policy) {
    return born_impl(circuit,conditions,false,policy);
}
FactorGraph FactorGraph::born_open(const QuantumCircuit& circuit,const std::vector<Predicate>& conditions,optimization::Policy policy) {
    return born_impl(circuit,conditions,true,policy);
}
FactorGraph FactorGraph::observations(const std::vector<Predicate>& conditions) const {
    FactorGraph graph(optimizations_);
    graph.next_variable_=next_variable_;
    for (const auto& event:conditions) graph.predicate(event,outputs_);
    return graph;
}
FactorGraph FactorGraph::born_impl(const QuantumCircuit& circuit,const std::vector<Predicate>& conditions,bool open,optimization::Policy policy) {
    FactorGraph graph(policy);
    auto dependencies=conditions;
    // Only an optimizer dependency: do not actually fix the output assignment.
    if (open) dependencies.push_back(Predicate::subcube((Integer(1)<<detail::index(circuit.qubits()))-1,0));
    const auto reduced=BornCompiler::compile(circuit.with_matrix_sharing(policy.enabled("0162",circuit.matrix_sharing())),dependencies);
    const auto program=compile_slice_program(reduced,policy);
    FactorGraph branches[2]{FactorGraph(policy),FactorGraph(policy)};
    std::vector<Integer> wires[2];
    Parallel::for_each(2,1,[&](std::size_t i){wires[i]=branches[i].branch(program,i==1);},policy);
    const Integer offset=branches[0].next_variable_;
    auto ket=std::move(wires[0]),bra=std::move(wires[1]);
    for (auto& variable:bra) variable+=offset;
    graph.next_variable_=offset+branches[1].next_variable_;
    const auto factor_offset=branches[0].factors_.size();
    graph.gathers_=std::move(branches[0].gathers_);
    for(auto site:branches[1].gathers_) {
        site.factor+=factor_offset;site.wire+=offset;
        for(auto& v:site.input) v+=offset;
        for(auto& v:site.output) v+=offset;
        graph.gathers_.push_back(std::move(site));
    }
    graph.factors_=std::move(branches[0].factors_);
    for (auto& factor:branches[1].factors_) {
        for (auto& variable:factor.variables) variable+=offset;
        graph.factors_.push_back(std::move(factor));
    }
    for (std::size_t q = 0; q < ket.size(); ++q)
        graph.factors_.push_back({{ket[q],bra[q]}, {{0,1},{3,1}}});
    graph.outputs_=ket;
    for (const auto& event : conditions) graph.predicate(event,ket);
    return graph;
}
} // namespace carrier
