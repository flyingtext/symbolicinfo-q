#include "representation/deferred/middle/fourier-cx/strategy.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/contraction/deferred/back/ket_lowering.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/back/local_matrix_product.hpp"
namespace carrier {
FactorGraph KetLowering::open(const QuantumCircuit& input_source,std::size_t* rewritten,optimization::Policy policy) {
    if(has_controlled(input_source.operations())){if(rewritten)*rewritten=0;return FactorGraph::ket_open(input_source,policy);}
    const auto source=input_source.with_matrix_sharing(policy.enabled("0162",input_source.matrix_sharing()));
    if(rewritten) *rewritten=0;
    const optimization::NumericBitOperations bits(policy);
    FactorGraph graph(policy);
    auto wires=graph.branch(compile_slice_program(source.with_operations({}),policy),false);
    std::map<Integer,std::vector<Number>> pending;
    auto flush=[&](const Integer& q) {
        auto it=pending.find(q);
        if(it!=pending.end()) {const auto begin=graph.factors_.size();graph.matrix({q},it->second,wires);graph.record_layer(begin,{q});pending.erase(it);}
    };
    auto single=[&](const Integer& q,std::vector<Number> matrix) {
        auto it=pending.find(q);
        if(it==pending.end()) pending.emplace(q,std::move(matrix));
        else it->second=local_matrix_product(matrix,it->second,2,policy);
    };
    if(!source.layer_ends().empty()) graph.layers_.resize(source.layer_ends().size());
    std::size_t operation_index=0;
    for(const auto& op:source.operations()) {
        if(!source.layer_ends().empty()) graph.forced_layer_=std::upper_bound(source.layer_ends().begin(),source.layer_ends().end(),operation_index)-source.layer_ends().begin();
        [&] {
        if(const auto* gate=std::get_if<Gate>(&op)) {
            const auto& targets=gate->targets();
            if(targets.size()==1) {single(targets[0],gate->matrix());return;}
            if(optimization::fourier_cx(policy).execute(*gate)) {
                // CX = H_raw CZ H_raw / 2, using exact binary scaling rather
                // than introducing two rounded inverse-square-root factors.
                if(rewritten) ++*rewritten;
                single(targets[1],{0.5f,0.5f,0.5f,-0.5f});
                flush(targets[0]);flush(targets[1]);
                const auto begin=graph.factors_.size();
                graph.matrix(targets,{1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,-1},wires);graph.record_layer(begin,targets);
                single(targets[1],{1,1,1,-1});
            } else {
                for(const auto& target:targets) flush(target);
                const auto begin=graph.factors_.size();
                graph.matrix(targets,gate->matrix(),wires);graph.record_layer(begin,targets);
            }
            return;
        }
        Integer support=0;
        if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            for(const auto& [mask,a]:phase->angles) {(void)a;support|=mask;}
            for(const auto& [mask,a]:phase->exact_angles) {(void)a;support|=mask;}
        } else if(const auto* diagonal=std::get_if<WalshDiagonal>(&op)) {
            for(const auto& [mask,a]:diagonal->coefficients) {(void)a;support|=mask;}
        } else {
            const auto& event=std::get<QuantumFilter>(op).event;
            if(const auto* cube=std::get_if<Subcube>(&event.data())) support=cube->mask;
            else if(const auto* parity=std::get_if<Parity>(&event.data())) support=parity->mask;
            else support=(Integer(1)<<detail::index(source.qubits()))-1;
        }
        std::vector<Integer> flushes;
        for(const auto& [q,m]:pending) { (void)m;if(bits.test(support,detail::index(q))) flushes.push_back(q);}
        for(const auto& q:flushes) flush(q);
        const auto begin=graph.factors_.size();
        if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            for(const auto& [mask,value]:phase->trigonometric_terms(policy)) {
                if(mask==0) graph.diagonal({{0,value}},wires,false);
                else graph.diagonal({{0,Number(value.real)},{mask,Complex{0,value.imag}}},wires,false);
            }
        } else if(const auto* diagonal=std::get_if<WalshDiagonal>(&op)) graph.diagonal(diagonal->coefficients,wires,false);
        else graph.predicate(std::get<QuantumFilter>(op).event,wires);
        std::vector<Integer> targets;for(std::size_t q=0;q<wires.size();++q) if(bits.test(support,q)) targets.emplace_back(q);
        graph.record_layer(begin,targets);
        }();
        ++operation_index;
        if(std::binary_search(source.layer_ends().begin(),source.layer_ends().end(),operation_index)) while(!pending.empty()) flush(pending.begin()->first);
    }
    while(!pending.empty()) flush(pending.begin()->first);
    graph.outputs_=wires;

    return graph;
}
}
