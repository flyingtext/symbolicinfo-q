#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/individual/middle/causal-output-peeling/strategy.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier {
void QueryPeeler::prepare(const QuantumCircuit& input_source) {
    const auto source=input_source.with_matrix_sharing(optimizations_.enabled("0162",input_source.matrix_sharing()));

    const Integer all=(Integer(1)<<detail::index(source.qubits()))-1;Integer blocked=0;
    std::vector<QuantumOperation> retained;
    std::vector<std::size_t> retained_indices;std::size_t source_index=source.operations().size();
    for(auto it=source.operations().rbegin();it!=source.operations().rend();++it) {
        --source_index;Integer support=0;bool can=true;
        if(const auto* gate=std::get_if<Gate>(&*it)) {for(const auto& q:gate->targets()) support|=Integer(1)<<detail::index(q);can=gate->monomial();}
        else if(const auto* phase=std::get_if<PhasePolynomial>(&*it)) {
            for(const auto& [mask,a]:phase->angles) {(void)a;support|=mask;}
            for(const auto& [mask,a]:phase->exact_angles) {(void)a;support|=mask;}
        } else if(const auto* walsh=std::get_if<WalshDiagonal>(&*it)) {for(const auto& [mask,a]:walsh->coefficients) {(void)a;support|=mask;}}
        else {
            const auto& event=std::get<QuantumFilter>(*it).event;
            if(const auto* cube=std::get_if<Subcube>(&event.data())) support=cube->mask&all;
            else if(const auto* parity=std::get_if<Parity>(&event.data())) support=parity->mask&all;
            else if(!event.is_all() && !event.is_empty()) support=all;
        }
        if(can && (support&blocked)==0) reverse_.push_back(*it);
        else {blocked|=support;retained.push_back(*it);retained_indices.push_back(source_index);}
    }
    std::reverse(retained.begin(),retained.end());prefix_=source.with_operations(std::move(retained));
    if(!source.layer_ends().empty()) {
        std::reverse(retained_indices.begin(),retained_indices.end());std::vector<std::size_t> ends;
        for(auto end:source.layer_ends()) ends.push_back(std::lower_bound(retained_indices.begin(),retained_indices.end(),end)-retained_indices.begin());
        prefix_=prefix_.with_layer_ends(std::move(ends));
    }

}
QueryPeeler::Result QueryPeeler::resolve(Integer key) const {
    const optimization::NumberProduct product(optimizations_);
    const optimization::NumericBitOperations bits(optimizations_);
    if(key<0 || (key>>detail::index(prefix_.qubits()))!=0) throw std::out_of_range("query key outside register");
    Result result{std::move(key),1};
    for(const auto& op:reverse_) {
        if(const auto* gate=std::get_if<Gate>(&op)) {
            std::size_t row=0;for(std::size_t j=0;j<gate->targets().size();++j)
                if(bits.test(result.key,detail::index(gate->targets()[j]))) row|=std::size_t(1)<<j;
            const auto dim=std::size_t(1)<<gate->targets().size();
            for(std::size_t col=0;col<dim;++col) if(!gate->matrix()[row*dim+col].is_zero()) {
                result.factor=product(result.factor,gate->matrix()[row*dim+col]);
                for(std::size_t j=0;j<gate->targets().size();++j) {
                    const auto q=detail::index(gate->targets()[j]);
                    if((col>>j)&1) bits.set(result.key,q);else bits.unset(result.key,q);
                }
                break;
            }
        } else if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            for(const auto& [mask,value]:phase->trigonometric_terms(optimizations_)) {
                auto z=value;if(tensor_detail::parity(Integer(mask&result.key))) z.imag=-z.imag;result.factor=product(result.factor,Number(z));
            }
        } else if(const auto* walsh=std::get_if<WalshDiagonal>(&op)) {
            Number value;for(const auto& [mask,a]:walsh->coefficients) value=value+(tensor_detail::parity(Integer(mask&result.key))?-a:a);
            result.factor=product(result.factor,value);
        } else if(!std::get<QuantumFilter>(op).event.matches(result.key,optimizations_)) return {std::move(result.key),0};
        if(result.factor.is_zero()) break;
    }
    return result;
}
}

namespace carrier::optimization {
void PrepareOutputFrontier::execute(PeelingRequest r) const {r.plan.prepare(r.source);}
}
