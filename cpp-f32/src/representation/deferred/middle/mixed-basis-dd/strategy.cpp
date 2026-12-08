#include "representation/deferred/middle/mixed-basis-dd/strategy.hpp"
#include "carrier/representation/deferred/middle/circuit_compile_checkpoint.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <set>
namespace carrier {
QuantumCircuit CircuitCompiler::mixed_basis_impl(const QuantumCircuit& source,std::size_t block_depth,optimization::Policy policy) {
 auto result=source.with_matrix_sharing(policy.enabled("0162",source.matrix_sharing()));
 auto flatten=[&](const QuantumCircuit& circuit) {
  CircuitCompileCheckpoint state(circuit,policy);
  while(!state.complete_){state.step();++state.work_;}
  return state.snapshot();
 };
    // A local Walsh frame represents physical = H(frame) * stored. Flush at
    // non-gate boundaries so filters and all public results retain their basis.
    auto candidate=[&](std::size_t block_depth) {
    auto framed=result; framed.operations_.clear();
    std::set<Integer> frame;
    auto flush=[&] {
        for(const auto& q:frame) framed.operations_.emplace_back(Gate::h(q,policy).with_matrix_sharing(result.matrix_sharing()));
        frame.clear();
    };
    std::size_t position=0;
    for(const auto& op:result.operations_) {
        if(block_depth && position++%block_depth==0) flush();
        const auto* gate=std::get_if<Gate>(&op);
        if(!gate) {flush();framed.operations_.push_back(op);continue;}
        if(gate->hadamard_) {
            const auto q=gate->targets().front();
            if(frame.contains(q)) frame.erase(q); else frame.insert(q);
            continue;
        }
        auto converted=*gate;
        for(const auto& target:gate->targets()) if(frame.contains(target)) {converted.symbolic_phase_.reset();converted.symbolic_matrix_.reset();break;}
        const auto dim=std::size_t(1)<<gate->targets().size();
        for(std::size_t q=0;q<gate->targets().size();++q) if(frame.contains(gate->targets()[q])) {
            const auto bit=std::size_t(1)<<q;
            for(std::size_t rb=0;rb<dim;rb+=2*bit) for(std::size_t r=rb;r<rb+bit;++r)
                for(std::size_t cb=0;cb<dim;cb+=2*bit) for(std::size_t c=cb;c<cb+bit;++c) {
                    auto& m=converted.matrix_;
                    const auto a=m[r*dim+c], b=m[r*dim+c+bit], d=m[(r+bit)*dim+c+bit], e=m[(r+bit)*dim+c];
                    m[r*dim+c]=(a+b+e+d)/Number(2);
                    m[r*dim+c+bit]=(a-b+e-d)/Number(2);
                    m[(r+bit)*dim+c]=(a+b-e-d)/Number(2);
                    m[(r+bit)*dim+c+bit]=(a-b-e+d)/Number(2);
                }
        }
        converted.refresh_structure(); framed.operations_.emplace_back(std::move(converted));
    }
    flush(); return flatten(framed);
    };
    auto score=[](const QuantumCircuit& circuit) {
        Integer entries=0;
        for(const auto& op:circuit.operations_) if(const auto* gate=std::get_if<Gate>(&op))
            for(const auto& value:gate->matrix()) if(!value.is_zero()) ++entries;
        return std::make_pair(entries,circuit.operations_.size());
    };
    auto best=result;
    auto depths=block_depth?std::vector<std::size_t>{block_depth}:std::vector<std::size_t>{0,4,16};
    if(score(result).first>16384) std::erase_if(depths,[](auto depth){return depth!=0;});
    std::vector<std::optional<QuantumCircuit>> trials(depths.size());
    Parallel::for_each(depths.size(),result.operations_.size()>=32?1:depths.size()+1,[&](std::size_t i){trials[i]=candidate(depths[i]);},policy);
    for(auto& framed:trials) if(score(*framed)<score(best)) best=std::move(*framed);
    result=std::move(best);
    return result;
}
}
namespace carrier::optimization {
QuantumCircuit SelectWalshBasis::execute(MixedBasisRequest r) const {return CircuitCompiler::mixed_basis_impl(r.source,r.block_depth,r.policy);}
}
