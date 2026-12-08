#include "representation/deferred/middle/parity-phase/command.hpp"
namespace carrier::optimization {
// Compress closed CX/parity-phase networks in one forward pass. Keeping the
// original block when its affine map is not identity preserves all residual
// permutations and lets the general compiler handle unsupported boundaries.
QuantumCircuit CompactParityFrame::execute(ParityPhaseRequest request) const {
    const auto& source=request.source;
    std::vector<QuantumOperation> output;
    const auto& ops=source.operations();
    const auto cx_matrix=Gate::cx(0,1,request.policy).matrix();
    auto is_cx=[&](const QuantumOperation& op) {
        const auto* gate=std::get_if<Gate>(&op);
        return gate && gate->targets().size()==2 && gate->matrix()==cx_matrix;
    };
    for(std::size_t begin=0;begin<ops.size();) {
        if(const auto* phase=std::get_if<PhasePolynomial>(&ops[begin]);phase &&
           (begin+1==ops.size() || (!std::holds_alternative<PhasePolynomial>(ops[begin+1]) &&
            !is_cx(ops[begin+1])))) {
            output.push_back(ops[begin++]);continue;
        }
        std::size_t end=begin, phases=0;
        std::map<Integer,Integer> rows;
        PhasePolynomial accumulated;
        auto row=[&](const Integer& q)->Integer& {
            return rows.try_emplace(q,detail::bit(q)).first->second;
        };
        for(;end<ops.size();++end) {
            if(const auto* phase=std::get_if<PhasePolynomial>(&ops[end])) {
                ++phases;
                auto transform=[&](Integer mask) {
                    Integer mapped=0;
                    while(mask!=0) {
                        Integer q=boost::multiprecision::lsb(mask);
                        mapped^=row(q);mask&=mask-1;
                    }
                    return mapped;
                };
                for(const auto& [mask,a]:phase->angles) accumulated.angles[transform(mask)]+=a;
                for(const auto& [mask,a]:phase->exact_angles) {
                    auto& value=accumulated.exact_angles[transform(mask)];value=value+a;
                }
            } else if(const auto* gate=std::get_if<Gate>(&ops[end]);is_cx(ops[end])) {
                const Integer control=row(gate->targets()[0]);row(gate->targets()[1])^=control;
            } else break;
        }
        bool closed=true;
        for(const auto& [q,mask]:rows) if(mask!=detail::bit(q)) {closed=false;break;}
        if(phases>=8 && closed) output.emplace_back(std::move(accumulated));
        else output.insert(output.end(),ops.begin()+begin,ops.begin()+end);
        if(end==begin) output.push_back(ops[end++]);
        begin=end;
    }
    return source.with_operations(std::move(output));
}

}
