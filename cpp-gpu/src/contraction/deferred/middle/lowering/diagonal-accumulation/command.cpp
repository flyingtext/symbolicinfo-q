#include "contraction/deferred/middle/lowering/diagonal-accumulation/command.hpp"
#include <bit>
namespace carrier::optimization {
std::optional<std::vector<DiagonalRun>> PrepareDiagonalRuns::execute(
    std::span<const QuantumOperation> operations,std::size_t& work) const {
    std::vector<DiagonalRun> runs;
    for(std::size_t i=0;i<operations.size();++i) {
        if(!work)return {};
        --work;
        const auto& op=operations[i];
        bool diagonal=false;
        std::size_t terms=0;
        if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            diagonal=true;terms=phase->angles.size()+phase->exact_angles.size();
        } else if(const auto* walsh=std::get_if<WalshDiagonal>(&op)) {
            diagonal=true;terms=walsh->coefficients.size();
        } else if(const auto* gate=std::get_if<Gate>(&op)) diagonal=gate->diagonal();
        if(terms>work)return {};
        work-=terms;
        // Filters and all non-diagonal operations are conservative barriers.
        if(diagonal && !runs.empty() && runs.back().diagonal)runs.back().end=i+1;
        else runs.push_back({i,i+1,diagonal});
    }
    return runs;
}
std::vector<QuantumOperation> PrepareDiagonalRuns::lower(
    std::span<const QuantumOperation> source,std::size_t& work,Policy policy) const {
    std::vector<QuantumOperation> result;result.reserve(source.size());
    for(const auto& op:source) {
        const auto* gate=std::get_if<Gate>(&op);
        if(!gate || !gate->diagonal()){result.push_back(op);continue;}
        if(gate->symbolic_phase() && policy.enabled("0075") && work>=2) {
            work-=2;
            // diag(1, exp(i theta)) = exp(i theta/2) exp(-i theta chi_q/2).
            const auto half=*gate->symbolic_phase()*SymbolicReal::rational(Rational(1)/2);
            PhasePolynomial phase;
            phase.exact_angles.emplace(0,half);
            phase.exact_angles.emplace(Integer(1)<<detail::index(gate->targets().at(0)),-half);
            result.emplace_back(std::move(phase));
            continue;
        }
        const auto width=gate->targets().size();
        const Integer dimension=Integer(1)<<width;
        const Integer cost=dimension*(2*Integer(width)+1);
        if(cost>work){result.push_back(op);continue;}
        work-=cost.convert_to<std::size_t>();
        const auto n=dimension.convert_to<std::size_t>();
        std::vector<Number> coefficients;coefficients.reserve(n);
        for(std::size_t x=0;x<n;++x)coefficients.push_back(gate->matrix()[x*n+x]);
        // Local normalized FWHT. No whole-register state or table is formed.
        for(std::size_t stride=1;stride<n;stride*=2)
            for(std::size_t base=0;base<n;base+=2*stride)
                for(std::size_t j=0;j<stride;++j) {
                    const auto lo=coefficients[base+j],hi=coefficients[base+j+stride];
                    coefficients[base+j]=(lo+hi)/Number(2);
                    coefficients[base+j+stride]=(lo-hi)/Number(2);
                }
        WalshDiagonal walsh;
        for(std::size_t mask=0;mask<n;++mask)if(!coefficients[mask].is_zero()) {
            Integer global=0;
            for(std::size_t j=0;j<width;++j)if((mask>>j)&1)
                global|=Integer(1)<<detail::index(gate->targets()[j]);
            walsh.coefficients.emplace(std::move(global),std::move(coefficients[mask]));
        }
        result.emplace_back(std::move(walsh));
    }
    return result;
}
}
