#include "carrier/representation/deferred/middle/boolean_phase.hpp"
#include <bit>
namespace carrier::structure {
std::optional<BooleanXor> boolean_xor(const Gate& g) {
    if(!g.monomial() || g.diagonal())return {};
    const auto width=g.targets().size(), n=std::size_t(1)<<width;
    std::vector<std::size_t> outputs(n);std::size_t changed=0;
    for(std::size_t x=0;x<n;++x)for(std::size_t y=0;y<n;++y)if(!(g.matrix()[y*n+x]==Number(0))) {
        if(!(g.matrix()[y*n+x]==Number(1)))return {};
        outputs[x]=y;changed|=x^y;
    }
    if(!std::has_single_bit(changed))return {};
    const auto target=std::size_t(std::countr_zero(changed));
    BooleanXor result{g.targets()[target],{},std::vector<bool>(n/2)};
    for(std::size_t q=0;q<width;++q)if(q!=target)result.controls.push_back(g.targets()[q]);
    for(std::size_t c=0;c<n/2;++c) {
        const auto x=(c&(changed-1))|((c&~(changed-1))<<1);
        if((outputs[x]^x)!=(outputs[x|changed]^(x|changed)))return {};
        result.truth[c]=(outputs[x]^x)!=0;
    }
    return result;
}
bool boolean_phase_operation(const QuantumOperation& op) {
    if(std::holds_alternative<PhasePolynomial>(op))return true;
    const auto* g=std::get_if<Gate>(&op);if(!g)return false;
    if(g->diagonal())return true;
    const auto c=clifford(*g);
    return c==Clifford::x || c==Clifford::cx || c==Clifford::swap || boolean_xor(*g).has_value();
}
}
