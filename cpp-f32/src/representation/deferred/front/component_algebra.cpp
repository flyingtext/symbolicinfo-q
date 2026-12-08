#include "carrier/representation/deferred/front/component_algebra.hpp"
#include "carrier/representation/deferred/middle/component_algebra.hpp"
#include <set>
namespace carrier {
std::optional<circuit::Candidate> recognize_component_algebra(std::span<const QuantumOperation> ops,const Integer& width,optimization::Policy policy,std::size_t* scanned) {
    if(scanned)*scanned=1;
    if(!policy.enabled("0076") || ops.size()<8 || ops.size()>4096 || algebra_clifford(ops))return {};
    std::set<Integer> wires;
    for(const auto& op:ops){auto support=algebra_support(op);if(!support)return {};for(const auto& q:*support){if(q<0 || q>=width)throw std::out_of_range("algebra candidate wire");wires.insert(q);}}
    if(wires.size()<=3 && ops.size()<16)return {};
    const auto reduced=cancel_operator_inverses(ops);
    // Only protect a complete algebraic region when its residual is compact.
    // A few cancellations in an otherwise generic wide circuit belong to the
    // normal compiler, whose other transformations must remain available.
    if(reduced.size()<ops.size() && reduced.size()>1 && !operator_components(reduced))return {};
    if(reduced.size()==ops.size()) {
        auto groups=operator_components(ops);if(!groups || (groups->size()<2 && ops.size()<16))return {};
        bool repeated=false;for(const auto& c:*groups)repeated|=c.operations.size()>1;if(!repeated)return {};
    }
    if(scanned)*scanned=ops.size();
    return circuit::Candidate{ops.size(),{wires.begin(),wires.end()},{},"component-algebra"};
}
}
