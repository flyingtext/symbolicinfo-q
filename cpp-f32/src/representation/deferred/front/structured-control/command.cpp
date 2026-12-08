#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <set>
namespace carrier {
ControlledGate::ControlledGate(std::vector<Integer> controls,Gate kernel,std::optional<Integer> pattern)
 : controls_(std::move(controls)),kernel_(std::move(kernel)),
   pattern_(pattern?*pattern:(Integer(1)<<controls_.size())-1) {
    if(pattern_<0 || (pattern_>>controls_.size())!=0)throw std::invalid_argument("control pattern outside controls");
    std::set<Integer> seen(kernel_.targets().begin(),kernel_.targets().end());
    for(const auto& q:controls_)if(q<0 || !seen.insert(q).second)
        throw std::invalid_argument("duplicate or overlapping control");
}
std::vector<Integer> ControlledGate::support() const {
    auto out=controls_;out.insert(out.end(),kernel_.targets().begin(),kernel_.targets().end());return out;
}
}
