#include "carrier/representation/deferred/front/product_update.hpp"
#include "carrier/representation/deferred/middle/product_update.hpp"
#include <set>
namespace carrier {
std::optional<circuit::Candidate> recognize_product_update(std::span<const QuantumOperation> ops,const Integer& width,optimization::Policy policy,std::size_t* scanned) {
    if(scanned)*scanned=1;
    if(!policy.enabled("0076") || ops.size()<3 || ops.size()>4096)return {};
    if(!product_update_pattern(ops))return {};
    // Collect only touched wires; never allocate by the physical register size.
    std::set<Integer> touched;
    for(const auto& op:ops)for(const auto& q:std::get<Gate>(op).targets()) {
        if(q<0 || q>=width)throw std::out_of_range("product update wire");
        touched.insert(q);
    }
    if(scanned)*scanned=ops.size();
    return circuit::Candidate{ops.size(),{touched.begin(),touched.end()},{},"product-update"};
}
}
