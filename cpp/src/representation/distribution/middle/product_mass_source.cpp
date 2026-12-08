#include "carrier/representation/distribution/middle/product_mass_source.hpp"
namespace carrier {
std::shared_ptr<const ProductMassSource> ProductMassSource::compile(const ProductStateSum& source) {
    // Bound optional exact-rational workspace; larger states keep their existing
    // Boost decimal contraction. This is backend selection, never truncation.
    if(source.qubits_>12 || source.terms_.size()<2 || source.terms_.size()>16) return {};
    auto result=std::make_shared<ProductMassSource>();result->qubits_=source.qubits_;
    for(const auto& term:source.terms_) {
        const auto scale=ExactComplex::from(term.scale);if(!scale) return {};
        Term exact;exact.scale=*scale;
        for(const auto& pair:term.wires) {
            const auto a=ExactComplex::from(pair[0]),b=ExactComplex::from(pair[1]);if(!a||!b) return {};
            exact.wires.push_back({*a,*b});
        }
        result->terms_.push_back(std::move(exact));
    }
    return result;
}
ProductMassSource::Stats ProductMassSource::stats() const {
    return {Integer(cross_.load()),Integer(skipped_.load()),Integer(decisions_.load())};
}
}
