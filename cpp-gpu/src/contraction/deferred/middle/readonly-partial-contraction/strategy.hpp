#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier::optimization {
class PartialContraction : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    virtual Number contract(const AdaptiveFactor&,const Integer&,const Integer&,const Policy&) const=0;
    virtual AdaptiveFactor conditioned(const AdaptiveFactor&,const Integer&,bool,const Policy&) const=0;
    virtual AdaptiveFactor summed(const AdaptiveFactor&,const Integer&,const RepresentationPolicy&) const=0;
};
class CompressedPartialContraction final : public PartialContraction {
public:
    Number contract(const AdaptiveFactor&,const Integer&,const Integer&,const Policy&) const override;
    AdaptiveFactor conditioned(const AdaptiveFactor&,const Integer&,bool,const Policy&) const override;
    AdaptiveFactor summed(const AdaptiveFactor&,const Integer&,const RepresentationPolicy&) const override;
};
class EnumeratedPartialContraction final : public PartialContraction {
public:
    Number contract(const AdaptiveFactor&,const Integer&,const Integer&,const Policy&) const override;
    AdaptiveFactor conditioned(const AdaptiveFactor&,const Integer&,bool,const Policy&) const override;
    AdaptiveFactor summed(const AdaptiveFactor&,const Integer&,const RepresentationPolicy&) const override;
};
const PartialContraction& partial_contraction(const Policy&);
}
