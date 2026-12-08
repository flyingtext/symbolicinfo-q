#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
namespace carrier::optimization {
class SymbolicOwnedIdentity final : public StageAction<Semantic::deferred,Engine::representation> {
    bool owned_;
public:
    explicit SymbolicOwnedIdentity(const Policy& policy):owned_(policy.enabled("0040")){}
    template<class Scalar,class Accumulate>
    Scalar sum(Scalar owned,const Scalar& other,Accumulate accumulate) const {
        if(owned_) {accumulate(owned,other);return owned;}
        Scalar copied=owned;accumulate(copied,other);return copied;
    }
    template<class Scalar,class Multiply>
    Scalar product(const Scalar& a,const Scalar& b,const Scalar& one,Multiply multiply) const {
        if(owned_) {
            if(a.zero() || b.zero())return {};
            if(a==one)return b;
            if(b==one)return a;
        }
        return multiply(a,b);
    }
};
}
