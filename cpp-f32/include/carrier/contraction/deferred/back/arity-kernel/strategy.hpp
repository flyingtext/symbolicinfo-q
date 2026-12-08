#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
namespace carrier::optimization {
using AritySelection=Strategy<Semantic::deferred,Engine::contraction,std::size_t,std::size_t>;
class FixedArity final : public AritySelection {
public: std::size_t execute(std::size_t count) const override {return count>=1 && count<=4?count:0;}
};
class DynamicArity final : public AritySelection {
public: std::size_t execute(std::size_t) const override {return 0;}
};
inline const AritySelection& arity_selection(const Policy& policy) {
    static const FixedArity fixed;static const DynamicArity dynamic;
    return policy.enabled("0156")?static_cast<const AritySelection&>(fixed):dynamic;
}
template<class Function> decltype(auto) dispatch_arity(std::size_t count,const Policy& policy,Function&& function) {
    switch(arity_selection(policy).execute(count)) {
    case 1:return function.template operator()<1>();
    case 2:return function.template operator()<2>();
    case 3:return function.template operator()<3>();
    case 4:return function.template operator()<4>();
    default:return function.template operator()<0>();
    }
}
}
