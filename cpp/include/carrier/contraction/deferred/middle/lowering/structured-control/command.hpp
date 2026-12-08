#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier::optimization {
class LowerControlled final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    static CarrierSlice execute(const CarrierSlice&);
};
}
namespace carrier { circuit::Rewrite lower_controlled_rule(const CarrierSlice&,std::size_t); }
