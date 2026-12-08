#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/middle/walsh_spectrum.hpp"
namespace carrier::optimization {
using WalshButterfly=Strategy<Semantic::deferred,Engine::representation,std::vector<Number>&,void>;
class PackedWalshButterfly final : public WalshButterfly {
Policy policy_;
public: explicit PackedWalshButterfly(Policy policy={}):policy_(policy){}
 void execute(std::vector<Number>&) const override;
};
class SequentialWalshButterfly final : public WalshButterfly {
public: void execute(std::vector<Number>&) const override;
};
class SelectedWalshButterfly final : public WalshButterfly {
 Policy policy_;
public:
 explicit SelectedWalshButterfly(Policy policy):policy_(policy){}
 void execute(std::vector<Number>& values) const override {
  if(policy_.enabled("0163")) PackedWalshButterfly(policy_).execute(values);
  else SequentialWalshButterfly{}.execute(values);
 }
};
SelectedWalshButterfly walsh_butterfly(const Policy&);
}
