#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <memory>
namespace carrier {class LazyProductBranch;}
namespace carrier::optimization {
struct ChildRequest {const LazyProductBranch& parent;bool high;bool* created;};
using ChildStrategy=Strategy<Semantic::distribution,Engine::sampling,ChildRequest,std::shared_ptr<LazyProductBranch>>;
class SelectedChild final : public ChildStrategy {
public: std::shared_ptr<LazyProductBranch> execute(ChildRequest) const override;
};
class PrefixQuery final : public ChildStrategy {
public: std::shared_ptr<LazyProductBranch> execute(ChildRequest r) const override {if(r.created)*r.created=false;return {};}
};
inline const ChildStrategy& child_strategy(const Policy& policy) {
    static const SelectedChild selected;static const PrefixQuery prefix;
    return policy.enabled("0090")?static_cast<const ChildStrategy&>(selected):prefix;
}
}
