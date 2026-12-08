#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/sampling/distribution/back/lazy_product_branch.hpp"
namespace carrier::optimization {
struct CertificateRequest {const LazyProductBranch& branch;const std::function<Real()>& random;};
using CertificateStrategy=Strategy<Semantic::distribution,Engine::sampling,CertificateRequest,LazyProductBranch::Choice>;
class CertifiedChoice final : public CertificateStrategy {
public: LazyProductBranch::Choice execute(CertificateRequest) const override;
};
class CompleteChoice final : public CertificateStrategy {
public: LazyProductBranch::Choice execute(CertificateRequest) const override;
};
inline const CertificateStrategy& certificate_strategy(const Policy& policy) {
    static const CertifiedChoice certified;static const CompleteChoice complete;
    return policy.enabled("0085")?static_cast<const CertificateStrategy&>(certified):complete;
}
}
