#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <vector>
namespace carrier::optimization {
template<class Prepare,class Create> struct InitialOutputRequest {
    bool input_ready;
    const std::vector<Complex>& cached;
    Prepare prepare;
    Create create;
};
template<class Prepare,class Create>
class RetainedInitialOutput final : public Strategy<Semantic::individual,Engine::contraction,
                                                    InitialOutputRequest<Prepare,Create>,std::vector<Complex>> {
public:
    std::vector<Complex> execute(InitialOutputRequest<Prepare,Create> request) const override {
        request.prepare();return request.cached;
    }
};
template<class Prepare,class Create>
class TransientInitialOutput final : public Strategy<Semantic::individual,Engine::contraction,
                                                     InitialOutputRequest<Prepare,Create>,std::vector<Complex>> {
public:
    std::vector<Complex> execute(InitialOutputRequest<Prepare,Create> request) const override {
        return request.input_ready?request.cached:request.create();
    }
};
template<class Prepare,class Create>
std::vector<Complex> initial_output(bool ready,const std::vector<Complex>& cached,Prepare prepare,Create create,const Policy& policy) {
    static const TransientInitialOutput<Prepare,Create> optimized;
    static const RetainedInitialOutput<Prepare,Create> reference;
    using Interface=Strategy<Semantic::individual,Engine::contraction,InitialOutputRequest<Prepare,Create>,std::vector<Complex>>;
    const Interface& strategy=policy.enabled("0153")?static_cast<const Interface&>(optimized):reference;
    return strategy.execute({ready,cached,std::move(prepare),std::move(create)});
}
}
