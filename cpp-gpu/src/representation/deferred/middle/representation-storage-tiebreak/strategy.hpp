#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier::optimization {
struct RepresentationSize {std::size_t units;TensorBackend backend;std::optional<Integer> bytes={},next_work={};};
struct StorageComparison {RepresentationSize candidate,current;};
using StoragePreference=Strategy<Semantic::deferred,Engine::representation,StorageComparison,bool>;
class StrictUnitDecrease final : public StoragePreference {
public:
    bool execute(StorageComparison request) const override {return request.candidate.units<request.current.units;}
};
class StorageCostPreference final : public StoragePreference {
public:
    static Integer cost(RepresentationSize size) {
        if(size.bytes)return *size.bytes;
        const auto overhead=size.backend==TensorBackend::dd?sizeof(Integer)+2*sizeof(std::size_t):sizeof(Integer)+3*sizeof(void*);
        return Integer(size.units)*(sizeof(Number)+overhead);
    }
    bool execute(StorageComparison request) const override {
        return request.candidate.units<=request.current.units && cost(request.candidate)<cost(request.current) &&
            (!request.candidate.next_work || !request.current.next_work || *request.candidate.next_work<=*request.current.next_work);
    }
};
inline bool prefer_representation(StorageComparison request,const optimization::Policy& policy) {
    if(policy.enabled("0048"))return StorageCostPreference{}.execute(request);
    return StrictUnitDecrease{}.execute(request);
}
}
