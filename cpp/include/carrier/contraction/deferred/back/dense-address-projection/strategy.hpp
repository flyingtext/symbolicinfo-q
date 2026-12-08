#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace carrier::optimization {
inline std::size_t gather_address(const std::vector<std::size_t>& positions,std::size_t key) {
    std::size_t local=0;
    for(std::size_t j=0;j<positions.size();++j)local|=((key>>positions[j])&1)<<j;
    return local;
}
struct AddressPlan {
    std::size_t dimension=0;
    bool indexed=false;
    std::vector<std::uint16_t> table;
    std::vector<std::vector<std::size_t>> positions;
    std::size_t at(std::size_t input,std::size_t key) const {
        return indexed?table[input*dimension+key]:gather_address(positions[input],key);
    }
    std::size_t units() const {std::size_t n=table.size();for(const auto& p:positions)n+=p.size();return n;}
};
struct ProjectionRequest {std::size_t axes;const std::vector<std::vector<std::size_t>>& positions;std::size_t minimum_dimension=32;};
using ProjectionStrategy=Strategy<Semantic::deferred,Engine::contraction,ProjectionRequest,AddressPlan>;
inline void validate_projection(ProjectionRequest r) {
    if(r.axes>16)throw std::invalid_argument("projection axes exceed bounded local addresses");
    const auto dimension=std::size_t(1)<<r.axes;
    if(r.positions.size()>65536/dimension)throw std::invalid_argument("projection cell budget exceeded");
    for(const auto& row:r.positions){if(row.size()>r.axes)throw std::invalid_argument("projection row exceeds scope");std::size_t used=0;for(auto p:row){if(p>=r.axes || (used&(std::size_t(1)<<p)))throw std::invalid_argument("invalid projection position");used|=std::size_t(1)<<p;}}
}
class GatheredProjection final : public ProjectionStrategy {
public: AddressPlan execute(ProjectionRequest r) const override {validate_projection(r);return {std::size_t(1)<<r.axes,false,{},r.positions};}
};
class IndexedProjection final : public ProjectionStrategy {
public: AddressPlan execute(ProjectionRequest r) const override {
    validate_projection(r);const auto dimension=std::size_t(1)<<r.axes;
    if(dimension<r.minimum_dimension)return GatheredProjection{}.execute(r);
    AddressPlan result;result.dimension=dimension;result.indexed=true;result.table.resize(dimension*r.positions.size());
    for(std::size_t i=0;i<r.positions.size();++i){std::vector<std::size_t> masks(r.axes);
        for(std::size_t j=0;j<r.positions[i].size();++j)masks[r.positions[i][j]]=std::size_t(1)<<j;
        auto* table=result.table.data()+i*dimension;table[0]=0;
        for(std::size_t key=1;key<dimension;++key)table[key]=table[key&(key-1)]|masks[std::countr_zero(key)];
    }
    return result;
}
};
inline const ProjectionStrategy& projection_strategy(const Policy& policy) {
    static const IndexedProjection indexed;static const GatheredProjection gathered;
    return policy.enabled("0041")?static_cast<const ProjectionStrategy&>(indexed):gathered;
}
}
