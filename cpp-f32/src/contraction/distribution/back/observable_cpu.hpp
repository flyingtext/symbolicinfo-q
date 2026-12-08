#pragma once
#include "carrier/common/numeric/number.hpp"
#include <vector>
namespace carrier::observable {
// Execute the compiler's topologically ordered DAG, retaining prior prefix values.
template<class Nodes>
std::vector<Real> evaluate_cpu(const Nodes& nodes,std::vector<Number>& values,const std::vector<std::size_t>& roots) {
    for(std::size_t i=values.size();i<nodes.size();++i){
        Number value=nodes[i].constant;
        for(const auto& [child,c]:nodes[i].edges)value=value+c*values[child];
        values.push_back(std::move(value));
    }
    std::vector<Real> result;result.reserve(roots.size());
    for(auto id:roots)result.push_back(values[id].real());
    return result;
}
}
