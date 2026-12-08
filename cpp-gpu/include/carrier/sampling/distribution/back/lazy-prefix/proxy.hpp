#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/exact_complex.hpp"
#include <vector>
namespace carrier::optimization {
class ProductPrefixes final : public StageAction<Semantic::distribution,Engine::sampling> {
    bool enabled_=false;
public:
    std::vector<std::vector<Rational>> norms;
    std::vector<std::vector<ExactComplex>> overlaps;
    bool enabled() const {return enabled_;}
    std::size_t units() const {std::size_t n=0;for(const auto& row:norms)n+=row.size();for(const auto& row:overlaps)n+=row.size();return n;}
    template<class Terms> void prepare(const Terms& terms,const Policy& policy) {
        norms.clear();overlaps.clear();enabled_=policy.enabled("0084");
        if(!enabled_)return;
        const auto count=terms.size();norms.resize(count);overlaps.resize(count*count);
        for(std::size_t i=0;i<count;++i) {
            auto& values=norms[i];values.push_back(Rational(1));
            for(const auto& wire:terms[i].wires)values.push_back(values.back()*(wire[0].norm()+wire[1].norm()));
            for(std::size_t j=i+1;j<count;++j) {
                auto& prefix=overlaps[i*count+j];prefix.push_back(ExactComplex{1,0});
                for(std::size_t q=0;q<terms[i].wires.size();++q) {
                    const auto& a=terms[i].wires[q];const auto& b=terms[j].wires[q];
                    prefix.push_back(prefix.back()*(a[0]*b[0].conjugated()+a[1]*b[1].conjugated()));
                }
            }
        }
    }
};
}
