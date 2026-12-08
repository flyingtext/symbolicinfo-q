#include "contraction/distribution/back/conditional-gpu/strategy.hpp"
#include "carrier/contraction/distribution/back/conditional_mass_batch.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/execution/compute_backend.hpp"
namespace carrier::optimization {
namespace {
struct Interval {Real lo,hi;};
struct Enclosure {Interval real,imag;};
Interval widen(Real lo,Real hi) {
    const auto guard=std::max(std::max(std::abs(lo),std::abs(hi))*0x1p-20f,0x1p-120f);
    return {lo-guard,hi+guard};
}
Interval add(Interval a,Interval b) {return widen(a.lo+b.lo,a.hi+b.hi);}
Interval neg(Interval a) {return {-a.hi,-a.lo};}
Interval product(Interval a,Interval b) {
    if((a.lo==0 && a.hi==0) || (b.lo==0 && b.hi==0)) return {0,0};
    const std::array values{a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
    // Reject any overflow before min/max can hide a NaN.
    for(auto value:values) if(!std::isfinite(value) || std::abs(value)>=1e30f) return {-INFINITY,INFINITY};
    return widen(*std::min_element(values.begin(),values.end()),*std::max_element(values.begin(),values.end()));
}
Enclosure mul(Enclosure a,Enclosure b) {return {add(product(a.real,b.real),neg(product(a.imag,b.imag))),add(product(a.real,b.imag),product(a.imag,b.real))};}
Enclosure sum(Enclosure a,Enclosure b) {return {add(a.real,b.real),add(a.imag,b.imag)};}
Interval norm(Enclosure a) {return add(product(a.real,a.real),product(a.imag,a.imag));}
}
ConditionalBounds BoundedConditionalMass::execute(ConditionalTile request) const {
    const auto input=request.input;const auto width=request.width;const auto lazy=request.lazy;
    if((!lazy && width!=4) || (lazy && (width<13 || (width-5)%8!=0)) || input.empty() || input.size()%width || input.size()>262144)
        throw std::invalid_argument("Invalid conditional tile");
    for(auto value:input) if(!std::isfinite(value) || std::abs(value)>1e15f) return {};
    if(auto gpu=ComputeExecutor::conditional_pairs(input,width,lazy)) return gpu;
    std::vector<std::array<Real,4>> output(input.size()/width);
    Parallel::for_each_cooperative(output.size(),16,[&](std::size_t row) {
        const auto* p=input.data()+row*width;
        auto z=[&](std::size_t offset,bool conjugate=false) {const auto im=conjugate?-p[offset+1]:p[offset+1];return Enclosure{{p[offset],p[offset]},{im,im}};};
        Interval low,high;
        if(!lazy) {
            const auto a=z(0),b=z(2);low=norm(sum(a,b));high=norm(sum(a,{neg(b.real),neg(b.imag)}));
        } else {
            auto value=mul(z(0,true),z(2));const auto wires=(width-5)/8;
            for(std::size_t q=0;q+1<wires;++q) {const auto f=4+q*8;value=mul(value,sum(mul(z(f,true),z(f+4)),mul(z(f+2,true),z(f+6))));}
            const auto f=4+(wires-1)*8;const Interval multiplicity{p[width-1],p[width-1]};
            low=product(mul(mul(value,z(f,true)),z(f+4)).real,multiplicity);
            high=product(mul(mul(value,z(f+2,true)),z(f+6)).real,multiplicity);
        }
        output[row]={low.lo,low.hi,high.lo,high.hi};
    },request.policy);
    for(const auto& row:output) for(auto value:row) if(!std::isfinite(value) || std::abs(value)>=1e30f) return {};
    return output;
}
}
