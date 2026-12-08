#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <array>
namespace carrier::optimization {
struct RxKernel {
 bool enabled;
 bool accepts(const std::array<Complex,4>& m) const {return enabled && m[0]==m[3] && m[1]==m[2] && m[0].imag==0 && m[1].real==0;}
 void apply(const std::array<Complex,4>& m,Complex& x,Complex& y) const {
  const auto a=x,b=y;const auto& c=m[0].real;const auto& s=m[1].imag;
  x={Real(c*a.real-s*b.imag),Real(c*a.imag+s*b.real)};
  y={Real(c*b.real-s*a.imag),Real(c*b.imag+s*a.real)};
 }
};
using RxStrategy=Strategy<Semantic::deferred,Engine::contraction,std::monostate,RxKernel>;
class RealRxArithmetic final:public RxStrategy {public:RxKernel execute(std::monostate) const override{return {true};}};
class ComplexMatrixArithmetic final:public RxStrategy {public:RxKernel execute(std::monostate) const override{return {false};}};
inline RxKernel rx_kernel(const Policy& p){static const RealRxArithmetic rx;static const ComplexMatrixArithmetic general;const RxStrategy& selected=p.enabled("0112")?static_cast<const RxStrategy&>(rx):general;return selected.execute({});}
}
