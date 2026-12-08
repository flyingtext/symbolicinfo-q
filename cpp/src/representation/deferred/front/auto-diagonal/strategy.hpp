#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <optional>
#include <cmath>
namespace carrier::optimization {
using DiagonalLogStrategy=Strategy<Semantic::deferred,Engine::representation,const Gate&,std::optional<std::vector<Complex>>>;
class WalshDiagonalLog final : public DiagonalLogStrategy {
public: std::optional<std::vector<Complex>> execute(const Gate& gate) const override {
 if(!gate.diagonal())return {};
 const auto dim=std::size_t(1)<<gate.targets().size();std::vector<Complex> coefficients(dim);
 for(std::size_t k=0;k<dim;++k){auto z=gate.matrix()[k*dim+k].complex();const Real norm=z.real*z.real+z.imag*z.imag;if(norm<=0)return {};using std::atan2;using std::log;coefficients[k]={Real(atan2(z.imag,z.real)),Real(log(norm)/2)};}
 for(std::size_t stride=1;stride<dim;stride*=2)for(std::size_t base=0;base<dim;base+=2*stride)for(std::size_t j=0;j<stride;++j){auto a=coefficients[base+j],b=coefficients[base+j+stride];coefficients[base+j]={Real(a.real+b.real),Real(a.imag+b.imag)};coefficients[base+j+stride]={Real(a.real-b.real),Real(a.imag-b.imag)};}
 for(auto& c:coefficients){c.real/=Real(dim);c.imag/=Real(dim);}return coefficients;
 }
};
class GeneralDiagonalGate final : public DiagonalLogStrategy {
public: std::optional<std::vector<Complex>> execute(const Gate&) const override{return {};}
};
inline const DiagonalLogStrategy& diagonal_log(const Policy& policy){static const WalshDiagonalLog optimized;static const GeneralDiagonalGate reference;return policy.enabled("0150")?static_cast<const DiagonalLogStrategy&>(optimized):reference;}
template<class Layer,class Rows> bool lower_diagonal(const Gate& gate,Layer& layer,const Rows& rows,const Policy& policy){
 auto coefficients=diagonal_log(policy).execute(gate);if(!coefficients)return false;
 for(std::size_t k=0;k<coefficients->size();++k){typename Rows::value_type mapped=0;for(std::size_t j=0;j<gate.targets().size();++j)if((k>>j)&1)mapped^=rows[detail::index(gate.targets()[j])];auto c=(*coefficients)[k];if(c.real!=0){if constexpr(requires {layer.numeric_phase;})layer.numeric_phase.add(Integer(mapped),c.real);else layer.phase.angles[Integer(mapped)]+=c.real;}if(c.imag!=0)layer.log_scales[Integer(mapped)]+=c.imag;}
 return true;
}
}
