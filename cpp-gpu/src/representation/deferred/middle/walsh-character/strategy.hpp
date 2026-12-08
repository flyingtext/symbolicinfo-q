#pragma once
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
namespace carrier::optimization {
struct CharacterRequest {const std::map<Integer,Number>& coefficients;const std::vector<Integer>& wires;const Policy& policy;};
struct CharacterSplit {std::vector<Factor> factors;std::map<Integer,Number> residual;};
using CharacterStrategy=Strategy<Semantic::deferred,Engine::representation,CharacterRequest,std::optional<CharacterSplit>>;
class LocalCharacters final : public CharacterStrategy {
public: std::optional<CharacterSplit> execute(CharacterRequest r) const override {
 const NumericBitOperations bits(r.policy);
 Integer support=0,common=(Integer(1)<<r.wires.size())-1;
 for(const auto& [mask,value]:r.coefficients)if(!value.is_zero()){support|=mask;common&=mask;}
 if(support==0 || common==0)return {};
 CharacterSplit result;
 for(std::size_t q=0;q<r.wires.size();++q)if(bits.test(common,q))result.factors.push_back({{r.wires[q]},{{0,1},{1,-1}}});
 for(const auto& [mask,value]:r.coefficients)if(!value.is_zero())result.residual.emplace(mask^common,value);
 return result;
 }
};
class JointCharacter final : public CharacterStrategy {public: std::optional<CharacterSplit> execute(CharacterRequest) const override{return {};}};
inline const CharacterStrategy& walsh_character(const Policy& policy){static const LocalCharacters local;static const JointCharacter joint;return policy.enabled("0074")?static_cast<const CharacterStrategy&>(local):joint;}
}
