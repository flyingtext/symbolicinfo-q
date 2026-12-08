#include "../../src/contraction/deferred/middle/small-interaction-bitsets/strategy.hpp"
#include "../../src/contraction/deferred/back/local-variable-ordinals/strategy.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location l=std::source_location::current()){if(!v)throw std::runtime_error("min-fill check at "+std::to_string(l.line()));}
int main(){try {
 for(bool enabled:{false,true}) {
  auto policy=Policy{}.with("0136",enabled);check((dynamic_cast<const LimbPopulation*>(&population(policy))!=nullptr)==enabled);
  for(unsigned bits:{0,1,63,64,65,127,128,129,257})check(population(policy).execute(Integer((Integer(1)<<bits)-1))==bits);
  check(population(policy).execute(Integer((Integer(1)<<500)|(Integer(1)<<63)))==2);
  bool rejected=false;try{population(policy).execute(Integer(-1));}catch(const std::invalid_argument&){rejected=true;}check(rejected);
 }
 const Integer base=Integer(1)<<200;NeighborScopes star;std::set<Integer> leaves;
 for(unsigned i=1;i<=130;++i){star.push_back({base,base+i});star.push_back(star.back());leaves.insert(base+i);}
 for(bool direct:{true,false,true})for(bool bits:{false,true})for(bool limbs:{false,true}) {
  auto policy=Policy{}.with("0024",direct).with("0037",bits).with("0136",limbs);auto graph=neighbor_graph(star,policy);auto current_leaves=leaves;
  check((dynamic_cast<BitsetNeighbors*>(graph.get())!=nullptr)==bits);
  check(graph->score(base)==std::pair<std::size_t,std::size_t>{8385,130});
  for(unsigned i=1;i<=130;++i)check(graph->score(base+i)==std::pair<std::size_t,std::size_t>{0,1});
  graph->eliminate(base,current_leaves);for(unsigned i=1;i<=130;++i)check(graph->score(base+i)==std::pair<std::size_t,std::size_t>{0,129});
  current_leaves.erase(base+1);graph->eliminate(base+1,current_leaves);check(graph->score(base+2)==std::pair<std::size_t,std::size_t>{0,128});
 }
 const ContractionPlan::Scopes scopes{{base,base+1,base+2},{base+1,base+3},{base+2,base+3},{base+3,base+4}};const std::set<Integer> retained{base+4};
 const auto baseline=OriginalLabels{}.execute({scopes,retained,1,99,nullptr,Policy{}.with("0037",false).with("0136",false)});
 for(bool direct:{true,false,true})for(bool bits:{false,true})for(bool limbs:{false,true})for(bool ordinals:{false,true}) {
  auto policy=Policy{}.with("0024",direct).with("0037",bits).with("0136",limbs).with("0046",ordinals);
  const auto plan=label_planner(policy).execute({scopes,retained,1,99,nullptr,policy});
  check(plan.work()==baseline.work() && plan.width()==baseline.width() && plan.output_scopes()==baseline.output_scopes() && plan.largest_scope()==baseline.largest_scope() && plan.execution_cost()==baseline.execution_cost());
  std::vector<AdaptiveFactor> factors;for(const auto& scope:scopes){Factor f{scope,{}};for(unsigned key=0;key<(1u<<scope.size());++key)f.entries.emplace(key,Number(Integer(key+1)));factors.emplace_back(f,policy);}
  auto result=plan.execute(factors,RepresentationPolicy{false,false,0,4,policy});
  for(unsigned bit=0;bit<2;++bit){Number expected;for(unsigned key=0;key<32;++key)if((key>>4)==bit){Number product=1;for(const auto& f:factors){Integer local=0;for(unsigned j=0;j<f.variables().size();++j)if((key>>(f.variables()[j]-base).convert_to<unsigned>())&1)local|=Integer(1)<<j;product=product*f.at(local);}expected=expected+product;}Number actual=1;for(const auto& f:result)actual=actual*f.at(f.variables().empty()?Integer(0):Integer(bit));check(actual==expected);}
  const auto compiled=ContractionPlan::compile(scopes,retained,policy);check(compiled.output_scopes()==baseline.output_scopes());
 }
 std::cout<<"min-fill: limb/bit population, negative guard, multi-limb star/clique scores, duplicate scopes, 200-bit labels and crossed numeric-bit/graph/population/ordinal policies with independent contraction passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
