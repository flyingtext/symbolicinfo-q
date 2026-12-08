#include "../../src/contraction/deferred/back/exact-slicing-workspace/strategy.hpp"
#include "carrier/representation/deferred/middle/factor_network.hpp"
#include "../../src/contraction/deferred/middle/memo-aware-slice-ranking/strategy.hpp"
#include <iostream>
#include <source_location>
#include "../../src/contraction/deferred/back/gray-worker-workspace/strategy.hpp"
#include "../../src/contraction/deferred/back/slice-memo-outer-contraction/proxy.hpp"
#include "../../src/contraction/deferred/back/outer/strategy.hpp"
using namespace carrier;
void check(bool b,std::source_location location=std::source_location::current()){if(!b)throw std::runtime_error("slice ranking check failed at "+std::to_string(location.line()));}
int main(){try{
 for(bool adaptive:{true,false,true}) {
  RepresentationPolicy policy;policy.optimizations=policy.optimizations.with("0008",adaptive).with("0072",false).with("0009",false);
  const std::vector<AdaptiveFactor> input{
   AdaptiveFactor(Factor{{0},{{0,1},{1,2}}}),
   AdaptiveFactor(Factor{{10,11},{{0,1},{1,2},{2,3},{3,4}}})};
  ContractionPlan::ConditioningStats stats;
  auto result=ContractionPlan::sliced(input,policy,{},1,65536,Integer(1)<<30,&stats,false);
  check(bool(result));Number value=1;for(const auto& factor:*result)value=value*factor.at(0);
  check(value==Number(30));check(stats.assignments==(adaptive?2:4));
 }

 for(bool enabled:{true,false,true})for(int exponent:{-3,0,3}) {
  FactorNetworkResult boundary;boundary.optimizations=optimization::Policy{}.with("0028",enabled);boundary.exponent=exponent;
  for(Number coefficient:{Number(Real(1)),Number(Complex(0,1)),Number(Real(2))})
   boundary.factors.emplace_back(Factor{{},{{0,coefficient}}});
  Real scale=exponent==-3?Real(0.125):(exponent==3?Real(8):Real(1));
  check(boundary.amplitude()==Number(Complex(0,2*scale)));
  auto materialized=boundary.materialized();Number actual=1;for(const auto& factor:materialized)actual=actual*factor.at(0);
  check(actual==Number(Complex(0,2*scale)));
  boundary.factors.emplace_back(Factor{{},{{0,Number(Real(0))}}});check(boundary.amplitude().is_zero());
 }

 std::vector<AdaptiveFactor> example{AdaptiveFactor(Factor{{0,1,2},{{0,1}}}),AdaptiveFactor(Factor{{3},{{0,1},{1,2}}})};
 ContractionPlan::Scopes remaining{{},{3}};auto candidate=ContractionPlan::compile(remaining,{3});std::set<Integer> cuts{0,1,2};Integer workspace=1;
 const auto& on=optimization::slice_ranking(optimization::Policy{}.with("0036",true));
 const auto& off=optimization::slice_ranking(optimization::Policy{}.with("0036",false));
 check(on.semantic()==optimization::Semantic::deferred && on.engine()==optimization::Engine::contraction);
 auto raw=off.execute({candidate,remaining,cuts,example,65536,workspace});check(raw==16);
 check(on.execute({candidate,remaining,cuts,example,0,workspace})==raw);
 auto discounted=on.execute({candidate,remaining,cuts,example,65536,workspace});check(discounted>0 && discounted<raw);
 check(off.execute({candidate,remaining,cuts,example,0,workspace})==raw);
 std::vector<AdaptiveFactor> factors;std::vector<std::pair<unsigned,unsigned>> edges;
 for(unsigned a=0;a<4;++a)for(unsigned b=a+1;b<4;++b){edges.emplace_back(a,b);factors.emplace_back(Factor{{a,b},{{0,1},{1,2},{2,3},{3,5}}});}
 Integer oracle=0;for(unsigned key=0;key<16;++key){Integer value=1;for(auto [a,b]:edges){const int table[]={1,2,3,5};value*=table[((key>>a)&1)|(((key>>b)&1)<<1)];}oracle+=value;}

 {
  ContractionPlan::Scopes scopes;for(const auto& f:factors)scopes.push_back(f.variables());
  const auto original=scopes;
  auto compile=[](const auto& input){return ContractionPlan::compile(input);};
  auto plan=compile(scopes);std::set<Integer> selected;
  unsigned builds=0;
  check(optimization::SequentialConditioningWorkspace::prepare({},scopes,plan,selected,
      [](const auto& p){return p.width()<=1;},[&](const auto& input){++builds;return compile(input);}));
  check(!selected.empty() && builds==selected.size() && plan.width()<=1);
  Number sum=0;std::vector<Integer> variables(selected.begin(),selected.end());
  for(Integer assignment=0;assignment<(Integer(1)<<variables.size());++assignment) {
   auto conditioned=factors;
   for(std::size_t bit=0;bit<variables.size();++bit)
    for(auto& f:conditioned)f=f.conditioned(variables[bit],boost::multiprecision::bit_test(assignment,bit));
   auto output=plan.execute(conditioned,RepresentationPolicy{});
   Number product=1;for(const auto& f:output)product=product*f.at(0);sum=sum+product;
  }
  check(sum==Number(oracle));
  scopes=original;plan=compile(scopes);selected.clear();builds=0;
  check(!optimization::SequentialConditioningWorkspace::prepare({0,1,2,3},scopes,plan,selected,
      [](const auto& p){return p.width()<=1;},[&](const auto& input){++builds;return compile(input);}));
  check(selected.empty() && builds==0 && scopes==original);
 }
 for(bool adaptive:{true,false,true}) {
  RepresentationPolicy p;p.optimizations=p.optimizations.with("0008",adaptive);
  auto tiny=ContractionPlan::sliced(factors,p,{},1,65536,Integer(1),nullptr,false);
  check(bool(tiny));Number total=1;for(const auto& f:*tiny)total=total*f.at(0);check(total==Number(oracle));
  auto retained=ContractionPlan::sliced(factors,p,{0,1,2,3},1,65536,Integer(1)<<30,nullptr,false);
  check(bool(retained));AdaptiveFactor joined(Factor{{},{{0,1}}});
  for(const auto& f:*retained)joined=joined.multiplied(f,p);
  check(joined.variables()==std::vector<Integer>({0,1,2,3}));
  for(unsigned key=0;key<16;++key){Number expected=1;for(auto [a,b]:edges){const int table[]={1,2,3,5};expected=expected*Number(table[((key>>a)&1)|(((key>>b)&1)<<1)]);}check(joined.at(key)==expected);}
  check(!ContractionPlan::sliced(factors,p,{},1,0,Integer(1)<<30,nullptr,false));
 }
 for(bool direct:{true,false,true})for(bool adaptive:{true,false,true})for(bool gray_enabled:{false,true})for(bool memo_enabled:{false,true})for(bool outer_enabled:{false,true})for(bool enabled:{false,true})for(unsigned budget:{16u,32768u}){
  RepresentationPolicy policy;policy.optimizations=optimization::Policy{}.with("0024",direct).with("0008",adaptive).with("0036",enabled).with("0072",outer_enabled).with("0009",memo_enabled).with("0031",gray_enabled);
  ContractionPlan::ConditioningStats stats;auto result=ContractionPlan::sliced(factors,policy,{},1,budget,Integer(1)<<30,&stats,false);
  check(bool(result));if(!memo_enabled)check(stats.reused_nodes==0);if(!gray_enabled)check(stats.gray_transitions==0);check(stats.assignments>1);Number value=1;for(const auto& f:*result){check(f.variables().empty());value=value*f.at(0);}check(value==Number(oracle));
 }
 for(bool adaptive:{true,false,true})for(bool gray_enabled:{false,true})for(bool enabled:{false,true}) {
  optimization::OuterContraction strategy(optimization::Policy{}.with("0072",enabled));
  check(strategy.semantic()==optimization::Semantic::deferred && strategy.engine()==optimization::Engine::contraction);
  auto accepted=strategy.prepare_exact({0,1},{{0,1},{1,2}},{{3},{4}},{3,4},65536);
  check(bool(accepted)==enabled);
  check(!strategy.prepare_exact({0,1},{{0,1},{1,2}},{{3},{4}},{3,4},1));
  RepresentationPolicy policy;policy.optimizations=optimization::Policy{}.with("0008",adaptive).with("0072",enabled).with("0031",gray_enabled);
  std::vector<AdaptiveFactor> inputs;
  for(const auto& shape:ContractionPlan::Scopes{{0,1,2},{1,3,4}}){Factor f{shape,{}};for(unsigned k=0;k<8;++k)f.entries.emplace(k,Number(1+k%3));inputs.emplace_back(f);}
  ContractionPlan::ConditioningStats stats;
  auto result=ContractionPlan::sliced(inputs,policy,{2,4},1,65536,Integer(1)<<30,&stats,false);check(bool(result));
  AdaptiveFactor actual(Factor{{},{{0,1}}});for(const auto& f:*result)actual=actual.multiplied(f,policy);
  for(unsigned out=0;out<4;++out){Integer expected=0;
   for(unsigned key=0;key<32;++key)if((((key>>2)&1)|(((key>>4)&1)<<1))==out){Integer product=1;
    for(const auto& f:inputs){unsigned local=0;for(unsigned j=0;j<f.variables().size();++j)local|=((key>>f.variables()[j].convert_to<unsigned>())&1)<<j;product*=std::get<Integer>(f.at(local).value());}expected+=product;}
   check(actual.at(out)==Number(expected));
  }
 }
 for(bool enabled:{false,true}) {
  optimization::ConditioningDependencyMemo memo({{0},{1}},{{},{}},{0,1,2,3},65536,1,optimization::Policy{}.with("0009",enabled));
  check(memo.semantic()==optimization::Semantic::deferred && memo.engine()==optimization::Engine::contraction);
  auto workspace=memo.workspace();unsigned calls=0;
  auto compute=[&]{++calls;return AdaptiveFactor(Factor{{},{{0,Number(7)}}});};
  for(Integer assignment:{Integer(0),Integer(8),Integer(0)})check(memo.get(0,memo.key(0,assignment),workspace,compute).at(0)==Number(7));
  check(calls==(enabled?1u:3u));check(workspace.stats.reused_nodes==(enabled?2:0));
  memo.get(0,memo.key(0,1),workspace,compute);check(calls==(enabled?2u:4u));
  memo.get(0,memo.key(0,0),workspace,compute);check(calls==(enabled?2u:5u));
  auto separate=memo.workspace();memo.get(0,memo.key(0,0),separate,compute);check(calls==(enabled?3u:6u));
  auto throwing=memo.workspace();bool threw=false;
  try{memo.get(0,0,throwing,[]()->AdaptiveFactor{throw std::runtime_error("producer failed");});}catch(const std::runtime_error&){threw=true;}check(threw);
  check(memo.get(0,0,throwing,compute).at(0)==Number(7));check(throwing.stats.evaluated_nodes==2);
  optimization::ConditioningDependencyMemo no_budget({{0}},{{}},{0,1,2,3},0,1,optimization::Policy{}.with("0009",enabled));
  auto empty=no_budget.workspace();no_budget.get(0,0,empty,compute);no_budget.get(0,0,empty,compute);check(empty.stats.reused_nodes==0);
 }
 for(bool enabled:{false,true}) {
  optimization::ConditioningSchedule schedule(optimization::Policy{}.with("0031",enabled));
  check(schedule.semantic()==optimization::Semantic::deferred && schedule.engine()==optimization::Engine::contraction);
  auto order=schedule.order({Integer(8),Integer(1),Integer(4),Integer(2)});
  check(order==(enabled?std::vector<std::size_t>{1,3,2,0}:std::vector<std::size_t>{0,1,2,3}));
  std::set<Integer> seen;
  for(unsigned worker=0;worker<3;++worker){auto [begin,end]=schedule.range(16,worker,3);Integer previous=0;
   for(Integer i=begin;i<end;++i){Integer value=schedule.assignment(i,order);check(value>=0 && value<16);check(seen.insert(value).second);
    if(enabled && i!=begin){Integer changed=value^previous;check(changed!=0 && (changed&(changed-1))==0);}if(!enabled)check(value==i);previous=value;}
  }
  check(seen.size()==16);
  Integer high=Integer(1)<<130;check(schedule.ordinal(high)>=Integer(1)<<130);
  if(enabled){Integer changed=schedule.ordinal(Integer(high-1))^schedule.ordinal(high);check(changed!=0 && (changed&(changed-1))==0);}
  else check(schedule.ordinal(high)==high);
  auto empty=schedule.range(1,0,4);check(empty.first==0 && empty.second==0);
 }
 std::cout<<"slice ranking: ON budget savings/OFF stable score and exact clique contraction across policies and budgets passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
