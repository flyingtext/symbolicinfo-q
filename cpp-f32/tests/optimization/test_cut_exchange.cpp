#include "../../src/contraction/deferred/back/exact-slicing-workspace/float_strategy.hpp"
#include "carrier/common/numeric/binary_scale.hpp"
#include "carrier/contraction/deferred/back/float_conditioning_memo.hpp"
#include "../../src/contraction/deferred/back/cut-exchange/strategy.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("cut exchange check failed");}
void near(Number a,Number b){auto x=a.complex(),y=b.complex();check(std::abs(x.real-y.real)+std::abs(x.imag-y.imag)<0.0001f);}
int main(){try{
 for(bool adaptive:{true,false,true}) {
  ContractionPlan::FloatSession session(optimization::Policy{}.with("0008",adaptive).with("0072",false).with("0167",false));
  const std::vector<AdaptiveFactor> input{
   AdaptiveFactor(Factor{{0},{{0,Real(0.5)},{1,Real(1.5)}}}),
   AdaptiveFactor(Factor{{10,11},{{0,Real(0.25)},{1,Real(0.5)},{2,Real(0.75)},{3,Real(1)}}})};
  for(unsigned repeat=0;repeat<2;++repeat) {
   ContractionPlan::FloatStats stats;auto value=ContractionPlan::floating_sum(input,1,1<<20,&stats,&session,false);
   check(bool(value));near(*value,Number(5));check(stats.cuts==(adaptive?1u:2u));
   if(repeat)check(stats.reused_plan);
  }
 }

 {
  const ContractionPlan::Scopes original{{0,1,2},{1,2,3}};
  for(bool capacity:{true,false}) {
   auto scopes=original;auto plan=ContractionPlan::compile(scopes);
   Integer arena=0;std::vector<Integer> cuts;unsigned builds=0,layouts=0;
   const bool accepted=optimization::SequentialFloatWorkspace::prepare(scopes,plan,arena,cuts,1,
    [&](const auto&,const auto& candidate){check(candidate.width()<=1);++layouts;return candidate.workspace_bytes();},
    [&](const Integer&){return capacity;},
    [&](const auto& input){++builds;return ContractionPlan::compile(input);});
   check(accepted==capacity && layouts>0 && builds==cuts.size());
   check(std::is_sorted(cuts.begin(),cuts.end()));
   if(capacity)check(plan.width()<=1 && cuts.size()<4);
   else check(cuts.size()==4);
  }
 }

 for(int magnitude:{-100,100}) for(bool separated:{true,false,true}) {
  ContractionPlan::FloatSession session(optimization::Policy{}.with("0080",separated));
  const Number large=Real(std::ldexp(Real(1),magnitude));
  std::vector<AdaptiveFactor> input{AdaptiveFactor(Factor{{0},{{0,large},{1,large}}}),AdaptiveFactor(Factor{{1},{{0,large},{1,large}}})};
  std::int64_t exponent=0;bool rejected=false;std::optional<Number> value;
  try {value=ContractionPlan::floating_sum(input,2,1<<20,nullptr,&session,false,&exponent);}
  catch(const std::domain_error& error) {rejected=std::string(error.what())=="non-finite numbers are not supported";}
  if(separated) {check(!rejected && value);check(exponent==2*magnitude+2);near(*value,Number(1));}
  else if(magnitude>0) check(rejected);
  else {check(!rejected && value);check(value->is_zero() && exponent==0);}
 }

 for(bool separated:{true,false,true}) {
  auto policy=optimization::Policy{}.with("0080",separated);
  std::vector<AdaptiveFactor> input{AdaptiveFactor(Factor{{0},{{0,Real(0.25)},{1,Real(0.5)}}})};
  ContractionPlan::FloatSession session(policy);ContractionPlan::FloatStats stats;
  for(unsigned repeat=0;repeat<2;++repeat) {
   std::int64_t exponent=0;
   auto result=ContractionPlan::floating_sum(input,2,1<<20,&stats,&session,false,&exponent);
   check(bool(result));near(BinaryScale::apply(*result,-int(exponent)),Number(Real(0.75)));
   check(separated?exponent!=0:exponent==0);
  }
 }

 for(bool adaptive:{true,false,true}) for(bool separated:{true,false,true}) for(bool identities:{true,false,true}) {
  auto policy=optimization::Policy{}.with("0008",adaptive).with("0028",identities).with("0080",separated);
  Factor wide;for(unsigned q=0;q<17;++q)wide.variables.emplace_back(q);
  for(unsigned key=0;key<64;++key)wide.entries.emplace(key,Number(Real(0.5)));
  std::vector<AdaptiveFactor> input{AdaptiveFactor(wide),AdaptiveFactor(Factor{{0},{{0,1}}})};
  ContractionPlan::FloatSession session(policy);ContractionPlan::FloatStats stats;
  for(bool scaled:{false,true}) {
   std::int64_t exponent=0;
   auto value=ContractionPlan::floating_sum(input,2,16*1024*1024,&stats,&session,true,scaled?&exponent:nullptr);
   check(bool(value) && stats.granular_carriers>0);
   check(exponent>=-1024 && exponent<=1024);
   near(BinaryScale::apply(*value,-int(exponent)),Number(16));
  }
 }

 const ContractionPlan::Scopes original{{2,3,7},{1,2,6},{0,2,5},{1,2,5},{0,1,6},{3,4,5},{0,1,2},{1,2,5},{1,4,6},{0,4,7},{1,2,7},{1,3,7}};
 std::vector<AdaptiveFactor> factors;for(const auto& shape:original){Factor f{shape,{}};for(unsigned k=0;k<8;++k)f.entries.emplace(k,Number(Real(0.5f)+Real(k%3)/16));factors.emplace_back(f);}
 Number expected;for(unsigned key=0;key<256;++key){Number product=1;for(const auto& f:factors){Integer local=0;for(unsigned j=0;j<f.variables().size();++j)if((key>>f.variables()[j].convert_to<unsigned>())&1)local|=Integer(1)<<j;product=product*f.at(local);}expected=expected+product;}
 for(bool adaptive:{true,false,true})for(bool exchange:{false,true}) {
  ContractionPlan::FloatSession session(optimization::Policy{}.with("0008",adaptive).with("0167",exchange));
  for(unsigned repeat=0;repeat<2;++repeat) {
   ContractionPlan::FloatStats stats;auto value=ContractionPlan::floating_sum(factors,2,1<<20,&stats,&session,false);
   check(bool(value));near(*value,expected);check(stats.cuts>0 && stats.width<=2);
   if(repeat)check(stats.reused_plan);
  }
 }
 for(bool owner:{false,true})for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0167",enabled).with("0168",owner);ContractionPlan::FloatSession session(policy);
  ContractionPlan::FloatStats stats;auto result=ContractionPlan::floating_sum(factors,3,1<<20,&stats,&session,false);check(bool(result));near(*result,expected);
  check(enabled?stats.exchanged_cuts>0:stats.exchanged_cuts==0);if(!enabled)check(stats.recovered_cuts==0);check(stats.width<=3);check(stats.workspace_bytes<=(1u<<20));
  auto again=ContractionPlan::floating_sum(factors,3,1<<20,&stats,&session,false);check(again && stats.reused_plan);near(*again,expected);
  // Exercise the same recovery kernel with exact work and a controllable arena bound.
  for(bool fits_budget:{false,true}){
   ContractionPlan::Scopes full{{0},{1}},scopes{{},{}};auto plan=ContractionPlan::compile(scopes);std::vector<Integer> cuts{0,1};std::size_t arena=0,recovered=0,exchanged=0;
   auto make_plan=[](const auto& input,const std::set<Integer>& retained,unsigned){return ContractionPlan::compile(input,retained);};
   auto layout=[](const auto&,const auto& p){return p.width();};auto work=[](const auto&,const auto&,const auto& selected)->Integer{return Integer(1)<<selected.size();};auto fits=[&](std::size_t){return fits_budget;};
   optimization::cut_exchange(policy).execute([&]{optimization::improve_cuts(full,scopes,plan,cuts,arena,recovered,exchanged,2,make_plan,layout,work,fits);});
   check(cuts.size()==(enabled&&fits_budget?0u:2u));check(recovered==(enabled&&fits_budget?2u:0u));check(exchanged==0);
  }
 }
 for(bool gray_order:{false,true})for(bool direct:{true,false,true})for(bool keep:{false,true}) for(bool enabled:{false,true}) {
  auto policy=optimization::Policy{}.with("0031",gray_order).with("0024",direct).with("0082",keep).with("0083",enabled);
  auto layout=FloatConditioningMemo::compile({{5,110,1},{10,100,1}},4,1,4096,policy);bool complete=false;for(const auto& table:layout.tables())complete|=table.complete;check(complete==enabled);check(layout.bytes()<=4096);
  for(const auto& table:layout.tables()) {
   check(table.direct_bits==direct);
   for(unsigned assignment=0;assignment<16;++assignment){std::size_t expected=0;for(std::size_t i=0;i<table.bits.size();++i)expected|=((assignment>>table.bits[i])&1u)<<i;check(table.index(Integer(assignment))==(table.complete?expected:0));}
  }
  for(unsigned ordinal=0;ordinal<16;++ordinal){unsigned gray=gray_order?(ordinal^(ordinal>>1)):ordinal,expected=0;for(std::size_t i=0;i<layout.gray_order().size();++i)expected|=((gray>>i)&1u)<<layout.gray_order()[i];check(layout.assignment(Integer(ordinal))==Integer(expected));}
  auto empty=FloatConditioningMemo::compile({{5,110,1}},4,1,0,policy);check(empty.bytes()==0);
  ContractionPlan::FloatSession session(policy);ContractionPlan::FloatStats stats;
  auto result=ContractionPlan::floating_sum(factors,3,1<<20,&stats,&session,false);check(bool(result));near(*result,expected);if(!enabled)check(stats.memo_tables==0);
  auto repeated=ContractionPlan::floating_sum(factors,3,1<<20,&stats,&session,false);check(bool(repeated));near(*repeated,expected);check(stats.reused_plan==keep);
  auto changed=factors;Factor first;first.variables=changed[0].variables();for(unsigned k=0;k<8;++k)first.entries.emplace(k,changed[0].at(k)*Number(2));changed[0]=AdaptiveFactor(first);
  auto modified=ContractionPlan::floating_sum(changed,3,1<<20,&stats,&session,false);check(bool(modified));near(*modified,expected*Number(2));check(stats.reused_plan==keep);

 }
 for(bool direct:{true,false,true})for(bool separated:{true,false,true})for(bool gray:{false,true}) for(bool enabled:{false,true}) for(bool memo:{false,true}) {
  auto policy=optimization::Policy{}.with("0024",direct).with("0080",separated).with("0072",enabled).with("0083",memo).with("0031",gray);
  std::vector<AdaptiveFactor> inputs;
  for(const auto& shape:ContractionPlan::Scopes{{0,1,2,3},{4,5,6,7}}){Factor f{shape,{}};for(unsigned k=0;k<16;++k)f.entries.emplace(k,Number(Complex{Real(0.5f)+Real(k%3)/32,Real(int(k%3)-1)/64}));inputs.emplace_back(f);}
  Number oracle;for(unsigned key=0;key<256;++key)oracle=oracle+inputs[0].at(key&15)*inputs[1].at(key>>4);
  ContractionPlan::FloatSession session(policy);ContractionPlan::FloatStats stats;
  auto actual=ContractionPlan::floating_sum(inputs,1,1<<20,&stats,&session,false);check(bool(actual));near(*actual,oracle);
  check(stats.outer_contraction==enabled);check(enabled?stats.evaluated_assignments<stats.assignments:stats.evaluated_assignments==stats.assignments);
  auto repeated=ContractionPlan::floating_sum(inputs,1,1<<20,&stats,&session,false);check(repeated && stats.reused_plan);near(*repeated,oracle);
 }
 for(bool gray:{false,true}) {
  auto layout=FloatConditioningMemo::compile({{1,8,1},{2,1,1},{4,4,1},{8,2,1}},4,1,1024,optimization::Policy{}.with("0031",gray));
  check(layout.gray_order()==(gray?std::vector<std::size_t>{1,3,2,0}:std::vector<std::size_t>{0,1,2,3}));
  std::set<Integer> seen;Integer previous=0;
  for(Integer i=0;i<16;++i){Integer value=layout.assignment(i);check(seen.insert(value).second);if(!gray)check(value==i);
   if(gray && i!=0){Integer changed=value^previous;check(changed!=0 && (changed&(changed-1))==0);}previous=value;}
  check(seen.size()==16);
 }
 std::cout<<"cut exchange: actual ON exchange/OFF preservation, enumeration oracle, session reuse, recovery fixed point and arena rejection passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
