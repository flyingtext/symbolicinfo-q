#include "../../src/contraction/deferred/back/local-variable-ordinals/strategy.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location l=std::source_location::current()){if(!v)throw std::runtime_error("ordinal check at "+std::to_string(l.line()));}
Number total(const std::vector<AdaptiveFactor>& factors,const Integer& retained,unsigned bit){std::set<Integer> all;for(const auto& f:factors)all.insert(f.variables().begin(),f.variables().end());std::vector<Integer> vars(all.begin(),all.end());Number sum;for(unsigned key=0;key<(1u<<vars.size());++key){auto pos=std::find(vars.begin(),vars.end(),retained)-vars.begin();if(pos<vars.size() && ((key>>pos)&1)!=bit)continue;Number value=1;for(const auto& f:factors){Integer local=0;for(unsigned i=0;i<f.variables().size();++i){auto p=std::find(vars.begin(),vars.end(),f.variables()[i])-vars.begin();if((key>>p)&1)local|=Integer(1)<<i;}value=value*f.at(local);}sum=sum+value;}return sum;}
int main(){try {
 for(const Integer base:std::vector<Integer>{0,Integer(std::numeric_limits<std::size_t>::max())-8,Integer(1)<<200}) {
  const ContractionPlan::Scopes scopes{{base,base+1,base+2},{base+1,base+2,base+3},{base,base+3}};
  std::vector<AdaptiveFactor> factors;for(unsigned i=0;i<scopes.size();++i){Factor f{scopes[i],{}};for(unsigned k=0;k<(1u<<scopes[i].size());++k)f.entries.emplace(k,Number(Integer(i+k+1)));factors.emplace_back(f);}
  const std::set<Integer> retained{base+3,base+1000};
  for(unsigned order=0;order<3;++order)for(std::size_t limit:{2,3,99}) {
   bool mapped=false,raw=true;auto on=OrdinalLabels{}.execute({scopes,retained,order,limit,&mapped});auto off=OriginalLabels{}.execute({scopes,retained,order,limit,&raw});
   check(mapped==(base>std::numeric_limits<std::size_t>::max()) && !raw);check(on.output_scopes()==off.output_scopes() && on.work()==off.work() && on.width()==off.width() && on.largest_scope()==off.largest_scope());
   for(const auto& plan:{on,off})for(unsigned bit=0;bit<2;++bit)check(total(plan.execute(factors,RepresentationPolicy{false,false,0,4}),base+3,bit)==total(factors,base+3,bit));
  }
  for(bool enabled:{false,true})for(bool search:{false,true})for(bool cached:{false,true}) {
   auto policy=Policy{}.with("0046",enabled).with("0006",search).with("0047",cached);
   check((dynamic_cast<const OrdinalLabels*>(&label_planner(policy))!=nullptr)==enabled);
   for(const auto& plan:{ContractionPlan::compile(scopes,retained,policy),ContractionPlan::preview(scopes,retained,2,policy)})for(unsigned bit=0;bit<2;++bit)check(total(plan.execute(factors,RepresentationPolicy{false,false,0,4,policy}),base+3,bit)==total(factors,base+3,bit));
  }
 }
 std::cout<<"ordinal/original labels: 200-bit IDs, native boundary, retained variables, three orderings, partial scope budgets, independent contraction and search/cache policy combinations passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
