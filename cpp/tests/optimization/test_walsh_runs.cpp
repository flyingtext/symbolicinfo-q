#include "../../src/sampling/distribution/back/sampling-direct-dd/proxy.hpp"
#include <bit>
#include "../../src/representation/deferred/middle/intern/proxy.hpp"
#include "../../src/representation/deferred/middle/dd-compaction-and-interning/command.hpp"
#include <barrier>
#include <future>
#include "../../src/representation/deferred/middle/dd-position/proxy.hpp"
#include "carrier/representation/deferred/middle/tensor_train.hpp"
#include "../../src/representation/deferred/middle/dd-apply-memo/proxy.hpp"
#include "../../src/representation/deferred/middle/walsh-sorted-runs/strategy.hpp"
#include "carrier/representation/deferred/middle/walsh_spectrum.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/representation/deferred/middle/decision_diagram.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location l=std::source_location::current()){if(!v)throw std::runtime_error("Walsh runs check at "+std::to_string(l.line()));}
int main(){try {
 for(bool direct:{true,false,true}) {
  const auto policy=Policy{}.with("0024",direct);
  const Factor source{{2,0,1},{{0,2},{1,3},{5,7}}};
  const AdaptiveFactor normalized(source,policy);
  check(normalized.at(4)==Number(3));check(normalized.at(6)==Number(7));
  const WalshSpectrum reordered({2,0,1},{{1,3},{5,7}},policy);
  check(reordered.coefficients().at(4)==Number(3));check(reordered.coefficients().at(6)==Number(7));
  const auto dd=DecisionDiagram::from_sparse(source,100000,policy);
  for(unsigned key=0;key<8;++key)check(dd.at(key)==Number(key==0?2:key==4?3:key==6?7:0));
  check(dd.contract(0,0)==Number(12));check(dd.contract(2,2)==Number(7));
  const auto switched=dd.with_optimizations(policy.with("0024",!direct));
  check(switched.at(6)==Number(7));check(switched.contract(4,4)==Number(10));
  const WalshSpectrum spectrum({0,1,2},{{0,2},{3,3},{4,7}});
  const auto spectral=DecisionDiagram::from_walsh(spectrum,100000,policy);
  for(unsigned key=0;key<8;++key)check(spectral.at(key)==spectrum.at(key));
  RepresentationPolicy representation;representation.optimizations=policy;
  const AdaptiveFactor a(Factor{{0,2},{{0,2},{1,3},{2,5},{3,7}}},policy);
  const AdaptiveFactor b(Factor{{1,2},{{0,11},{1,13},{2,17},{3,19}}},policy);
  const auto product=a.multiplied(b,representation);
  for(unsigned key=0;key<8;++key)
   check(product.at(key)==a.at((key&1)|((key>>1)&2))*b.at((key>>1)&3));
 }

 for(bool direct:{true,false,true})for(bool identities:{true,false,true})for(bool sorted:{false,true}){
  const auto policy=Policy{}.with("0024",direct).with("0028",identities).with("0052",sorted);
  const std::vector<Integer> scope{0,1,2,3,4,5,6};
  std::map<Integer,Number> left,right;
  for(unsigned i=0;i<128;++i){left.emplace(i,Number(Real(i%4)/Real(8)));right.emplace(i,Number(Complex{Real(i%3)/Real(4),Real(i%2)/Real(8)}));}
  WalshSpectrum a(scope,left),b(scope,right);
  const auto actual=a.multiplied(b,policy);
  const auto summed=a.summed(0,policy);
  for(unsigned key=0;key<64;++key)check(summed.at(key)==a.at(2*key)+a.at(2*key+1));
  for(unsigned key=0;key<128;++key)check(actual.at(key)==a.at(key)*b.at(key));
 }

 for(bool enabled:{false,true}) {
  ApplyMemo memo(enabled);
  const ApplyMemo::Key first{false,0,0},collision{true,0,std::size_t(0)-std::size_t(0x85ebca6bu)};
  check(!memo.get(first));memo.put(first,17);memo.put(collision,29);
  check(memo.get(first)==(enabled?std::optional<std::size_t>(17):std::nullopt));
  check(memo.get(collision)==(enabled?std::optional<std::size_t>(29):std::nullopt));
  ApplyMemo fresh(enabled);check(!fresh.get(first));
  for(std::size_t size:{1,16384,16385}) {
   TransferMemo transfer(size,enabled);check(!transfer.get(size-1));transfer.put(size-1,0);
   check(transfer.get(size-1)==(enabled?std::optional<std::size_t>(0):std::nullopt));
  }
 }
 {
  struct Node {Integer variable;};
  const std::vector<Integer> axes{Integer(1)<<100,(Integer(1)<<100)+9};
  const std::vector<Node> nodes{{-1},{axes[1]},{axes[0]}};
  PositionTable table;
  const auto on=Policy{}.with("0135",true),off=on.with("0135",false);
  const auto first=table.get(axes,nodes,on),second=table.get(axes,nodes,on);
  check(first==second && *first==std::vector<std::size_t>({2,1,0}));
  const auto a=table.get(axes,nodes,off),b=table.get(axes,nodes,off);
  check(a!=b && a!=first && *a==*first && *b==*first);
  check(table.get(axes,nodes,on)==first);
  PositionTable concurrent;
  std::barrier start(8);
  using Lease=std::shared_ptr<const std::vector<std::size_t>>;
  std::vector<std::future<Lease>> jobs;
  for(unsigned i=0;i<8;++i)jobs.push_back(std::async(std::launch::async,[&,i]{
   start.arrive_and_wait();return concurrent.get(axes,nodes,i%2?off:on);
  }));
  std::vector<Lease> leases;for(auto& job:jobs)leases.push_back(job.get());
  for(unsigned i=0;i<8;++i) {
   check(*leases[i]==*first);
   for(unsigned j=0;j<i;++j)check((leases[i]==leases[j])==(i%2==0 && j%2==0));
  }
  const auto dd=DecisionDiagram::from_sparse(Factor{{0,1,2},{{0,1},{3,2},{7,4}}},10000);
  std::barrier query_start(8);std::vector<std::future<void>> queries;
  for(unsigned i=0;i<8;++i)queries.push_back(std::async(std::launch::async,[&,i]{
   const auto selected=dd.with_optimizations(i%2?off:on);query_start.arrive_and_wait();
   for(unsigned iteration=0;iteration<8;++iteration){
    check(selected.at(3)==Number(2));check(selected.contract(0,0)==Number(7));
    check(selected.walsh(10000).at(7)==Number(4));
   }
  }));
  for(auto& query:queries)query.get();
 }
 {
  struct Node {Integer variable=-1;std::size_t low=0,high=0;Number value;};
  for(std::size_t count:{16383,16384,16385,32769}) {
   std::vector<Node> source(count);source[2].value=Number(Integer(1)<<120);source[7].value=Number(-3);
   source[count-2]={Integer(1)<<90,2,7,0};
   source[count-1]={0,count-2,count-2,0}; // Shared child must not be duplicated.
   source[11]={Integer(1)<<150,2,7,0}; // Retired variable outside the output scope.
   std::vector<Node> result;
   for(bool enabled:{true,false,true}) {
    const auto root=ReachableNodes(Policy{}.with("0019",enabled)).execute(source,count-1,result);
    check(result.size()==(enabled?4:count));check(root==(enabled?3:count-1));
    const auto child=result[root].low;check(child==result[root].high && child<root);
    check(result[child].low<child && result[child].high<child);
    check(result[result[child].low].value==Number(Integer(1)<<120));
    check(result[result[child].high].value==Number(-3));
    if(!enabled)check(result[11].variable<0 && result[11].value.is_zero());
    check(source[11].variable==(Integer(1)<<150));
   }
  }
 }
 {
  struct Node {Integer variable=-1;std::size_t low=0,high=0;Number value;};
  for(bool enabled:{false,true}) {
   NodeIntern intern(Policy{}.with("0073",enabled));std::vector<Node> nodes;
   std::size_t work=0;auto spend=[&]{++work;};
   const Number huge(Integer(1)<<200),adjacent((Integer(1)<<200)+1);
   const auto a=intern.terminal(nodes,huge,spend),b=intern.terminal(nodes,huge,spend);
   check((a==b)==enabled);
   const auto c=intern.terminal(nodes,adjacent,spend);check(c!=a);
   const auto x=intern.branch(nodes,Integer(1)<<100,a,c,spend);
   const auto y=intern.branch(nodes,Integer(1)<<100,a,c,spend);
   check((x==y)==enabled);check(intern.branch(nodes,0,a,a,spend)==a);
   check(nodes[a].value==huge && nodes[c].value==adjacent && work>0);
   const auto integer=intern.terminal(nodes,Number(3),spend);
   const auto real=intern.terminal(nodes,Number(Real(3)),spend);
   const auto complex=intern.terminal(nodes,Number(Complex{3,0}),spend);
   check((integer==real)==enabled && (integer==complex)==enabled);
   const auto different=intern.terminal(nodes,Number(Complex{3,1}),spend);check(different!=integer);
   NodeIntern reverse(Policy{}.with("0073",enabled));std::vector<Node> reverse_nodes;
   const auto r=reverse.terminal(reverse_nodes,Number(Real(3)),spend);
   const auto n=reverse.terminal(reverse_nodes,Number(3),spend);check((r==n)==enabled);
  }
  Factor parity{{0,1,2,3,4,5,6,7},{}};
  for(unsigned i=0;i<256;++i)parity.entries.emplace(i,Number(std::popcount(i)%2?-1:1));
  std::size_t counts[2]{};
  for(bool compact:{false,true})for(bool memo:{false,true})for(bool enabled:{false,true}) {
   const auto policy=Policy{}.with("0019",compact).with("0051",memo).with("0073",enabled);
   bool rejected=false;try{(void)DecisionDiagram::from_sparse(parity,1,policy);}catch(const ConversionLimit&){rejected=true;}check(rejected);
   const auto dd=DecisionDiagram::from_sparse(parity,1000000,policy);
   rejected=false;try{(void)dd.multiplied(dd,1);}catch(const ConversionLimit&){rejected=true;}check(rejected);
   const auto squared=dd.multiplied(dd,1000000);
   for(unsigned i=0;i<256;++i)check(squared.at(i)==Number(1));
   counts[enabled]=dd.nodes();
   for(unsigned i=0;i<256;++i)check(dd.at(i)==parity.entries.at(i));
   check(dd.contract(0,0)==Number(0));
   const auto sum=dd.summed(0);for(unsigned i=0;i<128;++i)check(sum.at(i)==Number(0));
  }
  check(counts[0]>counts[1]);
 }
 {
  struct Node {Integer variable=-1;std::size_t low=0,high=0;Number value;};
  const std::vector<Node> nodes{{-1,0,0,2},{-1,0,0,3},{0,0,1,0}};
  const std::vector<std::size_t> levels{3,3,0};
  TailMasses masses;
  const auto a=masses.get(nodes,levels),b=masses.get(nodes,levels);
  check(a==b && (*a)[2]==Number(20)); // Two skipped axes multiply each child by four.
  const auto c=masses.get(nodes,levels,false),d=masses.get(nodes,levels,false);
  check(c!=d && c!=a && *c==*a && *d==*a);
  check(masses.get(nodes,levels)==a);
  const auto off=Policy{}.with("0028",false);
  const auto e=masses.get(nodes,levels,true,off);
  check(e!=a && *e==*a);check(masses.get(nodes,levels,true,off)==e);
  check(masses.get(nodes,levels)==a);
  const auto fresh=masses.get(nodes,levels,false,off);check(fresh!=e && *fresh==*e);
 }
 std::vector<Integer> scope;for(unsigned i=0;i<96;++i)scope.emplace_back((Integer(1)<<110)+i);
 for(unsigned count:{0,3,63,64,65})for(bool integer:{false,true}) {
  std::map<Integer,Number> a,b,expected;
  for(unsigned i=0;i<count;++i){Integer mask=Integer(1)<<(i+31);a.emplace(mask,integer?Number(Integer((Integer(1)<<100)+i)):Number(Complex{Real(int(i%7)-3)/8,Real(1)/16}));b.emplace(mask,integer?Number(Integer(i%2?-(Integer(1)<<100):Integer(1)<<100)):Number(Complex{Real(i%3+1)/8,Real(int(i%5)-2)/16}));}
  WalshTerms left,right;for(const auto& [m,v]:a)left.emplace_back(m,&v);for(const auto& [m,v]:b)right.emplace_back(m,&v);
  for(const auto& [m,x]:a)for(const auto& [n,y]:b)expected[m^n]=expected[m^n]+x*y;
  std::erase_if(expected,[](const auto& item){return item.second.is_zero();});
  for(bool notifications:{false,true}) for(bool enabled:{false,true}) {
   auto policy=Policy{}.with("0053",notifications).with("0052",enabled);
   std::size_t runs=123;const auto actual=sparse_product(policy).execute({left,right,&runs});check(actual==expected);check((runs>0)==(enabled && count>=64));
   const WalshSpectrum x(scope,a),y(scope,b);const auto product=x.multiplied(y,policy);check(product.coefficients()==expected);
   for(const Integer key:{Integer(0),Integer(1)<<95,Integer((Integer(1)<<96)-1)})check(product.at(key)==x.at(key)*y.at(key));
  }
 }
 // Policy propagation through raw conversion and initial-state batch APIs.
 Factor source{{0,1,2,3,4,5,6,7,8},{}};
 source.entries.emplace(0,Number(3));source.entries.emplace(257,Number(-7));
 const QuantumCircuit initial(TensorTrain::basis(9,257));
 std::vector<Integer> keys;for(unsigned i=0;i<512;++i)keys.emplace_back(i);
 for(bool enabled:{false,true}) {
  const auto policy=Policy{}.with("0053",enabled);
  const auto spectrum=WalshSpectrum::from_sparse(source,4096,policy);
  check(spectrum.sparse(300000,policy).entries==source.entries);
  const auto amplitudes=AmplitudeEvaluator::evaluate_many(initial,keys,policy);
  for(unsigned i=0;i<512;++i)check(amplitudes[i]==Number(i==257?1:0));
 }
 // DD dense conversion and enumeration retain the selected notification policy.
 std::map<Integer,Number> dd_coefficients;
 for(unsigned i=0;i<512;++i)dd_coefficients.emplace(i,Number(int(i%7)-3));
 const WalshSpectrum dd_source({0,1,2,3,4,5,6,7,8},dd_coefficients);
 for(bool positions:{false,true})for(bool memoized:{false,true})for(bool notifications:{false,true}) {
  const auto policy=Policy{}.with("0135",positions).with("0051",memoized).with("0053",notifications);
  const auto diagram=DecisionDiagram::from_walsh(dd_source,100000,policy);
  const auto sparse=diagram.sparse(1000000,policy);
  const auto restored=diagram.walsh(1000000);
  Number expected_mass;for(unsigned i=0;i<512;++i)expected_mass=expected_mass+dd_source.at(i);
  check(diagram.contract(0,0)==expected_mass);check(diagram.contract(0,0)==expected_mass);
  for(unsigned i=0;i<512;++i)check(restored.at(i)==dd_source.at(i));
  const auto restricted=diagram.conditioned(0,true);
  const auto summed=diagram.summed(0);
  for(unsigned i=0;i<256;++i) {
   check(restricted.at(i)==dd_source.at(2*i+1));
   check(summed.at(i)==dd_source.at(2*i)+dd_source.at(2*i+1));
  }
  const auto doubled=AdaptiveFactor(dd_source).added(AdaptiveFactor(dd_source),policy);
  const auto squared=AdaptiveFactor(dd_source).multiplied(AdaptiveFactor(diagram),RepresentationPolicy{.optimizations=policy});
  for(unsigned i=0;i<512;++i) {
   const auto expected=dd_source.at(i);
   check(diagram.at(i)==expected);
   check(doubled.at(i)==Number(2)*expected);
   check(squared.at(i)==expected*expected);
   const auto found=sparse.entries.find(i);
   check((found==sparse.entries.end()?Number(0):found->second)==expected);
  }
 }
 for(bool enabled:{false,true}) {
  const auto policy=Policy{}.with("0051",enabled);
  const auto train=DecisionDiagram::from_train(TensorTrain::basis(9,257),262144,policy);
  const auto sparse=DecisionDiagram::from_sparse(Factor{{0,1},{{0,3},{3,7}}},262144,policy);
  check(train.optimizations()==policy && sparse.optimizations()==policy);
  const auto changed=sparse.with_optimizations(policy.with("0051",!enabled));
  check(changed.optimizations()!=sparse.optimizations());
  for(unsigned i=0;i<4;++i)check(changed.at(i)==sparse.at(i));
  check(sparse.added(changed).optimizations()==policy);
  check(changed.multiplied(sparse).optimizations()==changed.optimizations());
  const AdaptiveFactor input(changed);
  const auto conditioned=input.conditioned(0,true,policy);
  RepresentationPolicy representation;representation.optimizations=policy;representation.trial_work=0;
  const auto optimized=input.optimized(representation);
  const auto summed=input.summed(0,representation);
  for(unsigned i=0;i<2;++i) {
   check(conditioned.at(i)==sparse.at(2*i+1));
   check(summed.at(i)==sparse.at(2*i)+sparse.at(2*i+1));
  }
  for(unsigned i=0;i<4;++i)check(optimized.at(i)==sparse.at(i));
  for(unsigned i=0;i<512;++i)check(train.at(i)==Number(i==257?1:0));
 }
 // Shared parity DAG: disabling memoization must perform more bounded work.
 {
  const auto parity=DecisionDiagram::from_walsh(WalshSpectrum({0,1,2,3,4,5,6,7},{{255,Number(1)}}),100000);
  auto required=[&](bool enabled) {
   const auto selected=parity.with_optimizations(Policy{}.with("0051",enabled));
   auto succeeds=[&](std::size_t budget) {
    try {const auto result=selected.multiplied(selected,budget);check(result.nodes()==1);check(result.at(0)==Number(1));return true;}
    catch(const ConversionLimit&){return false;}
   };
   std::size_t low=0,high=1;
   while(!succeeds(high)){check(high<1000000);high*=2;}
   while(low+1<high){const auto mid=low+(high-low)/2;if(succeeds(mid))high=mid;else low=mid;}
   check(!succeeds(high-1) && succeeds(high));
   for(unsigned key=0;key<256;++key)check(selected.at(key)==parity.at(key));
   return high;
  };
  const auto on_work=required(true),off_work=required(false);
  check(off_work>on_work);check(required(true)==on_work);check(required(false)==off_work);
 }
 {
  const auto original=DecisionDiagram::from_walsh(WalshSpectrum({0,1,2,3,4,5,6,7},{{255,Number(1)}}),100000);
  std::size_t compact_nodes=0,retained_nodes=0;
  for(bool compact:{true,false})for(bool memo:{false,true})for(bool positions:{false,true}) {
   const auto policy=Policy{}.with("0019",compact).with("0051",memo).with("0135",positions);
   const auto dd=original.with_optimizations(policy);
   const auto squared=dd.multiplied(dd,1000000);
   if(compact)compact_nodes=squared.nodes();else retained_nodes=squared.nodes();
   for(unsigned i=0;i<256;++i)check(squared.at(i)==Number(1));
   check(squared.contract(0,0)==Number(256));
   const auto summed=dd.summed(0);check(summed.variables().size()==7);
   check(summed.contract(0,0)==Number(0));
   for(unsigned i=0;i<128;++i)check(summed.at(i)==Number(0));
   check(squared.walsh(100000).at(127)==Number(1));
   const auto train=TensorTrain::from_diagram(squared);check(train.amplitude(37)==Number(1));
  }
  check(compact_nodes==1 && retained_nodes>compact_nodes);
 }
 // Dense integer FWHT remains independent of the sparse strategy switch.
 std::map<Integer,Number> dense;for(unsigned i=0;i<64;++i)dense.emplace(i,Number(Integer(i+1)));
 WalshSpectrum d({0,1,2,3,4,5},dense);
 const auto reference=d.multiplied(d,Policy{}.with("0003",false).with("0052",false));
 for(bool fwht:{false,true})for(bool sorted:{false,true})check(d.multiplied(d,Policy{}.with("0003",fwht).with("0052",sorted)).coefficients()==reference.coefficients());
 std::cout<<"Walsh sorted runs: threshold, collisions and cancellation, 96-bit masks/110-bit labels, exact integer/complex oracle and FWHT combinations passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
