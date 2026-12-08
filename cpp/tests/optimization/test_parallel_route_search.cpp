#include "../../examples/support/tsp/tsp.hpp"
#include "../../examples/support/vrp/vrp.hpp"
#include <iostream>
using carrier::Integer;using carrier::Real;
void check(bool b){if(!b)throw std::runtime_error("route parallel mismatch");}
int main(){try{
 auto distance=[](std::size_t a,std::size_t b){auto delta=a>b?a-b:b-a;return Real(delta*delta);};
 std::vector<std::vector<std::size_t>> initial(2);for(unsigned i=1;i<=160;++i)initial[i%2].push_back(i);
 std::reverse(initial[0].begin(),initial[0].end());auto on=initial,off=initial;Integer count_on=0,count_off=0;
 auto demand=[](auto){return Integer(1);};
 auto cost=[&](const auto& routes){Real result=0;for(const auto& r:routes){std::size_t prev=0;for(auto v:r){result+=distance(prev,v);prev=v;}result+=distance(prev,0);}return result;};
 for(unsigned step=0;step<3;++step){auto before=cost(on);
  bool a=optimization::improve_routes(on,distance,demand,Integer(100),count_on,carrier::optimization::Policy{}.with("0070",true));
  bool b=optimization::improve_routes(off,distance,demand,Integer(100),count_off,carrier::optimization::Policy{}.with("0070",false));
  check(a==b && on==off && count_on==count_off);if(a)check(cost(on)<before);
  std::vector<unsigned> seen(161);for(const auto& route:on){check(route.size()<=100);for(auto v:route)++seen.at(v);}for(unsigned i=1;i<=160;++i)check(seen[i]==1);
 }
 check(count_on>0);
 for(bool enabled:{false,true}){
  std::vector<unsigned> visits(160);auto command=carrier::optimization::route_work(carrier::optimization::Policy{}.with("0070",enabled));
  check(command.execute({160,1,[&](std::size_t i){++visits[i];}})==enabled);for(auto n:visits)check(n==1);
 }
 {
  boost::random::mt19937 generation(42),r1(7),r2(7);
  tsp::Options options;options.cities=160;options.iterations=3;options.solver=optimization::SolverMode::classical;
  tsp::Problem problem(options,generation);
  tsp::Solver parallel(problem,r1,carrier::optimization::Policy{}.with("0070",true));
  tsp::Solver serial(problem,r2,carrier::optimization::Policy{}.with("0070",false));
  auto a=parallel.run(),b=serial.run();check(a==b && problem.valid(a));check(problem.cost(a)<=problem.cost(problem.initial));
 }
 {
  boost::random::mt19937 generation(42),r1(7),r2(7);
  vrp::Options options;options.customers=160;options.iterations=3;options.solver=optimization::SolverMode::classical;
  vrp::Problem problem(options,generation);
  vrp::Solver parallel(problem,r1,carrier::optimization::Policy{}.with("0070",true));
  vrp::Solver serial(problem,r2,carrier::optimization::Policy{}.with("0070",false));
  auto a=parallel.run(),b=serial.run();check(a==b && problem.valid(a));check(problem.cost(a)<=problem.cost(problem.initial));
 }
 {
  optimization::Routes routes{{1,2,3,4},{5},{},{6,7}};
  std::vector<optimization::RouteMove> moves{{}};
  for(std::size_t a=0;a<routes.size();++a)for(std::size_t i=0;i<routes[a].size();++i){
   for(std::size_t j=i;j<routes[a].size();++j)moves.push_back({1,a,i,a,j});
   for(std::size_t b=0;b<routes.size();++b){
    for(std::size_t j=0;j<routes[b].size();++j)moves.push_back({2,a,i,b,j});
    for(std::size_t j=0;j<=routes[b].size()-(a==b?1:0);++j)moves.push_back({3,a,i,b,j});
   }
  }
  for(auto move:moves){
   auto changed=routes;optimization::apply_move(changed,move);auto expected=Real(cost(changed)-cost(routes));
   for(bool enabled:{false,true})check(optimization::move_delta(routes,move,distance,carrier::optimization::Policy{}.with("0068",enabled))==expected);
  }
 }
 for(bool enabled:{false,true}) {
  carrier::optimization::QaoaPrefix prefix(3,carrier::optimization::Policy{}.with("0069",enabled));
  check(prefix.preparations()==(enabled?1:0));
  for(unsigned repeat=0;repeat<3;++repeat){
   auto state=prefix.get();auto h=carrier::Gate::h(0).matrix()[0];auto expected=h*h*h;
   for(unsigned key=0;key<8;++key){auto delta=(state.amplitude(key)-expected).complex();using std::abs;check(abs(delta.real)+abs(delta.imag)<Real(8192)*std::numeric_limits<Real>::epsilon());}
   auto session=state.session();session.gate("h",{Integer(repeat)});auto changed=session.compile();
   for(unsigned key=0;key<8;++key){auto target=(key&(1u<<repeat))?carrier::Number(0):carrier::Number(2)*h*h*h*h;auto delta=(changed.amplitude(key)-target).complex();using std::abs;check(abs(delta.real)+abs(delta.imag)<Real(8192)*std::numeric_limits<Real>::epsilon());}
  }
  check(prefix.preparations()==(enabled?1:3));
 }
 {
  boost::random::mt19937 generation(42);
  tsp::Options options;options.cities=8;options.qubits=2;options.shots=16;options.iterations=3;options.depth=2;
  tsp::Problem problem(options,generation);
  for(std::size_t i=0;i<problem.cities.size();++i)problem.cities[i]={Real((i*3)%8),Real(0)};
  std::optional<tsp::Solution> reference;
  for(bool prefix:{false,true})for(bool edges:{false,true}){
   boost::random::mt19937 random(7);
   auto policy=carrier::optimization::Policy{}.with("0069",prefix).with("0068",edges);
   auto result=tsp::Solver(problem,random,policy).run();check(problem.valid(result));check(problem.cost(result)<=problem.cost(problem.initial));
   if(reference)check(result==*reference);else reference=result;
  }
 }
 {
  boost::random::mt19937 generation(42);
  vrp::Options options;options.customers=8;options.vehicles=2;options.qubits=2;options.shots=16;options.iterations=3;options.depth=2;
  vrp::Problem problem(options,generation);
  for(std::size_t i=0;i<problem.customers.size();++i){problem.customers[i].x=Real((i*3)%9);problem.customers[i].y=0;}
  std::optional<vrp::Solution> reference;
  for(bool prefix:{false,true})for(bool edges:{false,true}){
   boost::random::mt19937 random(7);
   auto policy=carrier::optimization::Policy{}.with("0069",prefix).with("0068",edges);
   auto result=vrp::Solver(problem,random,policy).run();check(problem.valid(result));check(problem.cost(result)<=problem.cost(problem.initial));
   if(reference)check(result==*reference);else reference=result;
  }
 }
 std::cout<<"parallel route search: identical moves/counts, feasible decreasing routes and command dispatch passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
