#include "carrier/common/circuit/registry.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "contraction/distribution/middle/lifting/graph-frontier-order/strategy.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include <algorithm>
#include <bit>
#include <set>
#include <cstdlib>
#include <string_view>
namespace carrier {
namespace {
Complex add(const Complex& a,const Complex& b) {return {Real(a.real+b.real),Real(a.imag+b.imag)};}
Complex mul(const Complex& a,const Complex& b) {return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
Complex phase(const Real& angle) {const Complex value{Real(cos(angle)),Real(sin(angle))};(void)Number(value);return value;}
Real norm(const Complex& value) {return value.real*value.real+value.imag*value.imag;}
}
// Repeated diagonal/mixer layers can entangle across time. Only disconnected
// interaction components factor exactly; no single-layer trace cancellation is used.
std::shared_ptr<const ChainPhasePlan> ChainPhasePlan::compile_components(const QuantumCircuit& circuit,optimization::Policy policy) {
    const auto n=detail::index(circuit.qubits());
    std::vector<std::size_t> parent(n);for(std::size_t q=0;q<n;++q)parent[q]=q;
    auto root=[&](std::size_t q){while(parent[q]!=q){parent[q]=parent[parent[q]];q=parent[q];}return q;};
    auto connect=[&](const Integer& mask) {
        Integer rest=mask;std::optional<std::size_t> first;
        while(rest!=0) {
            const auto q=std::size_t(boost::multiprecision::lsb(rest));if(q>=n)throw std::invalid_argument("phase outside register");
            if(first)parent[root(q)]=root(*first);else first=q;rest&=rest-1;
        }
    };
    for(const auto& op:circuit.operations()) {
        if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            for(const auto& [mask,a]:phase->angles)if(a!=0)connect(mask);
            for(const auto& [mask,a]:phase->exact_angles){(void)a;connect(mask);}
        } else if(const auto* gate=std::get_if<Gate>(&op);!gate || gate->targets().size()!=1)return {};
    }
    std::map<std::size_t,std::vector<std::size_t>> connected;
    for(std::size_t q=0;q<n;++q)connected[root(q)].push_back(q);
    if(connected.size()<2)return {};
    const auto budget=WorkspaceBudget::automatic(policy);
    std::size_t bytes=0;
    for(const auto& [id,qubits]:connected) {
        (void)id;if(qubits.size()>16)return {};
        const auto cells=std::size_t(1)<<qubits.size();
        const auto required=cells*(4*sizeof(Complex)+2*sizeof(Real));
        if(required>budget-bytes)return {};bytes+=required;
    }
    auto plan=std::shared_ptr<ChainPhasePlan>(new ChainPhasePlan);
    plan->optimizations_=policy;plan->table_bytes_=bytes;plan->scratch_bytes_=sizeof(Complex);
    std::vector<std::vector<std::size_t>> component_qubits;
    std::vector<std::size_t> owner(n),position(n);
    for(const auto& [id,qubits]:connected) {
        (void)id;const auto c=component_qubits.size();component_qubits.push_back(qubits);
        for(std::size_t i=0;i<qubits.size();++i){owner[qubits[i]]=c;position[qubits[i]]=i;}
    }
    std::vector<std::vector<QuantumOperation>> buckets(component_qubits.size());
    for(const auto& op:circuit.operations()) {
        if(const auto* gate=std::get_if<Gate>(&op)) {
            const auto q=detail::index(gate->targets()[0]);buckets[owner[q]].emplace_back(gate->remapped({Integer(position[q])}));
        } else {
            std::vector<PhasePolynomial> phases(buckets.size());
            const auto& phase=std::get<PhasePolynomial>(op);
            auto scatter=[&](const auto& source,bool exact) {
                for(const auto& [mask,angle]:source) {
                    if(mask==0)continue;
                    if constexpr(std::is_same_v<std::decay_t<decltype(angle)>,Real>)if(angle==0)continue;
                    Integer rest=mask,local=0;const auto c=owner[boost::multiprecision::lsb(rest)];
                    while(rest!=0){const auto q=boost::multiprecision::lsb(rest);local|=Integer(1)<<position[q];rest&=rest-1;}
                    if constexpr(std::is_same_v<std::decay_t<decltype(angle)>,Real>)phases[c].angles[local]=angle;
                    else phases[c].exact_angles[local]=angle;
                    (void)exact;
                }
            };
            scatter(phase.angles,false);scatter(phase.exact_angles,true);
            for(std::size_t c=0;c<buckets.size();++c)buckets[c].emplace_back(std::move(phases[c]));
        }
    }
    for(std::size_t c=0;c<buckets.size();++c) {
        const auto& qubits=component_qubits[c];Integer basis=0;
        for(std::size_t i=0;i<qubits.size();++i)if((circuit.basis()&(Integer(1)<<qubits[i]))!=0)basis|=Integer(1)<<i;
        auto local=QuantumCircuit(Integer(qubits.size()),basis).with_operations(std::move(buckets[c]));
        auto kernel=circuit::Registry::execution(compile_slice_program(local,policy),bytes,false);
        if(!kernel)return {};
        auto component=std::make_shared<Component>();component->qubits=qubits;component->kernel=std::move(kernel);
        plan->width_=std::max(plan->width_,qubits.size());plan->components_.push_back(std::move(component));
    }
    return plan;
}
void ChainPhasePlan::prepare_component(const std::shared_ptr<Component>& component) const {
        std::call_once(component->once,[&] {
            const auto& amplitudes=component->kernel->amplitudes();
            const auto size=amplitudes.size();std::vector<Real> mass(2*size);
            for(std::size_t i=0;i<size;++i)mass[size+i]=norm(amplitudes[i]);
            for(std::size_t i=size-1;i>0;--i)mass[i]=mass[2*i]+mass[2*i+1];
            if(mass[1]<=0)throw std::domain_error("zero component sampling mass");
            component->mass=std::move(mass);
        });
 }
Integer ChainPhasePlan::sample_components(const std::function<bool(std::size_t,const Real&)>& choose) const {
    Integer key=0;
    for(const auto& component:components_) {
        prepare_component(component);
        std::size_t node=1;
        for(std::size_t bit=component->qubits.size();bit-->0;) {
            const auto& mass=component->mass;const auto q=component->qubits[bit];
            const bool high=choose(q,Real(mass[2*node]/mass[node]));node=2*node+high;
            if(mass[node]<=0)throw std::domain_error("selected impossible component branch");
            if(high)key|=Integer(1)<<q;
        }
    }
    return key;
}
std::shared_ptr<const ChainPhasePlan> ChainPhasePlan::compile_impl(const QuantumCircuit& circuit,optimization::Policy policy) {
    const optimization::NumericBitOperations bits(policy);
    if(circuit.initial_state() || circuit.qubits()<2 || circuit.qubits()>4096) return {};
    if(circuit.qubits()>16 && policy.enabled("0177") &&
        std::count_if(circuit.operations().begin(),circuit.operations().end(),[](const auto& op){return std::holds_alternative<PhasePolynomial>(op);})>1)
        return compile_components(circuit,policy);
    const auto n=detail::index(circuit.qubits());
    std::vector<std::array<Complex,2>> input(n);
    std::vector<std::array<Complex,4>> output(n,{Complex{1,0},Complex{0,0},Complex{0,0},Complex{1,0}});
    for(std::size_t q=0;q<n;++q) input[q][bits.test(circuit.basis(),q)]={1,0};
    const PhasePolynomial* polynomial=nullptr;
    for(const auto& op:circuit.operations()) {
        if(const auto* p=std::get_if<PhasePolynomial>(&op)) {
            if(polynomial) return {};
            polynomial=p;
        } else if(const auto* gate=std::get_if<Gate>(&op);gate && gate->targets().size()==1) {
            const auto q=detail::index(gate->targets()[0]);
            std::array<Complex,4> m;for(std::size_t i=0;i<4;++i)m[i]=gate->matrix()[i].complex();
            if(!polynomial) {
                const auto a=input[q];input[q]={add(mul(m[0],a[0]),mul(m[1],a[1])),add(mul(m[2],a[0]),mul(m[3],a[1]))};
            } else {
                const auto a=output[q];
                for(std::size_t r=0;r<2;++r) for(std::size_t c=0;c<2;++c)
                    output[q][r*2+c]=add(mul(m[r*2],a[c]),mul(m[r*2+1],a[2+c]));
            }
        } else return {};
    }
    if(!polynomial) return {};
    std::map<Integer,Real> phases=polynomial->angles;
    for(const auto& [mask,a]:polynomial->exact_angles) phases[mask]+=a.evaluate(policy);
    struct Term {std::vector<std::size_t> variables;Real angle;};std::vector<Term> terms;
    std::vector<std::set<std::size_t>> adjacent(n);
    bool coupled=false;
    for(const auto& [mask,a]:phases) {
        (void)Number(a);
        if(mask==0 || a==0) continue;
        Term term{{},a};Integer rest=mask;
        while(rest!=0) {const auto q=boost::multiprecision::lsb(rest);if(q>=n)return {};term.variables.push_back(q);rest&=rest-1;}
        for(auto q:term.variables)for(auto r:term.variables)if(q!=r)adjacent[q].insert(r);
        coupled|=term.variables.size()>1;terms.push_back(std::move(term));
    }
    if(!coupled) return {};
    const auto budget=WorkspaceBudget::automatic(policy);
    if(budget<sizeof(Complex)) return {};
    const auto max_width=std::min<std::size_t>(16,(std::bit_width(budget/sizeof(Complex))-1)/2);
    if(max_width==0)return {};
    std::vector<std::vector<std::size_t>> selected;
    std::size_t best=std::numeric_limits<std::size_t>::max();
    auto consider=[&](std::vector<std::vector<std::size_t>> blocks) {
        std::vector<std::size_t> layer(n);
        for(std::size_t i=0;i<blocks.size();++i) {
            if(blocks[i].empty() || blocks[i].size()>max_width)return;
            for(auto q:blocks[i])layer[q]=i;
        }
        for(const auto& term:terms) {
            auto lo=layer[term.variables[0]],hi=lo;
            for(auto q:term.variables){lo=std::min(lo,layer[q]);hi=std::max(hi,layer[q]);}
            if(hi-lo>1)return;
        }
        std::size_t cost=0;
        for(std::size_t i=0;i<blocks.size();++i)cost+=std::size_t(1)<<(blocks[i].size()+(i+1<blocks.size()?blocks[i+1].size():0));
        if(cost<best) {best=cost;selected=std::move(blocks);}
    };
    // Register layouts are cheap candidates, not correctness assumptions.
    for(std::size_t width=1;width<=max_width && width<n;++width) for(bool interleaved:{false,true}) {
        const auto count=(n+width-1)/width;
        std::vector<std::vector<std::size_t>> blocks(count);
        for(std::size_t q=0;q<n;++q)blocks[interleaved?q%count:q/width].push_back(q);
        consider(std::move(blocks));
    }
    // Graph-derived layers also work after arbitrary qubit renumbering. Vertices
    // at the same breadth-first distance form a block. Every hyperedge becomes
    // a clique above, so it can touch at most two adjacent accepted layers.
    std::vector<std::size_t> order(n);for(std::size_t q=0;q<n;++q)order[q]=q;
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return adjacent[a].size()<adjacent[b].size();});
    std::vector<std::vector<std::size_t>> seeds;
    for(std::size_t i=0;i<std::min(n,std::size_t(16));++i)seeds.push_back({order[i]});
    // Collect low-degree boundary vertices sharing a neighbour. This discovers
    // wide chain endpoints without relying on a grid shape or numeric labels.
    std::vector<std::size_t> component(n,n),minimum_degree;
    for(std::size_t q=0;q<n;++q)if(component[q]==n) {
        const auto id=minimum_degree.size();minimum_degree.push_back(adjacent[q].size());
        std::vector<std::size_t> pending{q};component[q]=id;
        for(std::size_t i=0;i<pending.size();++i) {
            const auto vertex=pending[i];minimum_degree[id]=std::min(minimum_degree[id],adjacent[vertex].size());
            for(auto neighbour:adjacent[vertex])if(component[neighbour]==n){component[neighbour]=id;pending.push_back(neighbour);}
        }
    }
    std::vector<std::vector<std::size_t>> preferred(minimum_degree.size());
    std::vector<std::size_t> parent(n);for(std::size_t q=0;q<n;++q)parent[q]=q;
    auto root=[&](std::size_t q){while(parent[q]!=q){parent[q]=parent[parent[q]];q=parent[q];}return q;};
    std::map<std::size_t,std::size_t> owner;
    for(auto q:order) {
        if(adjacent[q].size()!=minimum_degree[component[q]])continue;
        for(auto neighbour:adjacent[q]) {
            auto [it,inserted]=owner.emplace(neighbour,q);
            if(!inserted)parent[root(q)]=root(it->second);
        }
    }
    std::map<std::size_t,std::vector<std::size_t>> groups;
    for(auto q:order)if(adjacent[q].size()==minimum_degree[component[q]])groups[root(q)].push_back(q);
    for(const auto& [id,group]:groups) {
        (void)id;
        if(group.size()>max_width)continue;
        auto& boundary=preferred[component[group[0]]];if(group.size()>boundary.size())boundary=group;
        if(group.size()>1 && seeds.size()<32)seeds.push_back(group);
    }
    for(const auto& seed:seeds) {
        std::vector<unsigned char> seen(n,0);std::vector<std::vector<std::size_t>> blocks;
        std::vector<std::size_t> frontier=seed;for(auto q:frontier)seen[q]=1;
        bool valid=true;
        for(;;) {
            while(!frontier.empty()) {
                if(frontier.size()>max_width){valid=false;break;}
                blocks.push_back(frontier);std::vector<std::size_t> next;
                for(auto q:frontier)for(auto neighbour:adjacent[q])if(!seen[neighbour]){seen[neighbour]=1;next.push_back(neighbour);}
                std::sort(next.begin(),next.end());frontier=std::move(next);
            }
            if(!valid)break;
            auto next=std::find_if(order.begin(),order.end(),[&](auto q){return !seen[q];});
            if(next==order.end())break;
            frontier=preferred[component[*next]];
            if(frontier.empty())frontier={*next};
            for(auto q:frontier)seen[q]=1;
        }
        if(valid)consider(std::move(blocks));
    }
    const auto frontier_limit=std::min<std::size_t>(std::numeric_limits<std::size_t>::digits-2,
        std::bit_width(budget/(2*sizeof(Complex))));
    const auto frontier_order=optimization::graph_frontier_order(policy).execute({adjacent,frontier_limit,policy});
    const auto& vertex_order=frontier_order.vertices;
    const auto vertex_cost=frontier_order.work,vertex_width=frontier_order.width;
    // Account for per-vertex phase application and two branch buffers. Keep a
    // good existing block path unless the finer frontier is materially smaller.
    if(!vertex_order.empty() && (selected.empty() || vertex_cost<best/2)) {
        auto plan=std::shared_ptr<ChainPhasePlan>(new ChainPhasePlan);
        plan->optimizations_=policy;plan->width_=vertex_width;
        plan->scratch_bytes_=2*(std::size_t(1)<<vertex_width)*sizeof(Complex);
        std::vector<std::size_t> rank(n),active;std::vector<bool> done(n,false);
        for(std::size_t i=0;i<n;++i)rank[vertex_order[i]]=i;
        for(std::size_t i=0;i<n;++i) {
            const auto q=vertex_order[i];FrontierStep step;step.qubit=q;step.output=output[q];
            auto introduce=[&](std::size_t r){
                if(!done[r] && std::find(active.begin(),active.end(),r)==active.end()) {
                    active.push_back(r);step.input.push_back(input[r]);
                }
            };
            introduce(q);for(auto r:adjacent[q])introduce(r);
            step.position=std::find(active.begin(),active.end(),q)-active.begin();
            for(const auto& term:terms) {
                auto first=rank[term.variables.front()];for(auto r:term.variables)first=std::min(first,rank[r]);
                if(first!=i)continue;
                std::size_t mask=0;
                for(auto r:term.variables)mask|=std::size_t(1)<<(std::find(active.begin(),active.end(),r)-active.begin());
                step.phases.emplace_back(mask,phase(term.angle));
            }
            active.erase(active.begin()+step.position);done[q]=true;
            plan->frontier_.push_back(std::move(step));
        }
        return plan;
    }
    if(selected.empty()) return {};
    auto plan=std::shared_ptr<ChainPhasePlan>(new ChainPhasePlan);plan->optimizations_=std::move(policy);
    plan->blocks_.resize(selected.size());std::vector<std::size_t> layer(n),position(n);
    for(std::size_t i=0;i<selected.size();++i) {
        auto& b=plan->blocks_[i];b.qubits=selected[i];plan->width_=std::max(plan->width_,b.qubits.size());
        for(std::size_t j=0;j<b.qubits.size();++j) {const auto q=b.qubits[j];layer[q]=i;position[q]=j;b.input.push_back(input[q]);b.output.push_back(output[q]);}
        if(i+1<selected.size()) {b.edge=std::make_shared<Edge>();b.edge->left=b.qubits.size();b.edge->right=selected[i+1].size();}
        plan->scratch_bytes_=std::max(plan->scratch_bytes_,(std::size_t(1)<<(b.qubits.size()+(b.edge?b.edge->right:0)))*sizeof(Complex));
    }
    for(const auto& term:terms) {
        std::size_t first=layer[term.variables[0]];for(auto q:term.variables)first=std::min(first,layer[q]);
        std::size_t left=0,right=0;
        for(auto q:term.variables) {if(layer[q]==first)left|=std::size_t(1)<<position[q];else right|=std::size_t(1)<<position[q];}
        auto& b=plan->blocks_[first];
        if(!right)b.phases.emplace_back(left,term.angle);
        else b.edge->angles[{left,right}]+=term.angle;
    }
    // Repeated interactions between blocks share one immutable phase matrix.
    using EdgeKey=std::tuple<std::size_t,std::size_t,std::map<std::pair<std::size_t,std::size_t>,Real>>;
    std::map<EdgeKey,std::shared_ptr<Edge>> unique;
    for(auto& b:plan->blocks_) if(b.edge) {
        auto [it,inserted]=unique.emplace(std::make_tuple(b.edge->left,b.edge->right,b.edge->angles),b.edge);
        if(!inserted)b.edge=it->second;
        else plan->table_bytes_+=(std::size_t(1)<<(b.edge->left+b.edge->right))*sizeof(Complex);
    }
    std::size_t boundary_states=0;
    for(const auto& block:plan->blocks_)boundary_states+=std::size_t(1)<<block.qubits.size();
    plan->table_bytes_+=boundary_states*sizeof(Complex);
    plan->scratch_bytes_+=3*(std::size_t(1)<<plan->width_)*sizeof(Complex);
    if(plan->table_bytes_>budget || plan->scratch_bytes_>budget-plan->table_bytes_) return {};
    return plan;
}
std::size_t ChainPhasePlan::parallelism() const {
    const auto budget=WorkspaceBudget::automatic(optimizations_);
    return std::max(std::size_t(1),std::min(Parallel::concurrency(),budget>table_bytes_?(budget-table_bytes_)/scratch_bytes_:0));
}
void ChainPhasePlan::prepare() const {
    std::call_once(once_,[&] {
        std::set<const Edge*> prepared;
        for(const auto& block:blocks_) {
            const auto size=std::size_t(1)<<block.qubits.size();block.boundary.resize(size);
            for(std::size_t key=0;key<size;++key) {
                Real angle=0;for(const auto& [mask,a]:block.phases)angle+=(std::popcount(key&mask)%2)?Real(-a):a;
                auto value=phase(angle);
                for(std::size_t q=0;q<block.qubits.size();++q)value=mul(value,block.input[q][(key>>q)&1]);
                block.boundary[key]=std::move(value);
            }
            if(!block.edge || !prepared.insert(block.edge.get()).second)continue;
            auto& edge=*block.edge;const auto rows=std::size_t(1)<<edge.left,cols=std::size_t(1)<<edge.right;
            edge.values.resize(rows*cols);
            Parallel::for_each_cooperative(rows,8,[&](std::size_t row) {
                std::vector<Real> coefficients(cols);
                bool linear=true;
                for(const auto& [masks,angle]:edge.angles) {
                    const auto [left,right]=masks;
                    coefficients[right]+=(std::popcount(row&left)%2)?Real(-angle):angle;
                    linear&=std::has_single_bit(right);
                }
                auto* values=edge.values.data()+row*cols;
                if(linear) {
                    std::vector<Complex> ratios(edge.right);Real total=0;
                    // Equal couplings repeat conditional angles within a row.
                    // Cache only this row to bound storage and avoid shared locks.
                    std::map<Real,Complex> rotations;
                    for(std::size_t j=0;j<edge.right;++j) {
                        const auto& angle=coefficients[std::size_t(1)<<j];total+=angle;
                        auto [it,inserted]=rotations.try_emplace(angle);
                        if(inserted)it->second=angle==0?Complex{1,0}:phase(Real(-2*angle));
                        ratios[j]=it->second;
                    }
                    values[0]=phase(total);
                    for(std::size_t bit=0;bit<edge.right;++bit) for(std::size_t col=0;col<(std::size_t(1)<<bit);++col)
                        values[col|(std::size_t(1)<<bit)]=mul(values[col],ratios[bit]);
                } else {
                    for(std::size_t stride=1;stride<cols;stride*=2)for(std::size_t base=0;base<cols;base+=2*stride)for(std::size_t j=0;j<stride;++j) {
                        const Real a=coefficients[base+j],b=coefficients[base+j+stride];coefficients[base+j]=a+b;coefficients[base+j+stride]=a-b;
                    }
                    for(std::size_t col=0;col<cols;++col)values[col]=phase(coefficients[col]);
                }

            },optimizations_);
        }
    });
}
Integer ChainPhasePlan::sample_unreserved(const std::function<bool(std::size_t,const Real&)>& choose) const {
    if(!components_.empty())return sample_components(choose);
    if(!frontier_.empty())return sample_frontier(choose);
    const optimization::NumericBitOperations bits(optimizations_);
    prepare();Integer key=0;auto frontier=blocks_.front().boundary;
    std::vector<Complex> work;work.reserve(scratch_bytes_/sizeof(Complex)-3*(std::size_t(1)<<width_));
    for(std::size_t block_index=0;block_index<blocks_.size();++block_index) {
        const auto& block=blocks_[block_index];const auto rows=frontier.size();
        const auto cols=block.edge?(std::size_t(1)<<block.edge->right):std::size_t(1);
        work.resize(rows*cols);
        Parallel::for_each_cooperative(rows, std::max(std::size_t(1),std::size_t(4096)/cols), [&](std::size_t row) {
            for(std::size_t col=0;col<cols;++col)
                work[row*cols+col]=block.edge?mul(mul(frontier[row],block.edge->values[row*cols+col]),blocks_[block_index+1].boundary[col]):frontier[row];
        },optimizations_);
        Real selected_mass=0;
        for(std::size_t bit=block.qubits.size();bit-->0;) {
            const auto half=work.size()/2;const auto& m=block.output[bit];
            std::array<Real,32> left{},right{};
            const bool rx=m[0].imag==0 && m[3].imag==0 && m[1].real==0 && m[2].real==0;
            // Each lane owns disjoint amplitudes and a fixed reduction order.
            // Nested calls reuse the pool; saturated shot workers stay serial.
            auto contract_lane=[&](std::size_t lane) {
              for(std::size_t i=lane;i<half;i+=left.size()) {
                const auto a=work[i],b=work[i+half];Complex lo,hi;
                if(rx) {
                    lo={Real(m[0].real*a.real-m[1].imag*b.imag),Real(m[0].real*a.imag+m[1].imag*b.real)};
                    hi={Real(m[3].real*b.real-m[2].imag*a.imag),Real(m[3].real*b.imag+m[2].imag*a.real)};
                } else {lo=add(mul(m[0],a),mul(m[1],b));hi=add(mul(m[2],a),mul(m[3],b));}
                left[lane]+=norm(lo);right[lane]+=norm(hi);
                work[i]=std::move(lo);work[i+half]=std::move(hi);
              }
            };
            if(half>=4096)Parallel::for_each_cooperative(left.size(),1,contract_lane,optimizations_);
            else for(std::size_t lane=0;lane<left.size();++lane)contract_lane(lane);
            Real a=0,b=0;for(std::size_t lane=0;lane<left.size();++lane){a+=left[lane];b+=right[lane];}
            (void)Number(Real(a+b));
            if(a+b<=0)throw std::domain_error("zero block-chain sampling mass");
            const bool high=choose(block.qubits[bit],Real(a/(a+b)));
            selected_mass=high?b:a;
            if(selected_mass<=0)throw std::domain_error("selected an impossible block-chain branch");
            if(high) {bits.set(key,block.qubits[bit]);std::move(work.begin()+half,work.end(),work.begin());}
            work.resize(half);
        }
        const Real scale=1/sqrt(selected_mass);
        frontier.resize(cols);
        for(std::size_t col=0;col<cols;++col)frontier[col]={Real(work[col].real*scale),Real(work[col].imag*scale)};
    }
    return key;
}

}
