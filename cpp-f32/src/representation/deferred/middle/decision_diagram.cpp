#include "carrier/common/numeric/storage_size.hpp"
#include "representation/deferred/middle/lowering/selective-subcube/command.hpp"
#include "representation/deferred/back/independent-kernels/strategy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "sampling/distribution/back/sampling-direct-dd/proxy.hpp"
#include "representation/deferred/middle/intern/proxy.hpp"
#include "representation/deferred/middle/dd-compaction-and-interning/command.hpp"
#include "representation/deferred/middle/dd-position/proxy.hpp"
#include "representation/deferred/middle/dd-apply-memo/proxy.hpp"
#include "representation/deferred/back/compressed-state-evolution/kernel.hpp"
#include "representation/distribution/middle/born-dag/strategy.hpp"
#include "carrier/representation/distribution/middle/decision_sampling_dag.hpp"
#include "carrier/representation/deferred/middle/tensor_train.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/representation/deferred/middle/decision_diagram.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include "representation/deferred/middle/tensor-train-initial-state/strategy.hpp"
#include <functional>
#include "carrier/common/numeric/binary_scale.hpp"
#include <tuple>
#include <mutex>
#include <unordered_map>
namespace carrier {
struct DecisionDiagram::Data {
    struct Node { Integer variable=-1; std::size_t low=0,high=0; Number value; };
    std::vector<Integer> scope;
    std::vector<Node> nodes;
    std::size_t root=0;
    optimization::PositionTable positions;
    optimization::TailMasses tail_masses;
    mutable std::once_flag storage_once;
    mutable Integer owned_bytes=0;

};

DecisionDiagram DecisionDiagram::detached() const {
    auto result=std::make_shared<Data>();
    result->scope=data_->scope;result->nodes=data_->nodes;result->root=data_->root;
    // Derived query caches belong to the new snapshot and start empty.
    return DecisionDiagram(std::move(result),policy_);
}
std::shared_ptr<const DecisionSamplingDag> DecisionSamplingDag::compile(const DecisionDiagram& dd, std::size_t order_budget, optimization::Policy policy) {
    auto result=std::make_shared<DecisionSamplingDag>();
    result->optimizations_=policy;
    result->qubits_=dd.variables().size();
    result->root_=dd.data_->root;
    result->nodes_.reserve(dd.nodes());
    for(const auto& node:dd.data_->nodes) {
        if(node.variable<0) {
            const int exponent=node.value.is_zero()?0:BinaryScale::exponent(node.value);
            const auto z=BinaryScale::apply(node.value,exponent).complex();
            result->nodes_.push_back({result->qubits_,0,0,z.real*z.real+z.imag*z.imag,2*exponent});
        } else {
            const auto level=std::lower_bound(dd.variables().begin(),dd.variables().end(),node.variable)-dd.variables().begin();
            result->nodes_.push_back({std::size_t(level),node.low,node.high,0,0});
        }
    }
    optimization::ordered_born_dag(policy).execute({*result,order_budget});
    return result;
}
namespace detail {
using optimization::TransferMemo;
class DDBuilder {
public:
    using Node=DecisionDiagram::Data::Node;
    explicit DDBuilder(std::size_t budget=std::numeric_limits<std::size_t>::max(),optimization::Policy policy={}) : budget_(budget),policy_(policy),bits_(policy),product_(policy),intern_(policy),applied_(policy.enabled("0051")) {}
    std::size_t terminal(const Number& value) {
        return intern_.terminal(nodes_,value,[&]{tensor_detail::spend(budget_);});
    }
    std::size_t branch(const Integer& var,std::size_t low,std::size_t high) {
        return intern_.branch(nodes_,var,low,high,[&]{tensor_detail::spend(budget_);});
    }
    std::size_t apply(bool multiply,std::size_t a,std::size_t b) {
        struct Frame {std::size_t a,b,stage=0,lo=0,la=0,lb=0,ha=0,hb=0;Integer variable=0;};
        std::vector<Frame> stack;
        auto push=[&](std::size_t x,std::size_t y){if(x>y)std::swap(x,y);stack.push_back({x,y});};
        push(a,b);std::size_t result=0;
        while(!stack.empty()) {
            auto& frame=stack.back();const auto key=std::make_tuple(multiply,frame.a,frame.b);
            if(frame.stage==0) {
                tensor_detail::spend(budget_);
                if(auto found=applied_.get(key)){result=*found;stack.pop_back();continue;}
                const auto& x=nodes_[frame.a];const auto& y=nodes_[frame.b];
                if(x.variable<0 && y.variable<0)result=terminal(multiply?product_(x.value,y.value):x.value+y.value);
                else if(multiply && ((x.variable<0 && x.value.is_zero())||(y.variable<0 && y.value.is_zero())))result=terminal(0);
                else {
                    frame.variable=x.variable<0?y.variable:y.variable<0?x.variable:std::min(x.variable,y.variable);
                    frame.la=x.variable==frame.variable?x.low:frame.a;frame.lb=y.variable==frame.variable?y.low:frame.b;
                    frame.ha=x.variable==frame.variable?x.high:frame.a;frame.hb=y.variable==frame.variable?y.high:frame.b;
                    frame.stage=1;push(frame.la,frame.lb);continue;
                }
            } else if(frame.stage==1) {
                frame.lo=result;frame.stage=2;push(frame.ha,frame.hb);continue;
            } else result=branch(frame.variable,frame.lo,result);
            applied_.put(key,result);stack.pop_back();
        }
        return result;
    }

    std::size_t import(const DecisionDiagram& source) {
        const auto root = source.data_->root;
        const auto& nodes = source.data_->nodes;
        if (nodes[root].variable < 0) return terminal(nodes[root].value);
        return transfer(nodes, root, true, [&](std::size_t, const Node& node) -> std::optional<std::size_t> {
            if (node.variable < 0) {
                const Number value = node.value;
                return terminal(value);
            }
            return std::nullopt;
        });
    }
    std::size_t values(const Factor& source,std::size_t position,const std::vector<std::pair<Integer,Number>>& entries) {
        tensor_detail::spend(budget_);
        if(entries.empty()) return terminal(0);
        if(position==source.variables.size()) return terminal(entries.front().second);
        std::vector<std::pair<Integer,Number>> low,high;
        for(const auto& item:entries) {
            tensor_detail::spend(budget_);
            (bits_.test(item.first,position)?high:low).push_back(item);
        }
        auto lo=values(source,position+1,low),hi=values(source,position+1,high);
        return branch(source.variables[position],lo,hi);
    }
    std::size_t abstract(std::size_t root,const Integer& variable) {
        return transfer(nodes_, root, false, [&](std::size_t id, const Node& node) -> std::optional<std::size_t> {
            if (node.variable < 0 || node.variable > variable) return apply(true, id, terminal(2));
            if (node.variable == variable) return apply(false, node.low, node.high);
            return std::nullopt;
        });
    }

    std::size_t restrict(std::size_t root,const Integer& variable,bool bit) {
        return transfer(nodes_, root, true, [&](std::size_t id, const Node& node) -> std::optional<std::size_t> {
            if (node.variable < 0 || node.variable > variable) return id;
            if (node.variable == variable) return bit ? node.high : node.low;
            return std::nullopt;
        });
    }

private:
    template<class Resolve>
    std::size_t transfer(const std::vector<Node>& nodes, std::size_t root, bool charge, Resolve resolve) {
        struct Frame {
            std::size_t id;
            std::size_t stage = 0;
            std::size_t low = 0;
        };
        TransferMemo memo(nodes.size(), policy_.enabled("0051"));
        std::vector<Frame> pending{{root}};
        std::size_t result = 0;
        while (!pending.empty()) {
            auto& frame = pending.back();
            const auto id = frame.id;
            // Reacquire the node after each step because the arena can grow.
            const auto& node = nodes[id];
            if (frame.stage == 0) {
                if (charge) tensor_detail::spend(budget_);
                if (auto found = memo.get(id)) {
                    result = *found;
                    pending.pop_back();
                    continue;
                }
                if (auto resolved = resolve(id, node)) {
                    result = *resolved;
                } else {
                    frame.stage = 1;
                    pending.push_back({node.low});
                    continue;
                }
            } else if (frame.stage == 1) {
                frame.low = result;
                frame.stage = 2;
                pending.push_back({node.high});
                continue;
            } else {
                const Integer variable = node.variable;
                result = branch(variable, frame.low, result);
            }
            memo.put(id, result);
            pending.pop_back();
        }
        return result;
    }

public:
    DecisionDiagram finish(std::vector<Integer> scope,std::size_t root) const {
        // Select packed reachable storage or the slot-preserving reference arena.
        auto data=std::make_shared<DecisionDiagram::Data>(); data->scope=std::move(scope);
        data->root=optimization::ReachableNodes(policy_).execute(nodes_,root,data->nodes); return DecisionDiagram(data,policy_);
    }
private:
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> selected_memo_;
public:
    std::size_t selected_scale(std::size_t root,const std::vector<std::pair<Integer,bool>>& conditions,std::size_t pos,const Number& scale) {
        tensor_detail::spend(budget_);
        if(pos==conditions.size())return apply(true,root,terminal(scale));
        const auto key=std::pair{root,pos};
        if(auto it=selected_memo_.find(key);it!=selected_memo_.end())return it->second;
        const auto node=nodes_.at(root);
        const auto& [variable,bit]=conditions[pos];
        std::size_t result;
        if(node.variable>=0 && node.variable<variable) {
            auto low=selected_scale(node.low,conditions,pos,scale);
            auto high=selected_scale(node.high,conditions,pos,scale);
            result=branch(node.variable,low,high);
        } else {
            const auto low=node.variable==variable?node.low:root;
            const auto high=node.variable==variable?node.high:root;
            if(bit)result=branch(variable,low,selected_scale(high,conditions,pos+1,scale));
            else result=branch(variable,selected_scale(low,conditions,pos+1,scale),high);
        }
        selected_memo_.emplace(key,result);return result;
    }
private:
    std::size_t budget_;
    optimization::Policy policy_;
    optimization::NumericBitOperations bits_;
    optimization::NumberProduct product_;
    std::vector<Node> nodes_;
    optimization::NodeIntern intern_;
    optimization::ApplyMemo applied_;
};
}
DecisionDiagram DecisionDiagram::from_sparse(const Factor& factor,std::size_t budget,optimization::Policy policy) {
    const auto source=tensor_detail::canonical_factor(factor,optimization::NumericBitOperations(policy));
    detail::DDBuilder builder(budget,policy);
    std::vector<std::pair<Integer,Number>> values(source.entries.begin(),source.entries.end());
    auto root=builder.values(source,0,values); return builder.finish(source.variables,root);
}
DecisionDiagram DecisionDiagram::from_walsh(const WalshSpectrum& spectrum,std::size_t budget,optimization::Policy policy) {
    const optimization::NumericBitOperations bits(policy);
    Integer support=0;
    for (const auto& [mask,c]:spectrum.coefficients()) { (void)c; support|=mask; }
    std::vector<std::size_t> positions;
    for (std::size_t i=0;i<spectrum.variables().size();++i)
        if (bits.test(support,i)) positions.push_back(i);
    const Integer dimension=Integer(1)<<positions.size();
    // For dense spectra, build the local function with an inverse FWHT instead
    // of repeatedly adding character DDs. Workspace is bounded relative to the
    // input coefficient count; unused/global circuit wires are never expanded.
    if (dimension<=Integer(spectrum.coefficients().size())*4 &&
        dimension*Integer(positions.size()+8)<=budget) {
        const auto size=detail::index(dimension);
        tensor_detail::spend(budget,size);
        std::vector<Number> values(size);
        for (const auto& [mask,c]:spectrum.coefficients()) {
            std::size_t key=0;
            for (std::size_t i=0;i<positions.size();++i)
                if (bits.test(mask,positions[i])) key|=std::size_t(1)<<i;
            values[key]=c;
        }
        for (std::size_t stride=1;stride<size;stride*=2) {
            tensor_detail::spend(budget,size);
            Parallel::for_each(size/2,256,[&](std::size_t pair) {
                const auto low=(pair/stride)*(2*stride)+pair%stride,high=low+stride;
                const auto a=values[low],b=values[high];
                values[low]=a+b; values[high]=a-b;
            },policy);
        }
        detail::DDBuilder builder(budget,policy);
        std::function<std::size_t(std::size_t,std::size_t)> build=[&](std::size_t position,std::size_t key) {
            if (position==positions.size()) return builder.terminal(values[key]);
            const auto low=build(position+1,key),high=build(position+1,key|(std::size_t(1)<<position));
            return builder.branch(spectrum.variables()[positions[position]],low,high);
        };
        const auto root=build(0,0);
        return builder.finish(spectrum.variables(),root);
    }
    detail::DDBuilder builder(budget,policy); auto root=builder.terminal(0);
    for(const auto& [mask,c]:spectrum.coefficients()) {
        auto positive=builder.terminal(c),negative=builder.terminal(-c);
        for(std::size_t i=spectrum.variables().size();i>0;--i) if(bits.test(mask,i-1)) {
            auto p=builder.branch(spectrum.variables()[i-1],positive,negative);
            auto n=builder.branch(spectrum.variables()[i-1],negative,positive);
            positive=p; negative=n;
        }
        root=builder.apply(false,root,positive);
    }
    return builder.finish(spectrum.variables(),root);
}
const std::vector<Integer>& DecisionDiagram::variables() const { return data_->scope; }
std::size_t DecisionDiagram::nodes() const { return data_->nodes.size(); }
Integer DecisionDiagram::storage_bytes() const {
    std::call_once(data_->storage_once,[&] {
        Integer bytes=sizeof(Data)+detail::variable_storage(data_->scope)+Integer(data_->nodes.capacity())*sizeof(Data::Node);
        for(const auto& node:data_->nodes)bytes+=detail::integer_heap_bytes(node.variable)+detail::number_heap_bytes(node.value);
        data_->owned_bytes=std::move(bytes);
    });
    return data_->owned_bytes;
}
Number DecisionDiagram::at(const Integer& assignment) const {
    const optimization::NumericBitOperations bits(policy_);
    if(assignment<0 || (assignment>>variables().size())!=0) throw std::out_of_range("DD assignment outside scope");
    const auto position_table=data_->positions.get(data_->scope,data_->nodes,policy_);
    const auto& levels=*position_table;
    auto id=data_->root;
    while(data_->nodes[id].variable>=0) {
        const auto& node=data_->nodes[id];
        const auto position=levels[id];
        id=bits.test(assignment,position)?node.high:node.low;
    }
    return data_->nodes[id].value;
}
Number DecisionDiagram::contract(const Integer& mask,const Integer& pattern) const {
    const optimization::NumericBitOperations bits(policy_);
    const optimization::NumberProduct product(policy_);
    const auto n=variables().size();
    if (mask<0 || pattern<0 || (mask>>n)!=0 || (pattern&mask)!=pattern)
        throw std::invalid_argument("invalid DD contraction assignment");
    // Immutable DD nodes are postordered. Prepare both branch masses once;
    // later prefix queries visit only their selected path and reuse free tails.
    const auto position_table=data_->positions.get(data_->scope,data_->nodes,policy_);
    const auto& levels=*position_table;
    const auto masses=data_->tail_masses.get(data_->nodes,levels,policy_.enabled("0020"),policy_);
    std::vector<std::size_t> free(n+1);
    for(std::size_t i=0;i<n;++i) free[i+1]=free[i]+!bits.test(mask,i);
    std::vector<std::optional<Number>> memo(data_->nodes.size());
    std::function<Number(std::size_t)> visit=[&](std::size_t id)->Number {
        if (memo[id]) return *memo[id];
        const auto& node=data_->nodes[id];
        const auto level=levels[id];
        if((mask>>level)==0) return (*masses)[id];
        Number result;
        if (level==n) result=node.value;
        else {
            auto child=[&](std::size_t c) {return product(visit(c),Number(Integer(1)<<(free[levels[c]]-free[level+1])));};
            if(bits.test(mask,level)) result=child(bits.test(pattern,level)?node.high:node.low);
            else result=child(node.low)+child(node.high);
        }
        memo[id]=result; return result;
    };
    return product(visit(data_->root),Number(Integer(1)<<free[levels[data_->root]]));
}
DecisionDiagram DecisionDiagram::conditioned(const Integer& variable,bool value) const {
    auto scope=variables(); auto found=std::lower_bound(scope.begin(),scope.end(),variable);
    if(found==scope.end() || *found!=variable) return *this;
    scope.erase(found);
    detail::DDBuilder builder(std::numeric_limits<std::size_t>::max(),policy_);
    detail::TransferMemo memo(data_->nodes.size(),policy_.enabled("0051"));
    std::function<std::size_t(std::size_t)> visit=[&](std::size_t id) {
        if(auto value=memo.get(id)) return *value;
        const auto& node=data_->nodes[id]; std::size_t result;
        if(node.variable<0) result=builder.terminal(node.value);
        else if(node.variable==variable) result=visit(value?node.high:node.low);
        else { auto lo=visit(node.low),hi=visit(node.high); result=builder.branch(node.variable,lo,hi); }
        memo.put(id,result); return result;
    };
    const auto root=visit(data_->root); return builder.finish(std::move(scope),root);
}
DecisionDiagram DecisionDiagram::added(const DecisionDiagram& other) const {
    detail::DDBuilder builder(std::numeric_limits<std::size_t>::max(),policy_);
    const auto a=builder.import(*this),b=builder.import(other);
    return builder.finish(tensor_detail::joined(variables(),other.variables()),builder.apply(false,a,b));
}
DecisionDiagram DecisionDiagram::multiplied(const DecisionDiagram& other,std::size_t budget) const {
    detail::DDBuilder builder(budget,policy_);
    auto a=builder.import(*this),b=builder.import(other);
    auto root=builder.apply(true,a,b);
    return builder.finish(tensor_detail::joined(variables(),other.variables()),root);
}
DecisionDiagram DecisionDiagram::summed(const Integer& variable) const {
    auto scope=variables(); auto it=std::lower_bound(scope.begin(),scope.end(),variable);
    if(it==scope.end() || *it!=variable) throw std::invalid_argument("variable outside DD scope");
    scope.erase(it);
    detail::DDBuilder builder(std::numeric_limits<std::size_t>::max(),policy_); auto root=builder.import(*this);
    root=builder.abstract(root,variable); return builder.finish(std::move(scope),root);
}
WalshSpectrum DecisionDiagram::walsh(std::size_t budget) const {
    const auto position_table=data_->positions.get(data_->scope,data_->nodes,policy_);
    const auto& levels=*position_table;
    using Table=std::map<Integer,Number>;
    std::map<std::size_t,Table> memo;
    // Explicit postorder keeps shared tables in place and bounds call-stack use.
    // Charge visits (including memo hits) in the same low-before-high order.
    std::vector<std::pair<std::size_t,bool>> pending{{data_->root,false}};
    while(!pending.empty()) {
        const auto [id,expanded]=pending.back();pending.pop_back();
        const auto& node=data_->nodes[id];
        if(!expanded) {
            tensor_detail::spend(budget);
            if(memo.contains(id))continue;
            if(node.variable>=0) {
                pending.emplace_back(id,true);pending.emplace_back(node.high,false);pending.emplace_back(node.low,false);continue;
            }
        }
        Table result;
        if(node.variable<0)tensor_detail::add(result,0,node.value);
        else {
            const auto& lo=memo.at(node.low);const auto& hi=memo.at(node.high);
            const auto pos=levels[id];
            for(const auto& [mask,c]:lo) {
                tensor_detail::spend(budget,2); tensor_detail::add(result,mask,c/Number(2)); tensor_detail::add(result,mask|(Integer(1)<<pos),c/Number(2));
            }
            for(const auto& [mask,c]:hi) {
                tensor_detail::spend(budget,2); tensor_detail::add(result,mask,c/Number(2)); tensor_detail::add(result,mask|(Integer(1)<<pos),-c/Number(2));
            }
        }
        memo.emplace(id,std::move(result));
    }
    return WalshSpectrum(variables(),std::move(memo.at(data_->root)),policy_);
}
Factor DecisionDiagram::sparse(std::size_t budget,optimization::Policy policy) const {
    const Integer dimension=Integer(1)<<variables().size();
    if(dimension*Integer(variables().size()+1)>budget) throw ConversionLimit();
    const auto selected=with_optimizations(policy);
    Factor result{variables(),{}};
    std::vector<Number> values(detail::index(dimension));
    Parallel::for_each(values.size(),256,[&](std::size_t i){values[i]=selected.at(Integer(i));},policy);
    for (std::size_t i=0;i<values.size();++i) tensor_detail::add(result.entries,Integer(i),values[i]);
    return result;
}
TensorTrain TensorTrain::from_diagram(const DecisionDiagram& diagram) {
    const auto& data=*diagram.data_;
    if(data.scope.empty()) throw std::invalid_argument("state DD needs at least one wire");
    std::vector<Core> cores;
    std::vector<std::size_t> incoming{data.root};
    for(std::size_t q=0;q<data.scope.size();++q) {
        GatherCore core{Integer(incoming.size()),1,{},{} };
        std::map<std::size_t,std::size_t> index;
        std::vector<std::size_t> outgoing;
        for(auto id:incoming) for(bool bit:{false,true}) {
            const auto& node=data.nodes[id];
            const auto child=node.variable==data.scope[q]?(bit?node.high:node.low):id;
            if(q+1==data.scope.size()) {
                if(data.nodes[child].variable>=0) throw std::logic_error("DD order outside state scope");
                core.next.emplace_back(0);core.weights.push_back(data.nodes[child].value);
            } else {
                auto [it,inserted]=index.emplace(child,outgoing.size());
                if(inserted) outgoing.push_back(child);
                core.next.emplace_back(it->second);core.weights.emplace_back(1);
            }
        }
        if(q+1<data.scope.size()) core.right=outgoing.size();
        cores.emplace_back(std::move(core));incoming=std::move(outgoing);
    }
    return TensorTrain(std::move(cores));
}
} // namespace carrier

namespace carrier {
DecisionDiagram DecisionDiagram::from_train(const TensorTrain& train,std::size_t budget,optimization::Policy policy) {
    std::vector<Integer> initial_scope;
    for(std::size_t q=0;q<train.cores().size();++q)initial_scope.emplace_back(q);
    if(auto expanded=optimization::initial_state(policy).execute({train,initial_scope,policy,Integer(budget)}))
        return from_sparse(*expanded,budget,policy);
    detail::DDBuilder builder(budget,policy);
    const auto root=optimization::PreserveInitialBonds::diagram_root(train,builder);
    return builder.finish(std::move(initial_scope),root);
}
DecisionDiagram optimization::act_controlled(const DecisionDiagram& state,const ControlledGate& gate,std::size_t budget) {
    detail::DDBuilder builder(budget,state.optimizations());
    const auto root=builder.import(state);
    // Build complementary projectors in DD order. Pattern bits refer to
    // positions in the original control list, not sorted wire indices.
    std::map<Integer,bool> controls;
    for(std::size_t i=0;i<gate.controls().size();++i)
        controls.emplace(gate.controls()[i],((gate.pattern()>>i)&1)!=0);
    const auto zero=builder.terminal(0),one=builder.terminal(1);
    auto on=one,off=zero;
    for(auto it=controls.rbegin();it!=controls.rend();++it) {
        const auto& [wire,bit]=*it;
        on=builder.branch(wire,bit?zero:on,bit?on:zero);
        off=builder.branch(wire,bit?one:off,bit?off:one);
    }
    const auto active=act_compressed_root(builder,state.variables(),builder.apply(true,root,on),gate.kernel());
    const auto inactive=builder.apply(true,root,off);
    return builder.finish(state.variables(),builder.apply(false,inactive,active));
}
DecisionDiagram DecisionDiagram::acted(const Gate& gate,std::size_t budget) const {
    detail::DDBuilder builder(budget,policy_);
    return optimization::act_compressed(builder,*this,gate);
}
DecisionDiagram DecisionDiagram::acted_independent(const std::vector<Gate>& gates,std::size_t budget) const {
    optimization::IndependentKernels::validate(gates);
    if(gates.empty())return *this;
    if(!policy_.enabled("0181")) {
        auto state=*this;for(const auto& gate:gates)state=state.acted(gate,budget);return state;
    }
    detail::DDBuilder b(budget,policy_);
    return optimization::IndependentKernels::execute(b,*this,gates);
}
}

namespace carrier {
DecisionDiagram DecisionDiagram::rescaled() const {
    int exponent=std::numeric_limits<int>::min();
    for(const auto& node:data_->nodes) if(node.variable<0) exponent=std::max(exponent,BinaryScale::exponent(node.value));
    if(exponent==std::numeric_limits<int>::min() || exponent==0) return *this;
    detail::DDBuilder builder(std::numeric_limits<std::size_t>::max(),policy_);std::vector<std::optional<std::size_t>> memo(data_->nodes.size());
    std::function<std::size_t(std::size_t)> visit=[&](std::size_t id) {
        if(memo[id]) return *memo[id];
        const auto& node=data_->nodes[id];std::size_t out;
        if(node.variable<0) out=builder.terminal(BinaryScale::apply(node.value,exponent));
        else {const auto lo=visit(node.low),hi=visit(node.high);out=builder.branch(node.variable,lo,hi);}
        memo[id]=out;return out;
    };
    const auto root=visit(data_->root);return builder.finish(variables(),root);
}
}

namespace carrier {
DecisionDiagram DecisionDiagram::modulated(const Integer& mask,const Integer& pattern,const Number& scale,std::size_t budget) const {
    if(mask<0 || pattern<0 || (mask>>variables().size())!=0)throw std::invalid_argument("subcube outside DD scope");
    if((pattern&mask)!=pattern || scale.is_one())return *this;
    std::vector<std::pair<Integer,bool>> conditions;
    for(std::size_t i=0;i<variables().size();++i)if(((mask>>i)&1)!=0)
        conditions.emplace_back(variables()[i],((pattern>>i)&1)!=0);
    detail::DDBuilder b(budget,policy_);const auto root=b.import(*this);
    const auto out=optimization::SelectiveSubcube::execute(b,root,conditions,scale,policy_.enabled("0180"));
    return b.finish(variables(),out);
}
}
