#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "contraction/distribution/back/scalar_product.hpp"
#include "contraction/distribution/back/conditioned-dependency-memo/proxy.hpp"
#include "contraction/distribution/back/active-boundary-cache/proxy.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <atomic>
#include "carrier/common/numeric/binary_scale.hpp"
#include <list>
#include <mutex>
namespace carrier {
struct ConditionalPlanCache::Impl {
    struct Node {
        std::size_t id,leaf;
        Integer variable,dependencies;
        std::vector<std::shared_ptr<const Node>> inputs;
    };
    using Signature=std::tuple<Integer,std::size_t,Integer,std::vector<std::size_t>>;
    struct Plan {std::vector<std::shared_ptr<const Node>> roots;};
    struct InputShape {Integer mask;ContractionPlan::Topology topology;};
    // Keep one recent shape, rather than retaining a full scopes copy in every
    // one of the 64 plans. Concurrent builders own their shape independently.
    mutable std::shared_ptr<const InputShape> latest_shape;
    const bool projective;
    std::vector<AdaptiveFactor> factors;
    std::vector<Integer> outputs;
    struct OutputAxis {std::size_t slot,position;};
    std::vector<std::vector<OutputAxis>> output_axes;
    RepresentationPolicy policy{true,true,0,4};
    mutable std::mutex topology_mutex, boundary_mutex;
    using PlanKey=std::pair<Integer,Integer>;
    using PlanOrder=std::list<PlanKey>;
    struct CachedPlan {std::shared_ptr<const Plan> plan;PlanOrder::iterator order;};
    mutable std::map<PlanKey,CachedPlan> plans;
    mutable PlanOrder order;
    mutable optimization::ActiveBoundaryCache<Signature,Node> boundaries;
    mutable std::size_t next_id=0;
    mutable optimization::ConditionedDependencyMemo memo;
    mutable std::atomic<std::size_t> hits=0,misses=0,shared=0,compiled=0;
    Impl(std::vector<AdaptiveFactor> f,std::vector<Integer> o,bool p,optimization::Policy optimizations):projective(p),factors(std::move(f)),outputs(std::move(o)) {
        policy.optimizations=optimizations;
        for(auto& factor:factors) factor=factor.with_optimizations(optimizations);
        std::map<Integer,std::size_t> positions;
        for(std::size_t i=0;i<outputs.size();++i) positions.emplace(outputs[i],i);
        output_axes.resize(factors.size());
        for(std::size_t i=0;i<factors.size();++i)for(std::size_t slot=0;slot<factors[i].variables().size();++slot)
            if(auto it=positions.find(factors[i].variables()[slot]);it!=positions.end())
                output_axes[i].push_back({slot,it->second});
    }
    std::shared_ptr<const Node> node(Integer variable,std::size_t leaf,Integer dependencies,
                                     std::vector<std::shared_ptr<const Node>> inputs) const {
        std::vector<std::size_t> ids;
        for(const auto& input:inputs) ids.push_back(input->id);
        Signature signature{variable,leaf,dependencies,std::move(ids)};
        return boundaries.get(std::move(signature),policy.optimizations,[&] {
            return std::make_shared<const Node>(Node{next_id++,leaf,std::move(variable),std::move(dependencies),std::move(inputs)});
        },shared);
    }
    std::shared_ptr<const Plan> plan(const Integer& mask,const Integer& retained) const;
    AdaptiveFactor contract(const Node& node,const Integer& pattern,
                            const std::vector<AdaptiveFactor>& inputs) const {
        const optimization::NumericBitOperations bits(policy.optimizations);
        AdaptiveFactor value(Factor{{},{{0,1}}},policy.optimizations);
        if(node.inputs.empty()) {
            value=factors[node.leaf];
            for(const auto& axis:output_axes[node.leaf])if(bits.test(node.dependencies,axis.position))
                value=value.conditioned(factors[node.leaf].variables()[axis.slot],bits.test(pattern,axis.position),policy.optimizations);
        } else if(!projective) {
            if(auto dense=DenseContraction::apply(inputs,node.variable,policy)) value=std::move(*dense);
            else {
                for(const auto& input:inputs) value=value.multiplied(input,policy);
                value=value.summed(node.variable,policy);
            }
        } else {
            for(const auto& input:inputs) value=value.multiplied(input,policy).rescaled(policy.optimizations);
            value=value.summed(node.variable,policy);
        }
        if(projective) value=value.rescaled(policy.optimizations);
        return value;
    }
    AdaptiveFactor evaluate(const Node& root,const Integer& pattern) const {
        struct Frame {
            const Node* node;
            std::vector<AdaptiveFactor> inputs;
        };
        const bool memoized=policy.optimizations.enabled("0029");
        // Keep pending contractions on the heap and visit children only on a cache miss.
        std::vector<Frame> pending;
        const Node* next=&root;
        for(;;) {
            std::optional<AdaptiveFactor> value;
            if(memoized) value=memo.find(next->id,next->dependencies,pattern);
            if(value) ++hits;
            else {
                ++misses;
                pending.push_back({next,{}});
                pending.back().inputs.reserve(next->inputs.size());
            }

            while(!pending.empty()) {
                auto& frame=pending.back();
                if(value) {
                    frame.inputs.push_back(std::move(*value));
                    value.reset();
                }
                if(frame.inputs.size()<frame.node->inputs.size()) {
                    next=frame.node->inputs[frame.inputs.size()].get();
                    break;
                }
                value=contract(*frame.node,pattern,frame.inputs);
                if(memoized) memo.store(frame.node->id,frame.node->dependencies,pattern,*value);
                pending.pop_back();
            }
            if(value) return std::move(*value);
        }
    }
    std::vector<AdaptiveFactor> query(const Integer& mask,const Integer& pattern,const Integer& retained) const {
        auto compiled_plan=plan(mask,retained);
        std::vector<std::optional<AdaptiveFactor>> values(compiled_plan->roots.size());
        Parallel::for_each(values.size(),4,[&](std::size_t i){values[i]=evaluate(*compiled_plan->roots[i],pattern);},policy.optimizations);
        std::vector<AdaptiveFactor> result;
        for(auto& value:values) result.push_back(std::move(*value));
        return result;
    }
};
std::shared_ptr<const ConditionalPlanCache::Impl::Plan> ConditionalPlanCache::Impl::plan(const Integer& mask,const Integer& retained) const {
    const optimization::NumericBitOperations bits(policy.optimizations);
    const auto key=std::make_pair(mask,retained);
    std::shared_ptr<const InputShape> shape;
    {
        std::lock_guard lock(topology_mutex);
        if(auto it=plans.find(key);it!=plans.end()){order.splice(order.end(),order,it->second.order);return it->second.plan;}
        // Retaining a different split bit changes elimination, not input scopes.
        if(latest_shape && latest_shape->mask==mask)shape=latest_shape;
    }
    if(!shape) {
        ContractionPlan::Scopes scopes;scopes.reserve(factors.size());
        for(std::size_t i=0;i<factors.size();++i) {
            auto& scope=scopes.emplace_back();scope.reserve(factors[i].variables().size());
            std::size_t axis=0;
            for(std::size_t slot=0;slot<factors[i].variables().size();++slot) {
                bool observed=false;
                if(axis<output_axes[i].size() && output_axes[i][axis].slot==slot)
                    observed=bits.test(mask,output_axes[i][axis++].position);
                if(!observed)scope.push_back(factors[i].variables()[slot]);
            }
        }
        shape=std::make_shared<const InputShape>(InputShape{mask,ContractionPlan::Topology(std::move(scopes))});
    }
    const auto topology=ContractionPlan::compile(shape->topology,retained<0?std::set<Integer>{}:std::set<Integer>{retained},policy.optimizations);
    std::vector<std::shared_ptr<const Node>> nodes;nodes.reserve(factors.size()+topology.steps_.size());
    {
        // Intern this plan as one short critical section, never across topology
        // compilation or worker execution. No future waits are introduced.
        std::lock_guard lock(boundary_mutex);
        for(std::size_t i=0;i<factors.size();++i) {
            Integer dependencies=0;
            for(const auto& axis:output_axes[i])if(bits.test(mask,axis.position))bits.set(dependencies,axis.position);
            nodes.push_back(node(-1,i,std::move(dependencies),{}));
        }
        for(const auto& step:topology.steps_) {
            Integer dependencies=0;std::vector<std::shared_ptr<const Node>> inputs;inputs.reserve(step.inputs.size());
            for(auto index:step.inputs){inputs.push_back(nodes[index]);dependencies|=nodes[index]->dependencies;}
            nodes.push_back(node(step.variable,factors.size(),std::move(dependencies),std::move(inputs)));
        }
    }
    auto result=std::make_shared<Plan>();result->roots.reserve(topology.outputs_.size());
    for(auto index:topology.outputs_)result->roots.push_back(nodes[index]);
    std::lock_guard lock(topology_mutex);
    latest_shape=std::move(shape);
    if(auto it=plans.find(key);it!=plans.end()){order.splice(order.end(),order,it->second.order);return it->second.plan;}
    if(plans.size()==64) {plans.erase(order.front());order.pop_front();}
    order.push_back(key);
    try {plans.emplace(key,CachedPlan{result,std::prev(order.end())});}
    catch(...) {order.pop_back();throw;}
    ++compiled;
    return result;
}
ConditionalPlanCache::ConditionalPlanCache(std::vector<AdaptiveFactor> factors,std::vector<Integer> outputs,bool projective,optimization::Policy optimizations)
    :impl_(std::make_shared<Impl>(std::move(factors),std::move(outputs),projective,optimizations)) {}
Number ConditionalPlanCache::mass(Integer mask,Integer pattern) const {
    const optimization::NumberProduct product(impl_->policy.optimizations);
    const optimization::NumericBitOperations bits(impl_->policy.optimizations);
    if(impl_->projective) throw std::logic_error("projective cache has no absolute mass");
    if(mask<0 || pattern<0) throw std::invalid_argument("negative assignment");
    mask&=(Integer(1)<<impl_->outputs.size())-1;
    if((pattern&mask)!=pattern) return 0;
    detail::ScalarProduct result;
    for(const auto& factor:impl_->query(mask,pattern,-1)) result.multiply(factor.at(0),product);
    return result.absolute();
}
std::array<Number,2> ConditionalPlanCache::split(Integer mask,Integer pattern,std::size_t bit) const {
    const optimization::NumberProduct product(impl_->policy.optimizations);
    const optimization::NumericBitOperations bits(impl_->policy.optimizations);
    if(impl_->projective) throw std::logic_error("projective cache has no absolute split");
    if(bit>=impl_->outputs.size()) throw std::out_of_range("split bit outside register");
    if(mask<0 || pattern<0) throw std::invalid_argument("negative assignment");
    mask&=(Integer(1)<<impl_->outputs.size())-1;
    if((pattern&mask)!=pattern) return {Number(0),Number(0)};
    if(bits.test(mask,bit)) {
        const auto value=mass(mask,pattern);
        return bits.test(pattern,bit)?std::array<Number,2>{0,value}:std::array<Number,2>{value,0};
    }
    std::array<detail::ScalarProduct,2> result;
    for(const auto& factor:impl_->query(mask,pattern,impl_->outputs[bit]))
        for(std::size_t i=0;i<2;++i)
            result[i].multiply(factor.at(factor.variables().empty()?Integer(0):Integer(i)),product);
    return {result[0].absolute(),result[1].absolute()};
}
std::array<Number,2> ConditionalPlanCache::conditional_split(Integer mask,Integer pattern,std::size_t bit) const {
    const optimization::NumberProduct product(impl_->policy.optimizations);
    const optimization::NumericBitOperations bits(impl_->policy.optimizations);
    if(!impl_->projective) throw std::logic_error("conditional split requires projective cache");
    if(bit>=impl_->outputs.size()) throw std::out_of_range("split bit outside register");
    if(mask<0 || pattern<0) throw std::invalid_argument("negative assignment");
    mask&=(Integer(1)<<impl_->outputs.size())-1;
    if((pattern&mask)!=pattern) return {0,0};
    std::array<Number,2> result{1,1};
    for(const auto& factor:impl_->query(mask,pattern,impl_->outputs[bit])) {
        if(factor.variables().empty()) {
            const auto scalar=factor.at(0).complex();
            if(scalar.real==0 && scalar.imag==0) return {0,0};
            // A positive common root cancels exactly; do not multiply it back
            // into both branches only to remove its scale again.
            if(scalar.real>0 && scalar.imag==0) continue;
        }
        for(std::size_t i=0;i<2;++i) result[i]=product(result[i],factor.at(factor.variables().empty()?Integer(0):Integer(i)));
        const int exponent=std::max(BinaryScale::exponent(result[0]),BinaryScale::exponent(result[1]));
        if(exponent==std::numeric_limits<int>::min()) return {0,0};
        for(auto& value:result) value=BinaryScale::apply(value,exponent);
    }
    if(bits.test(mask,bit)) result[bits.test(pattern,bit)?0:1]=0;
    return result;
}
ConditionalPlanCache::Stats ConditionalPlanCache::stats() const {
    return {Integer(impl_->compiled.load()),Integer(impl_->hits.load()),Integer(impl_->misses.load()),Integer(impl_->shared.load())};
}
}
