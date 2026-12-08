#include "contraction/distribution/back/observable_cpu.hpp"
#define CARRIER_OBSERVABLE_DEVICE 1
#include "contraction/distribution/middle/lowering/pauli-observable/command.hpp"
#include "contraction/distribution/back/pauli_frontier.hpp"
#include <functional>
#include <tuple>
#include <limits>
#ifdef CARRIER_OBSERVABLE_DEVICE
#include "carrier/common/execution/compute_backend.hpp"
#include "contraction/distribution/back/observable_dag.hpp"
#include "contraction/distribution/back/pauli_frontier_device.hpp"
#endif
namespace carrier {
namespace {
using Word=std::pair<Integer,Integer>;
// Local Pauli action. Local bit i belongs to gate.targets()[i].
std::pair<std::size_t,Number> action(unsigned code,std::size_t column,std::size_t wires) {
    Number phase=1;auto row=column;
    for(std::size_t q=0;q<wires;++q) {
        const auto p=(code>>(2*q))&3;const bool bit=(column>>q)&1;
        if(p==1 || p==2)row^=std::size_t(1)<<q;
        if(p==2)phase=phase*Number(Complex{0,Real(bit?-1:1)});
        if(p==3 && bit)phase=-phase;
    }
    return {row,phase};
}
std::vector<std::pair<unsigned,Number>> channel(const Gate& gate,unsigned code) {
    // Gate already certifies unitarity. Preserve exact commuting identities,
    // avoiding artificial trace drift in the recurrent numeric frontier.
    if(code==0)return {{0,Number(1)}};
    if(gate.diagonal()){
        bool z_only=true;for(std::size_t q=0;q<gate.targets().size();++q){auto p=(code>>(2*q))&3;if(p==1 || p==2)z_only=false;}
        if(z_only)return {{code,Number(1)}};
    }
    const auto wires=gate.targets().size(),d=std::size_t(1)<<wires;
    const auto& u=gate.matrix();std::vector<Number> transformed(d*d);
    for(std::size_t a=0;a<d;++a)for(std::size_t b=0;b<d;++b)
        for(std::size_t k=0;k<d;++k) {
            const auto [row,phase]=action(code,k,wires);
            transformed[a*d+b]=transformed[a*d+b]+conjugate(u[row*d+a])*phase*u[k*d+b];
        }
    std::vector<std::pair<unsigned,Number>> result;
    for(unsigned p=0;p<d*d;++p) {
        Number trace;
        for(std::size_t k=0;k<d;++k) {
            const auto [row,phase]=action(p,k,wires);
            trace=trace+conjugate(phase)*transformed[row*d+k];
        }
        // Hermitian conjugation has real Pauli coefficients; no epsilon pruning.
        Number value=Number(trace.complex().real)/Number(d);
        if(!value.is_zero())result.emplace_back(p,std::move(value));
    }
    return result;
}

bool odd(Integer value) {bool result=false;while(value!=0){value &= value-1;result=!result;}return result;}
using observable::Phase;
using observable::Reset;
using observable::Step;
using observable::lower_steps;
using Edge=std::pair<std::size_t,Number>;
struct Node {std::vector<Edge> edges;Number constant;std::size_t depth=0;};
struct BudgetMiss {};

}
struct ObservablePlan::Impl {
    Integer qubits,basis;optimization::Policy policy;std::size_t limit;
    bool valid=false;std::vector<Step> steps;
    std::vector<Integer> supports;
    std::vector<bool> real_boundaries{true};
    std::vector<std::map<unsigned,std::vector<std::pair<unsigned,Number>>>> tables;
    using Key=std::tuple<std::size_t,Integer,Integer>;
    std::map<Key,std::size_t> memo;
    std::vector<Node> nodes;
    std::vector<Number> values,frontier;
    std::unique_ptr<observable::PauliFrontier> streaming;
    std::vector<std::pair<Gate,std::vector<Real>>> stream_channels;
    ObservableStatistics stats;
    std::size_t work=0,previous_boundary=0;
#ifdef CARRIER_OBSERVABLE_DEVICE
    observable::DeviceDag device;
    observable::DeviceFrontier stream_device;
#endif
    Impl(const QuantumCircuit& input,optimization::Policy p,std::size_t cap)
      :qubits(input.qubits()),basis(input.basis()),policy(p),limit(std::min<std::size_t>(cap,262144)) {
        const auto& source=input.layer_source();basis=source.basis();
        if(!policy.enabled("0185") || source.initial_state() || qubits>4096 || !limit)return;
        auto lowered=lower_steps(source.operations(),policy);if(!lowered)return;
        if(qubits>0 && qubits<=8 && (Integer(1)<<(2*detail::index(qubits)))<=Integer(limit)*4){
            streaming=std::make_unique<observable::PauliFrontier>(detail::index(qubits),basis.convert_to<unsigned>());
            stats.frontier_cells=streaming->values.size();
        }
        add(std::move(*lowered));valid=true;
    }
    bool mask_valid(const Integer& mask) const {return mask>=0 && (mask>>detail::index(qubits))==0;}
    void add(std::vector<Step> suffix) {
        previous_boundary=steps.size();
        for(auto& s:suffix){
            Integer support=0;
            if(const auto* g=std::get_if<Gate>(&s))for(const auto& q:g->targets())support|=Integer(1)<<detail::index(q);
            else if(const auto* p=std::get_if<Phase>(&s))support=p->mask;
            else support=std::get<Reset>(s).mask;
            bool real=real_boundaries.back();
            if(const auto* g=std::get_if<Gate>(&s))for(const auto& v:g->matrix())real=real && v.complex().imag==0;
            if(const auto* p=std::get_if<Phase>(&s))real=real && p->sine.is_zero();
            real_boundaries.push_back(real);
            supports.push_back(std::move(support));steps.push_back(std::move(s));
        }
        tables.resize(steps.size());
    }
    std::size_t node(std::size_t at,Word word) {
        if(real_boundaries[at] && odd(word.first&word.second)) {at=0;word={Integer(1),Integer(0)};}
        const Key original{at,word.first,word.second};
        if(auto it=memo.find(original);it!=memo.end()){
            ++stats.cache_hits;if(at<=previous_boundary)++stats.boundary_hits;return it->second;
        }
        // Identity, disjoint gates, and commuting parity phases need no DAG node.
        while(at) {
            if(++work>262144)throw BudgetMiss{};
            const auto& step=steps[at-1];
            if(((word.first|word.second)&supports[at-1])==0){--at;continue;}
            if(const auto* p=std::get_if<Phase>(&step))if(!odd(word.first&p->mask)){--at;continue;}
            break;
        }
        Key key{at,word.first,word.second};
        if(auto it=memo.find(key);it!=memo.end()){
            ++stats.cache_hits;if(at<=previous_boundary)++stats.boundary_hits;
            if(memo.size()<limit*2)memo.emplace(original,it->second);
            return it->second;
        }
        if(nodes.size()>=limit)throw BudgetMiss{};
        Node out;
        auto edge=[&](Word child,Number c) {
            if(c.is_zero())return;
            auto id=node(at-1,std::move(child));
            out.depth=std::max(out.depth,nodes[id].depth+1);
            out.edges.emplace_back(id,std::move(c));
        };
        if(!at) {
            if(frontier.empty())out.constant=word.first!=0?Number(0):Number(odd(word.second&basis)?-1:1);
            else {
                std::size_t code=0;
                for(std::size_t q=0;q<detail::index(qubits);++q){
                    bool x=boost::multiprecision::bit_test(word.first,q),z=boost::multiprecision::bit_test(word.second,q);
                    code|=std::size_t(x?(z?2:1):(z?3:0))<<(2*q);
                }
                out.constant=frontier[code];
            }
        } else if(const auto* reset=std::get_if<Reset>(&steps[at-1])) {
            // Dual of Tr_input(rho) tensor |basis><basis|. X/Y vanish exactly;
            // Z contributes its input eigenvalue and is removed from the past.
            if((word.first&reset->mask)==0)
                edge({word.first,word.second&~reset->mask},Number(odd(word.second&reset->mask&reset->basis)?-1:1));
        } else if(const auto* phase=std::get_if<Phase>(&steps[at-1])) {
            edge(word,phase->cosine);
            // -i Z_mask P: Z X = i Y; Z Y = -i X. The anticommuting
            // overlap is odd, hence this multiplier is real (+/-1).
            Integer overlap=word.first&phase->mask;unsigned exponent=0;
            while(overlap!=0){auto q=boost::multiprecision::lsb(overlap);exponent=(exponent+(boost::multiprecision::bit_test(word.second,q)?3:1))%4;overlap &= overlap-1;}
            edge({word.first,word.second^phase->mask},(exponent==1?phase->sine:-phase->sine));
        } else {
            const auto& gate=std::get<Gate>(steps[at-1]);unsigned code=0;
            for(std::size_t j=0;j<gate.targets().size();++j){
                const auto q=detail::index(gate.targets()[j]);
                bool x=boost::multiprecision::bit_test(word.first,q),z=boost::multiprecision::bit_test(word.second,q);
                code|=unsigned(x?(z?2:1):(z?3:0))<<(2*j);
            }
            auto& table=tables[at-1];if(!table.contains(code))table.emplace(code,channel(gate,code));
            for(const auto& [p,c]:table.at(code)) {
                Word child{word.first&~supports[at-1],word.second&~supports[at-1]};
                for(std::size_t j=0;j<gate.targets().size();++j){
                    unsigned local=(p>>(2*j))&3;Integer bit=Integer(1)<<detail::index(gate.targets()[j]);
                    if(local==1 || local==2)child.first|=bit;
                    if(local==2 || local==3)child.second|=bit;
                }
                edge(std::move(child),c);
            }
        }
        if(nodes.size()>=limit || stats.edges+out.edges.size()>limit*16)throw BudgetMiss{};
        const auto id=nodes.size();stats.edges+=out.edges.size();nodes.push_back(std::move(out));memo.emplace(std::move(key),id);
        if(memo.size()<limit*2)memo.emplace(original,id);
        return id;
    }
    std::vector<Real> evaluate_stream(const std::vector<Word>& words,bool gpu,const std::vector<std::size_t>& cuts={}) {
        std::vector<observable::PauliUpdate> updates;
        for(const auto& step:steps){
            observable::PauliUpdate update;
            if(const auto* gate=std::get_if<Gate>(&step)){
                update.kind=1;update.width=gate->targets().size();update.a=detail::index(gate->targets()[0]);
                if(update.width==2)update.b=detail::index(gate->targets()[1]);
                auto cached=std::find_if(stream_channels.begin(),stream_channels.end(),[&](const auto& entry){return entry.first==*gate;});
                if(cached!=stream_channels.end()){update.coefficients=cached->second;++stats.cache_hits;}
                else{
                    const unsigned count=update.width==1?4:16;update.coefficients.resize(count*count);
                    for(unsigned local=0;local<count;++local)for(const auto& [child,value]:channel(*gate,local))update.coefficients[local*count+child]=value.real();
                    if(stream_channels.size()==128)stream_channels.erase(stream_channels.begin());
                    stream_channels.emplace_back(*gate,update.coefficients);
                }
            }else if(const auto* phase=std::get_if<Phase>(&step)){
                update.kind=2;update.mask=phase->mask.convert_to<unsigned>();update.coefficients={phase->cosine.real(),phase->sine.real()};
            }else{
                const auto& reset=std::get<Reset>(step);update.kind=3;update.mask=reset.mask.convert_to<unsigned>();update.basis=reset.basis.convert_to<unsigned>();
            }
            updates.push_back(std::move(update));
        }
        std::vector<unsigned> roots;roots.reserve(words.size());
        for(const auto& word:words){unsigned code=0;for(unsigned q=0;q<streaming->qubits;++q){
            bool x=boost::multiprecision::bit_test(word.first,q),z=boost::multiprecision::bit_test(word.second,q);
            code|=unsigned(x?(z?2:1):(z?3:0))<<(2*q);
        }roots.push_back(code);}
        std::vector<Real> result;bool on_device=false;
#ifdef CARRIER_OBSERVABLE_DEVICE
        if(gpu && ComputeExecutor::selected(policy)!=ComputeBackend::cpu){
            try{result=stream_device.evaluate(*streaming,updates,roots,stats,cuts);on_device=true;}
            catch(const GpuUnavailable&){if(is_gpu_backend(ComputeExecutor::selected()))throw;}
        }
        if(!on_device && stream_device.resident()){stream_device.synchronize(*streaming);stream_device.invalidate();}
#else
        (void)gpu;
#endif
        if(!on_device){
            const auto boundaries=cuts.empty()?std::vector<std::size_t>{updates.size()}:cuts;
            std::size_t applied=0;
            for(const auto boundary:boundaries){
                while(applied<boundary)streaming->apply(updates[applied++]);
                auto snapshot=streaming->gather(roots);result.insert(result.end(),snapshot.begin(),snapshot.end());
            }
        }
        // A completed forward boundary replaces all pending source operations.
        // Device values remain resident; no 4^Q readback on ordinary GPU queries.
        if(!steps.empty())++stats.compactions;
        steps.clear();supports.clear();tables.clear();real_boundaries={false};previous_boundary=0;
        return result;
    }
    std::optional<std::vector<Real>> evaluate_words(const std::vector<Word>& words,bool gpu) {
        if(!valid || words.size()>262144)return {};
        if(streaming)return evaluate_stream(words,gpu);
        if(words.empty())return std::vector<Real>{};
        work=0;std::vector<std::size_t> roots;
        const auto checkpoint=nodes.size(),old_edges=stats.edges;
        try {for(const auto& word:words)roots.push_back(node(steps.size(),word));}
        catch(const BudgetMiss&) {
            // Roll back only this request; prior numeric boundaries stay usable.
            nodes.resize(checkpoint);stats.edges=old_edges;++stats.budget_misses;
            for(auto it=memo.begin();it!=memo.end();)if(it->second>=checkpoint)it=memo.erase(it);else ++it;
            return {};
        }
        stats.nodes=nodes.size();
#ifdef CARRIER_OBSERVABLE_DEVICE
        if(gpu && ComputeExecutor::selected(policy)!=ComputeBackend::cpu)
            if(auto result=device.evaluate(nodes,roots,stats))return result;
#else
        (void)gpu;
#endif
        return observable::evaluate_cpu(nodes,values,roots);
    }
    std::optional<std::vector<Real>> evaluate(const std::vector<Integer>& masks,bool gpu) {
        if(masks.size()>262144)return {};
        std::vector<Word> words;words.reserve(masks.size());
        for(const auto& mask:masks){if(!mask_valid(mask))return {};words.emplace_back(Integer(0),mask);}
        return evaluate_words(words,gpu);
    }
    bool compact(bool gpu) {
        if(!valid)return false;
        if(steps.empty())return true;
        if(streaming){evaluate_stream({},gpu);return true;}
        const auto n=detail::index(qubits);
        // Addressable workspace budget, not a simulator qubit limit.
        const Integer cells=Integer(1)<<(2*n);
        if(cells>std::min<std::size_t>(4096,limit/16))return false;
        std::vector<Word> words;words.reserve(cells.convert_to<std::size_t>());
        for(std::size_t code=0;code<cells.convert_to<std::size_t>();++code){
            Word word{0,0};
            for(std::size_t q=0;q<n;++q){unsigned p=(code>>(2*q))&3;
                if(p==1 || p==2)word.first|=Integer(1)<<q;
                if(p==2 || p==3)word.second|=Integer(1)<<q;
            }
            words.push_back(std::move(word));
        }
        auto result=evaluate_words(words,gpu);if(!result)return false;
        std::vector<Number> replacement;replacement.reserve(result->size());
        for(const auto& value:*result)replacement.emplace_back(value);
        frontier=std::move(replacement);steps.clear();supports.clear();tables.clear();
        // The mixed boundary may be complex; never discard its odd-Y entries.
        real_boundaries={false};memo.clear();nodes.clear();values.clear();previous_boundary=0;
        stats.nodes=stats.edges=0;++stats.compactions;stats.frontier_cells=frontier.size();
#ifdef CARRIER_OBSERVABLE_DEVICE
        device.invalidate();
#endif
        return true;
    }
};
ObservablePlan::ObservablePlan(const QuantumCircuit& c,optimization::Policy p,std::size_t n):impl_(std::make_unique<Impl>(c,p,n)){}
ObservablePlan::~ObservablePlan()=default;
ObservablePlan::ObservablePlan(ObservablePlan&&) noexcept=default;
ObservablePlan& ObservablePlan::operator=(ObservablePlan&&) noexcept=default;
bool ObservablePlan::supported() const{return impl_->valid;}
bool ObservablePlan::append(std::span<const QuantumOperation> ops){
    if(!impl_->valid)return false;
    // Reuse circuit validation without touching the retained prefix.
    const auto checked=QuantumCircuit(impl_->qubits).with_operations(std::vector<QuantumOperation>(ops.begin(),ops.end()));
    auto suffix=lower_steps(checked.operations(),impl_->policy);if(!suffix)return false;
    if(impl_->steps.size()+suffix->size()>4096)return false;
    impl_->add(std::move(*suffix));return true;
}
bool ObservablePlan::replace_inputs(const Integer& mask,const Integer& basis){
    if(!impl_->valid || !impl_->mask_valid(mask) || basis<0 || (basis&~mask)!=0 || impl_->steps.size()>=4096)return false;
    if(mask!=0)impl_->add({Reset{mask,basis}});
    return true;
}
std::optional<std::vector<Real>> ObservablePlan::parities(const std::vector<Integer>& masks,bool gpu){return impl_->evaluate(masks,gpu);}
std::optional<std::vector<Real>> ObservablePlan::repeated_parities(std::span<const QuantumOperation> ops,
        const std::vector<Integer>& masks,std::size_t repetitions,bool gpu) {
    if(!impl_->valid || !impl_->streaming || repetitions==0 || repetitions>4096 ||
       masks.size()>262144/repetitions)return {};
    std::vector<Word> words;words.reserve(masks.size());
    for(const auto& mask:masks){if(!impl_->mask_valid(mask))return {};words.emplace_back(Integer(0),mask);}
    const auto checked=QuantumCircuit(impl_->qubits).with_operations(std::vector<QuantumOperation>(ops.begin(),ops.end()));
    auto suffix=lower_steps(checked.operations(),impl_->policy);if(!suffix)return {};
    if(suffix->size()>(4096-impl_->steps.size())/repetitions)return {};
    std::vector<std::size_t> cuts;cuts.reserve(repetitions);
    for(std::size_t i=0;i<repetitions;++i){impl_->add(*suffix);cuts.push_back(impl_->steps.size());}
    return impl_->evaluate_stream(words,gpu,cuts);
}
bool ObservablePlan::compact(bool gpu){return impl_->compact(gpu);}
ObservableStatistics ObservablePlan::statistics() const{return impl_->stats;}
std::optional<std::vector<Real>> observable_parities(const QuantumCircuit& circuit,
    const std::vector<Integer>& masks,optimization::Policy policy,bool allow_gpu) {
    if(policy.enabled("0185") && masks.size()<=262144){
        bool singletons=true;for(const auto& mask:masks)if(mask<0 || (mask>>detail::index(circuit.qubits()))!=0 || (mask!=0 && (mask&(mask-1))!=0))singletons=false;
        if(singletons)if(auto plan=observable::lower(circuit))if(auto prefix=observable::prefix_plan(*plan)){
            std::optional<std::vector<Real>> all;
#ifdef CARRIER_OBSERVABLE_DEVICE
            if(allow_gpu && ComputeExecutor::selected(policy)!=ComputeBackend::cpu)
                all=ComputeExecutor::observable_prefix(prefix->z,prefix->readout);
#endif
            if(!all){all.emplace();Real product=1;for(std::size_t i=0;i<prefix->z.size();++i){product=product*prefix->z[i];all->push_back(product*prefix->readout[i]);}}
            std::vector<Real> result;for(const auto& mask:masks)result.push_back(mask==0?Real(1):(*all)[boost::multiprecision::lsb(mask)]);return result;
        }
    }
    if(!policy.enabled("0185"))return {};
    const auto& source=circuit.layer_source();
    if(source.initial_state() || source.operations().size()>4096 || source.qubits()>4096)return {};
    struct Cache {
        QuantumCircuit source;optimization::Policy policy;ObservablePlan plan;
        Cache(const QuantumCircuit& c,optimization::Policy p):source(c),policy(p),plan(c,p){}
    };
    // Content and policy equality, never pointer identity; one bounded plan per
    // thread. Explicit sessions retain prefix boundaries across append/reset.
    thread_local std::unique_ptr<Cache> cache;
    if(!cache || cache->policy!=policy || cache->source.qubits()!=source.qubits() ||
       cache->source.basis()!=source.basis() || cache->source.operations()!=source.operations())
        cache=std::make_unique<Cache>(source,policy);
    return cache->plan.parities(masks,allow_gpu);
}
}
