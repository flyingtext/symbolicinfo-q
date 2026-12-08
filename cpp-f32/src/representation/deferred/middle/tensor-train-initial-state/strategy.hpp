#pragma once
#include <array>
#include "carrier/representation/deferred/middle/walsh_spectrum.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
namespace carrier::optimization {
struct InitialStateRequest {const TensorTrain& train;const std::vector<Integer>& wires;const Policy& policy;std::optional<Integer> enumeration_limit={};};
class InitialStateStrategy:public Strategy<Semantic::deferred,Engine::representation,InitialStateRequest,std::optional<Factor>> {
public:virtual bool preserves_bonds() const=0;
};
class PreserveInitialBonds final:public InitialStateStrategy {
public:bool preserves_bonds() const override{return true;}
std::optional<Factor> execute(InitialStateRequest) const override{return {};}
template<class Builder>
static std::size_t diagram_root(const TensorTrain& train,Builder& builder) {
    using State = std::pair<std::size_t, Integer>;
    struct Frame {
        State state;
        std::array<std::size_t, 2> children{};
        std::size_t bit = 0;
        Integer right = 0;
        bool bit_started = false;
    };
    const auto& cores = train.cores();
    if (cores.empty()) return builder.terminal(1);
    const State root{0, 0};
    std::map<State, std::size_t> memo;
    // The depth follows the number of qubits, even on a small worker stack.
    std::vector<Frame> pending{{root}};
    while (!pending.empty()) {
        auto& frame = pending.back();
        const auto& [q, bond] = frame.state;
        if (frame.bit == 2) {
            const auto node = builder.branch(Integer(q), frame.children[0], frame.children[1]);
            memo.emplace(frame.state, node);
            pending.pop_back();
            continue;
        }
        if (!frame.bit_started) {
            frame.children[frame.bit] = builder.terminal(0);
            frame.bit_started = true;
        }
        const auto step = std::visit([&](const auto& core) -> std::optional<State> {
            using T = std::decay_t<decltype(core)>;
            const Integer row = bond * 2 + frame.bit;
            const Number* weight;
            Integer next;
            if constexpr (std::is_same_v<T, TensorTrain::GatherCore>) {
                const auto i = detail::index(row);
                weight = &core.weights[i];
                next = core.next[i];
            } else {
                weight = &core.values[detail::index(row * core.right + frame.right)];
                next = frame.right;
            }
            if (!weight->is_zero()) {
                std::size_t child;
                if (q + 1 < cores.size()) {
                    State successor{q + 1, std::move(next)};
                    const auto found = memo.find(successor);
                    if (found == memo.end()) return successor;
                    child = found->second;
                } else child = builder.terminal(1);
                const auto term = builder.apply(true, builder.terminal(*weight), child);
                auto& result = frame.children[frame.bit];
                if constexpr (std::is_same_v<T, TensorTrain::GatherCore>) result = term;
                else result = builder.apply(false, result, term);
            }
            if constexpr (!std::is_same_v<T, TensorTrain::GatherCore>) {
                if (++frame.right < core.right) return std::nullopt;
                frame.right = 0;
            }
            ++frame.bit;
            frame.bit_started = false;
            return std::nullopt;
        }, cores[q]);
        if (step) pending.push_back({*step});
    }
    return memo.at(root);
}
template<class Allocate,class Transform>
static void lower(const TensorTrain& initial,const std::vector<Integer>& wires,
                  std::vector<Factor>& factors,std::vector<GatherSite>& gathers,
                  Allocate allocate,Transform transform) {
        std::vector<Integer> left;
        for(std::size_t q=0;q<wires.size();++q) {
            const auto& core=initial.cores()[q];
            std::vector<Integer> right;
            for(Integer n=TensorTrain::right(core)-1;n>0;n>>=1) right.push_back(allocate());
            Factor factor;factor.variables=left;factor.variables.push_back(wires[q]);
            factor.variables.insert(factor.variables.end(),right.begin(),right.end());
            auto emit=[&](const Integer& l,bool bit,const Integer& r,const Number& value) {
                if(value.is_zero()) return;
                const Integer key=l|(Integer(bit)<<left.size())|(r<<(left.size()+1));
                factor.entries.emplace(key,transform(value));
            };
            std::visit([&](const auto& c) {
                using T=std::decay_t<decltype(c)>;
                for(std::size_t l=0;l<detail::index(c.left);++l) for(bool bit:{false,true}) {
                    if constexpr(std::is_same_v<T,TensorTrain::GatherCore>) emit(Integer(l),bit,c.next[l*2+bit],c.weights[l*2+bit]);
                    else for(std::size_t r=0;r<detail::index(c.right);++r) emit(Integer(l),bit,Integer(r),c.values[(l*2+bit)*detail::index(c.right)+r]);
                }
            },core);
            if(const auto* gather=std::get_if<TensorTrain::GatherCore>(&core)) {
                auto weights=gather->weights;for(auto& w:weights) w=transform(w);
                gathers.push_back({factors.size(),left,right,wires[q],gather->next,std::move(weights)});
            }
            factors.push_back(std::move(factor));left=std::move(right);
        }
}

};
class EnumerateInitialState final:public InitialStateStrategy {
public:bool preserves_bonds() const override{return false;}
std::optional<Factor> execute(InitialStateRequest r) const override {
 Factor result{r.wires,{}};
 const Integer dimension=Integer(1)<<detail::index(r.train.qubits());
 if(r.enumeration_limit && dimension>*r.enumeration_limit)throw ConversionLimit();
 for(Integer key=0;key<dimension;++key){auto value=r.train.amplitude(key,r.policy);if(!value.is_zero())result.entries.emplace(key,std::move(value));}
 return result;
}
};
inline const InitialStateStrategy& initial_state(const Policy& policy){
 static const PreserveInitialBonds compressed;static const EnumerateInitialState expanded;
 return policy.enabled("0017")?static_cast<const InitialStateStrategy&>(compressed):expanded;
}
}
