#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/representation/deferred/middle/tensor_train.hpp"
#include "carrier/representation/deferred/front/operations.hpp"
namespace carrier {
Integer TensorTrain::left(const Core& core) {return std::visit([](const auto& c){return c.left;},core);}
Integer TensorTrain::right(const Core& core) {return std::visit([](const auto& c){return c.right;},core);}
TensorTrain::TensorTrain(std::vector<Core> cores):cores_(std::move(cores)) {
    if(cores_.empty()) throw std::invalid_argument("empty tensor train");
    Integer previous=1;
    for(const auto& core:cores_) {
        if(left(core)!=previous || right(core)<=0) throw std::invalid_argument("tensor train bond mismatch");
        std::visit([&](const auto& c) {
            using T=std::decay_t<decltype(c)>;
            if constexpr(std::is_same_v<T,DenseCore>) {
                if(Integer(c.values.size())!=c.left*2*c.right) throw std::invalid_argument("dense core shape mismatch");
            } else {
                if(Integer(c.next.size())!=c.left*2 || c.weights.size()!=c.next.size()) throw std::invalid_argument("gather core shape mismatch");
                for(const auto& next:c.next) if(next<0 || next>=c.right) throw std::out_of_range("gather bond index");
            }
        },core);
        previous=right(core);
    }
    if(previous!=1) throw std::invalid_argument("tensor train must have a unit boundary bond");
}
TensorTrain TensorTrain::basis(Integer qubits,Integer key, optimization::Policy policy) {
    const optimization::NumericBitOperations bits(policy);
    if(qubits<=0 || key<0 || (key>>detail::index(qubits))!=0) throw std::invalid_argument("invalid basis state");
    std::vector<Core> cores;
    for(std::size_t q=0;q<detail::index(qubits);++q) {
        GatherCore core{1,1,{0,0},{0,0}};core.weights[bits.test(key,q)]=1;cores.emplace_back(std::move(core));
    }
    return TensorTrain(std::move(cores));
}
Integer TensorTrain::stored_entries() const {
    Integer result=0;
    for(const auto& core:cores_) std::visit([&](const auto& c) {
        using T=std::decay_t<decltype(c)>;
        if constexpr(std::is_same_v<T,DenseCore>) result+=c.values.size();else result+=c.weights.size();
    },core);return result;
}
Number TensorTrain::amplitude(const Integer& key, optimization::Policy policy) const {
    const optimization::NumberProduct product(policy);
    const optimization::NumericBitOperations bits(policy);
    if(key<0 || (key>>cores_.size())!=0) throw std::out_of_range("tensor train key");
    if(std::all_of(cores_.begin(),cores_.end(),[](const auto& core){return std::holds_alternative<GatherCore>(core);})) {
        Integer bond=0;Number value=1;
        for(std::size_t q=0;q<cores_.size();++q) {
            const auto& core=std::get<GatherCore>(cores_[q]);
            const auto index=detail::index(bond*2+Integer(bits.test(key,q)));
            value=product(value,core.weights[index]);if(value.is_zero()) return 0;
            bond=core.next[index];
        }
        return value;
    }
    std::vector<Number> state{1},next;
    for(std::size_t q=0;q<cores_.size();++q) {
        const auto bit=bits.test(key,q);
        next.assign(detail::index(right(cores_[q])),Number(0));
        std::visit([&](const auto& c) {
            using T=std::decay_t<decltype(c)>;
            for(std::size_t l=0;l<state.size();++l) if(!state[l].is_zero()) {
                if constexpr(std::is_same_v<T,DenseCore>) {
                    for(std::size_t r=0;r<next.size();++r) next[r]=next[r]+product(state[l],c.values[(l*2+bit)*next.size()+r]);
                } else {
                    const auto r=detail::index(c.next[l*2+bit]);next[r]=next[r]+product(state[l],c.weights[l*2+bit]);
                }
            }
        },cores_[q]);state.swap(next);
    }
    return state[0];
}
Number TensorTrain::mass(Integer mask,Integer pattern, optimization::Policy policy) const {
    const optimization::NumberProduct product(policy);
    const optimization::NumericBitOperations bits(policy);
    if(mask<0 || pattern<0) throw std::invalid_argument("negative TT assignment");
    mask&=(Integer(1)<<cores_.size())-1;if((pattern&mask)!=pattern) return 0;
    using Bonds=std::pair<Integer,Integer>;
    std::map<Bonds,Number> state{{{0,0},1}};
    auto conjugate=[](const Number& value) {
        if(!std::holds_alternative<Complex>(value.value())) return value;
        const auto z=value.complex();return Number(Complex{z.real,-z.imag});
    };
    for(std::size_t q=0;q<cores_.size();++q) {
        std::map<Bonds,Number> next;
        auto transitions=[&](const Integer& left,bool bit,const auto& emit) {
            std::visit([&](const auto& core) {
                using T=std::decay_t<decltype(core)>;
                if constexpr(std::is_same_v<T,GatherCore>) {
                    const auto index=detail::index(left*2+Integer(bit));
                    if(!core.weights[index].is_zero()) emit(core.next[index],core.weights[index]);
                } else for(Integer right=0;right<core.right;++right) {
                    const auto& value=core.values[detail::index((left*2+Integer(bit))*core.right+right)];
                    if(!value.is_zero()) emit(right,value);
                }
            },cores_[q]);
        };
        for(const auto& [bonds,weight]:state) for(bool bit:{false,true}) {
            if(bits.test(mask,q) && bits.test(pattern,q)!=bit) continue;
            transitions(bonds.first,bit,[&](const Integer& ket,const Number& a) {
                transitions(bonds.second,bit,[&](const Integer& bra,const Number& b) {
                    auto& value=next[{ket,bra}];value=value+product(product(weight,a),conjugate(b));
                });
            });
        }
        std::erase_if(next,[](const auto& entry){return entry.second.is_zero();});state=std::move(next);
    }
    if(auto it=state.find({0,0});it!=state.end()) return it->second;
    return 0;
}

}
