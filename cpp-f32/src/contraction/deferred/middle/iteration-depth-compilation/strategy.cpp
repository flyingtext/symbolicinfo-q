#include "contraction/deferred/middle/iteration-depth-compilation/strategy.hpp"
#include "carrier/representation/deferred/middle/symbolic_gate.hpp"
#include <set>
#include "carrier/contraction/deferred/back/local_matrix_product.hpp"
namespace carrier {
Gate CompiledIteration::compose(const Gate& after,const Gate& before,optimization::Policy policy) {
    const auto dim=std::size_t(1)<<before.targets().size();
    std::shared_ptr<const SymbolicGateMatrix> exact;
    if(after.symbolic_matrix_ && before.symbolic_matrix_) exact=SymbolicGateMatrix::multiply(*after.symbolic_matrix_,*before.symbolic_matrix_,policy);
    std::vector<Number> matrix(dim*dim);
    if(exact) matrix=exact->numbers(policy);
    else matrix=local_matrix_product(after.matrix(),before.matrix(),dim,policy);
    Gate result(before.targets(),std::move(matrix),policy);result.symbolic_matrix_=std::move(exact);return result.with_matrix_sharing(policy.enabled("0162",before.matrix_sharing()));
}
std::optional<CompiledIteration> CompiledIteration::compile_kernel(const std::vector<Gate>& input_gates,std::size_t max_wires,optimization::Policy policy) {
    std::vector<Gate> gates;gates.reserve(input_gates.size());
    for(const auto& gate:input_gates) gates.push_back(gate.with_matrix_sharing(policy.enabled("0162",gate.matrix_sharing())));
    CompiledIteration result;result.optimizations_=policy;if(gates.empty()) return result;
    // Diagonal factors commute, so their powers need no wide dense operator.
    if(std::all_of(gates.begin(),gates.end(),[](const Gate& g){return g.diagonal();})) {result.gates_=gates;return result;}
    std::set<Integer> active;for(const auto& g:gates) active.insert(g.targets().begin(),g.targets().end());
    if(active.size()>std::min(max_wires,std::size_t(4))) {
        // Independent components commute; compile each without constructing a
        // full-register operator. Keep original gate order inside a component.
        std::map<Integer,Integer> parent;for(const auto& q:active) parent.emplace(q,q);
        auto root=[&](Integer q) {while(parent.at(q)!=q) q=parent.at(q);return q;};
        for(const auto& gate:gates) if(!gate.targets().empty()) {
            auto a=root(gate.targets()[0]);for(const auto& q:gate.targets()) {auto b=root(q);if(a!=b) parent[b]=a;}
        }
        std::map<Integer,std::vector<Gate>> components;
        for(const auto& gate:gates) components[gate.targets().empty()?Integer(-1):root(gate.targets()[0])].push_back(gate);
        if(components.size()==1) return {};
        for(const auto& [id,component]:components) {
            (void)id;auto kernel=compile(component,max_wires,policy);if(!kernel) return {};
            result.gates_.insert(result.gates_.end(),kernel->gates_.begin(),kernel->gates_.end());
        }
        return result;
    }
    std::vector<Integer> wires(active.begin(),active.end());const auto dim=std::size_t(1)<<wires.size();
    std::vector<Number> identity(dim*dim);for(std::size_t i=0;i<dim;++i) identity[i*dim+i]=1;
    auto kernel=Gate(wires,std::move(identity)).with_matrix_sharing(policy.enabled("0162"));
    for(const auto& gate:gates) {
        std::vector<std::size_t> positions;std::size_t mask=0;
        for(const auto& q:gate.targets()) {auto p=std::lower_bound(wires.begin(),wires.end(),q)-wires.begin();positions.push_back(p);mask|=std::size_t(1)<<p;}
        const auto local=std::size_t(1)<<positions.size();std::vector<Number> matrix(dim*dim);
        auto exact=gate.symbolic_matrix_?std::make_shared<SymbolicGateMatrix>():nullptr;if(exact) exact->cells.resize(dim*dim);
        for(std::size_t r=0;r<dim;++r) for(std::size_t c=0;c<dim;++c) if((r&~mask)==(c&~mask)) {
            std::size_t row=0,column=0;for(std::size_t j=0;j<positions.size();++j) {row|=((r>>positions[j])&1)<<j;column|=((c>>positions[j])&1)<<j;}
            matrix[r*dim+c]=gate.matrix()[row*local+column];if(exact) exact->cells[r*dim+c]=gate.symbolic_matrix_->cells[row*local+column];
        }
        auto embedded=Gate(wires,std::move(matrix)).with_matrix_sharing(policy.enabled("0162"));embedded.symbolic_matrix_=std::move(exact);kernel=compose(embedded,kernel,policy);
    }
    result.gates_.push_back(std::move(kernel));return result;
}
CompiledIteration CompiledIteration::power_kernel(Integer repetitions) const {
    if(repetitions<0) throw std::invalid_argument("negative block repetition count");
    CompiledIteration result;result.optimizations_=optimizations_;if(repetitions==0) return result;
    for(const auto& gate:gates_) {
        if(optimizations_.enabled("0075") && gate.symbolic_phase_) {result.gates_.push_back(Gate::phase(gate.targets()[0],*gate.symbolic_phase_*SymbolicReal::rational(Rational(repetitions)),optimizations_).with_matrix_sharing(optimizations_.enabled("0162",gate.matrix_sharing())));continue;}
        const auto dim=std::size_t(1)<<gate.targets().size();std::vector<Number> identity(dim*dim);
        for(std::size_t i=0;i<dim;++i) identity[i*dim+i]=1;
        auto accumulated=Gate(gate.targets(),std::move(identity)).with_matrix_sharing(optimizations_.enabled("0162",gate.matrix_sharing()));auto base=gate;
        for(Integer count=repetitions;count!=0;count>>=1) {
            if((count&1)!=0) accumulated=compose(base,accumulated,optimizations_);
            if(count>1) base=compose(base,base,optimizations_);
        }
        result.gates_.push_back(std::move(accumulated));
    }
    return result;
}
}
namespace carrier::optimization {
std::optional<CompiledIteration> CompiledBlockPower::compile(const std::vector<Gate>& gates,std::size_t wires,Policy policy) const {return CompiledIteration::compile_kernel(gates,wires,policy);}
CompiledIteration CompiledBlockPower::power(const CompiledIteration& source,Integer repetitions) const {return source.power_kernel(std::move(repetitions));}
std::optional<CompiledIteration> OriginalBlockRepeat::compile(const std::vector<Gate>& gates,std::size_t,Policy policy) const {
 CompiledIteration result;for(const auto& gate:gates)result.gates_.push_back(gate.with_matrix_sharing(policy.enabled("0162",gate.matrix_sharing())));result.optimizations_=policy;return result;
}
CompiledIteration OriginalBlockRepeat::power(const CompiledIteration& source,Integer repetitions) const {
 if(repetitions<0)throw std::invalid_argument("negative block repetition count");
 CompiledIteration result;result.optimizations_=source.optimizations_;
 const Integer cells=repetitions*Integer(source.gates_.size());
 if(cells>Integer(result.gates_.max_size()))throw std::length_error("expanded repeated block exceeds vector capacity");
 result.gates_.reserve(cells.convert_to<std::size_t>());
 if(source.gates_.empty())return result;
 for(Integer i=0;i<repetitions;++i)result.gates_.insert(result.gates_.end(),source.gates_.begin(),source.gates_.end());
 return result;
}
}

namespace carrier::optimization {
std::vector<QuantumOperation> CompiledBlockPower::compact(const std::vector<QuantumOperation>& operations,Policy policy) const {
    std::vector<QuantumOperation> result;
    for(std::size_t i=0;i<operations.size();) {
        std::size_t selected=0,repeats=1;
        for(std::size_t width=1;width<=8 && i+2*width<=operations.size();++width) {
            bool gates=true;for(std::size_t j=0;j<width;++j) gates&=std::holds_alternative<Gate>(operations[i+j]);
            if(!gates) break;
            std::size_t count=1;
            while(i+(count+1)*width<=operations.size() && std::equal(operations.begin()+i,operations.begin()+i+width,operations.begin()+i+count*width)) ++count;
            if(count>=4 && count*width>repeats*selected) {selected=width;repeats=count;}
        }
        bool accepted=false;
        if(selected) {
            std::vector<Gate> gates;for(std::size_t j=0;j<selected;++j) gates.push_back(std::get<Gate>(operations[i+j]));
            if(auto kernel=CompiledIteration::compile(gates,4,policy)) {
                auto powered=kernel->power(Integer(repeats));
                Integer old_work=0,new_work=0;
                for(const auto& g:gates) for(const auto& x:g.matrix()) old_work+=!x.is_zero();
                for(const auto& g:powered.gates()) for(const auto& x:g.matrix()) new_work+=!x.is_zero();
                if(new_work<old_work*repeats) {for(const auto& g:powered.gates()) result.emplace_back(g);i+=selected*repeats;accepted=true;}
            }
        }
        if(!accepted) {auto op=operations[i++];if(auto* gate=std::get_if<Gate>(&op))*gate=gate->with_matrix_sharing(policy.enabled("0162",gate->matrix_sharing()));result.push_back(std::move(op));}
    }
    return result;
}
std::vector<QuantumOperation> OriginalBlockRepeat::compact(const std::vector<QuantumOperation>& operations,Policy policy) const {auto result=operations;for(auto& op:result)if(auto* gate=std::get_if<Gate>(&op))*gate=gate->with_matrix_sharing(policy.enabled("0162",gate->matrix_sharing()));return result;}
}
