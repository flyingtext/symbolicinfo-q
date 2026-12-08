#include "carrier/contraction/deferred/middle/lowering/structured-control/command.hpp"
#include <set>
namespace carrier::optimization {
CarrierSlice LowerControlled::execute(const CarrierSlice& source) {
    const auto& ops=std::get<OperationSlicePayload>(source.payload()).operations;
    if(ops.size()!=1 || !std::holds_alternative<ControlledGate>(ops[0]))
        throw std::invalid_argument("controlled lowering requires one structured operation");
    const auto& g=std::get<ControlledGate>(ops[0]);
    const auto& b=source.boundary();
    // Bounded dense reference for policy comparison; wide controls always retain
    // the mandatory structural representation instead of allocating 4^width.
    if(!source.context().policy.enabled("0179") && b.inputs.size()<=8) {
        Factor f;
        for(const auto& p:b.inputs)f.variables.push_back(p.variable);
        for(const auto& p:b.outputs)f.variables.push_back(p.variable);
        const auto width=b.inputs.size(),dim=std::size_t(1)<<width;
        const auto local_dim=std::size_t(1)<<g.kernel().targets().size();
        for(std::size_t x=0;x<dim;++x) {
            Integer condition=0;
            for(std::size_t j=0;j<g.controls().size();++j)if((x>>detail::index(g.controls()[j]))&1)condition|=Integer(1)<<j;
            if(condition!=g.pattern()){f.entries.emplace(Integer(x)|(Integer(x)<<width),1);continue;}
            std::size_t column=0,base=x;
            for(std::size_t j=0;j<g.kernel().targets().size();++j) {
                const auto q=detail::index(g.kernel().targets()[j]);column|=((x>>q)&1)<<j;base&=~(std::size_t(1)<<q);
            }
            for(std::size_t row=0;row<local_dim;++row) {
                auto y=base;for(std::size_t j=0;j<g.kernel().targets().size();++j)y|=((row>>j)&1)<<detail::index(g.kernel().targets()[j]);
                const auto& v=g.kernel().matrix()[row*local_dim+column];
                if(!v.is_zero())f.entries.emplace(Integer(x)|(Integer(y)<<width),v);
            }
        }
        return CarrierSlice::factorized(b,{std::move(f)},source.context(),source.scale(),source.residual(),source.origin());
    }
    Integer fresh=0;for(const auto& p:b.ports())fresh=std::max(fresh,Integer(p.variable+1));
    std::vector<Factor> factors;
    Integer enable=fresh++;
    factors.push_back({{enable},{{1,1}}});
    for(std::size_t i=0;i<g.controls().size();++i) {
        const auto q=detail::index(g.controls()[i]);
        const Integer next=fresh++;
        Factor f{{enable,b.inputs.at(q).variable,next},{}};
        const bool expected=((g.pattern()>>i)&1)!=0;
        for(unsigned a=0;a<2;++a)for(unsigned x=0;x<2;++x)
            f.entries.emplace(Integer(a+2*x+4*(a && (bool(x)==expected))),1);
        factors.push_back(std::move(f));enable=next;
    }
    std::set<Integer> targets(g.kernel().targets().begin(),g.kernel().targets().end());
    for(std::size_t q=0;q<b.inputs.size();++q)if(!targets.count(Integer(q)))
        factors.push_back({{b.inputs[q].variable,b.outputs[q].variable},{{0,1},{3,1}}});
    Factor action{{enable},{}};
    for(const auto& q:g.kernel().targets())action.variables.push_back(b.inputs.at(detail::index(q)).variable);
    for(const auto& q:g.kernel().targets())action.variables.push_back(b.outputs.at(detail::index(q)).variable);
    const auto k=g.kernel().targets().size();
    const std::size_t dim=std::size_t(1)<<k;
    for(std::size_t in=0;in<dim;++in) {
        action.entries.emplace((Integer(in)<<1)|(Integer(in)<<(k+1)),1);
        for(std::size_t out=0;out<dim;++out) {
            const auto& value=g.kernel().matrix()[out*dim+in];
            if(!value.is_zero())action.entries.emplace(Integer(1)|(Integer(in)<<1)|(Integer(out)<<(k+1)),value);
        }
    }
    factors.push_back(std::move(action));
    return CarrierSlice::factorized(b,std::move(factors),source.context(),source.scale(),source.residual(),source.origin());
}
}
namespace carrier {
circuit::Rewrite lower_controlled_rule(const CarrierSlice& source,std::size_t cells) {
    circuit::Rewrite r;
    const auto* ops=std::get_if<OperationSlicePayload>(&source.payload());
    if(!ops || ops->operations.size()!=1 || !std::holds_alternative<ControlledGate>(ops->operations[0]))return r;
    const auto& g=std::get<ControlledGate>(ops->operations[0]);
    Integer work=4*Integer(g.controls().size())+2*Integer(g.kernel().matrix().size())+2*Integer(source.boundary().inputs.size())+1;
    if(!source.context().policy.enabled("0179") && source.boundary().inputs.size()<=8)work=Integer(1)<<(2*source.boundary().inputs.size());
    if(work>cells){r.outcome=circuit::Outcome::cell_budget;return r;}
    r.before=1;r.after=0;r.direction=circuit::Direction::lowering;r.rule="structured-control-lowering";
    r.replacement=optimization::LowerControlled::execute(source);r.outcome=circuit::Outcome::applied;return r;
}
}
