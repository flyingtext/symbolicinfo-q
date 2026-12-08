#include "carrier/contraction/deferred/middle/lowering/quadratic_path.hpp"
#include "carrier/representation/deferred/middle/quadratic_path.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include <set>
namespace carrier {
namespace {
CarrierSlice network(const CarrierSlice& source,const QuadraticPath& path,std::size_t cells) {
    const auto ports=source.boundary().ports();Integer fresh=0;
    for(const auto& p:ports)if(p.variable>=fresh)fresh=p.variable+1;
    std::map<Integer,Integer> variables;std::set<std::size_t> pivot_ports;
    for(std::size_t q=0;q<path.pivots.size();++q){variables.emplace(Integer(1)<<q,ports.at(path.pivots[q]).variable);pivot_ports.insert(path.pivots[q]);}
    std::vector<Factor> factors;std::size_t used=0;
    auto append=[&](Factor factor){if(factor.entries.size()>cells-used)throw std::length_error("quadratic factor budget");used+=factor.entries.size();factors.push_back(std::move(factor));};
    std::function<Integer(const Integer&)> variable=[&](const Integer& mask)->Integer {
        if(auto it=variables.find(mask);it!=variables.end())return it->second;
        if(mask==0)throw std::logic_error("constant quadratic parity requires unary relation");
        const Integer bit=Integer(1)<<boost::multiprecision::lsb(mask);
        const auto left=variable(Integer(mask^bit)),right=variable(bit);const Integer out=fresh++;
        append({{left,right,out},{{0,1},{3,1},{5,1},{6,1}}});variables.emplace(mask,out);return out;
    };
    for(std::size_t q=0;q<path.linear.size();++q) {
        const auto a=variables.at(Integer(1)<<q);
        if(path.linear[q])append({{a},{{0,1},{1,structure::imaginary_power(path.linear[q])}}});
        Integer neighbors=path.edges[q];
        while(neighbors!=0) {
            const auto j=boost::multiprecision::lsb(neighbors);neighbors&=neighbors-1;
            if(q<j)append({{a,variables.at(Integer(1)<<j)},{{0,1},{1,1},{2,1},{3,-1}}});
        }
    }
    for(std::size_t q=0;q<path.boundary.size();++q)if(!pivot_ports.count(q)) {
        const auto& row=path.boundary[q];const auto out=ports[q].variable;
        if(row.mask==0)append({{out},{{Integer(row.offset),1}}});
        else if(auto it=variables.find(row.mask);it!=variables.end())
            append({{it->second,out},row.offset?std::map<Integer,Number>{{1,1},{2,1}}:std::map<Integer,Number>{{0,1},{3,1}}});
        else {
            // Make the last XOR produce the external port directly. An extra
            // internal bond plus equality would undo the contraction benefit.
            const Integer bit=Integer(1)<<boost::multiprecision::lsb(row.mask);
            const auto left=variable(Integer(row.mask^bit)),right=variable(bit);
            Factor relation{{left,right,out},{}};
            for(unsigned x=0;x<2;++x)for(unsigned y=0;y<2;++y)
                relation.entries.emplace(Integer(x+2*y+4*(x^y^unsigned(row.offset))),1);
            append(std::move(relation));if(!row.offset)variables.emplace(row.mask,out);
        }
    }
    std::set<Integer> present;for(const auto& f:factors)present.insert(f.variables.begin(),f.variables.end());
    for(const auto& p:ports)if(!present.count(p.variable))append({{p.variable},{{0,1},{1,1}}});
    if(path.linear.size()<path.input_width)throw std::logic_error("unitary Choi support below input rank");
    const auto exponent=path.linear.size()-path.input_width;
    const Number halfroot(Real(1/sqrt(Real(2))));
    Number scale=source.scale()*structure::imaginary_power(path.phase8/2)/Number(Integer(1)<<(exponent/2));
    if(exponent%2)scale=scale*halfroot;
    if(path.phase8%2)scale=scale*halfroot*Number(Complex{1,1});
    return CarrierSlice::factorized(source.boundary(),std::move(factors),source.context(),std::move(scale),source.residual(),source.origin());
}
}
circuit::Rewrite lower_quadratic_path(const CarrierSlice& source,std::size_t cells) {
    circuit::Rewrite result;
    if(!source.context().policy.enabled("0076") || !source.boundary().parameters.empty())return result;
    const auto& ops=std::get<OperationSlicePayload>(source.payload()).operations;
    if(ops.size()<2)return result;
    bool hadamard=false;
    for(const auto& op:ops){const auto* g=std::get_if<Gate>(&op);if(!g || structure::clifford(*g)==structure::Clifford::none)return result;hadamard|=structure::clifford(*g)==structure::Clifford::h;}
    if(!hadamard)return result; // Pure affine/diagonal blocks use their existing rules.
    try {
        const auto path=QuadraticPath::compile(ops,source.boundary().inputs.size(),cells);
        auto next=network(source,path,cells);result.before=local_slice_cost(source);result.after=local_slice_cost(next);
        if(result.after>=result.before){result.outcome=circuit::Outcome::non_improving;return result;}
        result.replacement=std::move(next);result.outcome=circuit::Outcome::applied;
    }catch(const std::length_error&){result.outcome=circuit::Outcome::cell_budget;}
    return result;
}
}
