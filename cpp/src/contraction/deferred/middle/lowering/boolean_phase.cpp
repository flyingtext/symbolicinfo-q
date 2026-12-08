#include "carrier/contraction/deferred/middle/lowering/boolean_phase.hpp"
#include "carrier/representation/deferred/middle/boolean_phase.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include <numeric>
namespace carrier {
namespace {
struct Expression { Integer mask; bool offset=false; };
struct PredicateNode { std::vector<Integer> arguments; std::vector<bool> truth; };
class BooleanPhaseNetwork {
    const CarrierSlice& source;
    std::size_t cells,used=0;
    Integer fresh=0;
    std::vector<Expression> rows;
    std::vector<PredicateNode> atoms;
    std::map<std::pair<std::vector<Integer>,std::vector<bool>>,std::size_t> predicates;
    std::map<Integer,Integer> variables;
    std::map<std::vector<Integer>,std::vector<Number>> diagonals;
    PhasePolynomial phase;
    std::vector<Factor> factors;
    Number scale=1;
    Real magnitude=0;
    void reserve(std::size_t count) {
        if(count>cells-used)throw std::length_error("Boolean phase cell budget");
        used+=count;
    }
    Expression expression(Integer mask) const {
        Expression result{};
        while(mask!=0){const auto q=boost::multiprecision::lsb(mask);result.mask^=rows.at(q).mask;result.offset^=rows.at(q).offset;mask&=mask-1;}
        return result;
    }
    // Canonicalize argument order and absorb affine NOT offsets into a local table.
    template<class T> std::pair<std::vector<Integer>,std::vector<T>> canonical(const std::vector<Integer>& wires,const std::vector<T>& values) const {
        std::vector<std::size_t> order(wires.size());std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](auto a,auto b){return rows.at(detail::index(wires[a])).mask<rows.at(detail::index(wires[b])).mask;});
        std::vector<Integer> args;for(auto q:order)args.push_back(rows.at(detail::index(wires[q])).mask);
        std::vector<T> table(values.size());
        for(std::size_t x=0;x<values.size();++x) {
            std::size_t original=0;
            for(std::size_t q=0;q<order.size();++q)original|=std::size_t((((x>>q)&1)!=0)^rows.at(detail::index(wires[order[q]])).offset)<<order[q];
            table[x]=values[original];
        }
        // Remove truth-table axes proved irrelevant by exact equality.
        for(std::size_t q=args.size();q-->0;) {
            const auto bit=std::size_t(1)<<q;bool independent=true;
            for(std::size_t x=0;x<table.size();++x)if(!(x&bit) && !(table[x]==table[x|bit])){independent=false;break;}
            if(!independent)continue;
            std::vector<T> compact;compact.reserve(table.size()/2);
            for(std::size_t x=0;x<table.size();++x)if(!(x&bit))compact.push_back(table[x]);
            table=std::move(compact);args.erase(args.begin()+q);
        }
        return {std::move(args),std::move(table)};
    }
    Integer variable(const Integer& mask) {
        if(auto it=variables.find(mask);it!=variables.end())return it->second;
        if(mask==0)throw std::logic_error("constant Boolean expression requires scalar handling");
        const auto bit=boost::multiprecision::lsb(mask);const Integer low=Integer(1)<<bit;
        if(mask==low) {
            const auto& node=atoms.at(bit);
            reserve(node.truth.size());Factor f;
            for(const auto& a:node.arguments)f.variables.push_back(variable(a));
            const Integer out=fresh++;f.variables.push_back(out);
            for(std::size_t x=0;x<node.truth.size();++x)f.entries.emplace(Integer(x)+(node.truth[x]?(Integer(1)<<node.arguments.size()):Integer(0)),1);
            factors.push_back(std::move(f));variables.emplace(mask,out);return out;
        }
        reserve(4);const Integer left=variable(Integer(mask^low)),right=variable(low),out=fresh++;
        factors.push_back({{left,right,out},{{0,1},{3,1},{5,1},{6,1}}});variables.emplace(mask,out);return out;
    }
    void diagonal(const Gate& gate) {
        const auto n=std::size_t(1)<<gate.targets().size();reserve(n);
        std::vector<Number> table(n);for(std::size_t x=0;x<n;++x)table[x]=gate.matrix()[x*n+x];
        auto [args,values]=canonical(gate.targets(),table);
        used-=n-values.size();
        if(auto it=diagonals.find(args);it!=diagonals.end()) {
            for(std::size_t x=0;x<values.size();++x)it->second[x]=it->second[x]*values[x];
            used-=values.size();
        } else diagonals.emplace(std::move(args),std::move(values));
    }
public:
    BooleanPhaseNetwork(const CarrierSlice& s,std::size_t budget):source(s),cells(budget) {
        const auto n=s.boundary().inputs.size();reserve(n);
        for(const auto& port:s.boundary().ports())if(port.variable>=fresh)fresh=port.variable+1;
        for(std::size_t q=0;q<n;++q){const Integer m=Integer(1)<<q;rows.push_back({m,false});atoms.push_back({});variables.emplace(m,s.boundary().inputs[q].variable);}
        scale=s.scale();
    }
    void append(const QuantumOperation& op) {
        if(const auto* p=std::get_if<PhasePolynomial>(&op)) {
            for(const auto& [mask,a]:p->angles) {
                using std::abs;
                const Real size=abs(a);
                if(size>std::numeric_limits<Real>::max()/2-magnitude)throw std::overflow_error("Boolean phase coefficient magnitude");
                magnitude+=size;
                const auto e=expression(mask);auto it=phase.angles.find(e.mask);
                if(it==phase.angles.end()){reserve(1);it=phase.angles.emplace(e.mask,Real(0)).first;}
                it->second+=e.offset?-a:a;
                (void)Number(it->second); // Reject non-finite coefficient accumulation.
            }
            for(const auto& [mask,a]:p->exact_angles) {
                const auto e=expression(mask);auto it=phase.exact_angles.find(e.mask);
                if(it==phase.exact_angles.end()){reserve(1);it=phase.exact_angles.emplace(e.mask,SymbolicReal{}).first;}
                it->second=it->second+(e.offset?-a:a);
            }
            return;
        }
        const auto& g=std::get<Gate>(op);const auto c=structure::clifford(g);
        if(g.diagonal()){diagonal(g);return;}
        const auto a=detail::index(g.targets()[0]);
        if(c==structure::Clifford::x){rows[a].offset=!rows[a].offset;return;}
        if(c==structure::Clifford::cx){auto& t=rows.at(detail::index(g.targets()[1]));t.mask^=rows[a].mask;t.offset^=rows[a].offset;return;}
        if(c==structure::Clifford::swap){std::swap(rows[a],rows.at(detail::index(g.targets()[1])));return;}
        const auto update=structure::boolean_xor(g);
        if(!update)throw std::logic_error("unsupported Boolean phase gate");
        auto key=canonical(update->controls,update->truth);
        auto& target=rows.at(detail::index(update->target));
        bool affine=true;Integer linear=0;
        for(std::size_t x=0;x<key.second.size();++x) {
            bool value=key.second[0];
            for(std::size_t q=0;q<key.first.size();++q)if((x>>q)&1)value=value!=(key.second[std::size_t(1)<<q]!=key.second[0]);
            if(value!=key.second[x]){affine=false;break;}
        }
        if(affine) {
            for(std::size_t q=0;q<key.first.size();++q)if(key.second[std::size_t(1)<<q]!=key.second[0])linear^=key.first[q];
            target.mask^=linear;target.offset^=key.second[0];return;
        }
        auto it=predicates.find(key);
        if(it==predicates.end()) {
            reserve(key.second.size());const auto index=atoms.size();
            atoms.push_back({key.first,key.second});it=predicates.emplace(std::move(key),index).first;
        }
        target.mask^=Integer(1)<<it->second;
    }
    CarrierSlice finish() {
        // Lazy predicates that disappear during uncomputation allocate no network bonds.
        for(const auto& [mask,z]:phase.trigonometric_terms(source.context().policy)) {
            if(z==Complex{1,0})continue;
            if(mask==0){scale=scale*Number(z);continue;}
            reserve(2);const auto v=variable(mask);
            factors.push_back({{v},{{0,Number(z)},{1,Number(Complex{z.real,Real(-z.imag)})}}});
        }
        for(const auto& [args,table]:diagonals) {
            if(std::all_of(table.begin(),table.end(),[&](const auto& v){return v==table.front();})){scale=scale*table.front();continue;}
            Factor f;for(const auto& mask:args)f.variables.push_back(variable(mask));
            for(std::size_t x=0;x<table.size();++x)if(!(table[x]==Number(0)))f.entries.emplace(Integer(x),table[x]);
            factors.push_back(std::move(f));
        }
        for(std::size_t q=0;q<rows.size();++q) {
            reserve(2);const auto v=variable(rows[q].mask);
            factors.push_back({{v,source.boundary().outputs[q].variable},rows[q].offset?std::map<Integer,Number>{{1,1},{2,1}}:std::map<Integer,Number>{{0,1},{3,1}}});
        }
        // Inputs can become redundant in a multiplier but remain explicit in the open map.
        return CarrierSlice::factorized(source.boundary(),std::move(factors),source.context(),scale,source.residual(),source.origin());
    }
};
}
circuit::Rewrite lower_boolean_phase(const CarrierSlice& source,std::size_t cells) {
    circuit::Rewrite r;
    if(!source.context().policy.enabled("0076") || !source.boundary().parameters.empty())return r;
    const auto& ops=std::get<OperationSlicePayload>(source.payload()).operations;
    if(ops.size()<2)return r;
    bool special=false;
    for(const auto& op:ops) {
        if(!structure::boolean_phase_operation(op))return r;
        if(const auto* g=std::get_if<Gate>(&op)) {
            const auto c=structure::clifford(*g);
            special|=c!=structure::Clifford::x && c!=structure::Clifford::cx && c!=structure::Clifford::swap;
        } else special=true;
    }
    if(!special)return r;
    try {
        BooleanPhaseNetwork network(source,cells);for(const auto& op:ops)network.append(op);
        auto replacement=network.finish();r.before=local_slice_cost(source);r.after=local_slice_cost(replacement);
        if(r.after>=r.before){r.outcome=circuit::Outcome::non_improving;return r;}
        r.replacement=std::move(replacement);r.outcome=circuit::Outcome::applied;
    } catch(const std::length_error&){r.outcome=circuit::Outcome::cell_budget;}
    catch(const std::overflow_error&){r.outcome=circuit::Outcome::non_improving;}
    return r;
}
}
