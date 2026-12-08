#include "representation/deferred/front/deferred-phase-validation/command.hpp"
#include "representation/deferred/middle/local-gate-and-symbolic-cache/proxy.hpp"
#include <tuple>
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <algorithm>
#include <map>
#include <deque>
#include <set>
namespace carrier {
namespace {
Number cis(const optimization::Policy& policy,const Real& angle) {
    thread_local optimization::LocalGateCache<Real,Number,64,optimization::GateCacheEviction::clear_all> cache;
    return cache.get(angle,policy.enabled("0011"),[&]{return Number(Complex{Real(cos(angle)),Real(sin(angle))});});
}
Gate scaled(const optimization::Policy& policy,Gate g, const Number& scale) {
    const optimization::NumberProduct product(policy);
    auto m = g.matrix(); for (auto& v : m) v = product(v,scale);
    return Gate(g.targets(),std::move(m),policy);
}
Gate u3(const optimization::Policy& policy,Integer q, const Real& theta, const Real& phi, const Real& lambda) {
    const optimization::NumberProduct product(policy);
    Number c(Real(cos(theta/2))), s(Real(sin(theta/2)));
    return Gate({q},{c,product(-cis(policy,lambda),s),product(cis(policy,phi),s),product(cis(policy,phi+lambda),c)},policy);
}
// Compose local gates into a small gate tensor, never a whole-register state.
Gate sequence(const optimization::Policy& policy,const std::vector<Integer>& targets, const std::vector<Gate>& gates) {
    const optimization::NumberProduct product(policy);
    const std::size_t dim = std::size_t(1)<<targets.size();
    std::vector<Number> matrix(dim*dim);
    for (std::size_t i=0;i<dim;++i) matrix[i*dim+i]=1;
    for (const auto& gate : gates) {
        std::vector<std::size_t> positions;
        std::size_t mask=0;
        for (const auto& q : gate.targets()) {
            auto it=std::find(targets.begin(),targets.end(),q);
            if (it==targets.end()) throw std::logic_error("invalid gate decomposition");
            auto index=static_cast<std::size_t>(it-targets.begin()); positions.push_back(index); mask|=std::size_t(1)<<index;
        }
        const std::size_t local_dim=std::size_t(1)<<positions.size();
        std::vector<Number> next(dim*dim);
        for (std::size_t input=0;input<dim;++input) {
            std::size_t local_input=0;
            for (std::size_t j=0;j<positions.size();++j) if ((input>>positions[j])&1) local_input|=std::size_t(1)<<j;
            for (std::size_t local_out=0;local_out<local_dim;++local_out) {
                const auto& value=gate.matrix()[local_out*local_dim+local_input];
                if (value.is_zero()) continue;
                auto output=input&~mask;
                for (std::size_t j=0;j<positions.size();++j) if ((local_out>>j)&1) output|=std::size_t(1)<<positions[j];
                for (std::size_t col=0;col<dim;++col)
                    next[output*dim+col]=next[output*dim+col]+product(value,matrix[input*dim+col]);
            }
        }
        matrix=std::move(next);
    }
    return Gate(targets,std::move(matrix),policy);
}
Gate pauli_rotation(const optimization::Policy& policy,const std::vector<Integer>& q, const Real& angle, char first, char second) {
    const optimization::NumberProduct product(policy);
    auto pauli=[&](char kind) { return kind=='x' ? Gate::x(0,policy) : kind=='y' ? Gate::y(0,policy) : Gate::z(0,policy); };
    auto a=pauli(first), b=pauli(second);
    Number c(Real(cos(angle/2))), s(Complex{0,Real(-sin(angle/2))});
    std::vector<Number> m(16);
    for(std::size_t r=0;r<4;++r) for(std::size_t col=0;col<4;++col)
        m[r*4+col]=product(Number(r==col?1:0),c)+product(product(s,a.matrix()[(r&1)*2+(col&1)]),b.matrix()[(r>>1)*2+(col>>1)]);
    return Gate(q,std::move(m),policy);
}
}
const std::vector<GateSignature>& GateLibrary::catalog() {
    static const std::vector<GateSignature> gates{
        {"id",1,0},{"u0",1,1},{"u",1,3},{"u1",1,1},{"u2",1,2},{"u3",1,3},
        {"p",1,1},{"x",1,0},{"y",1,0},{"z",1,0},{"h",1,0},{"s",1,0},{"sdg",1,0},
        {"t",1,0},{"tdg",1,0},{"sx",1,0},{"sxdg",1,0},{"rx",1,1},{"ry",1,1},{"rz",1,1},{"r",1,2},
        {"cx",2,0},{"cy",2,0},{"cz",2,0},{"ch",2,0},{"cp",2,1},{"cu1",2,1},
        {"cu3",2,3},{"cu",2,4},{"crx",2,1},{"cry",2,1},{"crz",2,1},{"csx",2,0},
        {"swap",2,0},{"iswap",2,0},{"dcx",2,0},{"ecr",2,0},
        {"rxx",2,1},{"ryy",2,1},{"rzz",2,1},{"rzx",2,1},{"xx_plus_yy",2,2},{"xx_minus_yy",2,2},
        {"ccx",3,0},{"ccz",3,0},{"cswap",3,0},{"rccx",3,0},{"rc3x",4,0},
        {"c3x",4,0},{"c3sqrtx",4,0},{"c4x",5,0},{"cs",2,0},{"csdg",2,0}};
    return gates;
}
Gate GateLibrary::make(std::string_view name, std::vector<Integer> q, std::vector<Real> p, optimization::Policy policy) {
    const optimization::NumberProduct product(policy);
    if(name=="CX") name="cx";
    if(name=="phase") name="p";
    if(name=="cphase") name="cp";
    std::set<Integer> unique;
    for(const auto& target:q) if(target<0 || !unique.insert(target).second) throw std::invalid_argument("invalid or repeated gate target");
    for(const auto& angle:p) (void)Number(angle);
    using Key=std::tuple<std::string,std::vector<Real>,bool>;
    thread_local optimization::LocalGateCache<Key,Gate,256,optimization::GateCacheEviction::fifo> cache;
    Key key{std::string(name),p,policy.enabled("0028")};
    auto gate=cache.get(key,policy.enabled("0011"),[&] {
        std::vector<Integer> canonical;for(std::size_t i=0;i<q.size();++i) canonical.emplace_back(i);
        return make_uncached(name,std::move(canonical),std::move(p),policy);
    });
    if(q.size()!=gate.targets_.size())throw std::invalid_argument("gate argument count mismatch");
    gate.targets_=std::move(q);return gate;
}
Gate GateLibrary::make_uncached(std::string_view name, std::vector<Integer> q, std::vector<Real> p, optimization::Policy policy) {
    const optimization::NumberProduct product(policy);
    if(name=="csxdg") {
        if(q.size()!=2 || !p.empty()) throw std::invalid_argument("gate argument count mismatch");
        return Gate::controlled(q[0],make("sxdg",{q[1]},{},policy),policy);
    }
    if(name=="CX") name="cx";
    if(name=="phase") name="p";
    if(name=="cphase") name="cp";
    const bool builtin_u=name=="U", global=name=="gphase";
    const auto& gates=catalog();
    auto it=std::find_if(gates.begin(),gates.end(),[&](const auto& g){return g.name==name;});
    if(it==gates.end() && !builtin_u && !global) throw std::invalid_argument("unknown gate name");
    Integer nq=builtin_u ? 1 : global ? 0 : it->qubits;
    Integer np=builtin_u ? 3 : global ? 1 : it->parameters;
    if(Integer(q.size())!=nq || Integer(p.size())!=np) throw std::invalid_argument("gate argument count mismatch");
    for(const auto& angle:p) (void)Number(angle);
    const Real pi=optimization::LocalGateConstant<Real>::get(policy.enabled("0011"),[]{return Real(acos(Real(-1)));});
    if(global) return Gate({}, {cis(policy,p[0])},policy);
    if(builtin_u) return scaled(policy,u3(policy,q[0],p[0],p[1],p[2]),cis(policy,p[0]/2));
    if(name=="id" || name=="u0") return Gate({q[0]},{1,0,0,1},policy);
    if(name=="x") return Gate::x(q[0],policy);
    if(name=="y") return Gate::y(q[0],policy);
    if(name=="z") return Gate::z(q[0],policy);
    if(name=="h") return Gate::h(q[0],policy);
    if(name=="u" || name=="u3") return u3(policy,q[0],p[0],p[1],p[2]);
    if(name=="u2") return u3(policy,q[0],pi/2,p[0],p[1]);
    if(name=="u1" || name=="p") return Gate::phase(q[0],p[0],policy);
    if(name=="s" || name=="sdg") return Gate({q[0]},{1,0,0,Complex{0,name=="s" ? Real(1) : Real(-1)}},policy);
    if(name=="t" || name=="tdg") return Gate::phase(q[0],SymbolicReal::pi()*SymbolicReal::rational(name=="t" ? Rational(1)/4 : Rational(-1)/4),policy);
    if(name=="sx" || name=="sxdg") {
        const Real half = 0.5f, sign=name=="sx" ? Real(1) : Real(-1);
        return Gate({q[0]},{Complex{half,half*sign},Complex{half,-half*sign},Complex{half,-half*sign},Complex{half,half*sign}},policy);
    }
    if(name=="rx") { Number c(Real(cos(p[0]/2))), s(Complex{0,Real(-sin(p[0]/2))}); return Gate(q,{c,s,s,c},policy); }
    if(name=="ry") { Number c(Real(cos(p[0]/2))), s(Real(sin(p[0]/2))); return Gate(q,{c,-s,s,c},policy); }
    if(name=="rz") return Gate(q,{cis(policy,-p[0]/2),0,0,cis(policy,p[0]/2)},policy);
    if(name=="r") {
        Number c(Real(cos(p[0]/2))), s(Complex{0,Real(-sin(p[0]/2))});
        return Gate(q,{c,product(s,cis(policy,-p[1])),product(s,cis(policy,p[1])),c},policy);
    }
    if(name=="swap") return Gate::swap(q[0],q[1],policy);
    if(name=="iswap") return Gate(q,{1,0,0,0,0,0,Complex{0,1},0,0,Complex{0,1},0,0,0,0,0,1},policy);
    if(name=="dcx") return sequence(policy,q,{Gate::cx(q[0],q[1],policy),Gate::cx(q[1],q[0],policy)});
    if(name=="ecr") {
        Number s(Real(1/sqrt(Real(2)))), i(Complex{0,1});
        return Gate(q,{0,s,0,product(i,s),s,0,product(-i,s),0,0,product(i,s),0,s,product(-i,s),0,s,0},policy);
    }
    if(name=="rxx") return pauli_rotation(policy,q,p[0],'x','x');
    if(name=="ryy") return pauli_rotation(policy,q,p[0],'y','y');
    if(name=="rzz") return pauli_rotation(policy,q,p[0],'z','z');
    if(name=="rzx") return pauli_rotation(policy,q,p[0],'z','x');
    if(name=="xx_plus_yy" || name=="xx_minus_yy") {
        std::vector<Number> m(16); for(std::size_t j=0;j<4;++j)m[j*4+j]=1;
        std::size_t a=name=="xx_plus_yy"?1:0, b=name=="xx_plus_yy"?2:3;
        Number c(Real(cos(p[0]/2))), s(Complex{0,Real(-sin(p[0]/2))});
        m[a*4+a]=c; m[b*4+b]=c; m[a*4+b]=product(s,cis(policy,-p[1])); m[b*4+a]=product(s,cis(policy,p[1]));
        return Gate(q,std::move(m),policy);
    }
    if(name=="cu" || name=="cu3") {
        auto base=u3(policy,q[1],p[0],p[1],p[2]);
        if(name=="cu") base=scaled(policy,base,cis(policy,p[3]));
        return Gate::controlled(q[0],base,policy);
    }
    if(name=="ccx" || name=="ccz" || name=="c3x" || name=="c4x" || name=="c3sqrtx") {
        auto base=make(name=="ccz"?"z":name=="c3sqrtx"?"sx":"x",{q.back()},{},policy);
        for(std::size_t i=q.size()-1;i>0;--i) base=Gate::controlled(q[i-1],base,policy);
        return base;
    }
    if(name=="cswap") return Gate::controlled(q[0],Gate::swap(q[1],q[2],policy),policy);
    if(name=="rccx" || name=="rc3x") {
        const auto target=q.back();
        auto h=Gate::h(target,policy), t=make("t",{target},{},policy), tdg=t.adjoint(policy);
        if(name=="rccx") return sequence(policy,q,{h,t,Gate::cx(q[1],target,policy),tdg,Gate::cx(q[0],target,policy),t,Gate::cx(q[1],target,policy),tdg,h});
        return sequence(policy,q,{h,t,Gate::cx(q[2],target,policy),tdg,h,Gate::cx(q[0],target,policy),t,Gate::cx(q[1],target,policy),tdg,
            Gate::cx(q[0],target,policy),t,Gate::cx(q[1],target,policy),tdg,h,t,Gate::cx(q[2],target,policy),tdg,h});
    }
    // Remaining entries are controlled forms; aliases preserve their base phase.
    auto base_name=name.substr(1);
    if(name=="cu1") base_name="p";
    return Gate::controlled(q[0],make(base_name,{q[1]},std::move(p),policy),policy);
}
QuantumOperation GateLibrary::deferred(std::string_view name,std::vector<Integer> q,std::vector<Real> p, optimization::Policy policy) {
    if(name=="mcx" || name=="mcz" || name=="mcp") {
        if(q.empty() || p.size()!=(name=="mcp"?1u:0u))throw std::invalid_argument("multi-control argument count mismatch");
        const auto target=q.back();q.pop_back();
        auto kernel=name=="mcx"?Gate::x(target,policy):name=="mcz"?Gate::z(target,policy):Gate::phase(target,p[0],policy);
        return ControlledGate(std::move(q),std::move(kernel));
    }
    std::optional<Gate> matrix;
    if(policy.enabled("0173") && optimization::DeferredGateValidation::phase(name)) validate_deferred(name,q,p);
    else matrix=make(name,q,p,policy);
    if(name=="gphase") return PhasePolynomial{{{0,p[0]}}};
    if(name=="rz") return PhasePolynomial{{{detail::bit(q[0]),Real(-p[0]/2)}}};
    if(name=="rzz") return PhasePolynomial{{{detail::bit(q[0])|detail::bit(q[1]),Real(-p[0]/2)}}};
    if(name=="p" || name=="u1" || name=="phase")
        return PhasePolynomial{{{0,Real(p[0]/2)},{detail::bit(q[0]),Real(-p[0]/2)}}};
    if(name=="cp" || name=="cu1" || name=="cphase") {
        Integer a=detail::bit(q[0]),b=detail::bit(q[1]);
        Real angle=p[0]/4;
        return PhasePolynomial{{{0,angle},{a,Real(-angle)},{b,Real(-angle)},{a|b,angle}}};
    }
    if(name=="crz") {
        Integer a=detail::bit(q[0]),b=detail::bit(q[1]);
        return PhasePolynomial{{{b,Real(-p[0]/4)},{a|b,Real(p[0]/4)}}};
    }
    return *matrix;
}
} // namespace carrier

namespace carrier { void GateLibrary::validate_deferred(std::string_view name,const std::vector<Integer>& q,const std::vector<Real>& p){optimization::DeferredGateValidation::validate(name,q,p);} }
