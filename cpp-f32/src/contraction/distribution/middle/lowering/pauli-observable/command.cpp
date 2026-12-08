#include "carrier/contraction/distribution/front/observable_front.hpp"
#include "contraction/distribution/middle/lowering/pauli-observable/command.hpp"
namespace carrier::observable {
std::optional<Plan> lower(const QuantumCircuit& input) {
    const auto& circuit=input.layer_source();
    if(circuit.initial_state() || circuit.operations().size()>4096 || circuit.qubits()>4096) return {};
    if(!ObservableFront::eligible(circuit.operations()))return {};
    Plan plan;
    const auto n=detail::index(circuit.qubits());
    std::vector<std::array<Number,2>> state(n);
    for(std::size_t q=0;q<n;++q) state[q][boost::multiprecision::bit_test(circuit.basis(),q)?1:0]=1;
    bool prefix=true, real=true;
    for(const auto& op:circuit.operations()) {
        const auto* gate=std::get_if<Gate>(&op);
        if(!gate || gate->targets().empty() || gate->targets().size()>2) return {};
        for(const auto& v:gate->matrix()) real &= v.complex().imag==0;
        if(prefix && gate->targets().size()==1) {
            auto& s=state[detail::index(gate->targets()[0])];
            const auto& m=gate->matrix();
            s={m[0]*s[0]+m[1]*s[1],m[2]*s[0]+m[3]*s[1]};
        } else {
            if(prefix) {
                bool boundary_real=true;
                for(const auto& s:state)for(const auto& v:s)boundary_real &= v.complex().imag==0;
                plan.real_prefix.push_back(boundary_real);
            }
            prefix=false;
            plan.gates.push_back(*gate);
            plan.real_prefix.push_back(real);
        }
    }
    for(const auto& s:state) {
        const auto u=s[0].complex(),v=s[1].complex();
        const Number a(u.real*u.real+u.imag*u.imag),b(v.real*v.real+v.imag*v.imag);
        const auto cross=conjugate(s[0])*s[1];
        const auto norm=a+b;
        if(norm.is_zero())return {};
        plan.product.push_back({Number(1),Number(2)*Number(cross.complex().real)/norm,
            Number(2)*Number(cross.complex().imag)/norm,(a-b)/norm});
    }
    return plan;
}
}

namespace carrier::observable {
std::optional<std::vector<Step>> lower_steps(std::span<const QuantumOperation> ops,optimization::Policy policy) {
    if(!ObservableFront::eligible(ops))return {};
    std::vector<Step> result;
    for(const auto& op:ops) {
        if(const auto* g=std::get_if<Gate>(&op)) {
            if(g->targets().empty() || g->targets().size()>2)return {};
            result.emplace_back(*g);
        } else if(const auto* p=std::get_if<PhasePolynomial>(&op)) {
            // exp(i a Z_mask): conjugation uses cos(2a), sin(2a). Keep exact
            // symbolic angles through cis, including their Clifford identities.
            PhasePolynomial doubled=*p;
            for(auto& [mask,a]:doubled.angles)a=Real(2)*a;
            for(auto& [mask,a]:doubled.exact_angles)a=a+a;
            for(const auto& [mask,c]:doubled.trigonometric_terms(policy))
                if(mask!=0)result.emplace_back(Phase{mask,Number(c.real),Number(c.imag)});
        } else return {};
        if(result.size()>4096)return {};
    }
    return result;
}
}

namespace carrier::observable {
std::optional<PrefixPlan> prefix_plan(const Plan& plan){
    const auto n=plan.product.size();if(!n)return {};
    PrefixPlan result;
    if(n==1 && plan.gates.empty()){result.z.push_back(plan.product[0][3].real());result.readout.push_back(1);return result;}
    for(const auto& state:plan.product){if(!state[2].is_zero())return {};result.z.push_back(state[3].real());}
    if(plan.gates.size()!=2*n-1)return {};
    for(std::size_t q=1;q<n;++q)if(!(plan.gates[q-1]==Gate::cx(Integer(q-1),Integer(q))))return {};
    for(std::size_t q=0;q<n;++q){
        const auto& gate=plan.gates[n-1+q];const auto& m=gate.matrix();
        if(gate.targets()!=std::vector<Integer>{Integer(q)} || m.size()!=4)return {};
        const auto a=m[0].complex(),b=m[1].complex();
        if(a.imag!=0 || b.real!=0 || m[0]!=m[3] || m[1]!=m[2])return {};
        result.readout.push_back(a.real*a.real-b.imag*b.imag);
    }
    return result;
}
}
