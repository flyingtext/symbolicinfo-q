#include "carrier/contraction/deferred/middle/lifting/gauss_phase.hpp"
#include "carrier/common/execution/run_telemetry.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <bit>
#include <stdexcept>

namespace carrier {
namespace {
using Bits=std::pair<Integer,bool>;
bool bit(const Integer& value,std::size_t q) {return boost::multiprecision::bit_test(value,q);}
std::size_t weight(Integer mask) {
    std::size_t count=0;
    for(;mask!=0;mask&=mask-1)++count;
    return count;
}
Integer flag(std::size_t q) {return Integer(1)<<q;}

class Equations {
public:
    explicit Equations(std::size_t width):rows_(width) {}
    bool add(Integer mask,bool value) {
        while(mask!=0) {
            auto& row=rows_[boost::multiprecision::lsb(mask)];
            if(row.first==0) {row={std::move(mask),value};return true;}
            mask^=row.first;
            value^=row.second;
        }
        return !value;
    }
    std::pair<std::size_t,std::vector<Bits>> substitution() const {
        std::vector<Bits> result(rows_.size());
        std::size_t free=0;
        for(std::size_t i=rows_.size();i-->0;) {
            if(rows_[i].first==0) {result[i]={flag(free++),false};continue;}
            result[i].second=rows_[i].second;
            for(Integer rest=rows_[i].first^flag(i);rest!=0;rest&=rest-1) {
                const auto& term=result[boost::multiprecision::lsb(rest)];
                result[i].first^=term.first;
                result[i].second^=term.second;
            }
        }
        return {free,std::move(result)};
    }
private:
    std::vector<Bits> rows_;
};

Bits substitute(Integer mask,const std::vector<Bits>& substitution,std::size_t first=0) {
    Bits result{};
    for(;mask!=0;mask&=mask-1) {
        const auto& entry=substitution[first+boost::multiprecision::lsb(mask)];
        result.first^=entry.first;
        result.second^=entry.second;
    }
    return result;
}
void insert_form(GaussQuadratic& target,const GaussQuadratic& source,
    const std::vector<Bits>& substitution,std::size_t first,bool conjugate=false) {
    target.constant=(target.constant+(conjugate?4-source.constant:source.constant))&3;
    for(std::size_t i=0;i<source.linear.size();++i) {
        const auto& [a,offset_a]=substitution[first+i];
        target.parity(a,conjugate?4-source.linear[i]:source.linear[i],offset_a);
        for(Integer edges=source.edges[i]>>(i+1);edges!=0;edges&=edges-1) {
            const auto& [b,offset_b]=substitution[first+i+1+boost::multiprecision::lsb(edges)];
            target.product(a,b,offset_a,offset_b);
        }
    }
}

Complex product(Complex a,Complex b) {
    return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};
}
Complex omega(unsigned phase) {
    // Exact axes avoid trigonometric residues at the Clifford roots.
    static const Real h=Real(1)/sqrt(Real(2));
    const std::array<Complex,8> roots{{{1,0},{h,h},{0,1},{-h,h},{-1,0},{-h,-h},{0,-1},{h,-h}}};
    return roots[phase&7];
}
Real scale(Real x,int exponent) {using std::ldexp;return Real(ldexp(x,exponent));}
struct Sum {
    Complex value{};
    int exponent=0;
    void add(Complex coefficient,GaussValue g,int normalization,bool real_only=false,bool double_real=false) {
        if(g.zero) return;
        int power=g.sqrt2_exponent-normalization;
        coefficient=product(coefficient,omega(g.phase8));
        if(power%2!=0) {--power;coefficient.real*=sqrt(Real(2));coefficient.imag*=sqrt(Real(2));}
        power/=2;
        if(double_real) coefficient.real*=2;
        if(real_only) coefficient.imag=0;
        if(value.real==0 && value.imag==0) exponent=power;
        if(power>exponent) {
            value={scale(value.real,exponent-power),scale(value.imag,exponent-power)};
            exponent=power;
        }
        value.real+=scale(coefficient.real,power-exponent);
        value.imag+=scale(coefficient.imag,power-exponent);
    }
};

using FrameOp=std::array<std::size_t,3>;
void transform(const FrameOp& op,std::vector<Integer>& rows,Integer& offsets) {
    const auto [kind,a,b]=op;
    if(kind==1) offsets^=flag(a);
    if(kind==2 && bit(offsets,a)) offsets^=flag(b);
    if(kind==2) rows[b]^=rows[a];
    if(kind==3) {
        std::swap(rows[a],rows[b]);
        if(bit(offsets,a)!=bit(offsets,b)) offsets^=flag(a)|flag(b);
    }
}
Integer transform(const FrameOp& op,Integer value) {
    const auto [kind,a,b]=op;
    if(kind==1) value^=flag(a);
    if(kind==2 && bit(value,a)) value^=flag(b);
    if(kind==3 && bit(value,a)!=bit(value,b)) value^=flag(a)|flag(b);
    return value;
}
std::optional<unsigned> clifford_angle(const SymbolicReal& angle) {
    if(angle.zero())return 0;
    const auto& terms=angle.terms();
    if(terms.size()!=1 || terms.begin()->first!=SymbolicReal::Monomial{1,1})return {};
    const Rational quarters=terms.begin()->second*4;
    if(denominator(quarters)!=1)return {};
    return ((numerator(quarters)%8+8)%8).convert_to<unsigned>();
}

void record(std::string_view query,std::size_t rank,std::size_t terms,
    bool adopted,std::string_view reason) {
    RunTelemetry::gauss_decision(query,rank,terms,adopted,reason);
}
} // namespace

bool GaussPhasePlan::has_boundaries(const QuantumCircuit& circuit,optimization::Policy policy) {
    if(!policy.enabled("0187") || !policy.enabled("0101") || circuit.initial_state())return false;
    const auto& operations=circuit.operations();
    if(operations.empty())return false;
    const auto h=Gate::h(0,policy).matrix();
    const auto eligible=[&](auto first,auto last) {
        for(;first!=last;++first) {
            const auto* gate=std::get_if<Gate>(&*first);
            if(!gate)return false;
            if(gate->targets().size()==1 && gate->matrix()==h)return true;
            if(!gate->monomial())return false;
        }
        return false;
    };
    return eligible(operations.begin(),operations.end()) && eligible(operations.rbegin(),operations.rend());
}

std::shared_ptr<const GaussPhasePlan> GaussPhasePlan::compile(const QuantumCircuit& input,
    optimization::Policy policy,Use use,bool compare_cost) {
    const std::string_view query=use==Use::amplitude?"amplitude":"marginal";
    auto plan=std::shared_ptr<GaussPhasePlan>(new GaussPhasePlan);
    auto reject=[&](std::string_view why) -> std::shared_ptr<const GaussPhasePlan> {
        record(query,plan->rank_,plan->terms_,false,why);return {};
    };
    if(!policy.enabled("0187")) return reject("disabled");
    if(!policy.enabled("0101")) return reject("phase_recognition_disabled");
    const auto& circuit=input.layer_source();
    if(circuit.initial_state() || circuit.qubits()<1 || circuit.qubits()>4096) return reject("input_or_width");
    const auto width=detail::index(circuit.qubits());
    const auto& ops=circuit.operations();
    const auto h=Gate::h(0,policy).matrix(),x=Gate::x(0,policy).matrix(),
        cx=Gate::cx(0,1,policy).matrix(),swap=Gate::swap(0,1,policy).matrix();
    auto frame=[&](const QuantumOperation& op) -> std::optional<FrameOp> {
        const auto* gate=std::get_if<Gate>(&op);if(!gate)return {};
        const auto& q=gate->targets();
        if(q.size()==1 && gate->matrix()==x) return FrameOp{1,detail::index(q[0]),0};
        if(q.size()==2 && gate->matrix()==cx) return FrameOp{2,detail::index(q[0]),detail::index(q[1])};
        if(q.size()==2 && gate->matrix()==swap) return FrameOp{3,detail::index(q[0]),detail::index(q[1])};
        return {};
    };
    auto hadamard=[&](const QuantumOperation& op) -> std::optional<std::size_t> {
        if(const auto* gate=std::get_if<Gate>(&op);gate && gate->targets().size()==1 && gate->matrix()==h)
            return detail::index(gate->targets()[0]);
        return {};
    };
    std::size_t begin=0,end=ops.size();
    Integer basis=circuit.basis();
    for(;begin<end;++begin) {
        const auto prefix=frame(ops[begin]);if(!prefix)break;
        basis=transform(*prefix,std::move(basis));
    }
    for(;begin<end;--end) {
        const auto suffix=frame(ops[end-1]);if(!suffix)break;
        plan->suffix_.push_back(*suffix);
    }
    plan->rows_.resize(width);
    plan->offsets_=basis;
    Integer initial_sign=0;
    std::size_t n=0;
    for(;begin<end;++begin) {
        const auto q=hadamard(ops[begin]);if(!q)break;
        if(plan->rows_[*q]!=0)return reject("repeated_input_h");
        plan->rows_[*q]=flag(n);
        if(bit(basis,*q))initial_sign|=flag(n);
        boost::multiprecision::bit_unset(plan->offsets_,*q);
        ++n;
    }
    for(;begin<end;--end) {
        const auto q=hadamard(ops[end-1]);if(!q)break;
        if(bit(plan->post_h_,*q))return reject("repeated_output_h");
        boost::multiprecision::bit_set(plan->post_h_,*q);
    }
    if(begin==end || n==0 || plan->post_h_==0)return reject("phase_shape");
    plan->quadratic_=GaussQuadratic(n);
    plan->quadratic_.parity(initial_sign,2);

    struct Angle {Real numerical=0;SymbolicReal exact;};
    std::map<Integer,Angle> angles;
    const auto fraction=[](const Rational& value){return SymbolicReal::pi()*SymbolicReal::rational(value);};
    auto mapped=[&](Integer mask) {
        Integer result=0;
        for(;mask!=0;mask&=mask-1)result^=plan->rows_[boost::multiprecision::lsb(mask)];
        return result;
    };
    auto add_exact=[&](const Integer& mask,SymbolicReal angle) {
        auto& target=angles[mapped(mask)].exact;
        target=target+(gauss_parity(mask&plan->offsets_)?-angle:angle);
    };
    const auto z=Gate::z(0,policy).matrix();
    const std::vector<Number> s{1,0,0,Complex{0,1}},sdg{1,0,0,Complex{0,-1}};
    const auto cz=GateLibrary::make("cz",{0,1},{},policy).matrix();
    for(;begin<end;++begin) {
        const auto& op=ops[begin];
        if(const auto affine=frame(op)) {transform(*affine,plan->rows_,plan->offsets_);continue;}
        if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            for(const auto& [mask,a]:phase->angles)angles[mapped(mask)].numerical+=gauss_parity(mask&plan->offsets_)?-a:a;
            for(const auto& [mask,a]:phase->exact_angles)add_exact(mask,a);
            continue;
        }
        const auto* gate=std::get_if<Gate>(&op);
        if(!gate || !gate->diagonal()) return reject("phase_shape");
        const auto& q=gate->targets();
        if(q.size()==1) {
            const auto& m=gate->matrix();
            SymbolicReal angle;
            if(gate->symbolic_phase())angle=*gate->symbolic_phase();
            else if(m==z)angle=fraction(1);
            else if(m==s)angle=fraction(Rational(1)/2);
            else if(m==sdg)angle=fraction(Rational(-1)/2);
            else return reject("diagonal_provenance");
            const auto half=angle*SymbolicReal::rational(Rational(1)/2);
            add_exact(0,half);add_exact(flag(detail::index(q[0])),-half);
        } else if(q.size()==2 && gate->matrix()==cz) {
            // CZ=(-1)^(a*b) is already quadratic on affine wire labels.
            const auto a=detail::index(q[0]),b=detail::index(q[1]);
            plan->quadratic_.product(plan->rows_[a],plan->rows_[b],bit(plan->offsets_,a),bit(plan->offsets_,b));
        } else return reject("diagonal_provenance");
    }

    std::vector<Integer> pivots(n),basis_masks;
    std::vector<std::size_t> pivot_coordinates(n);
    std::vector<std::pair<std::size_t,Complex>> nonclifford;
    unsigned global_phase=0;
    for(const auto& [mask,angle]:angles) {
        if(angle.numerical==0) if(auto quarter=clifford_angle(angle.exact)) {
            global_phase=(global_phase+*quarter)&7;
            plan->quadratic_.parity(mask,(4-(*quarter&3))&3);
            continue;
        }
        const auto contribution=product(angle.exact.cis(policy),{Real(cos(angle.numerical)),Real(sin(angle.numerical))});
        ++plan->terms_;
        if(mask==0) {plan->global_=product(plan->global_,contribution);continue;}
        Integer remaining=mask;
        std::size_t coordinates=0;
        while(remaining!=0) {
            const auto pivot=boost::multiprecision::msb(remaining);
            if(pivots[pivot]==0) {
                pivots[pivot]=remaining;
                pivot_coordinates[pivot]=basis_masks.size();
                basis_masks.push_back(remaining);
                remaining=0;
            } else remaining^=pivots[pivot];
            if(pivot_coordinates[pivot]<16)coordinates^=std::size_t(1)<<pivot_coordinates[pivot];
        }
        if(basis_masks.size()<=16)nonclifford.emplace_back(coordinates,contribution);
    }
    plan->rank_=basis_masks.size();
    if(plan->rank_>16)return reject("rank_budget");
    const auto entries=std::size_t(1)<<plan->rank_;
    const auto f=weight(plan->post_h_);
    const Integer estimated=Integer(plan->terms_)*entries+Integer(entries)*n*n*n;
    const Integer dense=(Integer(1)<<std::max(n,std::size_t(f)))*std::max<std::size_t>(n,1);
    if(compare_cost && estimated>=dense) return reject("cost");
    if(use==Use::probability && entries>256) return reject("pair_budget");

    plan->global_=product(plan->global_,omega(global_phase));
    plan->characters_.resize(entries);
    plan->coefficients_.resize(entries);
    plan->coefficients_[0]={1,0};
    for(std::size_t i=1;i<entries;++i)
        plan->characters_[i]=plan->characters_[i&(i-1)]^basis_masks[std::countr_zero(i)];
    for(const auto& [coordinate,rotation]:nonclifford) {
        // Each XOR pair updates in place; no term-subset enumeration.
        for(std::size_t a=0;a<entries;++a) {
            const auto b=a^coordinate;if(a>=b)continue;
            const auto left=plan->coefficients_[a],right=plan->coefficients_[b];
            plan->coefficients_[a]={Real(left.real*rotation.real-right.imag*rotation.imag),Real(left.imag*rotation.real+right.real*rotation.imag)};
            plan->coefficients_[b]={Real(right.real*rotation.real-left.imag*rotation.imag),Real(right.imag*rotation.real+left.real*rotation.imag)};
        }
    }
    if(!plan->suffix_.empty()) {
        for(std::size_t i=0;i<width;++i)plan->output_rows_.push_back(flag(i));
        for(auto it=plan->suffix_.rbegin();it!=plan->suffix_.rend();++it)
            transform(*it,plan->output_rows_,plan->output_offsets_);
    }

    bool identity=n==width && f==width && plan->offsets_==0 && plan->suffix_.empty();
    for(std::size_t i=0;identity && i<width;++i)identity=plan->rows_[i]==flag(i);
    if(use==Use::probability && identity && plan->rank_==0) {
        // On the radical of the polar form, q(v)-q(0) is even and linear.
        // Fourier support is the affine set 2*y.v=q(v)-q(0), with uniform mass.
        Equations radical(n);
        for(std::size_t i=0;i<n;++i)
            radical.add(plan->quadratic_.edges[i]^((plan->quadratic_.linear[i]&1)?flag(i):Integer(0)),false);
        auto [free,substitution]=radical.substitution();
        std::vector<Integer> vectors(free);
        for(std::size_t i=0;i<n;++i)
            for(Integer scan=substitution[i].first;scan!=0;scan&=scan-1)
                vectors[boost::multiprecision::lsb(scan)]|=flag(i);
        plan->support_.emplace(n);
        for(auto v:vectors) {
            bool rhs=((plan->quadratic_.value(v)+4-plan->quadratic_.constant)&3)==2;
            while(v!=0) {
                auto& row=(*plan->support_)[boost::multiprecision::lsb(v)];
                if(row.first==0) {row={std::move(v),rhs};break;}
                v^=row.first;rhs^=row.second;
            }
        }
        for(std::size_t i=0;i<n;++i)if((*plan->support_)[i].first!=0)plan->check_pivots_.push_back(i);
    }
    record(query,plan->rank_,plan->terms_,true,"cost");
    return plan;
}

Number GaussPhasePlan::amplitude(const Integer& requested) const {
    RunTelemetry::cpu_contraction();
    RunTelemetry::gauss_query("amplitude",0);
    Integer key=requested;
    for(const auto& op:suffix_)key=transform(op,std::move(key));
    const auto n=quadratic_.linear.size();
    Equations equations(n);
    Integer sign=0;
    for(std::size_t i=0;i<rows_.size();++i) {
        if(bit(post_h_,i)) {if(bit(key,i))sign^=rows_[i];}
        else if(!equations.add(rows_[i],bit(key^offsets_,i))) return Number(0);
    }
    const auto [free,substitution]=equations.substitution();
    GaussQuadratic q(free);
    insert_form(q,quadratic_,substitution,0);
    const auto [s,offset]=substitute(sign,substitution);
    q.parity(s,2,offset ^ gauss_parity(key&post_h_&offsets_));
    Sum sum;
    std::size_t count=0;
    const int normalization=int(n+weight(post_h_));
    for(std::size_t i=0;i<coefficients_.size();++i) {
        const auto coefficient=coefficients_[i];if(coefficient.real==0 && coefficient.imag==0)continue;
        auto shifted=q;
        const auto [mask,flip]=substitute(characters_[i],substitution);
        shifted.parity(mask,2,flip);
        sum.add(coefficient,shifted.sum(),normalization);
        ++count;
    }
    RunTelemetry::gauss_query("amplitude",count);
    const auto result=product(sum.value,global_);
    return Complex{scale(result.real,sum.exponent),scale(result.imag,sum.exponent)};
}

GaussPhasePlan::ScaledMass GaussPhasePlan::clifford_mass(const Integer& mask,const Integer& pattern) const {
    std::size_t constrained=0;
    const auto measured=weight(mask);
    const Integer unmeasured=((Integer(1)<<rows_.size())-1)^mask;
    // Prefixes use the already triangular radical checks.
    if((unmeasured&(unmeasured+1))==0) {
        const auto first=unmeasured==0?0:boost::multiprecision::msb(unmeasured)+1;
        for(std::size_t i=first;i<support_->size();++i) {
            const auto& [row,rhs]=(*support_)[i];if(row==0)continue;
            if(gauss_parity(row&pattern)!=rhs)return {};
            ++constrained;
        }
    } else {
        std::vector<Bits> eliminated(rows_.size());
        for(const auto& [row,rhs]:*support_) {
            Integer remaining=row&unmeasured;
            if(row==0)continue;
            bool value=rhs^gauss_parity(row&pattern);
            bool inserted=false;
            while(remaining!=0) {
                auto& pivot=eliminated[boost::multiprecision::lsb(remaining)];
                if(pivot.first==0) {pivot={std::move(remaining),value};inserted=true;break;}
                remaining^=pivot.first;value^=pivot.second;
            }
            if(inserted)continue;
            if(value)return {};
            ++constrained;
        }
    }
    return {Real(1),int(constrained)-int(measured)};
}

GaussPhasePlan::ScaledMass GaussPhasePlan::mass(const Integer& requested_mask,const Integer& requested_pattern,std::string_view query) const {
    RunTelemetry::cpu_contraction();
    RunTelemetry::gauss_query(query,0);
    const Integer register_mask=(Integer(1)<<rows_.size())-1;
    if((requested_mask&requested_pattern&~register_mask)!=0)return {};
    const Integer mask=requested_mask&register_mask,pattern=requested_pattern&mask;
    if(mask==0)return {Real(1),0};
    if(support_)return clifford_mass(mask,pattern);
    const auto n=quadratic_.linear.size();
    const auto f=weight(post_h_);
    const bool general=!suffix_.empty();
    Equations equations(2*n+(general?f:0));
    std::vector<Integer> measured_rows(rows_.size());
    Integer observed_offsets=0,sign=0;
    int normalization=2*int(n+f);
    std::vector<std::pair<Integer,Integer>> products;
    std::size_t y=2*n;
    for(std::size_t i=0;i<rows_.size();++i) {
        const auto& row=rows_[i];
        const Integer difference=row^(row<<n);
        const bool hadamard=bit(post_h_,i);
        if(!hadamard) {
            if(!equations.add(difference,false))return {};
            if(general) {
                measured_rows[i]=row;
                if(bit(offsets_,i))observed_offsets|=flag(i);
            } else if(bit(mask,i) && !equations.add(row,bit(pattern^offsets_,i))) return {};
        } else if(general) {
            measured_rows[i]=flag(y++);
            products.emplace_back(measured_rows[i],difference);
        } else if(bit(mask,i)) {
            if(bit(pattern,i))sign^=difference;
        } else {
            if(!equations.add(difference,false))return {};
            normalization-=2;
        }
    }
    if(general) for(Integer scan=mask;scan!=0;scan&=scan-1) {
        const auto i=boost::multiprecision::lsb(scan);
        Integer observation=0;
        for(Integer source=output_rows_[i];source!=0;source&=source-1)
            observation^=measured_rows[boost::multiprecision::lsb(source)];
        if(!equations.add(observation,bit(pattern^output_offsets_,i)^gauss_parity(output_rows_[i]&observed_offsets)))return {};
    }
    const auto [free,substitution]=equations.substitution();
    GaussQuadratic q(free);
    insert_form(q,quadratic_,substitution,0);
    insert_form(q,quadratic_,substitution,n,true);
    const auto [shift,offset]=substitute(sign,substitution);
    q.parity(shift,2,offset);
    for(const auto& [a,b]:products) {
        const auto [ma,oa]=substitute(a,substitution);
        const auto [mb,ob]=substitute(b,substitution);
        q.product(ma,mb,oa,ob);
    }
    // The affine diagonal trace uses only parity and Boolean products;
    // the representation enforces even cross terms after substitution.
    for(std::size_t i=0;i<free;++i)assert(!bit(q.edges[i],i));
    std::vector<std::pair<Bits,Bits>> mapped;
    for(const auto& character:characters_)
        mapped.emplace_back(substitute(character,substitution),substitute(character,substitution,n));
    Sum sum;
    std::size_t count=0;
    for(std::size_t i=0;i<coefficients_.size();++i) {
        const auto a=coefficients_[i];if(a.real==0 && a.imag==0)continue;
        for(std::size_t j=i;j<coefficients_.size();++j) {
            const auto b=coefficients_[j];if(b.real==0 && b.imag==0)continue;
            auto shifted=q;
            shifted.parity(mapped[i].first.first^mapped[j].second.first,2,
                           mapped[i].first.second^mapped[j].second.second);
            sum.add(product(a,{b.real,-b.imag}),shifted.sum(),normalization,i!=j,i!=j);
            ++count;
        }
    }
    RunTelemetry::gauss_query(query,count,static_cast<long double>(abs(sum.value.imag)));
    if(sum.value.real<0)throw std::domain_error("negative Gauss marginal mass");
    return {sum.value.real,sum.exponent};
}

Real GaussPhasePlan::marginal(const Integer& mask,const Integer& pattern) const {
    const auto scaled=mass(mask,pattern,"marginal");
    return scale(scaled.value,scaled.exponent);
}
std::array<Real,2> GaussPhasePlan::sampling_split(const Integer& mask,const Integer& pattern,std::size_t bit_index) const {
    const Integer next=flag(bit_index),fixed=mask|next;
    if(support_ && mask==(((Integer(1)<<rows_.size())-1)^(flag(bit_index+1)-1))) {
        // The sampler fixes a descending prefix, so only the new pivot can
        // constrain the next bit. Return weights with the shared scale omitted.
        const auto& [check,rhs]=(*support_)[bit_index];
        RunTelemetry::cpu_contraction();
        RunTelemetry::gauss_query("sampling_split",0);
        for(auto i:check_pivots_) if(i>bit_index) {
            const auto& [prior,expected]=(*support_)[i];
            if(gauss_parity(prior&pattern)!=expected)return {};
        }
        if(check==0)return {Real(1),Real(1)};
        return gauss_parity(check&pattern)==rhs?std::array<Real,2>{1,0}:std::array<Real,2>{0,1};
    }
    const auto low=mass(fixed,pattern&~next,"sampling_split"),high=mass(fixed,pattern|next,"sampling_split");
    const int common=low.value==0?high.exponent:high.value==0?low.exponent:std::max(low.exponent,high.exponent);
    return {scale(low.value,low.exponent-common),scale(high.value,high.exponent-common)};
}
} // namespace carrier
