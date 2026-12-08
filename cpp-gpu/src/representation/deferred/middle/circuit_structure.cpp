#include "carrier/representation/deferred/middle/circuit_structure.hpp"
#include <bit>
namespace carrier::structure {
Matrix2 multiply(const Matrix2& a,const Matrix2& b) {
    Matrix2 c{};for(std::size_t y=0;y<2;++y)for(std::size_t k=0;k<2;++k)for(std::size_t x=0;x<2;++x)c[2*y+x]=c[2*y+x]+a[2*y+k]*b[2*k+x];return c;
}
Number imaginary_power(unsigned k) {switch(k%4){case 0:return 1;case 1:return Number(Complex{0,1});case 2:return -1;default:return Number(Complex{0,-1});}}
unsigned weight_mod4(Integer m){unsigned n=0;while(m!=0){n=(n+1)%4;m&=m-1;}return n;}
unsigned parity(Integer m){return weight_mod4(std::move(m))%2;}
Clifford clifford(const Gate& g) {
    static const auto x=Gate::x(0).matrix(),y=Gate::y(0).matrix(),z=Gate::z(0).matrix(),h=Gate::h(0).matrix(),cx=Gate::cx(0,1).matrix(),swap=Gate::swap(0,1).matrix();
    const auto& m=g.matrix();
    if(g.targets().size()==1) {
        if(m==x)return Clifford::x;
        if(m==y)return Clifford::y;
        if(m==z)return Clifford::z;
        if(m==h)return Clifford::h;
        if(m==std::vector<Number>{1,0,0,Number(Complex{0,1})})return Clifford::s;
        if(m==std::vector<Number>{1,0,0,Number(Complex{0,-1})})return Clifford::sdg;
    } else if(g.targets().size()==2) {
        if(m==cx)return Clifford::cx;
        if(m==swap)return Clifford::swap;
        bool cz=true;for(std::size_t y=0;y<4;++y)for(std::size_t x=0;x<4;++x)if(!(m[y*4+x]==Number(y==x?(x==3?-1:1):0)))cz=false;
        if(cz)return Clifford::cz;
    }
    return Clifford::none;
}
bool inverse_pair(const Gate& a,const Gate& b) {
    if(a.targets()!=b.targets())return false;
    const auto n=std::size_t(1)<<a.targets().size();
    for(std::size_t y=0;y<n;++y)for(std::size_t x=0;x<n;++x)if(!(a.matrix()[y*n+x]==conjugate(b.matrix()[x*n+y])))return false;
    return true;
}
std::optional<Pauli> pauli(const Gate& g) {
    const auto width=g.targets().size();if(width==0 || width>2)return {};
    const auto n=std::size_t(1)<<width;const auto& m=g.matrix();
    // Exact structural equality; no angle snapping or near-zero truncation.
    for(std::size_t xmask=0;xmask<n;++xmask)for(std::size_t zmask=0;zmask<n;++zmask)if(xmask || zmask) {
        const auto phase=imaginary_power(std::popcount(xmask&zmask));
        Number a,b;bool equal=true;
        if(xmask) {
            const Number diagonal=m[0],off=m[xmask*n];if(off==Number(0))continue;
            for(std::size_t y=0;y<n && equal;++y)for(std::size_t x=0;x<n;++x) {
                const Number expected=y==x?diagonal:y==(x^xmask)?(std::popcount(x&zmask)%2?-off:off):Number(0);
                if(!(m[y*n+x]==expected)){equal=false;break;}
            }
            a=diagonal;b=off*conjugate(phase);
        } else {
            const auto bit=std::countr_zero(zmask);const auto neg=std::size_t(1)<<bit;
            const Number positive=m[0],negative=m[neg*n+neg];if(positive==negative)continue;
            for(std::size_t y=0;y<n && equal;++y)for(std::size_t x=0;x<n;++x) {
                const Number expected=y==x?(std::popcount(x&zmask)%2?negative:positive):Number(0);
                if(!(m[y*n+x]==expected)){equal=false;break;}
            }
            // Structural matching uses original entries. Coefficient arithmetic
            // may round in the backend and must not be used as an equality proof.
            a=(positive+negative)/Number(2);b=(positive-negative)/Number(2);
        }
        if(equal) {
            Pauli result;result.a=a;result.b=b;
            for(std::size_t q=0;q<width;++q){if((xmask>>q)&1)result.x|=Integer(1)<<detail::index(g.targets()[q]);if((zmask>>q)&1)result.z|=Integer(1)<<detail::index(g.targets()[q]);}
            return result;
        }
    }
    return {};
}
bool commutes(const Pauli& a,const Pauli& b){return parity((a.x&b.z)^(a.z&b.x))==0;}
void conjugate_pauli(Clifford c,const std::vector<Integer>& wires,Integer& x,Integer& z,unsigned& phase,bool inverse) {
    auto mask=[&](std::size_t q)->Integer {Integer result=1;result<<=detail::index(wires.at(q));return result;};
    auto bit=[](const Integer& v,const Integer& m){return (v&m)!=0;};
    auto sign=[&](bool b){if(b)phase=(phase+2)%4;};
    const Integer a=mask(0);const bool xa=bit(x,a),za=bit(z,a);
    switch(c) {
    case Clifford::x:sign(za);break;
    case Clifford::z:sign(xa);break;
    case Clifford::y:sign(xa!=za);break;
    case Clifford::h:sign(xa&&za);if(xa!=za){x^=a;z^=a;}break;
    case Clifford::s:case Clifford::sdg:
        sign(xa && ((c==Clifford::sdg)^inverse ? !za:za));if(xa)z^=a;break;
    case Clifford::cx:{const Integer b=mask(1);const bool xb=bit(x,b),zb=bit(z,b);sign(xa&&zb&&!(xb!=za));if(xa)x^=b;if(zb)z^=a;break;}
    case Clifford::cz:
        conjugate_pauli(Clifford::h,{wires[1]},x,z,phase);
        conjugate_pauli(Clifford::cx,wires,x,z,phase);
        conjugate_pauli(Clifford::h,{wires[1]},x,z,phase);break;
    case Clifford::swap:{const Integer b=mask(1);if(xa!=bit(x,b))x^=a|b;if(za!=bit(z,b))z^=a|b;break;}
    default:throw std::invalid_argument("unsupported Clifford conjugation");
    }
}
std::size_t conjugation_depth(std::span<const QuantumOperation> ops) {
    // Pure affine updates already have a cheaper whole-map representation.
    const bool affine=std::all_of(ops.begin(),ops.end(),[](const auto& op){
        const auto* g=std::get_if<Gate>(&op);if(!g)return false;
        const auto c=clifford(*g);return c==Clifford::x || c==Clifford::cx || c==Clifford::swap;
    });
    if(affine)return 0;
    std::size_t depth=0;
    while(2*(depth+1)<ops.size()) {
        const auto* a=std::get_if<Gate>(&ops[depth]);
        const auto* b=std::get_if<Gate>(&ops[ops.size()-1-depth]);
        if(!a || !b || clifford(*a)==Clifford::none || !inverse_pair(*a,*b))break;
        ++depth;
    }
    for(;depth>0;--depth) {
        bool valid=true;
        for(std::size_t i=depth;i<ops.size()-depth;++i) {
            const auto* g=std::get_if<Gate>(&ops[i]);
            if(!g || !pauli(*g)){valid=false;break;}
        }
        if(valid)return depth;
    }
    return 0;
}
bool conserves(const Gate& g,bool number) {
    if(g.targets().size()>3)return false;
    const auto n=std::size_t(1)<<g.targets().size();
    for(std::size_t y=0;y<n;++y)for(std::size_t x=0;x<n;++x) {
        const auto a=std::popcount(x),b=std::popcount(y);
        if((number?a!=b:(a%2)!=(b%2)) && !(g.matrix()[y*n+x]==Number(0)))return false;
    }
    return true;
}
bool controlled_on(const Gate& g,const Integer& control) {
    if(g.targets().size()!=2)return false;
    const auto it=std::find(g.targets().begin(),g.targets().end(),control);if(it==g.targets().end())return false;
    const auto q=it-g.targets().begin();
    for(std::size_t y=0;y<4;++y)for(std::size_t x=0;x<4;++x)if(((x>>q)&1)!=((y>>q)&1) && !(g.matrix()[y*4+x]==Number(0)))return false;
    return true;
}
std::optional<ControlRun> control_run(std::span<const QuantumOperation> ops) {
    if(ops.empty())return {};
    const auto* first=std::get_if<Gate>(&ops[0]);
    if(!first || first->targets().size()!=2)return {};
    std::optional<ControlRun> best;
    for(const auto& c:first->targets()) {
        std::size_t count=0,pairs=0;
        for(const auto& op:ops) {
            const auto* g=std::get_if<Gate>(&op);if(!g)break;
            if(g->targets().size()==2 && controlled_on(*g,c))++pairs;
            else if(g->targets().size()!=1 || (g->targets()[0]==c && !g->diagonal()))break;
            ++count;
        }
        if(pairs>=2 && (!best || count>best->count))best=ControlRun{c,count};
    }
    return best;
}
}
