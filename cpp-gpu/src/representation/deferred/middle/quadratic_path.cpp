#include "carrier/representation/deferred/middle/quadratic_path.hpp"
namespace carrier {
namespace {
template<class F> void bits(Integer mask,F fn) {
    while(mask!=0){const auto q=boost::multiprecision::lsb(mask);fn(std::size_t(q));mask&=mask-1;}
}
class Builder {
    QuadraticPath path;
    void pair(std::size_t a,std::size_t b) {
        if(a==b){path.linear[a]=(path.linear[a]+2)%4;return;}
        path.edges[a]^=Integer(1)<<b;path.edges[b]^=Integer(1)<<a;
    }
    void parity(const AffinePathBit& bit,unsigned coefficient) {
        coefficient%=4;
        if(bit.offset)path.phase8=(path.phase8+2*coefficient)%8;
        const auto signed_coefficient=bit.offset?(4-coefficient)%4:coefficient;
        bits(bit.mask,[&](auto q){path.linear[q]=(path.linear[q]+signed_coefficient)%4;});
        // XOR = sum(bits) - 2 sum(pairs) modulo 4.
        if(coefficient%2)bits(bit.mask,[&](auto a){bits(bit.mask,[&](auto b){if(a<b)pair(a,b);});});
    }
    void product(const AffinePathBit& a,const AffinePathBit& b) {
        if(a.offset && b.offset)path.phase8=(path.phase8+4)%8;
        if(a.offset)parity({b.mask,false},2);
        if(b.offset)parity({a.mask,false},2);
        bits(a.mask,[&](auto i){bits(b.mask,[&](auto j){pair(i,j);});});
    }
    void substitute(const std::vector<AffinePathBit>& expressions,std::size_t rank) {
        const auto old=std::move(path);
        path.input_width=old.input_width;path.phase8=old.phase8;
        path.linear.assign(rank,0);path.edges.assign(rank,0);path.boundary.clear();path.pivots.clear();
        for(std::size_t q=0;q<old.linear.size();++q) {
            parity(expressions[q],old.linear[q]);
            bits(old.edges[q],[&](auto j){if(q<j)product(expressions[q],expressions[j]);});
        }
        for(const auto& row:old.boundary) {
            AffinePathBit next{0,row.offset};
            bits(row.mask,[&](auto q){next.mask^=expressions[q].mask;next.offset^=expressions[q].offset;});
            path.boundary.push_back(std::move(next));
        }
    }
    void hadamard(std::size_t wire) {
        const auto rank=path.linear.size();
        std::vector<Integer> pivots(rank);std::size_t dimension=0;
        for(std::size_t q=0;q<path.boundary.size();++q)if(q!=wire) {
            Integer row=path.boundary[q].mask;
            while(row!=0) {
                const auto p=boost::multiprecision::lsb(row);
                if(pivots[p]==0){pivots[p]=row;++dimension;break;}
                row^=pivots[p];
            }
        }
        if(dimension==rank) {
            const auto previous=path.boundary[wire];
            path.linear.push_back(0);path.edges.push_back(0);
            path.boundary[wire]={Integer(1)<<rank,false};
            product(previous,path.boundary[wire]);return;
        }
        if(dimension+1!=rank)throw std::logic_error("non-injective quadratic support");
        const auto free=std::size_t(std::find(pivots.begin(),pivots.end(),Integer(0))-pivots.begin());
        Integer null= Integer(1)<<free;
        for(std::size_t q=rank;q-->0;)if(pivots[q]!=0 && structure::parity(pivots[q]&null))null^=Integer(1)<<q;
        if(!structure::parity(path.boundary[wire].mask&null))throw std::logic_error("invalid Hadamard null direction");
        const Integer last=Integer(1)<<(rank-1);
        std::vector<AffinePathBit> expressions(rank);
        for(std::size_t q=0;q<rank;++q) {
            if(q!=free)expressions[q].mask=Integer(1)<<(q<free?q:q-1);
            if(((null>>q)&1)!=0)expressions[q].mask^=last;
        }
        substitute(expressions,rank);
        auto previous=path.boundary[wire];previous.mask^=last;
        const auto coefficient=path.linear.back();const Integer neighbors=path.edges.back();
        bits(neighbors,[&](auto q){path.edges[q]^=last;});
        path.linear.back()=0;path.edges.back()=0;
        if(coefficient%2==0) {
            // Sum_s (-1)^(s*(t+neighbors+coefficient/2)) imposes one affine relation.
            path.linear.pop_back();path.edges.pop_back();
            path.boundary[wire]={neighbors,coefficient==2};
            product(path.boundary[wire],previous);
        } else {
            // Sum_s i^(a*s) (-1)^(s*p) = sqrt(2) exp(+-i*pi/4) i^(-a*p).
            path.boundary[wire]={last,false};
            product(path.boundary[wire],previous);
            parity({neighbors|last,false},(4-coefficient)%4);
            path.phase8=(path.phase8+(coefficient==1?1:7))%8;
        }
    }
    void canonicalize() {
        const auto rank=path.linear.size();std::vector<Integer> pivots(rank),matrix,inverse;
        std::vector<std::size_t> selected;
        for(std::size_t q=0;q<path.boundary.size() && selected.size()<rank;++q) {
            Integer row=path.boundary[q].mask;
            while(row!=0) {
                const auto p=boost::multiprecision::lsb(row);
                if(pivots[p]==0){pivots[p]=row;selected.push_back(q);matrix.push_back(path.boundary[q].mask);break;}
                row^=pivots[p];
            }
        }
        if(selected.size()!=rank)throw std::logic_error("quadratic support lost rank");
        for(std::size_t q=0;q<rank;++q)inverse.push_back(Integer(1)<<q);
        for(std::size_t col=0;col<rank;++col) {
            std::size_t row=col;while(row<rank && ((matrix[row]>>col)&1)==0)++row;
            if(row==rank)throw std::logic_error("quadratic support inverse missing pivot");
            std::swap(matrix[row],matrix[col]);std::swap(inverse[row],inverse[col]);
            for(std::size_t q=0;q<rank;++q)if(q!=col && ((matrix[q]>>col)&1)!=0){matrix[q]^=matrix[col];inverse[q]^=inverse[col];}
        }
        Integer offset=0;for(std::size_t q=0;q<rank;++q)if(path.boundary[selected[q]].offset)offset|=Integer(1)<<q;
        std::vector<AffinePathBit> expressions;for(auto& row:inverse)expressions.push_back({row,structure::parity(row&offset)!=0});
        substitute(expressions,rank);path.pivots=std::move(selected);
        for(std::size_t q=0;q<rank;++q)if(path.boundary[path.pivots[q]].mask!=(Integer(1)<<q) || path.boundary[path.pivots[q]].offset)
            throw std::logic_error("non-canonical quadratic boundary");
    }
public:
    explicit Builder(std::size_t width) {
        path.input_width=width;path.linear.assign(width,0);path.edges.assign(width,0);
        for(std::size_t q=0;q<2*width;++q)path.boundary.push_back({Integer(1)<<(q%width),false});
    }
    void append(const Gate& gate) {
        using structure::Clifford;const auto c=structure::clifford(gate);
        auto position=[&](std::size_t q){return path.input_width+detail::index(gate.targets().at(q));};
        const auto a=position(0);
        switch(c) {
        case Clifford::x:path.boundary[a].offset=!path.boundary[a].offset;break;
        case Clifford::y:parity(path.boundary[a],2);path.phase8=(path.phase8+2)%8;path.boundary[a].offset=!path.boundary[a].offset;break;
        case Clifford::z:parity(path.boundary[a],2);break;
        case Clifford::s:parity(path.boundary[a],1);break;
        case Clifford::sdg:parity(path.boundary[a],3);break;
        case Clifford::cx:{auto& b=path.boundary[position(1)];b.mask^=path.boundary[a].mask;b.offset^=path.boundary[a].offset;break;}
        case Clifford::cz:product(path.boundary[a],path.boundary[position(1)]);break;
        case Clifford::swap:std::swap(path.boundary[a],path.boundary[position(1)]);break;
        case Clifford::h:hadamard(a);break;
        default:throw std::invalid_argument("non-Clifford operation in quadratic path");
        }
    }
    QuadraticPath finish(){canonicalize();return std::move(path);}
};
}
QuadraticPath QuadraticPath::compile(std::span<const QuantumOperation> operations,std::size_t width,std::size_t cells) {
    // Workspace is polynomial in the open boundary, never in 2^width or circuit depth.
    if(Integer(2)*width*(Integer(2)*width+1)>cells || operations.size()>cells)
        throw std::length_error("quadratic path workspace budget");
    Builder builder(width);
    for(const auto& op:operations) {
        const auto* gate=std::get_if<Gate>(&op);
        if(!gate || structure::clifford(*gate)==structure::Clifford::none)throw std::invalid_argument("unsupported quadratic path operation");
        for(const auto& q:gate->targets())if(q<0 || q>=width)throw std::out_of_range("quadratic path wire outside boundary");
        builder.append(*gate);
    }
    return builder.finish();
}
}
