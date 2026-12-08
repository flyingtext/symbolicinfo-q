#pragma once
#include "carrier/common/numeric/number.hpp"
#include <cassert>
#include <vector>

namespace carrier {

inline bool gauss_parity(Integer mask) {
    bool result=false;
    while(mask!=0) { mask&=mask-1; result=!result; }
    return result;
}

struct GaussValue {
    bool zero=false;
    int sqrt2_exponent=0;
    unsigned phase8=0;
};

// q(x)=constant+sum a_i x_i+2 sum_{i<j} B_ij x_i x_j (mod 4).
// Storing just the Boolean adjacency makes an odd cross coefficient unrepresentable.
struct GaussQuadratic {
    unsigned constant=0;
    std::vector<unsigned> linear;
    std::vector<Integer> edges;

    explicit GaussQuadratic(std::size_t n):linear(n),edges(n) {}

    void parity(Integer mask,unsigned coefficient,bool offset=false) {
        coefficient&=3;
        if(offset) {constant=(constant+coefficient)&3;coefficient=(4-coefficient)&3;}
        if(!coefficient) return;
        const Integer support=mask;
        while(mask!=0) {
            const auto i=boost::multiprecision::lsb(mask);
            linear[i]=(linear[i]+coefficient)&3;
            boost::multiprecision::bit_unset(mask,i);
            if(coefficient&1) edges[i]^=support^(Integer(1)<<i);
        }
    }

    void product(Integer a,Integer b,bool offset_a=false,bool offset_b=false) {
        constant^=offset_a && offset_b?2:0;
        const Integer diagonal=(a&b)^(offset_a?b:Integer(0))^(offset_b?a:Integer(0));
        for(Integer scan=a|b;scan!=0;scan&=scan-1) {
            const auto i=boost::multiprecision::lsb(scan);
            const bool in_a=boost::multiprecision::bit_test(a,i),in_b=boost::multiprecision::bit_test(b,i);
            edges[i]^=(in_a?b:Integer(0))^(in_b?a:Integer(0));
            if(boost::multiprecision::bit_test(diagonal,i)) linear[i]^=2;
        }
    }

    unsigned value(const Integer& x) const {
        unsigned result=constant;
        for(Integer scan=x;scan!=0;scan&=scan-1) {
            const auto i=boost::multiprecision::lsb(scan);
            result+=linear[i]+(gauss_parity(edges[i]&(scan&(scan-1)))?2:0);
        }
        return result&3;
    }

    // Half-Gauss-sum elimination: Amy, Towards Large-scale Functional
    // Verification (2019), and Bu & Koh, arXiv:1812.00224, Appendix C.
    // Odd pivot: 1 +/- i*(-1)^L = sqrt(2)*omega^(+/-1)*i^(∓L).
    // Even pivot: sum_x (-1)^(x L) imposes L=0 and contributes 2.
    GaussValue sum() const {
        auto q=*this;
        Integer live=(Integer(1)<<linear.size())-1;
        GaussValue result;
        while(live!=0) {
            const auto i=boost::multiprecision::lsb(live);
            boost::multiprecision::bit_unset(live,i);
            const Integer neighbors=q.edges[i]&live;
            const auto a=q.linear[i];
            if(a&1) {
                ++result.sqrt2_exponent;
                result.phase8=(result.phase8+(a==1?1:7))&7;
                q.parity(neighbors,a==1?3:1);
                continue;
            }
            if(neighbors==0) {
                if(a==2) return {true,0,0};
            } else {
                const auto j=boost::multiprecision::lsb(neighbors);
                boost::multiprecision::bit_unset(live,j);
                const Integer replacement=neighbors&live;
                q.parity(replacement,q.linear[j],a==2);
                q.product(replacement,q.edges[j]&live,a==2);
            }
            result.sqrt2_exponent+=2;
        }
        result.phase8=(result.phase8+2*q.constant)&7;
        return result;
    }
};

} // namespace carrier
