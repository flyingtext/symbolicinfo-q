#pragma once
#include "carrier/common/numeric/number.hpp"
#include <vector>
namespace carrier::observable {
// Compiler output: local Pauli channel, commuting phase, or input trace/prepare.
// Addresses refer only to a bounded resident frontier, never to simulation keys.
struct PauliUpdate {
    unsigned kind=0,a=0,b=0,width=0,mask=0,basis=0;
    std::vector<Real> coefficients;
};
inline unsigned pauli_flip(unsigned mask,unsigned n){unsigned out=0;for(unsigned q=0;q<n;++q)if((mask>>q)&1)out|=3u<<(2*q);return out;}
class PauliFrontier {
public:
    unsigned qubits;std::vector<Real> values,scratch;
    PauliFrontier(unsigned n,unsigned basis):qubits(n),values(std::size_t(1)<<(2*n)),scratch(values.size()){
        for(unsigned code=0;code<values.size();++code){Real value=1;
            for(unsigned q=0;q<n;++q){unsigned p=(code>>(2*q))&3;
                if(p==1 || p==2){value=0;break;}if(p==3 && ((basis>>q)&1))value=-value;
            }values[code]=value;
        }
    }
    void apply(const PauliUpdate& step){
        const auto flip=pauli_flip(step.mask,qubits);
        for(unsigned code=0;code<values.size();++code){
            Real value=0;
            if(step.kind==1){
                unsigned local=(code>>(2*step.a))&3;
                unsigned cleared=code&~(3u<<(2*step.a));
                const unsigned count=step.width==1?4:16;
                if(step.width==2){local|=((code>>(2*step.b))&3)<<2;cleared&=~(3u<<(2*step.b));}
                for(unsigned child=0;child<count;++child){auto c=step.coefficients[local*count+child];if(c==0)continue;
                    unsigned from=cleared|((child&3)<<(2*step.a));if(step.width==2)from|=((child>>2)<<(2*step.b));
                    value=Real(value+Real(c*values[from]));
                }
            }else if(step.kind==2){
                unsigned exponent=0;for(unsigned q=0;q<qubits;++q)if((step.mask>>q)&1){unsigned p=(code>>(2*q))&3;if(p==1)exponent+=1;if(p==2)exponent+=3;}
                if(!(exponent&1))value=values[code];
                else {auto other=Real(step.coefficients[1]*values[code^flip]);if((exponent&3)==3)other=-other;value=Real(Real(step.coefficients[0]*values[code])+other);}
            }else {
                value=1;for(unsigned q=0;q<qubits;++q)if((step.mask>>q)&1){unsigned p=(code>>(2*q))&3;
                    if(p==1 || p==2){value=0;break;}if(p==3 && ((step.basis>>q)&1))value=-value;
                }
                value=Real(value*values[code&~flip]);
            }
            scratch[code]=value;
        }
        values.swap(scratch);
    }
    std::vector<Real> gather(const std::vector<unsigned>& roots)const{
        std::vector<Real> out;out.reserve(roots.size());for(auto root:roots)out.push_back(values[root]);return out;
    }
};
}
