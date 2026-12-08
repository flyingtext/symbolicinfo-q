#pragma once
#include "carrier/common/numeric/number.hpp"
#include <fstream>
#include <cstdlib>
#include <string>
namespace carrier::detail {
// Offline calibration, in integer picoseconds. Loading is opt-in and occurs
// once; compiling a first circuit never runs a timing probe. Profiles are
// precision/backend specific and only rank equivalence-checked candidates.
struct ExecutionCostProfile {
    bool valid=false;
    Integer arithmetic=1,memory=0,compile=0,launch=0,transfer=0,reuse=1;
    static ExecutionCostProfile read(const char* path,const char* backend,unsigned precision) {
        ExecutionCostProfile p;if(!path)return p;
        std::ifstream stream(path);std::string magic,target;unsigned bits=0;
        unsigned long long a=0,m=0,c=0,l=0,t=0,r=0;
        if(!(stream>>magic>>target>>bits>>a>>m>>c>>l>>t>>r) || magic!="carrier-cost-v1" || target!=backend || bits!=precision || !a || !r || r>1000000000)return p;
        // Reject unreasonable/corrupted inputs rather than overflow native
        // costs. The actual estimate uses arbitrary-precision integers.
        for(auto value:{a,m,c,l,t})if(value>1000000000000000ULL)return p;
        p.valid=true;p.arithmetic=a;p.memory=m;p.compile=c;p.launch=l;p.transfer=t;p.reuse=r;return p;
    }
    Integer score(const Integer& work,const Integer& bytes,bool device=false) const {
        if(!valid)return work;
        return bytes*compile+(device?Integer(bytes*transfer+launch):Integer(0))+reuse*(work*arithmetic+bytes*memory);
    }
};
}
