#include "carrier/representation/deferred/front/gate_library.hpp"
#include <iostream>
#include <iomanip>
using namespace carrier;
int main() {
    try {
        std::cout<<std::setprecision(100);
        std::string name; std::size_t nq,np;
        while(std::cin>>name>>nq>>np) {
            std::vector<Integer> q(nq); for(std::size_t i=0;i<nq;++i)q[i]=i;
            std::vector<Real> parameters(np); for(auto& p:parameters)std::cin>>p;
            auto gate=GateLibrary::make(name,q,parameters);
            const auto dim=std::size_t(1)<<nq;
            std::cout<<dim;
            for(const auto& value:gate.matrix()) { auto c=value.complex(); std::cout<<' '<<c.real<<' '<<c.imag; }
            std::cout<<'\n';
        }
    }catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
