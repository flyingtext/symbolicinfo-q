#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/representation/deferred/middle/decision_diagram.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <iostream>
#include <iomanip>
using namespace carrier;
int main() {
    try {
        std::cout<<std::setprecision(100);std::size_t bits,count;
        while(std::cin>>bits>>count) {
            if(bits==0 || bits>8) throw std::invalid_argument("fixture register size");
            const auto size=std::size_t(1)<<bits;Factor state;
            for(std::size_t q=0;q<bits;++q) state.variables.emplace_back(q);
            for(std::size_t i=0;i<size;++i) {Real re,im;std::cin>>re>>im;state.entries.emplace(Integer(i),Number(Complex{re,im}));}
            QuantumCircuit circuit(TensorTrain::from_diagram(DecisionDiagram::from_sparse(state)));
            for(std::size_t i=0;i<count;++i) {
                std::string name;std::size_t nq,np;std::cin>>name>>nq>>np;
                std::vector<Integer> targets(nq);for(auto& q:targets) std::cin>>q;
                std::vector<Real> parameters(np);for(auto& p:parameters) std::cin>>p;
                circuit=circuit.appended(GateLibrary::make(name,std::move(targets),std::move(parameters)));
            }
            if(!std::cin) throw std::runtime_error("incomplete fixture input");
            std::vector<Integer> keys;for(std::size_t i=0;i<size;++i) keys.emplace_back(i);
            const auto values=AmplitudeEvaluator::evaluate_many(circuit,keys);
            for(const auto& value:values) {const auto z=value.complex();std::cout<<z.real<<' '<<z.imag<<' ';}
            std::cout<<'\n';
        }
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
