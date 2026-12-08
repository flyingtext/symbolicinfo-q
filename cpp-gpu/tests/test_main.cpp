#include "test_support.hpp"
#include <iostream>
#include "carrier/common/execution/compute_backend.hpp"
int main(int argc,char**) {
    const auto run=[](const char* name,auto test) {
        try {test();} catch(const std::exception& e) {throw std::runtime_error(std::string(name)+": "+e.what());}
    };
    try {
        if(argc>1) {
            carrier::ComputeExecutor::select(carrier::ComputeBackend::webgpu);
            try {std::cout<<"adapter="<<carrier::ComputeExecutor::initialize()<<'\n';}
            catch(const carrier::GpuUnavailable& e) {std::cerr<<e.what()<<'\n';return 77;}
        }
        run("test_phase_batch",test_phase_batch); run("test_backend_transfer",test_backend_transfer); run("test_retirement_optimizations",test_retirement_optimizations); run("test_four_optimizations",test_four_optimizations); run("test_remaining_optimizations",test_remaining_optimizations); run("test_query_optimizations",test_query_optimizations); run("test_parallel",test_parallel); run("test_number",test_number); run("test_carrier_map",test_carrier_map); run("test_compiler",test_compiler); run("test_evaluator",test_evaluator); run("test_session",test_session);
        run("test_dynamics",test_dynamics); run("test_carrier_session",test_carrier_session); run("test_distribution",test_distribution); run("test_quantum",test_quantum); run("test_tensors",test_tensors); run("test_sampling",test_sampling); run("test_amplitude",test_amplitude);
        std::cout << checks << " checks passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
