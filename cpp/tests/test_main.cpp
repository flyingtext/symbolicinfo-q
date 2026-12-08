#include "test_support.hpp"
#include <iostream>
int main() {
    try {
        test_phase_batch(); test_retirement_optimizations(); test_four_optimizations(); test_remaining_optimizations(); test_query_optimizations(); test_parallel(); test_number(); test_carrier_map(); test_compiler(); test_evaluator(); test_session();
        test_dynamics(); test_carrier_session(); test_distribution(); test_quantum(); test_tensors(); test_sampling(); test_amplitude();
        std::cout << checks << " checks passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
