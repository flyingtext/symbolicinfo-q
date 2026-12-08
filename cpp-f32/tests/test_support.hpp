#pragma once
#include <atomic>
#include <stdexcept>
#include <string>

inline std::atomic<std::size_t> checks{0};
inline void check(bool result, const char* expression, const char* file, int line) {
    ++checks;
    if (!result) throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expression);
}
#define CHECK(...) check(bool(__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)
template<class Exception, class F> void throws(F&& f) {
    bool caught = false;
    try { f(); } catch (const Exception&) { caught = true; }
    CHECK(caught);
}
void test_number();
void test_carrier_map();
void test_session();
void test_compiler();
void test_evaluator();
void test_dynamics();
void test_carrier_session();
void test_distribution();

void test_quantum();

void test_tensors();

void test_sampling();

void test_amplitude();

void test_parallel();

void test_query_optimizations();

void test_remaining_optimizations();

void test_four_optimizations();

void test_retirement_optimizations();

void test_backend_transfer();

void test_phase_batch();
