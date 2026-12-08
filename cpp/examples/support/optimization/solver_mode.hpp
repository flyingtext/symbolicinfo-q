#pragma once
#include <stdexcept>
#include <string_view>
namespace optimization {
enum class SolverMode { qaoa, classical, hybrid };
inline SolverMode parse_solver(std::string_view name) {
    if (name == "qaoa")
        return SolverMode::qaoa;
    if (name == "classical")
        return SolverMode::classical;
    if (name == "hybrid")
        return SolverMode::hybrid;
    throw std::invalid_argument("solver must be qaoa, classical or hybrid");
}
inline const char *solver_name(SolverMode mode) {
    switch (mode) {
    case SolverMode::qaoa:
        return "qaoa";
    case SolverMode::classical:
        return "classical";
    default:
        return "hybrid";
    }
}
} // namespace optimization
