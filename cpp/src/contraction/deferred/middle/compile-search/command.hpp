#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/middle/circuit_compiler.hpp"
namespace carrier::optimization {
struct CompileSearchRequest {const QuantumCircuit& source;std::size_t rounds,max_operations,max_wires,max_nodes;CircuitCompiler::SearchReport* report;Policy policy;};
using CompileSearchCommand=Strategy<Semantic::deferred,Engine::contraction,CompileSearchRequest,QuantumCircuit>;
class SearchCompiledCandidates final : public CompileSearchCommand {
public: QuantumCircuit execute(CompileSearchRequest) const override;
};
class LocalCompilationOnly final : public CompileSearchCommand {
public: QuantumCircuit execute(CompileSearchRequest) const override;
};
inline const CompileSearchCommand& compile_search(const Policy& policy) {
 static const SearchCompiledCandidates search;static const LocalCompilationOnly local;
 return policy.enabled("0022")?static_cast<const CompileSearchCommand&>(search):local;
}
}
