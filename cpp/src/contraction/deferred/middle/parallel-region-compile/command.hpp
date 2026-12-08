#pragma once
#include "carrier/common/optimization/policy_bound_strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier::optimization {
struct RegionCompileRequest {std::size_t count;std::function<void(std::size_t)> compile;Policy policy{};};
using RegionCompileCommand=Strategy<Semantic::deferred,Engine::contraction,RegionCompileRequest,bool>;
class ParallelRegionCompile final : public RegionCompileCommand {
public: bool execute(RegionCompileRequest request) const override {Parallel::for_each(request.count,1,request.compile,request.policy);return true;}
};
class SerialRegionCompile final : public RegionCompileCommand {
public: bool execute(RegionCompileRequest request) const override {for(std::size_t i=0;i<request.count;++i)request.compile(i);return false;}
};
inline PolicyBoundStrategy<RegionCompileCommand,RegionCompileRequest,bool> region_compile(const Policy& policy){
 static const ParallelRegionCompile parallel;static const SerialRegionCompile serial;
 return {policy.enabled("0044")?static_cast<const RegionCompileCommand&>(parallel):serial,policy};
}
}
