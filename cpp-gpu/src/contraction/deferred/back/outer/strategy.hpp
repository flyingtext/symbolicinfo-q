#include "contraction/deferred/back/binary-scale/strategy.hpp"
#pragma once
#include "carrier/common/execution/progress.hpp"
#include "contraction/deferred/back/gray-worker-workspace/strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/deferred/back/float_conditioning_memo.hpp"
#include "carrier/common/numeric/complex_arithmetic.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier::optimization {
// The policy is captured by the immutable session; dispatch occurs at plan boundaries.
class OuterContraction final : public StageAction<Semantic::deferred,Engine::contraction> {
 Policy policy_;
 NumericBitOperations key_bits_;
 using Scopes=ContractionPlan::Scopes;
public:
 explicit OuterContraction(Policy policy):policy_(std::move(policy)),key_bits_(policy_){}
 template<class Scaled,class Layout,class Nodes,class LayoutFn>
 Integer score(Integer score,const ContractionPlan& p,const Layout& a,const std::vector<Integer>& selected,
               const Nodes& nodes,std::size_t workers,std::size_t budget,std::size_t factor_count,LayoutFn layout) const {
 if(!policy_.enabled("0072")) return score;
        if(!selected.empty() && p.outputs_.size()>1) {
            Scopes root_scopes;Integer jobs=0;
            for(auto root:p.outputs_) {
                std::vector<Integer> scope;
                for(std::size_t bit=0;bit<selected.size();++bit) if(key_bits_.test(nodes[root].dependencies,bit)) scope.emplace_back(bit);
                jobs+=Integer(1)<<scope.size();root_scopes.push_back(std::move(scope));
            }
            if(jobs<(Integer(1)<<selected.size()) && jobs<=budget/(2*sizeof(Scaled))) {
                const auto outer=ContractionPlan::greedy(root_scopes,{},0);
                if(outer.width()<=22) {
                    const auto outer_arena=layout(root_scopes,outer);
                    const auto bytes=outer_arena.cells*sizeof(Scaled);
                    if(bytes<budget && a.cells<=(budget-bytes)/sizeof(Complex)) {
                        const auto lanes=std::min({workers,detail::index(jobs),(budget-bytes)/(a.cells*sizeof(Complex))});
                        Integer root_work=0;
                        for(std::size_t r=0;r<p.outputs_.size();++r) {
                            std::vector<unsigned char> needed(nodes.size());needed[p.outputs_[r]]=1;
                            for(std::size_t i=p.steps_.size();i-->0;) if(needed[factor_count+i]) for(auto input:p.steps_[i].inputs) needed[input]=1;
                            Integer local=0;for(std::size_t i=0;i<nodes.size();++i) if(needed[i]) local+=nodes[i].work;
                            root_work+=local*(Integer(1)<<root_scopes[r].size());
                        }
                        const Integer outer_score=(root_work+lanes-1)/lanes+outer.work()+Integer(4096)*lanes;
                        score=std::min(score,outer_score);
                    }
                }
            }
        }
 return score;
 }
 template<class Outer,class Scaled,class Instruction,class Program,class LayoutFn,class WorkersFn,class DescribeFn,class ProjectionFn>
 void prepare(Program& prepared,std::size_t budget,std::size_t factor_count,LayoutFn layout,WorkersFn workers_for,DescribeFn describe,ProjectionFn projection) const {
 if(!policy_.enabled("0072")) return;
 auto& cuts=prepared.cuts;auto& plan=prepared.plan;auto& arena=prepared.arena;
    if(!cuts.empty() && plan.outputs_.size()>1) {
        Outer candidate;Scopes root_scopes;Integer jobs=0;
        for(auto root:plan.outputs_) {
            std::vector<Integer> scope;std::vector<std::size_t> bits;
            for(std::size_t bit=0;bit<cuts.size();++bit) if(key_bits_.test(prepared.cut_dependencies[root],bit)) {scope.emplace_back(bit);bits.push_back(bit);}
            jobs+=Integer(1)<<bits.size();root_scopes.push_back(std::move(scope));candidate.bits.push_back(std::move(bits));
        }
        if(jobs<(Integer(1)<<cuts.size()) && jobs<=budget/(2*sizeof(Scaled))) {
            candidate.plan=ContractionPlan::compile(root_scopes,{},policy_);
            if(candidate.plan.width()<=22) {
                candidate.arena=layout(root_scopes,candidate.plan);
                const auto bytes=candidate.arena.cells*sizeof(Scaled);
                if(bytes<budget && arena.cells<=(budget-bytes)/sizeof(Complex)) {
                    candidate.jobs=detail::index(jobs);
                    candidate.workers=std::min({workers_for(cuts.size(),arena.cells),candidate.jobs,(budget-bytes)/(arena.cells*sizeof(Complex))});
                    const auto allowance=(budget-bytes)/candidate.workers-arena.cells*sizeof(Complex);
                    prepared.memo=FloatConditioningMemo::compile(describe(plan,arena,cuts),cuts.size(),candidate.workers,allowance,policy_);
                    candidate.values.resize(candidate.arena.cells);
                    std::size_t end=0;
                    for(std::size_t r=0;r<plan.outputs_.size();++r) {
                        end+=std::size_t(1)<<candidate.bits[r].size();candidate.ends.push_back(end);
                        std::vector<unsigned char> needed(arena.scopes.size());needed[plan.outputs_[r]]=1;
                        for(std::size_t i=plan.steps_.size();i-->0;) if(needed[factor_count+i])
                            for(auto input:plan.steps_[i].inputs) needed[input]=1;
                        candidate.needed.push_back(std::move(needed));
                    }
                    for(const auto& step:candidate.plan.steps_) {
                        std::vector<Integer> scope;for(auto input:step.inputs) scope=tensor_detail::joined(scope,candidate.arena.scopes[input]);
                        Instruction op{std::size_t(std::lower_bound(scope.begin(),scope.end(),step.variable)-scope.begin()),{}};
                        for(auto input:step.inputs) op.projections.push_back(projection(scope,candidate.arena.scopes[input]));
                        candidate.instructions.push_back(std::move(op));
                    }
                    prepared.outer=std::move(candidate);
                }
            }
        }
    }
 }
 struct Job {Integer assignment=0;std::size_t root=0,slot=0;};
 template<class Outer> Job job(const Outer& outer,const Integer& ordinal) const {
  Job result;const auto index=detail::index(ordinal);
  result.root=std::upper_bound(outer.ends.begin(),outer.ends.end(),index)-outer.ends.begin();
  const auto local=index-(result.root?outer.ends[result.root-1]:0);result.slot=ConditioningSchedule(policy_).ordinal(local);
  for(std::size_t bit=0;bit<outer.bits[result.root].size();++bit)
   if((result.slot>>bit)&1)key_bits_.set(result.assignment,outer.bits[result.root][bit]);
  return result;
 }
 template<class Scaled,class Outer,class Add>
 Scaled contract(Outer& outer,std::size_t root_count,Add add) const {
        const BinaryScaleStrategy scaling(policy_);
        auto multiply=[&](Scaled a,Scaled b) {return scaling.multiply(a,b);};
        for(std::size_t i=0;i<outer.plan.steps_.size();++i) {
            const auto& step=outer.plan.steps_[i];const auto& op=outer.instructions[i];
            const auto node=root_count+i,axis=std::size_t(1)<<op.axis,mask=axis-1;
            for(std::size_t key=0;key<outer.arena.sizes[node];++key) {
                const auto low=(key&mask)|((key&~mask)<<1),high=low|axis;
                Scaled a{{1,0},0},b=a;
                for(std::size_t j=0;j<step.inputs.size();++j) {
                    const auto offset=outer.arena.offsets[step.inputs[j]];
                    a=multiply(a,outer.values[offset+op.projections[j].at(low)]);b=multiply(b,outer.values[offset+op.projections[j].at(high)]);
                }
                outer.values[outer.arena.offsets[node]+key]=add(a,b);
            }
        }
        Scaled result{{1,0},0};for(auto root:outer.plan.outputs_) result=multiply(result,outer.values[outer.arena.offsets[root]]);
 return result;
 }
 struct ExactPlan {Scopes scopes;ContractionPlan plan;Integer units=0;};
 std::optional<ExactPlan> prepare_exact(const std::vector<std::size_t>& roots,const Scopes& dependencies,const Scopes& node_scopes,
     const std::set<Integer>& retained,std::size_t memo_units) const {
  if(!policy_.enabled("0072")) return {};
  ExactPlan candidate;
  for(auto root:roots)candidate.scopes.push_back(tensor_detail::joined(dependencies[root],node_scopes[root]));
  candidate.plan=ContractionPlan::compile(candidate.scopes,retained,policy_);
  candidate.units=(Integer(1)<<candidate.plan.width())*7;
  for(const auto& scope:candidate.scopes)candidate.units+=Integer(2)<<scope.size();
  if(candidate.units>memo_units)return {};
  return candidate;
 }
 template<class Workspace,class Evaluate>
 static std::vector<AdaptiveFactor> contract_exact(const ExactPlan& prepared,const std::vector<std::size_t>& roots_ids,
   const Scopes& dependencies,const std::vector<Integer>& cut_variables,Workspace& workspace,Evaluate evaluate,
   const RepresentationPolicy& policy,ContractionPlan::ConditioningStats* statistics) {
    const ConditioningSchedule schedule(policy.optimizations);
    const NumericBitOperations bits(policy.optimizations);
    Integer total_jobs=0;
    for(auto root:roots_ids) total_jobs+=Integer(1)<<dependencies[root].size();
    ProgressScope execution("cpu.contraction.exact_root_jobs",0,true,"root jobs",total_jobs.str());
    ProgressScope::Batch progress(execution);
    std::vector<AdaptiveFactor> roots;
    for(std::size_t r=0;r<roots_ids.size();++r) {
        const auto root=roots_ids[r];Factor table{prepared.scopes[r],{}};
        for(Integer ordinal=0;ordinal<(Integer(1)<<dependencies[root].size());++ordinal) {
            const Integer assignment=schedule.ordinal(ordinal);
            ++workspace.stats.assignments;
            if(schedule.gray() && ordinal!=0) ++workspace.stats.gray_transitions;
            const Integer global=tensor_detail::embed(assignment,dependencies[root],cut_variables,bits);
            const auto value=evaluate(evaluate,root,global,workspace);
            const Integer fixed=tensor_detail::embed(assignment,dependencies[root],table.variables,bits);
            for(Integer local=0;local<(Integer(1)<<value.variables().size());++local)
                tensor_detail::add(table.entries,fixed|tensor_detail::embed(local,value.variables(),table.variables,bits),value.at(local));
            progress.completed();
        }
        roots.emplace_back(AdaptiveFactor(table,policy.optimizations).optimized(policy));
    }
    progress.flush();
    if(statistics) {*statistics=workspace.stats;statistics->workers=1;}
    return ProgressScope::run("cpu.contraction.exact_root_reduce",[&]{return prepared.plan.execute(roots,policy);});
 }

};
}
