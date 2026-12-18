#include "carrier/common/execution/run_telemetry.hpp"
#include "carrier/common/execution/progress.hpp"
#include "contraction/deferred/back/exact-slicing-workspace/strategy.hpp"
#include "contraction/deferred/back/exact-slicing-workspace/float_strategy.hpp"
#include "contraction/deferred/back/binary-scale/strategy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/deferred/back/workspace-lock-partition/strategy.hpp"
#include "contraction/deferred/back/device-buffer-budget/strategy.hpp"
#include "contraction/deferred/back/outer/strategy.hpp"
#include "contraction/deferred/back/float-session/proxy.hpp"
#include "contraction/deferred/back/cut-exchange/strategy.hpp"
#include "carrier/contraction/deferred/back/output-facts/proxy.hpp"
#include "carrier/contraction/deferred/back/split-projection/strategy.hpp"
#include "contraction/deferred/back/last-use/strategy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/numeric/complex_arithmetic.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <atomic>
#include "carrier/contraction/deferred/middle/lifting/factor_network_compiler.hpp"
#include <array>
#include "carrier/contraction/deferred/back/float_contraction_kernel.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <bit>
#include <cstdlib>
#include <string_view>
#include <numeric>
#include "carrier/contraction/deferred/back/float_conditioning_memo.hpp"

namespace carrier {
std::vector<AdaptiveFactor> ContractionPlan::compact(const std::vector<AdaptiveFactor>& factors,std::size_t max_scope,optimization::Policy policy) {
    return refine(factors,{},RepresentationPolicy{.optimizations=policy},max_scope);
}
std::optional<Number> ContractionPlan::floating_sum(const std::vector<AdaptiveFactor>& source,
    std::size_t max_scope,std::size_t budget,FloatStats* statistics,FloatSession* session,ConditionedComputeGraph* capture,bool allow_granular,std::int64_t* binary_exponent) {
    ProgressScope progress("contraction.floating_sum");
    const optimization::NumericBitOperations key_bits(session?session->optimizations_:optimization::Policy{});
    if(binary_exponent) *binary_exponent=0;
    if(statistics) *statistics={};
    const optimization::DeviceBufferBudget device_budget(session?session->optimizations_:optimization::Policy{});
    if(!budget) {
        const auto allowance=[&] {
            const auto backend=ComputeExecutor::selected();
            return device_budget.allowance(WorkspaceBudget::automatic(session?session->optimizations_:optimization::Policy{}),backend,std::getenv("CARRIER_WORKSPACE_MIB")!=nullptr,
                backend==ComputeBackend::gpu?ComputeExecutor::storage_binding_limit():0);
        };
        if(session) {std::lock_guard lock(session->mutex_);if(!session->automatic_budget_) session->automatic_budget_=allowance();budget=session->automatic_budget_;}
        else budget=allowance();
    }
    // Local addresses are bounded machine indices; simulation labels stay cpp_int.
    if(max_scope>24 || max_scope==0 || budget<sizeof(Complex)) return {};
    // Dense query arenas retain their dependency cache. Compressed networks
    // and large frontiers re-enter representation refinement before lowering.
    const bool adaptive=source.size()>64 || std::any_of(source.begin(),source.end(),[](const auto& f) {
        return f.backend()!=TensorBackend::sparse;
    });
    const auto factors=adaptive?ProgressScope::run("cpu.contraction.refine",[&]{return compact(source,std::min(max_scope,std::size_t(3)),session?session->optimizations_:optimization::Policy{});}):source;
    if(allow_granular && !capture) {
        FactorNetworkOptions options;options.mode=FactorNetworkOptions::configured_mode();options.max_scope=max_scope;options.workspace_bytes=budget;
        if(auto result=ProgressScope::run("contraction.factor_network",[&]{return FactorNetworkCompiler::attempt(factors,{},options,RepresentationPolicy{.optimizations=session?session->optimizations_:optimization::Policy{}});})) {
            if(statistics) {statistics->granular_carriers=result->report.carriers;statistics->granular_splits=result->report.splits;statistics->granular_leaf_work=result->report.leaf_work;statistics->assignments=statistics->evaluated_assignments=result->report.assignments;statistics->evaluated_nodes=result->report.evaluated_nodes.convert_to<std::size_t>();statistics->width=result->report.width;statistics->cuts=result->report.cuts;statistics->workspace_bytes=budget;}
            if(binary_exponent) { *binary_exponent=result->exponent;const optimization::NumberProduct product(result->optimizations);Number value=1;for(const auto& f:result->factors) value=product(value,f.at(0));return value; }
            return result->amplitude();
        }
    }
    Scopes original;
    std::vector<std::vector<Complex>> constants;
    bool floating=false;
    std::size_t constant_cells=0;
    for(const auto& factor:factors) {
        if(factor.variables().size()>16) return {};
        const auto size=std::size_t(1)<<factor.variables().size();
        if(size>(1U<<20)-constant_cells) return {};
        constant_cells+=size;
        constants.emplace_back(size);
        const auto selected=factor.with_optimizations(session?session->optimizations_:optimization::Policy{});
        for(std::size_t key=0;key<size;++key) {
            const auto value=selected.at(Integer(key));
            if(value.is_integer()) {
                const auto& integer=std::get<Integer>(value.value());
                if(integer < -1 || integer > 1) return {};
            } else floating=true;
            constants.back()[key]=value.complex();
        }
        original.push_back(factor.variables());
    }
    if(!floating) return {};
    struct Layout {Scopes scopes;std::vector<std::size_t> offsets,sizes;std::size_t cells=0;};
    using Projection=optimization::SplitAddress;
    struct Instruction {std::size_t axis;std::vector<Projection> projections;};
    struct CachedTensor { std::vector<Complex> values; std::vector<std::int64_t> exponents; std::vector<unsigned char> valid; std::vector<FloatTensorClass> classes; Integer assignment=-1; };
    struct Worker {std::vector<FloatTensorClass> classes;std::vector<Complex> values;std::vector<std::int64_t> exponents;std::vector<CachedTensor> cache;};
    struct Scaled {Complex value{};std::int64_t exponent=0;};
    struct Outer {
        ContractionPlan plan;Layout arena;std::vector<Instruction> instructions;
        std::vector<std::vector<unsigned char>> needed;
        std::vector<std::vector<std::size_t>> bits;
        std::vector<std::size_t> ends;
        std::vector<Scaled> values;
        std::size_t jobs=0,workers=0;
    };
    struct Program {
        Scopes original,scopes;ContractionPlan plan;std::vector<Integer> cuts;
        Layout arena;std::vector<Instruction> instructions;
        std::vector<Projection> input_projection;
        std::vector<std::vector<std::pair<std::size_t,std::size_t>>> cut_positions;
        std::vector<Integer> dependencies,cut_dependencies;
        std::vector<std::vector<Complex>> constants;
        std::vector<Worker> workers;
        FloatConditioningMemo memo;std::optional<Outer> outer;
        std::size_t max_scope=0,budget=0,concurrency=0,recovered=0,exchanged=0;
        ComputeBackend backend=ComputeBackend::cpu;
    };
    const optimization::WorkspaceLocks workspace_locks(session?session->optimizations_:optimization::Policy{});
    auto lock=workspace_locks.scalar(session?&session->mutex_:nullptr);
    const optimization::OuterContraction outer_strategy(session?session->optimizations_:optimization::Policy{});
    const optimization::FloatSessionReuse reuse(session?session->optimizations_:optimization::Policy{});
    auto [prepared,reused]=reuse.acquire<Program>(session?session->program_:std::shared_ptr<void>{},[&](const Program& program){return program.original==original && program.max_scope==max_scope && program.budget==budget && program.concurrency==Parallel::concurrency() && program.backend==ComputeExecutor::selected();});
    auto& scopes=prepared->scopes;auto& plan=prepared->plan;auto& cuts=prepared->cuts;
    auto& arena=prepared->arena;auto& instructions=prepared->instructions;
    auto& input_projection=prepared->input_projection;auto& cut_positions=prepared->cut_positions;
    auto workers_for=[&](std::size_t bits,std::size_t cells) {
        const auto lanes=bits>=std::numeric_limits<std::size_t>::digits?Parallel::concurrency():std::min(Parallel::concurrency(),std::size_t(1)<<bits);
        return std::max<std::size_t>(1,std::min(lanes,budget/std::max<std::size_t>(sizeof(Complex),cells*sizeof(Complex))));
    };
    const auto device_storage=ComputeExecutor::storage_binding_limit();
    auto fits=[&](const Layout& candidate) {return device_budget.fits(candidate.cells,budget,ComputeExecutor::selected(),device_storage);};
    if(!reused) {
    ProgressScope plan_progress("cpu.contraction.plan");
    prepared->original=original;prepared->max_scope=max_scope;prepared->budget=budget;prepared->concurrency=Parallel::concurrency();prepared->backend=ComputeExecutor::selected();
    scopes=original;plan=compile(scopes,{},session?session->optimizations_:optimization::Policy{});
    auto layout=[&](const Scopes& shapes,const ContractionPlan& program) {
        Layout result;result.scopes=shapes;
        const auto count=shapes.size()+program.steps_.size();
        const auto last=optimization::last_uses(count,program.steps_,program.outputs_,shapes.size(),0,count);
        for(const auto& step:program.steps_) {
            std::vector<Integer> scope;
            for(auto input:step.inputs) scope=tensor_detail::joined(scope,result.scopes[input]);
            std::erase(scope,step.variable);result.scopes.push_back(std::move(scope));
        }
        const auto releases=optimization::release_schedule(last,count);
        auto allocator=optimization::arena_allocator(session?session->optimizations_:optimization::Policy{},false);
        for(std::size_t node=0;node<count;++node) {
            const auto size=std::size_t(1)<<result.scopes[node].size();result.sizes.push_back(size);
            const auto offset=allocator->reserve(size);if(!offset)throw std::overflow_error("float arena size overflow");
            result.offsets.push_back(*offset);
            if(node>=shapes.size())for(auto input:releases[node])allocator->release(result.offsets[input],result.sizes[input]);
        }
        result.cells=allocator->cells();
        return result;
    };

    auto describe=[&](const ContractionPlan& p,const Layout& a,const std::vector<Integer>& selected) {
        std::vector<FloatConditioningMemo::Node> nodes(a.scopes.size());
        for(std::size_t i=0;i<original.size();++i) {
            nodes[i].cells=a.sizes[i];nodes[i].work=a.sizes[i];
            for(std::size_t bit=0;bit<selected.size();++bit)
                if(std::binary_search(original[i].begin(),original[i].end(),selected[bit])) nodes[i].dependencies|=Integer(1)<<bit;
        }
        for(std::size_t i=0;i<p.steps_.size();++i) {
            auto& node=nodes[original.size()+i];node.cells=a.sizes[original.size()+i];
            node.work=Integer(node.cells)*2*p.steps_[i].inputs.size();
            for(auto input:p.steps_[i].inputs) node.dependencies|=nodes[input].dependencies;
        }
        return nodes;
    };
    // CPU ranking models workers, memo tables and Gray scheduling. GPU ranking
    // counts total node work: CPU worker count cannot discount GPU slice work.
    // Rank with the model of the device that executes the candidate: automatic
    // selection keeps arenas below the dispatch threshold on the CPU.
    auto ranks_on_gpu=[](const Layout& a) {
        const auto backend=ComputeExecutor::selected();
        return is_gpu_backend(backend) || (backend==ComputeBackend::automatic && a.cells>=32768);
    };
    auto wall_work=[&](const ContractionPlan& p,const Layout& a,const std::vector<Integer>& selected)->Integer {
        const auto workers=workers_for(selected.size(),a.cells);
        if(ranks_on_gpu(a)) {
            Integer per_assignment=p.work();
            for(std::size_t i=0;i<original.size();++i)per_assignment+=a.sizes[i];
            return per_assignment*(Integer(1)<<selected.size());
        }
        const auto allowance=budget/workers-a.cells*sizeof(Complex);
        const auto nodes=describe(p,a,selected);
        const auto memo=FloatConditioningMemo::compile(nodes,selected.size(),workers,allowance,session?session->optimizations_:optimization::Policy{});
        const Integer work=memo.estimated_work();
        const Integer traffic=work*a.cells*sizeof(Complex)/(8U<<20);
        Integer score=work+traffic+Integer(4096)*workers;
        // Include the outer contraction in the same plan ranking when root
        // tables remove slice enumeration. Its execution is a serial reduction.
        score=outer_strategy.score<Scaled>(score,p,a,selected,nodes,workers,budget,original.size(),layout);
        return score;
    };

    {
    ProgressScope cut_progress("cpu.contraction.cut_search");
    const auto policy=session?session->optimizations_:optimization::Policy{};
    const optimization::ConditioningWorkspacePolicy workspace_policy(policy);
    struct Candidate {Scopes scopes;ContractionPlan plan;Layout arena;std::vector<Integer> cuts;std::size_t recovered=0,exchanged=0;};
    const auto initial_plan=plan;
    optimization::FloatCutSearchBudget search_budget(initial_plan.steps_.size());
    auto trial_count=[&](std::size_t requested) {return search_budget.take(requested);};
    auto solve=[&](std::size_t width)->std::optional<Candidate> {
        Candidate candidate;candidate.scopes=original;candidate.plan=initial_plan;
        auto& scopes=candidate.scopes;auto& plan=candidate.plan;auto& arena=candidate.arena;auto& cuts=candidate.cuts;
        const auto make_plan=[&](const Scopes& input,const std::set<Integer>& retained,unsigned order){return greedy(input,retained,order,std::numeric_limits<std::size_t>::max(),policy);};
        const bool feasible=workspace_policy.adaptive()
            ?optimization::FloatConditioningWorkspace::prepare(scopes,plan,arena,cuts,width,layout,fits,make_plan,policy,search_budget.candidate_limit())
            :optimization::SequentialFloatWorkspace::prepare(scopes,plan,arena,cuts,width,layout,fits,
                [&](const Scopes& input){return make_plan(input,{},0);});
        if(!feasible)return {};
        ProgressScope::note("cpu.contraction.cut_feasible",[&](auto& log) {
            log<<" cuts="<<cuts.size()<<" width="<<plan.width()<<" arena_cells="<<arena.cells;
        });
        optimization::cut_exchange(policy).execute([&] {
            ProgressScope exchange("cpu.contraction.cut_exchange");
            optimization::improve_cuts(original,scopes,plan,cuts,arena,candidate.recovered,candidate.exchanged,width,make_plan,layout,wall_work,fits,policy,trial_count);
        });
        if(workspace_policy.adaptive())optimization::FloatConditioningWorkspace::improve(scopes,plan,arena,cuts,width,layout,fits,wall_work,make_plan,policy,
            [&](std::size_t requested) {
                return ComputeExecutor::selected()==ComputeBackend::cpu || cuts.size()<31?trial_count(requested):0;
            });
        return candidate;
    };
    auto best=solve(max_scope);if(!best)return {};
    // Keep the established width-22 path as a candidate. Wider workspaces can
    // land on a worse cut set; only a strict total-work improvement wins.
    if(!search_budget.large() && ComputeExecutor::selected()!=ComputeBackend::cpu && workspace_policy.adaptive() && policy.enabled("0006") && best->cuts.size()>=8 && max_scope>22) {
        ProgressScope alternatives("cpu.contraction.width_search",max_scope-22);
        for(std::size_t width=22;width<max_scope;++width) {
            auto candidate=solve(width);
            if(candidate && wall_work(candidate->plan,candidate->arena,candidate->cuts)<wall_work(best->plan,best->arena,best->cuts))best=std::move(candidate);
            alternatives.completed();
        }
    }
    scopes=std::move(best->scopes);plan=std::move(best->plan);arena=std::move(best->arena);cuts=std::move(best->cuts);
    prepared->recovered=best->recovered;prepared->exchanged=best->exchanged;
    }
    // Export the same cheap-bit-first numbering to the GPU graph as well.
    const auto ordered=FloatConditioningMemo::compile(describe(plan,arena,cuts),cuts.size(),1,0,session?session->optimizations_:optimization::Policy{}).gray_order();
    auto unsorted=cuts;for(std::size_t i=0;i<cuts.size();++i) cuts[i]=unsorted[ordered[i]];
    const auto memo_workers=workers_for(cuts.size(),arena.cells);
    prepared->memo=FloatConditioningMemo::compile(describe(plan,arena,cuts),cuts.size(),memo_workers,budget/memo_workers-arena.cells*sizeof(Complex),session?session->optimizations_:optimization::Policy{});
    auto projection=[&](const std::vector<Integer>& domain,const std::vector<Integer>& target) {
        return optimization::split_projection(session?session->optimizations_:optimization::Policy{}).execute({domain,target});
    };

    for(const auto& step:plan.steps_) {
        std::vector<Integer> scope;
        for(auto input:step.inputs) scope=tensor_detail::joined(scope,arena.scopes[input]);
        Instruction op{std::size_t(std::lower_bound(scope.begin(),scope.end(),step.variable)-scope.begin()),{}};
        for(auto input:step.inputs) op.projections.push_back(projection(scope,arena.scopes[input]));
        instructions.push_back(std::move(op));
    }
    cut_positions.resize(factors.size());
    for(std::size_t i=0;i<factors.size();++i) {
        input_projection.push_back(projection(scopes[i],original[i]));
        for(std::size_t c=0;c<cuts.size();++c) {
            auto it=std::lower_bound(original[i].begin(),original[i].end(),cuts[c]);
            if(it!=original[i].end() && *it==cuts[c]) cut_positions[i].emplace_back(c,it-original[i].begin());
        }
    }
    prepared->dependencies.resize(arena.scopes.size());
    prepared->cut_dependencies.resize(arena.scopes.size());
    for(std::size_t i=0;i<factors.size();++i) {
        prepared->dependencies[i]=Integer(1)<<i;
        for(auto [cut,bit]:cut_positions[i]) prepared->cut_dependencies[i]|=Integer(1)<<cut;
    }
    for(std::size_t i=0;i<plan.steps_.size();++i) for(auto input:plan.steps_[i].inputs) {
        prepared->dependencies[factors.size()+i]|=prepared->dependencies[input];
        prepared->cut_dependencies[factors.size()+i]|=prepared->cut_dependencies[input];
    }
    // A disconnected conditioned graph can have overlapping root dependency
    // tables. Build only those tables, then contract their shared cut variables.
    // Per-cell binary exponents survive this second contraction unchanged.
    outer_strategy.prepare<Outer,Scaled,Instruction>(*prepared,budget,factors.size(),layout,workers_for,describe,projection);
    if(session) reuse.publish(session->program_,prepared);
    }
    if(prepared->outer) prepared->outer->plan.record_plan({},"float_outer",0,Integer(prepared->outer->jobs),plan.outputs_.size());
    plan.record_plan(factors,"float_sliced",cuts.size());
    reuse.invalidate(*prepared,constants);
    if(statistics) {statistics->reused_plan=reused;statistics->recovered_cuts=prepared->recovered;statistics->exchanged_cuts=prepared->exchanged;}
    const auto backend=ComputeExecutor::selected();
    ProgressScope::note("contraction.plan",[&](auto& log) {
        log<<" factors="<<factors.size()<<" steps="<<plan.steps_.size()<<" width="<<plan.width()
           <<" cuts="<<cuts.size()<<" assignments="<<(Integer(1)<<cuts.size())
           <<" arena_cells="<<arena.cells<<" budget_bytes="<<budget<<" reused="<<reused
           <<" contraction_work="<<(plan.work()*(Integer(1)<<cuts.size()));
    });
    if(capture || is_gpu_backend(backend) || (backend==ComputeBackend::automatic && arena.cells>=32768)) {
        if(cuts.size()>31 || arena.cells>std::numeric_limits<std::uint32_t>::max()) {
            if(is_gpu_backend(backend)) throw GpuUnavailable("GPU sliced address range exceeded");
            if(backend==ComputeBackend::automatic) ProgressScope::note("contraction.cpu_fallback",[&](auto& log) {
                log<<" reason=gpu_sliced_address_range cuts="<<cuts.size()<<" arena_cells="<<arena.cells;
            });
        } else {
            ConditionedComputeGraph gpu;gpu.optimizations=session?session->optimizations_:optimization::Policy{};
            gpu.cells=arena.cells;gpu.cut_count=cuts.size();
            auto convert=[](const Projection& p) {
                return ConditionedProjection{{p.low.begin(),p.low.end()},{p.high.begin(),p.high.end()}};
            };
            for(std::size_t i=0;i<factors.size();++i) {
                ConditionedInput input;
                input.output=arena.offsets[i];input.size=arena.sizes[i];
                input.constant=gpu.constants.size();input.constant_size=constants[i].size();
                input.projection=convert(input_projection[i]);
                for(auto [cut,bit]:cut_positions[i]) input.cuts.emplace_back(cut,bit);
                gpu.constants.insert(gpu.constants.end(),constants[i].begin(),constants[i].end());
                gpu.inputs.push_back(std::move(input));
            }
            for(std::size_t i=0;i<plan.steps_.size();++i) {
                const auto node=factors.size()+i;ConditionedStep step;
                step.output=arena.offsets[node];step.size=arena.sizes[node];step.axis=instructions[i].axis;
                for(std::size_t j=0;j<plan.steps_[i].inputs.size();++j)
                    step.inputs.push_back({std::uint32_t(plan.steps_[i].inputs[j]),convert(instructions[i].projections[j])});
                gpu.steps.push_back(std::move(step));
            }
            for(auto root:plan.outputs_) gpu.roots.push_back(root);
            if(prepared->outer) {
                const auto& source=*prepared->outer;ConditionedOuterPlan outer;outer.cells=source.arena.cells;
                for(std::size_t r=0;r<plan.outputs_.size();++r) {outer.inputs.push_back(plan.outputs_[r]);outer.offsets.push_back(source.arena.offsets[r]);outer.sizes.push_back(source.arena.sizes[r]);}
                for(std::size_t i=0;i<source.plan.steps_.size();++i) {
                    const auto node=plan.outputs_.size()+i;ConditionedStep step;
                    step.output=source.arena.offsets[node];step.size=source.arena.sizes[node];step.axis=source.instructions[i].axis;
                    for(std::size_t j=0;j<source.plan.steps_[i].inputs.size();++j) step.inputs.push_back({std::uint32_t(source.plan.steps_[i].inputs[j]),convert(source.instructions[i].projections[j])});
                    outer.steps.push_back(std::move(step));
                }
                for(auto root:source.plan.outputs_) outer.roots.push_back(root);
                gpu.outer=std::move(outer);
            }
            if(capture) {*capture=std::move(gpu);return Number(0);}
            if(is_gpu_backend(backend)) {
                if(statistics){statistics->cuts=cuts.size();statistics->width=plan.width();statistics->assignments=Integer(1)<<cuts.size();}
                workspace_locks.release_captured(lock);
                auto value=ComputeExecutor::sliced(gpu,binary_exponent);
                if(!value)throw GpuUnavailable("explicit GPU execution unavailable");
                return Number(*value);
            }
            if(auto value=ComputeExecutor::sliced(gpu,binary_exponent)) {
                if(statistics) {statistics->cuts=cuts.size();statistics->width=plan.width();statistics->assignments=Integer(1)<<cuts.size();}
                return Number(*value);
            }
        }
    }
    RunTelemetry::cpu_contraction();
    const Integer assignments=Integer(1)<<cuts.size();
    const auto workers=prepared->outer?prepared->outer->workers:workers_for(cuts.size(),arena.cells);
    const Integer executed=prepared->outer?Integer(prepared->outer->jobs):assignments;
    plan.record_plan(factors,"float_cpu_execute",cuts.size(),executed);
    ProgressScope execution_progress("cpu.contraction.execute",0,true,
                                    prepared->outer?"root jobs":"assignments",executed.str());
    const optimization::BinaryScaleStrategy scaling(session?session->optimizations_:optimization::Policy{});
    auto add=[&](Scaled a,Scaled b) {return scaling.add(a,b);};
    auto scaled_product=[&](Scaled a,Scaled b) {return scaling.multiply(a,b);};
    // Stable contiguous ranges preserve Gray locality and deterministic reduction.
    const auto groups=workers;
    std::vector<Scaled> partial(groups);
    prepared->workers.resize(workers);
    std::vector<std::pair<std::size_t,std::size_t>> reports(workers);
    Parallel::for_each_cooperative(workers,1,[&](std::size_t worker_index) {
        std::size_t reused_nodes=0,evaluated_nodes=0;
        auto& worker=prepared->workers[worker_index];
        worker.classes.resize(arena.scopes.size());
        worker.values.resize(arena.cells);worker.exponents.resize(arena.scopes.size());
        auto& values=worker.values;auto& exponents=worker.exponents;
        if(worker.cache.empty()) {
            worker.cache.resize(arena.scopes.size());
            for(std::size_t node=0;node<worker.cache.size();++node) {
                const auto slots=prepared->memo.tables()[node].slots;
                worker.cache[node].values.resize(arena.sizes[node]*slots);
                worker.cache[node].exponents.resize(slots);worker.cache[node].valid.resize(slots);worker.cache[node].classes.resize(slots);
            }
        }
        auto restore=[&](std::size_t node,const Integer& assignment) {
            auto& cached=worker.cache[node];const auto& table=prepared->memo.tables()[node];
            if(cached.values.empty()) return false;
            const auto slot=table.complete?table.index(assignment):0;
            if(!cached.valid[slot] || (!table.complete && cached.assignment!=(assignment&prepared->cut_dependencies[node]))) return false;
            std::copy_n(cached.values.begin()+slot*arena.sizes[node],arena.sizes[node],values.begin()+arena.offsets[node]);exponents[node]=cached.exponents[slot];worker.classes[node]=cached.classes[slot];
            ++reused_nodes;return true;
        };
        auto retain=[&](std::size_t node,const Integer& assignment) {
            ++evaluated_nodes;auto& cached=worker.cache[node];if(cached.values.empty()) return;
            const auto& table=prepared->memo.tables()[node];const auto slot=table.complete?table.index(assignment):0;
            std::copy_n(values.begin()+arena.offsets[node],arena.sizes[node],cached.values.begin()+slot*arena.sizes[node]);
            cached.exponents[slot]=exponents[node];cached.classes[slot]=worker.classes[node];cached.assignment=assignment&prepared->cut_dependencies[node];cached.valid[slot]=1;
        };
        ProgressScope::Batch progress(execution_progress);
        for(auto group=worker_index;group<groups;group+=workers) {
            Scaled sum;
            const auto [begin,end]=optimization::ConditioningSchedule::range(executed,group,groups);
            for(Integer ordinal=begin;ordinal<end;++ordinal) {
                Integer assignment;std::size_t root_index=0,root_slot=0;
                const std::vector<unsigned char>* needed=nullptr;
                if(prepared->outer) {
                    auto& outer=*prepared->outer;
                    const auto job=outer_strategy.job(outer,ordinal);
                    assignment=job.assignment;root_index=job.root;root_slot=job.slot;
                    needed=&outer.needed[root_index];
                } else assignment=prepared->memo.assignment(ordinal);
                for(std::size_t i=0;i<factors.size();++i) {
                    if(needed && !(*needed)[i]) continue;
                    if(restore(i,assignment)) continue;
                    std::size_t fixed=0;
                    for(const auto& [cut,bit]:cut_positions[i]) if(key_bits.test(assignment,cut)) fixed|=std::size_t(1)<<bit;
                    const optimization::OutputFacts collector(session?session->optimizations_:optimization::Policy{});
                    worker.classes[i]={};
                    for(std::size_t k=0;k<arena.sizes[i];++k) {
                        const auto z=constants[i][fixed|input_projection[i].at(k)];
                        values[arena.offsets[i]+k]=z;collector.write(worker.classes[i],z);
                    }
                    collector.finish(worker.classes[i],std::span<const Complex>(values.data()+arena.offsets[i],arena.sizes[i]));
                    exponents[i]=0;retain(i,assignment);
                }
                for(std::size_t s=0;s<plan.steps_.size();++s) {
                    const auto node=factors.size()+s;
                    if(needed && !(*needed)[node]) continue;
                    if(restore(node,assignment)) continue;
                    const auto& step=plan.steps_[s];const auto& op=instructions[s];
                    const auto axis=std::size_t(1)<<op.axis;
                    auto* output=values.data()+arena.offsets[node];
                    std::int64_t exponent=0;
                    for(auto input:step.inputs) exponent+=exponents[input];
                    Real largest=0;
                    std::array<const Complex*,32> stack_inputs;
                    std::array<FloatTensorClass,32> stack_classes;
                    std::vector<const Complex*> heap_inputs;
                    std::vector<FloatTensorClass> heap_classes;
                    const auto arity=step.inputs.size();
                    if(arity>stack_inputs.size()) {heap_inputs.resize(arity);heap_classes.resize(arity);}
                    auto inputs=std::span<const Complex*>(arity<=stack_inputs.size()?stack_inputs.data():heap_inputs.data(),arity);
                    auto classes=std::span<FloatTensorClass>(arity<=stack_classes.size()?stack_classes.data():heap_classes.data(),arity);
                    for(std::size_t j=0;j<arity;++j) {
                        inputs[j]=values.data()+arena.offsets[step.inputs[j]];
                        classes[j]=worker.classes[step.inputs[j]];
                    }
                    worker.classes[node]=FloatContractionKernel::execute(inputs,classes,op.projections,axis,
                        std::span<Complex>(output,arena.sizes[node]),largest,session?session->optimizations_:optimization::Policy{});
                    if(!std::isfinite(largest)) throw std::overflow_error("float contraction overflow");
                    if(scaling.tensor(
                        std::span<Complex>(output,arena.sizes[node]),largest,exponent))
                        worker.classes[node].unit=false;
                    exponents[node]=exponent;retain(node,assignment);
                }
                if(prepared->outer) {
                    const auto node=plan.outputs_[root_index];auto& outer=*prepared->outer;
                    outer.values[outer.arena.offsets[root_index]+root_slot]={values[arena.offsets[node]],exponents[node]};
                    progress.completed();
                    continue;
                }
                Scaled product{{1,0},0};
                for(auto root:plan.outputs_) product=scaled_product(product,Scaled{values[arena.offsets[root]],exponents[root]});
                sum=add(sum,product);
                progress.completed();
            }
            partial[group]=sum;
        }
        progress.flush();
        reports[worker_index]={reused_nodes,evaluated_nodes};
    },session?session->optimizations_:optimization::Policy{});
    std::size_t reused_nodes=0,evaluated_nodes=0;
    for(const auto& report:reports) {reused_nodes+=report.first;evaluated_nodes+=report.second;}
    Scaled result;
    if(prepared->outer) {
        auto& outer=*prepared->outer;
        result=outer_strategy.contract<Scaled>(outer,plan.outputs_.size(),add);
    } else for(const auto& value:partial) result=add(result,value);
    if(statistics) {statistics->outer_contraction=bool(prepared->outer);statistics->evaluated_assignments=executed;statistics->memo_bytes=prepared->memo.bytes()*workers;for(const auto& table:prepared->memo.tables()) if(table.complete) ++statistics->memo_tables;statistics->cuts=cuts.size();statistics->workers=workers;statistics->workspace_bytes=arena.cells*sizeof(Complex)*workers+(prepared->outer?prepared->outer->values.size()*sizeof(Scaled):0);statistics->width=plan.width();statistics->assignments=assignments;statistics->reused_nodes=reused_nodes;statistics->evaluated_nodes=evaluated_nodes;
        for(const auto& worker:prepared->workers) for(const auto& cached:worker.cache) statistics->workspace_bytes+=cached.values.size()*sizeof(Complex)+cached.exponents.size()*sizeof(std::int64_t)+cached.valid.size();}
    if(binary_exponent) {*binary_exponent=result.exponent;return Number(result.value);}
    if(result.exponent>std::numeric_limits<int>::max()) throw std::overflow_error("float contraction exponent overflow");
    if(result.exponent<std::numeric_limits<int>::min()) return Number(Real(0));
    return Number(Complex{std::ldexp(result.value.real,int(result.exponent)),std::ldexp(result.value.imag,int(result.exponent))});
}
} // namespace carrier

namespace carrier {
std::optional<std::vector<Number>> ContractionPlan::floating_gpu_batch(const std::vector<std::vector<AdaptiveFactor>>& factors,FloatSession* session) {
    if(factors.empty()) return std::vector<Number>{};
    if(factors.size()>std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("GPU key batch exceeds shader address range");
    FloatSession local;auto* cache=session?session:&local;ConditionedComputeGraph graph;
    for(std::size_t i=0;i<factors.size();++i) {
        ConditionedComputeGraph candidate;
        if(!floating_sum(factors[i],optimization::DeviceBufferBudget::scope_limit(ComputeExecutor::selected()),0,nullptr,cache,&candidate) || candidate.inputs.empty()) return {};
        if(i==0) {
            graph=std::move(candidate);
            for(const auto& input:graph.inputs) graph.constant_rows.push_back(input.constant);
        }
        else {
            if(candidate.cells!=graph.cells || candidate.cut_count!=graph.cut_count || candidate.inputs!=graph.inputs || candidate.steps!=graph.steps || candidate.roots!=graph.roots || candidate.outer!=graph.outer) return {};
            // Only changed boundary rows enter the host batch; immutable gate
            // rows are shared by every key instead of copied key_count times.
            for(std::size_t node=0;node<graph.inputs.size();++node) {
                const auto& input=candidate.inputs[node];const auto begin=candidate.constants.begin()+input.constant;
                std::optional<std::uint32_t> offset;
                for(std::size_t key=0;key<graph.key_count;++key) {
                    const auto previous=graph.constant_rows[key*graph.inputs.size()+node];
                    if(std::equal(begin,begin+input.constant_size,graph.constants.begin()+previous)) {offset=previous;break;}
                }
                if(!offset) {offset=graph.constants.size();graph.constants.insert(graph.constants.end(),begin,begin+input.constant_size);}
                graph.constant_rows.push_back(*offset);
            }
            ++graph.key_count;
        }
    }
    // Two independent readback slots let CPU preparation of the next graph
    // overlap the previous GPU submission. Queue order preserves memo contents.
    static const bool pipeline=[] {
        const char* value=std::getenv("CARRIER_GPU_PIPELINE");
        if(!value || std::string_view(value)=="1") return true;
        if(std::string_view(value)=="0") return false;
        throw std::invalid_argument("CARRIER_GPU_PIPELINE must be 0 or 1");
    }();
    if(pipeline && graph.key_count>16) {
        std::vector<ConditionedComputeGraph> batches;
        for(std::size_t begin=0;begin<graph.key_count;begin+=16) {
            auto batch=graph;batch.key_count=std::min<std::size_t>(16,graph.key_count-begin);
            batch.constant_rows.assign(graph.constant_rows.begin()+begin*graph.inputs.size(),
                graph.constant_rows.begin()+(begin+batch.key_count)*graph.inputs.size());
            batches.push_back(std::move(batch));
        }
        auto values=ComputeExecutor::sliced_pipeline(batches);if(!values) return {};
        std::vector<Number> result;result.reserve(graph.key_count);
        for(const auto& batch:*values) for(auto value:batch) result.emplace_back(value);
        return result;
    }
    auto values=ComputeExecutor::sliced_many(graph);if(!values) return {};
    std::vector<Number> result;for(auto value:*values) result.emplace_back(value);return result;
}
}
