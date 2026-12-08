#include "carrier/common/execution/progress.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "support/random_ensemble.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/common/circuit/registry.hpp"
#include "carrier/contraction/deferred/middle/lowering/phase_slice.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/numeric/float_lanes.hpp"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#ifdef CARRIER_ITER_WEBGPU
#include "carrier/common/execution/compute_backend.hpp"
#endif
namespace {
using namespace carrier;
Integer decimal(std::string_view text) {
    if(text.empty()) throw std::invalid_argument("empty numeric argument");
    Integer value=0;
    for(char c:text) {if(c<'0'||c>'9') throw std::invalid_argument("expected nonnegative decimal integer");value=value*10+(c-'0');}
    return value;
}
void help() {
    std::cout<<"Usage: random_circuit_iter --qubits N --depth N --limit N [--seed N]\n"
        "  Rust random_demo-compatible circuit and amplitude iteration (not shots).\n"
        "  --qubits N       Register size (default 8)\n"
        "  --depth N        Single-qubit + shuffled entangling layers (default 4; alias --layers)\n"
        "  --limit N        Keys 0..N-1; -1 means all keys (default 1; alias --entries)\n"
        "  --key N          Query a decimal key; repeatable, mutually exclusive with --limit\n"
        "  --seed N         SplitMix64 seed, uint64 range (default 42)\n"
        "  --max-controls N 1..4 (default 1); same Rust gate choices in this range\n"
        "  --threads N      CPU workers (default hardware concurrency)\n"
        "  --no-progress    Disable stage and completed-work logs\n"
        "  --plan-only      Build and report the slice plan without amplitude queries\n"
        "  --dump-circuit P Write gate targets and exact float32 angle bits to JSON\n"
#ifdef CARRIER_ITER_WEBGPU
        "  --backend B      cpu|gpu|hybrid|auto (default cpu for comparison with rust-f32)\n"
        "  GPU memory: grow batches dynamically within 90% of NVIDIA free VRAM.\n"
        "  CARRIER_GPU_BATCH_MODE: adaptive (default) or maximum.\n"
        "  CARRIER_GPU_MEMORY_MIB: explicit usable budget (capped by detected free-memory budget).\n"
        "  CARRIER_GPU_INFLIGHT_SUBMISSIONS: 1..64 commands before waiting (default 8).\n"
#endif
        "Results stream as key, complex amplitude, and probability; timings and cumulative SliceOptimizer worklist rounds go to stderr.\n";
}
}
int main(int argc,char** argv) {
    using Clock=std::chrono::steady_clock;
    try {
        Integer qubits=8,depth=4,seed=42,limit=1,controls=1;
        bool has_limit=false,all=false,plan_only=false,progress=true;std::vector<Integer> keys;
        std::optional<std::string> threads,dump;
#ifdef CARRIER_ITER_WEBGPU
        ComputeBackend backend=ComputeBackend::cpu;
#endif
        for(int i=1;i<argc;++i) {
            const std::string_view flag(argv[i]);if(flag=="--help"||flag=="-h") {help();return 0;}
            if(flag=="--no-progress"){progress=false;continue;}
            if(flag=="--plan-only"){plan_only=true;continue;}
            if(++i==argc) throw std::invalid_argument("missing value for "+std::string(flag));
            const std::string value(argv[i]);
            if(flag=="--qubits"||flag=="-q") qubits=decimal(value);
            else if(flag=="--depth"||flag=="--layers"||flag=="-d") depth=decimal(value);
            else if(flag=="--seed") seed=decimal(value);
            else if(flag=="--max-controls") controls=decimal(value);
            else if(flag=="--key") keys.push_back(decimal(value));
            else if(flag=="--limit"||flag=="--entries") {
                if(has_limit) throw std::invalid_argument("provide --limit/--entries only once");
                has_limit=true;all=value=="-1";if(!all) limit=decimal(value);
            } else if(flag=="--threads") {
                if(decimal(value)==0) throw std::invalid_argument("threads must be positive");
                (void)detail::index(decimal(value));threads=value;
            } else if(flag=="--dump-circuit") dump=value;
#ifdef CARRIER_ITER_WEBGPU
            else if(flag=="--backend") {
                backend=parse_compute_backend(value);
            }
#endif
            else throw std::invalid_argument("unknown flag: "+std::string(flag));
        }
        if(qubits<=0 || controls<1 || controls>4) throw std::invalid_argument("qubits must be positive; max-controls must be 1..4");
        if(seed>std::numeric_limits<std::uint64_t>::max()) throw std::invalid_argument("seed outside uint64 range");
        if(has_limit && !keys.empty()) throw std::invalid_argument("--key and --limit/--entries are mutually exclusive");
        const auto n=detail::index(qubits),layers=detail::index(depth);
        if(all) limit=Integer(1)<<n;
        if((limit>>n)!=0 && limit!=(Integer(1)<<n)) throw std::invalid_argument("limit exceeds key domain");
        for(const auto& key:keys) if((key>>n)!=0) throw std::invalid_argument("key outside register");
        if(threads) {
#ifdef _WIN32
            if(_putenv_s("CARRIER_THREADS",threads->c_str())) throw std::runtime_error("cannot set worker count");
#else
            if(setenv("CARRIER_THREADS",threads->c_str(),1)) throw std::runtime_error("cannot set worker count");
#endif
        }
#ifdef CARRIER_ITER_WEBGPU
        ComputeExecutor::select(backend);
        if(is_gpu_backend(backend)) std::cerr<<"adapter="<<ComputeExecutor::initialize()<<'\n';
#endif
        const auto started=Clock::now();
        const auto elapsed=[&](auto since) {return std::chrono::duration<float>(Clock::now()-since).count();};
        ProgressReporter progress_reporter(progress);
        const auto gates=demo::random_ensemble(n,layers,seed.convert_to<std::uint64_t>(),detail::index(controls));
        if(dump) {std::ofstream file(*dump);if(!file) throw std::runtime_error("cannot open circuit output");demo::write_ensemble(file,n,gates);if(!file) throw std::runtime_error("cannot write circuit output");}
        std::cerr<<"ensemble=carrier-random-demo-v1 qubits="<<qubits<<" depth="<<depth<<" seed="<<seed
                 <<" gates="<<gates.size()<<" workers="<<Parallel::concurrency()<<" precision=24\n";
        if(!plan_only && keys.empty() && limit==0) {std::cerr<<"records=0 elapsed_s="<<elapsed(started)<<'\n';return 0;}
        const auto report_middle=[](const char* stage) {
            const auto stats=SliceOptimizer::statistics();
            std::cerr<<"middle_stage="<<stage<<" middle_optimizers="<<stats.optimizers
                <<" middle_rounds="<<stats.rounds<<" middle_max_rounds="<<stats.max_rounds
                <<" middle_attempts="<<stats.attempts<<" middle_lowerings="<<stats.lowerings
                <<" middle_liftings="<<stats.liftings<<'\n';
            for(const auto trial_stage:{PhaseTrialStage::front,PhaseTrialStage::middle}) {
                const auto trials=PhaseSliceLowering::statistics(trial_stage);
                std::cerr<<"phase_trial_stage="<<(trial_stage==PhaseTrialStage::front?"front":"middle")<<" report_stage="<<stage;
                for(std::size_t i=0;i<trials.outcomes.size();++i)
                    std::cerr<<" "<<phase_rejection_names[i]<<"="<<trials.outcomes[i];
                std::cerr<<" errors="<<trials.errors<<'\n';
            }
            std::cerr<<"middle_skips_stage="<<stage<<" empty="<<stats.empty<<" partial="<<stats.partial
                <<" cell_budget="<<stats.cell_budget<<" terminal="<<stats.terminal
                <<" no_rule="<<stats.no_rule<<" non_improving="<<stats.non_improving<<'\n';
            for(const auto& rule:circuit::Registry::statistics())
                std::cerr<<"circuit_rule="<<rule.id<<" report_stage="<<stage<<" attempts="<<rule.attempts
                    <<" applied="<<rule.applied<<" rejected="<<rule.rejected<<" errors="<<rule.errors<<'\n';
        };
        const auto compile_started=Clock::now();
        auto session=Carrier::quantum(qubits).session();
        for(std::size_t i=0;i<gates.size();++i) {
            const auto& gate=gates[i];session.gate(gate.name,gate.targets,gate.angles);
        }
        const auto snapshot=session.compile();
        const auto& circuit=snapshot.circuit();
        std::cerr<<"circuit_compile_s="<<elapsed(compile_started)<<" compiled_operations="<<circuit.operations().size()<<'\n';
        report_middle("compile");
        if(plan_only) {
            const auto plan_started=Clock::now();
            const auto program=compile_slice_program(circuit,snapshot.optimizations());
            std::cerr<<"slice_plan_s="<<elapsed(plan_started)<<" slice_nodes="<<program.graph.nodes().size()<<'\n';
            report_middle("plan");return 0;
        }
        std::cout<<std::scientific<<std::setprecision(std::numeric_limits<Real>::max_digits10);
        Integer completed=0;Real sum=0;
        const auto emit=[&](const Integer& key,const Number& number,float seconds,std::size_t batch_size) {
            const auto amplitude=number.complex();
            const Real probability=amplitude.real*amplitude.real+amplitude.imag*amplitude.imag;
            sum+=probability;++completed;
            std::cout<<"key="<<key<<" amplitude=("<<amplitude.real<<std::showpos<<amplitude.imag<<std::noshowpos
                     <<"i) probability="<<probability<<" precision=24 "<<(batch_size==1?"query_elapsed_s=":"batch_elapsed_s=")<<seconds
                     <<" query_batch_size="<<batch_size<<std::endl;
            if(completed==1) std::cerr<<"first_result_s="<<elapsed(started)<<'\n';
        };
        std::size_t batch_size=FloatLanes::preferred();
#ifdef CARRIER_ITER_WEBGPU
        if(is_gpu_backend(backend)) batch_size=32;
#endif
        const Integer total=keys.empty()?limit:Integer(keys.size());
        for(Integer index=0;index<total;) {
            const auto count=index==0?std::size_t(1):std::min(Integer(batch_size),Integer(total-index)).convert_to<std::size_t>();
            std::vector<Integer> batch;batch.reserve(count);
            for(std::size_t i=0;i<count;++i) batch.push_back(keys.empty()?Integer(index+i):keys[detail::index(index+i)]);
            const auto query_started=Clock::now();
            const auto values=ProgressScope::run("amplitude.batch",[&]{return snapshot.amplitudes(batch);});
            const auto seconds=elapsed(query_started);
            for(std::size_t i=0;i<count;++i) emit(batch[i],values[i],seconds,count);
            if(index==0) {
                report_middle("first_result");
                const auto stats=snapshot.layer_statistics();
                std::cerr<<"granular_layers="<<stats.layers<<" granular_carriers="<<stats.carriers<<" contraction_regions="<<stats.regions
                    <<" layer_merges="<<stats.merges<<" layer_eliminated="<<stats.eliminated
                    <<" compiled_carriers="<<stats.compiled_carriers<<" parent_execution="<<(stats.parent_uses_layers?"layer":"global")<<" stored_units="<<stats.message_units<<'\n';
            }
            index+=count;
        }
        report_middle("final");
        std::cerr<<"records="<<completed<<" elapsed_s="<<elapsed(started)<<" queried_probability_sum="<<sum<<'\n';
#ifdef CARRIER_ITER_WEBGPU
        const auto stats=ComputeExecutor::statistics();
        if(stats.sliced_queries) std::cerr<<"gpu_sliced_queries="<<stats.sliced_queries
            <<" gpu_key_batches="<<stats.sliced_key_batches<<" gpu_keys="<<stats.sliced_keys
            <<" gpu_skipped_dispatches="<<stats.sliced_skipped_dispatches
            <<" gpu_upload_bytes="<<stats.upload_bytes<<" gpu_constant_upload_bytes="<<stats.sliced_constant_upload_bytes
            <<" gpu_plan_builds="<<stats.sliced_plan_builds<<" gpu_plan_hits="<<stats.sliced_plan_hits
            <<" gpu_arena_bytes="<<stats.sliced_arena_bytes<<" gpu_retained_bytes="<<stats.sliced_retained_bytes
            <<" gpu_memo_nodes="<<stats.sliced_memo_nodes<<" gpu_outer_queries="<<stats.sliced_outer_queries
            <<" gpu_executed_lanes="<<stats.sliced_executed_lanes<<" gpu_uniform_cells="<<stats.sliced_uniform_cells
            <<" hybrid_cpu_lanes="<<stats.hybrid_cpu_lanes<<" hybrid_gpu_lanes="<<stats.hybrid_gpu_lanes
            <<" hybrid_cpu_workers="<<stats.hybrid_cpu_workers<<" hybrid_cpu_tensor_tasks="<<stats.hybrid_cpu_tensor_tasks<<'\n';
#endif
    } catch(const std::exception& error) {std::cerr<<"random_circuit_iter: "<<error.what()<<'\n';return 1;}
}
