#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <boost/random/seed_seq.hpp>
#include <boost/random/uniform_int_distribution.hpp>
#include <iostream>
#include "carrier/common/execution/compute_backend.hpp"
#include <string_view>
#include "carrier/common/execution/parallel.hpp"

namespace {
using namespace carrier;
struct Options { Integer qubits=4, depth=4, shots=1000, seed=42; bool profile=false; };

void usage() {
    std::cout << "Usage: random_circuit [--qubits N] [--depth N] [--shots N] [--seed N]\n"
                 "  -q, --qubits N  Register width (default: 4, positive)\n"
                 "  -d, --depth N   Alternating single-qubit / CX layers (default: 4)\n"
                 "  --shots N      Number of samples (default: 1000; 0 compiles only)\n"
                 "  --seed N       Nonnegative reproducible seed (default: 42)\n"
                 "  --backend MODE cpu|gpu|hybrid|auto (default: auto)\n"
                 "  --profile      Print contraction cache and DD counters\n"
                 "  -h, --help     Show this help\n";
}
Integer decimal(std::string_view text) {
    if (text.empty()) throw std::invalid_argument("empty numeric argument");
    Integer value=0;
    for (char c:text) {
        if (c<'0' || c>'9') throw std::invalid_argument("arguments must be nonnegative decimal integers");
        value=value*10+(c-'0');
    }
    return value;
}
std::string bitstring(Integer key, const Integer& qubits) {
    std::string text(detail::index(qubits),'0');
    for (std::size_t i=text.size(); i>0; --i) {
        if ((key&1)!=0) text[i-1]='1';
        key >>= 1;
    }
    return text;
}
}
int main(int argc, char** argv) {
    try {
        Options options;
        for (int i=1;i<argc;++i) {
            const std::string_view flag(argv[i]);
            if (flag=="--help" || flag=="-h") { usage(); return 0; }
            if(flag=="--profile") {options.profile=true;continue;}
            if(flag=="--backend") {
                if(++i==argc) throw std::invalid_argument("missing backend");
                const std::string_view backend(argv[i]);
                ComputeExecutor::select(parse_compute_backend(backend));
                continue;
            }
            Integer* target=nullptr;
            if (flag=="--qubits" || flag=="-q") target=&options.qubits;
            else if (flag=="--depth" || flag=="-d") target=&options.depth;
            else if (flag=="--shots") target=&options.shots;
            else if (flag=="--seed") target=&options.seed;
            else throw std::invalid_argument("unknown flag: "+std::string(flag));
            if (++i==argc) throw std::invalid_argument("missing value for "+std::string(flag));
            *target=decimal(argv[i]);
        }
        if (options.qubits==0) throw std::invalid_argument("qubits must be positive");
        (void)detail::index(options.qubits);
        if(is_gpu_backend(ComputeExecutor::selected()))
            std::cerr << "webgpu_adapter=" << ComputeExecutor::initialize() << '\n';
        boost::random::mt19937 random;
        std::vector<boost::random::mt19937::result_type> words;
        Integer seed=options.seed;
        do {
            words.push_back((seed&Integer("4294967295")).convert_to<boost::random::mt19937::result_type>());
            seed >>= 32;
        } while (seed!=0);
        boost::random::seed_seq sequence(words.begin(),words.end());
        random.seed(sequence);
        auto session=Carrier::quantum(options.qubits).session();
        const Real pi=acos(Real(-1));
        Integer gates=0;
        std::cout << "qubits=" << options.qubits << " depth=" << options.depth
                  << " shots=" << options.shots << " seed=" << options.seed
                  << " workers=" << Parallel::concurrency() << std::endl;
        for (Integer layer=0;layer<options.depth;++layer) {
            if ((layer&1)==0 || options.qubits==1) {
                for (Integer q=0;q<options.qubits;++q) {
                    const Integer choice=Integer(random())&3;
                    if (choice==0) session.gate("h",{q});
                    else {
                        const Real angle=2*pi*static_cast<Real>(random() >> 8)*0x1p-24f-pi;
                        session.gate(choice==1?"rx":choice==2?"ry":"rz",{q},{angle});
                    }
                    ++gates;
                }
            } else {
                // Random matching on a fully connected register; no shared wire within a layer.
                std::vector<Integer> targets(detail::index(options.qubits));
                for (std::size_t i=0;i<targets.size();++i) targets[i]=i;
                for (std::size_t i=targets.size();i>1;--i) {
                    boost::random::uniform_int_distribution<std::size_t> pick(0,i-1);
                    std::swap(targets[i-1],targets[pick(random)]);
                }
                for (std::size_t i=0;i+1<targets.size();i+=2) {
                    session.gate("cx",{targets[i],targets[i+1]});
                    ++gates;
                }
            }
        }
        auto state=session.compile();
        std::cout << "generated_gates=" << gates << " compiled_operations="
                  << state.circuit().operations().size() << std::endl;
        if (options.shots==0) return 0;
        std::cout << "preparing distribution..." << std::endl;
        auto distribution=state.distribution();
        auto sampler=state.sampling().sampler(distribution,options.seed);
        std::cout << "sampling " << options.shots << " shots..." << std::endl;
        const auto result=sampler.sample(options.shots,[&](const Integer& shot,const Integer& key) {
            std::cout << "shot " << shot << '/' << options.shots << ": "
                      << bitstring(key,options.qubits) << std::endl;
        });
        if(options.profile) for(const auto& [name,value]:distribution.contraction_statistics())
            std::cerr << "profile_" << name << "=" << value << '\n';
        if(options.profile) {
            const auto gpu=ComputeExecutor::statistics();
            std::cerr << "profile_gpu_dispatches=" << gpu.dispatches << "\nprofile_gpu_jobs=" << gpu.jobs
                      << "\nprofile_hybrid_cpu_lanes=" << gpu.hybrid_cpu_lanes
                      << "\nprofile_hybrid_gpu_lanes=" << gpu.hybrid_gpu_lanes
                      << "\nprofile_hybrid_cpu_workers=" << gpu.hybrid_cpu_workers
                      << "\nprofile_hybrid_cpu_tensor_tasks=" << gpu.hybrid_cpu_tensor_tasks
                      << "\nprofile_gpu_upload_bytes=" << gpu.upload_bytes << "\nprofile_gpu_download_bytes=" << gpu.download_bytes << '\n';
        }
        std::cout << "probability_queries=" << result.probability_queries << "\nbitstring count\n";
        for (const auto& [key,count]:result.counts)
            std::cout << bitstring(key,options.qubits) << ' ' << count << '\n';
    } catch (const std::exception& error) {
        std::cerr << "random_circuit: " << error.what() << "\nUse --help for usage.\n";
        return 1;
    }
}
