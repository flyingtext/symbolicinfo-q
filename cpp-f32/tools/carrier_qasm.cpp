// carrier_qasm: OpenQASM file -> Carrier session -> compile (contraction) -> sample/amplitude.
//   front   : QASM text recognition and lowering to GateLibrary primitives
//   dynamics: deferred session commands (gate enqueue)
//   middle  : session compile (lowering/lifting/contraction of the deferred circuit)
//   back    : Born distribution, conditional sampling, amplitude evaluation
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/representation/deferred/front/qasm_frontend.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#if __has_include("carrier/common/execution/compute_backend.hpp")
#include "carrier/common/execution/compute_backend.hpp"
#define CARRIER_QASM_GPU 1
#endif
#if __has_include("carrier/common/numeric/float_lanes.hpp")
#include "carrier/common/numeric/float_lanes.hpp"
#define CARRIER_QASM_LANES 1
#endif
#include "carrier/common/execution/progress.hpp"
#include "carrier/common/execution/run_telemetry.hpp"
#include "carrier_qasm_build_info.hpp"
#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <thread>
#include <sys/resource.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

using namespace carrier;
namespace {
using Clock=std::chrono::steady_clock;

#ifndef CARRIER_QASM_FLAVOR
#define CARRIER_QASM_FLAVOR "carrier"
#endif

// ------------------------------------------------------------------ logging
std::string csv_field(const std::string& s) {
    if(s.find_first_of(",\"\n\r")==std::string::npos)return s;
    std::string o="\"";for(char c:s){if(c=='"')o+='"';o+=c;}return o+'"';
}
std::size_t counted_total(const Integer& total) {
    return total<=std::numeric_limits<std::size_t>::max()?total.convert_to<std::size_t>():0;
}
std::string fixed3(double v){std::ostringstream s;s<<std::fixed<<std::setprecision(3)<<v;return s.str();}

// Console/file log at `level`.
class Logger {
public:
    QasmLogLevel level=QasmLogLevel::info;
    std::ostream* out=&std::cerr;
    std::unique_ptr<std::ofstream> file;
    Clock::time_point start=Clock::now();
    bool console(QasmLogLevel l) const {return l<=level;}
    bool enabled(QasmLogLevel l) const {return l<=level;}
    void write(QasmLogLevel l, std::string_view stage, const std::string& message) const;
};
Logger logger;
void info(std::string_view stage,const std::string& m){logger.write(QasmLogLevel::info,stage,m);}
void debug(std::string_view stage,const std::string& m){logger.write(QasmLogLevel::debug,stage,m);}
void trace(std::string_view stage,const std::string& m){logger.write(QasmLogLevel::trace,stage,m);}
void warn(std::string_view stage,const std::string& m){logger.write(QasmLogLevel::warn,stage,m);}

double ms_since(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
class OutputTimer {
public:
    explicit OutputTimer(double& total):total_(total),start_(Clock::now()) {}
    ~OutputTimer() {total_+=ms_since(start_);}
private:
    double& total_;
    Clock::time_point start_;
};
std::string ms(double v){std::ostringstream s;s<<std::fixed<<std::setprecision(3)<<v<<" ms";return s.str();}

// ------------------------------------------------------------------ memory
// Process memory: resident set, physical footprint (macOS: phys_footprint, the
// figure Activity Monitor reports; elsewhere = RSS) and the process peak RSS.
struct MemorySample { std::uint64_t rss=0, footprint=0, peak=0, gpu_arena=0, gpu_retained=0; bool gpu=false; };
MemorySample memory_now() {
    MemorySample m;
#if defined(__APPLE__)
    task_vm_info_data_t vm{};mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
    if(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&vm),&count)==KERN_SUCCESS) {
        m.rss=vm.resident_size;m.footprint=vm.phys_footprint;
    }
#elif defined(__linux__)
    if(std::ifstream statm("/proc/self/statm");statm) {
        std::uint64_t size=0,resident=0;statm>>size>>resident;
        m.rss=resident*std::uint64_t(sysconf(_SC_PAGESIZE));m.footprint=m.rss;
    }
#endif
    rusage usage{};
    if(getrusage(RUSAGE_SELF,&usage)==0) {
#if defined(__APPLE__)
        m.peak=std::uint64_t(usage.ru_maxrss);          // bytes on macOS
#else
        m.peak=std::uint64_t(usage.ru_maxrss)*1024;     // KiB on Linux
#endif
    }
    m.peak=std::max(m.peak,m.rss);
#ifdef CARRIER_QASM_GPU
    if(is_gpu_backend(ComputeExecutor::selected())) {
        // Arena/retained bytes describe the most recent sliced GPU query.
        const auto g=ComputeExecutor::statistics();
        m.gpu=true;m.gpu_arena=g.sliced_arena_bytes;m.gpu_retained=g.sliced_retained_bytes;
    }
#endif
    return m;
}
void Logger::write(QasmLogLevel l, std::string_view stage, const std::string& message) const {
    if(!enabled(l))return;
    const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    if(console(l)) {
        std::ostringstream line;
        line<<"[+"<<std::fixed<<std::setprecision(3)<<std::setw(11)<<ms<<" ms] "
            <<std::left<<std::setw(5)<<qasm_log_level_name(l)<<' '<<std::setw(8)<<stage<<"| "<<message<<'\n';
        std::lock_guard lock(progress_detail::state().mutex);
        *out<<line.str()<<std::flush;
    }
}
std::string bytes_str(std::uint64_t b) {
    std::ostringstream s;s<<std::fixed<<std::setprecision(2);
    if(b>=(1ull<<30))s<<double(b)/double(1ull<<30)<<" GiB";
    else if(b>=(1ull<<20))s<<double(b)/double(1ull<<20)<<" MiB";
    else if(b>=(1ull<<10))s<<double(b)/double(1ull<<10)<<" KiB";
    else s<<b<<" B";
    return s.str();
}
std::string delta_str(std::uint64_t now,std::uint64_t before) {
    return now>=before?"+"+bytes_str(now-before):"-"+bytes_str(before-now);
}
std::string memory_str(const MemorySample& m,const MemorySample* previous=nullptr) {
    std::string s="mem rss="+bytes_str(m.rss);
    if(previous)s+=" ("+delta_str(m.rss,previous->rss)+")";
    s+=" footprint="+bytes_str(m.footprint);
    if(previous)s+=" ("+delta_str(m.footprint,previous->footprint)+")";
    s+=" peak="+bytes_str(m.peak);
    if(m.gpu)s+=" gpu_arena="+bytes_str(m.gpu_arena)+" gpu_retained="+bytes_str(m.gpu_retained);
    return s;
}
// Tracks the per-record delta and the extremes over a streaming stage.
struct MemoryTrack {
    MemorySample start=memory_now(),last=start,max_seen=start,previous=start;
    std::string step() {
        const auto now=memory_now();previous=last;
        const auto text=memory_str(now,&last);
        max_seen.rss=std::max(max_seen.rss,now.rss);max_seen.footprint=std::max(max_seen.footprint,now.footprint);
        max_seen.gpu_arena=std::max(max_seen.gpu_arena,now.gpu_arena);max_seen.gpu_retained=std::max(max_seen.gpu_retained,now.gpu_retained);
        last=now;return text;
    }
    // rss,rss_delta,footprint,footprint_delta,peak,gpu_arena,gpu_retained (deltas vs the previous record)
    std::string csv_full() const {
        auto delta=[](std::uint64_t a,std::uint64_t b){return std::to_string(std::int64_t(a)-std::int64_t(b));};
        return std::to_string(last.rss)+','+delta(last.rss,previous.rss)+','+std::to_string(last.footprint)+','+delta(last.footprint,previous.footprint)
            +','+std::to_string(last.peak)+','+std::to_string(last.gpu_arena)+','+std::to_string(last.gpu_retained);
    }
    std::string csv() const {
        return std::to_string(last.rss)+','+std::to_string(last.footprint)+','+std::to_string(last.peak)
            +','+std::to_string(last.gpu_arena)+','+std::to_string(last.gpu_retained);
    }
    std::string summary() const {
        return "memory rss "+bytes_str(start.rss)+" -> "+bytes_str(last.rss)+" ("+delta_str(last.rss,start.rss)+", max "+bytes_str(max_seen.rss)
            +"), footprint "+bytes_str(start.footprint)+" -> "+bytes_str(last.footprint)+" (max "+bytes_str(max_seen.footprint)+"), process peak "+bytes_str(last.peak)
            +(last.gpu?", gpu arena max "+bytes_str(max_seen.gpu_arena)+" retained max "+bytes_str(max_seen.gpu_retained):"");
    }
};

// Logs begin at debug and the elapsed time at info; failures are reported once.
class Stage {
public:
    Stage(std::string stage,std::string what,std::size_t total=0,std::string_view wide_total={}):stage_(std::move(stage)),what_(std::move(what)),begin_(Clock::now()),
        exceptions_(std::uncaught_exceptions()),memory_(memory_now()),progress_(stage_,total,true,what_,wide_total) {debug(stage_,"begin "+what_+" | "+memory_str(memory_));}
    ~Stage() {
        const auto now=memory_now();
        if(std::uncaught_exceptions()>exceptions_)logger.write(QasmLogLevel::error,stage_,"failed "+what_+" after "+ms(ms_since(begin_))+" | "+memory_str(now,&memory_));
        else info(stage_,"done  "+what_+" in "+ms(ms_since(begin_))+" | "+memory_str(now,&memory_));
    }
    void completed(std::size_t amount=1) {progress_.completed(amount);}
    void completed_decimal(const Integer& count) {progress_.completed_decimal(count);}
    double elapsed() const {return ms_since(begin_);}
private:
    std::string stage_,what_;Clock::time_point begin_;int exceptions_;MemorySample memory_;ProgressScope progress_;
};

template<class T> std::string str(const T& v){std::ostringstream s;s<<v;return s.str();}
std::string real_str(const Real& v,int precision){std::ostringstream s;s<<std::setprecision(precision)<<v;return s.str();}

// ------------------------------------------------------------------ options
enum class Mode { shot, iter };
struct Options {
    std::string input;
    Mode mode=Mode::shot; bool mode_given=false;
    Integer limit=1; bool limit_given=false;
    std::string start, end;   // --start/--end: key range [start, end), resolved once the width is known
    std::vector<std::string> keys;
    std::string keys_file;    // --keys-file: one decimal key per line, read once the width is known
    std::size_t batch=0, log_every=1, keep_amplitudes=4096;
    std::string records;
    Integer shots=1024;
    std::optional<Integer> seed;
    bool probabilities=false, prefer_native=true;
    std::size_t max_exact_bits=16, top=64;
    int precision=10;
    std::string json, backend="cpu";
    std::vector<std::filesystem::path> include_paths;
    bool report=true;         // result.csv + README.md beside the input (or in --report-dir)
    std::string report_dir;
    std::string machine;      // --machine: README machine label (default: detected)
    std::string command_line;
    optimization::Policy optimizations;
};
void usage(std::ostream& o) {
    o<<"usage: carrier_qasm FILE.qasm [--mode shot|iter] [options]\n"
       "mode shot (default): Born sampling of the measured bits, each shot logged as it is drawn\n"
       "  --shots N             number of samples (default 1024)\n"
       "  --seed N              sampler seed (default: nondeterministic)\n"
       "mode iter: amplitude iteration <key|psi>, each amplitude logged as its batch completes\n"
       "  --limit N             keys 0..N-1 (default 1; -1 = all 2^n keys)\n"
       "  --start K             first key of the range (inclusive, default 0); with --limit N\n"
       "                        the range is K..K+N-1\n"
       "  --end K               end of the range (exclusive; -1 = 2^n); excludes --limit\n"
       "                        K = decimal index or n bits q[n-1]..q[0], as for --key\n"
       "  --key K               K = n bits written q[n-1]..q[0], or a decimal index (repeatable;\n"
       "                        excludes --limit). --amplitude is an alias, --statevector = --limit -1\n"
       "  --keys-file PATH      read keys from PATH, one decimal index per line (blank lines and\n"
       "                        '#' comments skipped); appended after --key, excludes --limit/--start/--end\n"
       "  --batch N             keys per amplitude batch after the first (default: lane width)\n"
       "  --keep N              keep at most N amplitudes for the summary/JSON (default 4096)\n"
       "live output (both modes)\n"
       "  --log-every N         log every N-th result as it arrives (default 1, 0 = none);\n"
       "                        N > 1 adds 10% progress lines with rate and ETA\n"
       "  --records PATH        stream every result as a CSV line (flushed per record)\n"
       "other\n"
       "  --probabilities       exact Born probabilities of the measured bits\n"
       "  --max-exact-bits N    limit for --probabilities enumeration (default 16)\n"
       "  --top N               print the N most frequent outcomes (default 64, 0 = all)\n"
       "  --precision N         digits for printed reals (default 10)\n"
       "  --json PATH           also write results as JSON\n"
       "  --opt-on ID|all       enable a registered optimization (repeatable)\n"
       "  --opt-off ID|all      disable a registered optimization (repeatable)\n"
       "                        Four-digit IDs. Last override wins. Omitted IDs use their defaults.\n"
       "report (written beside the QASM file unless --no-report)\n"
       "  README.md             run summary, file roles, timing, results, license\n"
       "  result.csv            every shot / amplitude with timing and memory per record\n"
       "  counts.csv            per-outcome counts and exact probabilities (shot mode)\n"
       "  --report-dir DIR      write the report to DIR (default: the QASM file's directory)\n"
       "  --no-report           do not write the report files\n"
       "  --machine TEXT        machine label for README.md (default: detected, e.g. Mac mini, Apple M4, 16 GB)\n"
       "  -I DIR                extra include search directory\n"
       "  --expand-user-gates   expand user gate bodies even if a native primitive matches\n"
#ifdef CARRIER_QASM_GPU
       "  --backend B           cpu | gpu | hybrid | auto (default cpu)\n"
#endif
       "  --log-level L         error | warn | info | debug | trace (default info)\n"
       "  Progress at info includes periodic updates; debug adds stage events.\n"
       "  -v / -vv              shorthand for debug / trace\n"
       "  -q                    errors only\n"
       "  --log-file PATH       write the log to PATH instead of stderr\n";
    const auto ids=optimization::Policy::integrated_ids();
    o<<"Runtime optimization IDs in this build ("<<ids.size()<<")\n";
    for(std::size_t i=0;i<ids.size();++i)
        o<<(i%12==0?"  ":" ")<<ids[i]<<(i%12==11 || i+1==ids.size()?"\n":"");
    o<<"See docs/optimizations/ for the optimization catalog.\n";
}
Options parse_options(int argc,char** argv) {
    Options o;
    auto value=[&](int& i)->std::string{if(i+1>=argc)throw std::invalid_argument(std::string(argv[i])+" needs a value");return argv[++i];};
    for(int i=1;i<argc;++i) {
        const std::string a=argv[i];
        if(a=="-h" || a=="--help"){usage(std::cout);std::exit(0);}
        else if(a=="--opt-on" || a=="--opt-off") {
            const auto id=value(i);
            const bool enabled=a=="--opt-on";
            if(id=="all") {
                for(auto registered:optimization::Policy::integrated_ids())
                    o.optimizations=o.optimizations.with(registered,enabled);
            } else {
                if(!optimization::Policy::integrated(id))
                    throw std::invalid_argument(a+": optimization "+id+" is unavailable in this build");
                o.optimizations=o.optimizations.with(id,enabled);
            }
        }
        else if(a=="--shots"){o.shots=Integer(value(i));if(o.shots<0)throw std::invalid_argument("--shots must be >= 0");}
        else if(a=="--seed")o.seed=Integer(value(i));
        else if(a=="--probabilities")o.probabilities=true;
        else if(a=="--max-exact-bits")o.max_exact_bits=std::stoul(value(i));
        else if(a=="--mode"){const auto m=value(i);if(m=="shot"||m=="shots")o.mode=Mode::shot;else if(m=="iter")o.mode=Mode::iter;
            else throw std::invalid_argument("--mode must be shot or iter");o.mode_given=true;}
        else if(a=="--limit"||a=="--entries"){const auto v=value(i);o.limit=v=="-1"?Integer(-1):Integer(v);if(o.limit<-1)throw std::invalid_argument("--limit must be >= -1");o.limit_given=true;}
        else if(a=="--start")o.start=value(i);
        else if(a=="--end")o.end=value(i);
        else if(a=="--key"||a=="--amplitude")o.keys.push_back(value(i));
        else if(a=="--keys-file")o.keys_file=value(i);
        else if(a=="--statevector"){o.limit=-1;o.limit_given=true;}
        else if(a=="--batch"){o.batch=std::stoul(value(i));if(!o.batch)throw std::invalid_argument("--batch must be positive");}
        else if(a=="--keep")o.keep_amplitudes=std::stoul(value(i));
        else if(a=="--log-every")o.log_every=std::stoul(value(i));
        else if(a=="--records")o.records=value(i);
        else if(a=="--top")o.top=std::stoul(value(i));
        else if(a=="--precision")o.precision=std::stoi(value(i));
        else if(a=="--json")o.json=value(i);
        else if(a=="--report-dir")o.report_dir=value(i);
        else if(a=="--no-report")o.report=false;
        else if(a=="--machine")o.machine=value(i);
        else if(a=="-I")o.include_paths.emplace_back(value(i));
        else if(a=="--expand-user-gates")o.prefer_native=false;
        else if(a=="--backend")o.backend=value(i);
        else if(a=="--log-level"){auto l=parse_qasm_log_level(value(i));if(!l)throw std::invalid_argument("unknown log level");logger.level=*l;}
        else if(a=="-v")logger.level=QasmLogLevel::debug;
        else if(a=="-vv")logger.level=QasmLogLevel::trace;
        else if(a=="-q")logger.level=QasmLogLevel::error;
        else if(a=="--log-file"){logger.file=std::make_unique<std::ofstream>(value(i));if(!*logger.file)throw std::runtime_error("cannot open log file");logger.out=logger.file.get();}
        else if(!a.empty() && a[0]=='-')throw std::invalid_argument("unknown option "+a);
        else if(o.input.empty())o.input=a;
        else throw std::invalid_argument("more than one input file");
    }
    if(o.input.empty())throw std::invalid_argument("missing input file");
    for(int i=0;i<argc;++i) {
        std::string a=argv[i];
        if(a.find_first_of(" \t\"'")!=std::string::npos)a="'"+a+"'";
        o.command_line+=(i?" ":"")+a;
    }
    const bool range_given=!o.start.empty() || !o.end.empty();
    const bool keys_given=!o.keys.empty() || !o.keys_file.empty();
    const bool iter_options=o.limit_given || range_given || keys_given || o.batch;
    if(iter_options && !o.mode_given)o.mode=Mode::iter;
    if(iter_options && o.mode!=Mode::iter)throw std::invalid_argument("--limit/--start/--end/--key/--keys-file/--statevector/--batch need --mode iter");
    if(o.limit_given && keys_given)throw std::invalid_argument("--key/--keys-file and --limit are mutually exclusive");
    if(range_given && keys_given)throw std::invalid_argument("--key/--keys-file and --start/--end are mutually exclusive");
    if(!o.end.empty() && o.limit_given)throw std::invalid_argument("--end and --limit are mutually exclusive");
    if(!o.end.empty() && !o.limit_given)o.limit=-1;   // --end alone: range runs to --end
#ifndef CARRIER_QASM_GPU
    if(o.backend!="cpu")throw std::invalid_argument("this build has no GPU backend; --backend must be cpu");
#endif
    return o;
}

// ------------------------------------------------------------------ result helpers
// Carrier keys: bit i of the key is qubit i (AmplitudeEvaluator::parse reads q[n-1]..q[0]).
// Classical strings follow the OpenQASM/Qiskit convention: last register first,
// each register printed from its highest bit to bit 0, registers separated by spaces.
std::string classical_string(const QasmProgram& p,const std::vector<bool>& bits) {
    std::string s;
    for(auto r=p.classical.rbegin();r!=p.classical.rend();++r) {
        if(!s.empty())s+=' ';
        for(std::size_t i=r->size;i-->0;)s+=bits[r->offset+i]?'1':'0';
    }
    return s;
}
std::string outcome(const QasmProgram& p,const Integer& key) {
    std::vector<bool> bits(p.clbits,false);
    for(const auto& m:p.measurements)bits[m.clbit]=bit_test(key,unsigned(m.qubit));
    return classical_string(p,bits);
}
std::string key_bits(const Integer& key,std::size_t n) {
    std::string s(n,'0');for(std::size_t q=0;q<n;++q)if(bit_test(key,unsigned(q)))s[n-1-q]='1';return s;
}
std::string json_escape(const std::string& s){std::string o;for(char c:s){if(c=='"'||c=='\\')o+='\\';o+=c;}return o;}
std::string operation_kind(const QuantumOperation& op) {
    return std::visit([](const auto& v)->std::string{
        using T=std::decay_t<decltype(v)>;
        if constexpr(std::is_same_v<T,Gate>) return v.diagonal()?"gate(diagonal)":v.monomial()?"gate(monomial)":"gate(dense)";
        else if constexpr(std::is_same_v<T,ControlledGate>) return "controlled";
        else if constexpr(std::is_same_v<T,PhasePolynomial>) return "phase_polynomial";
        else if constexpr(std::is_same_v<T,WalshDiagonal>) return "walsh_diagonal";
        else if constexpr(std::is_same_v<T,QuantumFilter>) return "filter";
        else return "other";
    },op);
}
std::string local_time_str() {
    const std::time_t t=std::time(nullptr);std::tm tm{};localtime_r(&t,&tm);
    std::ostringstream s;s<<std::put_time(&tm,"%Y-%m-%d %H:%M:%S %z");return s.str();
}
std::string precision_str() {
    std::ostringstream s;
    if constexpr(std::is_same_v<Real,float>) s<<"**f32** — IEEE-754 binary32 `float`";
    else if constexpr(std::is_same_v<Real,double>) s<<"**f64** — IEEE-754 binary64 `double`";
    else s<<"**arbitrary precision** — boost `cpp_dec_float`";
    s<<" (digits10="<<std::numeric_limits<Real>::digits10<<", epsilon="<<std::numeric_limits<Real>::epsilon()<<")";
    return s.str();
}
std::string precision_short() {
    if constexpr(std::is_same_v<Real,float>) return "f32";
    else if constexpr(std::is_same_v<Real,double>) return "f64";
    else return "arbitrary-precision ("+std::to_string(std::numeric_limits<Real>::digits10)+"-digit)";
}
// Machine description for the report: model, chip and installed memory.
std::string trim(std::string s) {
    const auto b=s.find_first_not_of(" \t\r\n");if(b==std::string::npos)return "";
    return s.substr(b,s.find_last_not_of(" \t\r\n")-b+1);
}
std::string machine_str() {
    std::string model,chip;std::uint64_t memory=0;
#if defined(__APPLE__)
    auto sysctl_string=[](const char* name){
        std::size_t size=0;if(sysctlbyname(name,nullptr,&size,nullptr,0)!=0 || !size)return std::string();
        std::string v(size,'\0');if(sysctlbyname(name,v.data(),&size,nullptr,0)!=0)return std::string();
        return trim(v.c_str());
    };
    chip=sysctl_string("machdep.cpu.brand_string");
    const auto identifier=sysctl_string("hw.model");
    std::size_t size=sizeof(memory);sysctlbyname("hw.memsize",&memory,&size,nullptr,0);
    // Marketing name (e.g. "Mac mini") is only exposed by system_profiler.
    if(FILE* pipe=popen("/usr/sbin/system_profiler SPHardwareDataType 2>/dev/null","r")) {
        char buffer[512];
        while(std::fgets(buffer,sizeof buffer,pipe)) {
            const std::string line=buffer;
            if(const auto at=line.find("Model Name:");at!=std::string::npos){model=trim(line.substr(at+11));break;}
        }
        pclose(pipe);
    }
    if(model.empty())model=identifier;
    else if(!identifier.empty())model+=" ("+identifier+")";
#elif defined(__linux__)
    if(std::ifstream cpu("/proc/cpuinfo");cpu)
        for(std::string line;std::getline(cpu,line);)
            if(line.rfind("model name",0)==0){chip=trim(line.substr(line.find(':')+1));break;}
    if(std::ifstream dmi("/sys/devices/virtual/dmi/id/product_name");dmi)std::getline(dmi,model),model=trim(model);
    memory=std::uint64_t(sysconf(_SC_PHYS_PAGES))*std::uint64_t(sysconf(_SC_PAGESIZE));
#endif
    std::string s=model;
    if(!chip.empty())s+=(s.empty()?"":", ")+chip;
    if(memory)s+=(s.empty()?"":", ")+std::to_string((memory+(1ull<<29))>>30)+" GB";
    s+=(s.empty()?"":", ")+std::to_string(std::thread::hardware_concurrency())+" threads";
    return s;
}
std::string histogram_str(const std::map<std::string,std::size_t>& h) {
    std::vector<std::pair<std::string,std::size_t>> v(h.begin(),h.end());
    std::stable_sort(v.begin(),v.end(),[](auto& a,auto& b){return a.second>b.second;});
    std::string s;for(const auto& [k,n]:v)s+=(s.empty()?"":", ")+k+"="+std::to_string(n);
    return s.empty()?"(none)":s;
}
} // namespace

int main(int argc,char** argv) {
    Options opt;
    try {opt=parse_options(argc,argv);}
    catch(const std::exception& e){std::cerr<<"carrier_qasm: "<<e.what()<<"\n";usage(std::cerr);return 2;}
    const auto total_begin=Clock::now();
    std::ofstream metadata;
    try {
        std::filesystem::path report_dir;
        if(opt.report) {
            report_dir=opt.report_dir.empty()?std::filesystem::path(opt.input).parent_path():std::filesystem::path(opt.report_dir);
            if(report_dir.empty())report_dir=".";
            std::filesystem::create_directories(report_dir);
        }
        std::ofstream plans,stages,slice_payloads,representation_counts,gauss;
        if(opt.report) {
            metadata.open(report_dir/"run_metadata.csv");
            plans.open(report_dir/"contraction_plans.csv");
            stages.open(report_dir/"stages.csv");
            slice_payloads.open(report_dir/"slice_payloads.csv");
            representation_counts.open(report_dir/"representation_counts.csv");
            gauss.open(report_dir/"gauss_phase.csv");
            if(!metadata || !plans || !stages || !slice_payloads || !representation_counts || !gauss)throw std::runtime_error("cannot open run telemetry in "+report_dir.string());
            metadata<<"field,value\n";
        }
        RunTelemetry telemetry(opt.report?&plans:nullptr,opt.report?&stages:nullptr,
                               opt.report?&slice_payloads:nullptr,opt.report?&representation_counts:nullptr,opt.report?&gauss:nullptr);
        auto metric=[&](std::string_view name,const auto& value) {
            if(metadata.is_open()) metadata<<name<<','<<csv_field(str(value))<<'\n';
        };
        metric("input",opt.input);
        metric("command",opt.command_line);
        metric("carrier_commit",CARRIER_BUILD_COMMIT);
        metric("source_worktree",CARRIER_BUILD_WORKTREE);
        metric("build_flavor",CARRIER_QASM_FLAVOR);
        metric("build_configuration",CARRIER_BUILD_CONFIG);
        metric("build_compiler",CARRIER_BUILD_COMPILER);
        metric("backend_requested",opt.backend);
        metric("numeric_precision",precision_str());
        metric("numeric_implementation",std::is_same_v<Real,float>?"IEEE-754 binary32 float":"Boost cpp_dec_float<100>");
        metric("integer_implementation","Boost cpp_int");
        metric("repetitions",1);
        std::string optimizations_on,optimizations_off;
        for(auto id:optimization::Policy::integrated_ids()) {
            const auto choice=opt.optimizations.choice(id);
            if(choice==optimization::Policy::Choice::inherit) continue;
            auto& list=choice==optimization::Policy::Choice::on?optimizations_on:optimizations_off;
            if(!list.empty())list+=' ';
            list+=id;
        }
        metric("optimizations_on",optimizations_on);
        metric("optimizations_off",optimizations_off);
        metric("mode",opt.mode==Mode::shot?"shot":"iter");
        metric("status","started");
        if(metadata.is_open())metadata.flush();
        // ------------------------------------------------------------ environment
        info("env","carrier_qasm ["+std::string(CARRIER_QASM_FLAVOR)+"] input="+opt.input+" | "+memory_str(memory_now()));
        debug("env","Real: digits10="+std::to_string(std::numeric_limits<Real>::digits10)+" epsilon="
              +str(std::numeric_limits<Real>::epsilon())+"; Integer: boost cpp_int; hardware threads="
              +std::to_string(std::thread::hardware_concurrency()));
        info("env",opt.mode==Mode::shot
              ?"mode=shot shots="+str(opt.shots)+" seed="+(opt.seed?str(*opt.seed):std::string("random"))
              :"mode=iter "+(opt.keys.empty() && opt.keys_file.empty()?"limit="+(opt.limit<0?std::string("all"):str(opt.limit))
                +(opt.start.empty()?std::string():" start="+opt.start)+(opt.end.empty()?std::string():" end="+opt.end)
                :"keys="+std::to_string(opt.keys.size())+(opt.keys_file.empty()?std::string():" keys-file="+opt.keys_file)));
        debug("env","probabilities="+std::string(opt.probabilities?"on":"off")+" log-every="+std::to_string(opt.log_every)
              +" records="+(opt.records.empty()?std::string("off"):opt.records)+" log-level="+std::string(qasm_log_level_name(logger.level)));
        ProgressReporter progress(logger.enabled(QasmLogLevel::info),*logger.out,
                                  logger.enabled(QasmLogLevel::debug),std::chrono::seconds(5));
#ifdef CARRIER_QASM_GPU
        {
            Stage s("env","backend selection ("+opt.backend+")");
            ComputeExecutor::select(parse_compute_backend(opt.backend));
            if(is_gpu_backend(ComputeExecutor::selected())) info("env","GPU: "+ComputeExecutor::initialize());
            else info("env","compute backend: "+opt.backend);
        }
#endif
        // ------------------------------------------------------------ front
        QasmFrontendOptions fo;
        fo.verbosity=logger.level;fo.prefer_native=opt.prefer_native;fo.include_paths=opt.include_paths;
        fo.log=[](QasmLogLevel l,const std::string& m){logger.write(l,"front",m);};
        QasmProgram program;
        double front_ms=0,dynamics_ms=0,middle_ms=0,distribution_ms=0,run_ms=0,probabilities_ms=0;
        double output_ms=0,query_compute_ms=0;
        std::optional<double> first_result_ms;
        Integer probability_queries=0;
        {
            Stage s("front","parse + lower "+opt.input);
            program=QasmFrontend(fo).parse_file(opt.input);
            front_ms=s.elapsed();
        }
        const auto& st=program.statistics;
        std::size_t multi=0;for(const auto& g:program.gates)if(g.qubits.size()>=2)++multi;
        info("front","source: "+std::to_string(st.files)+" file(s), "+std::to_string(st.bytes)+" bytes, "
             +std::to_string(st.lines)+" lines, "+std::to_string(st.tokens)+" tokens, "+std::to_string(st.statements)+" statements");
        info("front","registers: "+std::to_string(program.qubits)+" qubits in "+std::to_string(program.quantum.size())
             +" qreg, "+std::to_string(program.clbits)+" clbits in "+std::to_string(program.classical.size())+" creg");
        info("front","lowered: "+std::to_string(program.gates.size())+" primitives ("+std::to_string(multi)+" multi-qubit), depth "
             +std::to_string(program.depth())+", from "+std::to_string(st.top_level_calls)+" top-level calls");
        info("front","primitive histogram: "+histogram_str(st.native_histogram));
        if(st.gate_definitions || st.macro_expansions)
            info("front","user gates: "+std::to_string(st.gate_definitions)+" definitions, "+std::to_string(st.macro_expansions)
                 +" expansions (max depth "+std::to_string(st.max_expansion_depth)+"): "+histogram_str(st.macro_histogram));
        if(st.barriers || st.resets_elided || st.identities_dropped)
            debug("front","ignored: "+std::to_string(st.barriers)+" barriers, "+std::to_string(st.resets_elided)
                  +" initial resets, "+std::to_string(st.identities_dropped)+" identities");
        {
            std::string m;for(const auto& x:program.measurements)m+=(m.empty()?"":", ")+program.qubit_name(x.qubit)+"->"+program.clbit_name(x.clbit);
            info("front",std::string(program.implicit_measurement?"implicit ":"")+"measurement: "+std::to_string(program.measurements.size())+" bits"
                 +(logger.enabled(QasmLogLevel::debug)?" ["+m+"]":""));
        }

        // ------------------------------------------------------------ dynamics
        const Integer n(program.qubits);
        const auto initial=Carrier::quantum(n);
        const auto source=opt.optimizations==optimization::Policy{}?initial:initial.with_optimizations(opt.optimizations);
        auto session=source.session();
        {
            Stage s("dynamics","enqueue "+std::to_string(program.gates.size())+" deferred gates",program.gates.size());
            for(const auto& g:program.gates) {
                try {
                    if(g.pi_parameter && (g.name=="rz" || g.name=="rzz")) {
                        Integer mask=0;for(const auto& q:g.qubits)mask|=detail::bit(q);
                        session.z_rotation(mask,SymbolicReal::pi()*SymbolicReal::rational(*g.pi_parameter));
                    } else if(g.pi_parameter && (g.name=="p" || g.name=="u1" || g.name=="phase")) {
                        const auto half=SymbolicReal::pi()*SymbolicReal::rational(*g.pi_parameter/2);
                        session.symbolic_walsh_phase({{0,half},{detail::bit(g.qubits[0]),-half}});
                    } else if(g.pi_parameter && (g.name=="cp" || g.name=="cu1" || g.name=="cphase" || g.name=="crz")) {
                        const Integer a=detail::bit(g.qubits[0]),b=detail::bit(g.qubits[1]);
                        const auto quarter=SymbolicReal::pi()*SymbolicReal::rational(*g.pi_parameter/4);
                        if(g.name=="crz")session.symbolic_walsh_phase({{b,-quarter},{a|b,quarter}});
                        else session.symbolic_walsh_phase({{0,quarter},{a,-quarter},{b,-quarter},{a|b,quarter}});
                    } else if(g.pi_parameter && g.name=="gphase") {
                        session.symbolic_walsh_phase({{0,SymbolicReal::pi()*SymbolicReal::rational(*g.pi_parameter)}});
                    } else session.gate(g.name,g.qubits,g.parameters);
                }
                catch(const std::exception& e){throw QasmError(g.where,"session rejected '"+g.name+"': "+e.what());}
                s.completed();
            }
            info("dynamics","pending session operations: "+std::to_string(session.pending().size()));
            dynamics_ms=s.elapsed();
        }

        // ------------------------------------------------------------ middle
        std::optional<Carrier> compiled;
        {
            Stage s("middle","session compile (lowering / lifting / contraction)");
            compiled.emplace(session.compile());
            middle_ms=s.elapsed();
        }
        const auto& circuit=compiled->circuit();
        std::map<std::string,std::size_t> kinds;for(const auto& op:circuit.operations())++kinds[operation_kind(op)];
        {
            info("middle","compiled circuit: "+std::to_string(circuit.operations().size())+" operations (from "
                 +std::to_string(program.gates.size())+" primitives): "+histogram_str(kinds));
            debug("middle","layers: input="+std::to_string(circuit.input_layer_count())+" compiled ends="+std::to_string(circuit.layer_ends().size()));
            if(logger.enabled(QasmLogLevel::trace)) {
                std::size_t i=0;
                for(const auto& op:circuit.operations()) {
                    std::string sup;
                    std::visit([&](const auto& v){
                        using T=std::decay_t<decltype(v)>;
                        if constexpr(std::is_same_v<T,Gate>){for(const auto& q:v.targets())sup+=" q"+str(q);}
                        else if constexpr(std::is_same_v<T,ControlledGate>){for(const auto& q:v.support())sup+=" q"+str(q);}
                        else if constexpr(std::is_same_v<T,PhasePolynomial>){sup=" terms="+std::to_string(v.angles.size()+v.exact_angles.size());}
                        else if constexpr(std::is_same_v<T,WalshDiagonal>){sup=" terms="+std::to_string(v.coefficients.size());}
                    },op);
                    trace("middle","op["+std::to_string(i++)+"] "+operation_kind(op)+sup);
                }
            }
        }

        // ------------------------------------------------------------ back
        std::optional<Distribution> distribution;
        auto need_distribution=[&]{
            if(distribution)return;
            telemetry.phase("born");
            Stage s("back","Born distribution contraction");
            distribution.emplace(compiled->distribution());
            distribution_ms=s.elapsed();
            info("back","total mass = "+real_str(distribution->total_mass(),opt.precision));
            if(logger.enabled(QasmLogLevel::debug)) {
                for(const auto& [k,v]:distribution->contraction_statistics()) if(v!=0) debug("back","stat "+k+" = "+str(v));
                if(auto chain=distribution->chain_sampling_plan())
                    debug("back","chain sampling plan: blocks="+str(chain->blocks())+" width="+str(chain->block_width())
                          +" workspace="+str(chain->workspace_bytes())+" bytes");
            }
        };

        // ------------------------------------------------------------ results header (stdout, before streaming)
        auto& o=std::cout;
        const std::string seed_text=opt.seed?str(*opt.seed):std::string("random");
        o<<"# carrier_qasm "<<CARRIER_QASM_FLAVOR<<" mode="<<(opt.mode==Mode::shot?"shot":"iter")<<"\n";
        o<<"file: "<<opt.input<<"\nqubits: "<<program.qubits<<"\nclbits: "<<program.clbits
         <<"\nprimitives: "<<program.gates.size()<<"\ncompiled_operations: "<<circuit.operations().size()<<"\n";
        {
            std::string order;for(auto r=program.classical.rbegin();r!=program.classical.rend();++r)
                order+=(order.empty()?"":" ")+r->name+"["+std::to_string(r->size-1)+".."+"0]";
            o<<"bit_order: "<<order<<"\n"<<std::flush;
        }
        std::unique_ptr<std::ofstream> records;
        if(!opt.records.empty()) {
            records=std::make_unique<std::ofstream>(opt.records);
            if(!*records)throw std::runtime_error("cannot write "+opt.records);
            *records<<(opt.mode==Mode::shot?"shot,key,qubits,outcome,elapsed_ms,rss_bytes,footprint_bytes,peak_bytes,gpu_arena_bytes,gpu_retained_bytes\n"
                       :"index,key,qubits,re,im,probability,batch,elapsed_ms,rss_bytes,footprint_bytes,peak_bytes,gpu_arena_bytes,gpu_retained_bytes\n")<<std::flush;
            info("back","streaming records to "+opt.records);
        }

        // Report: result.csv streams every record (as detailed as the live log, with memory).
        const auto report_csv_path=report_dir/"result.csv";
        const auto counts_csv_path=report_dir/"counts.csv";
        const auto report_md_path=report_dir/"README.md";
        std::unique_ptr<std::ofstream> report_csv;
        if(opt.report) {
            report_csv=std::make_unique<std::ofstream>(report_csv_path);
            if(!*report_csv)throw std::runtime_error("cannot write "+report_csv_path.string());
            constexpr const char* memory_columns="rss_bytes,rss_delta_bytes,footprint_bytes,footprint_delta_bytes,peak_bytes,gpu_arena_bytes,gpu_retained_bytes";
            *report_csv<<(opt.mode==Mode::shot?"shot,key,qubits,outcome,outcome_seen,distinct_outcomes,elapsed_ms,since_launch_ms,"
                          :"index,key,qubits,re,im,probability,sum_probability,batch_size,batch_ms,elapsed_ms,since_launch_ms,")<<memory_columns<<'\n';
        }

        // Live reporting: every --log-every-th record is logged the moment it arrives;
        // a progress line follows each 10% milestone when records are thinned.
        struct Live {
            Clock::time_point begin=Clock::now(),last=Clock::now();
            Integer total=0,done=0,next_milestone=0;
            std::optional<double> first_ms;
        };
        auto live_step=[&](Live& live,const char* stage,const std::string& record_text) {
            ++live.done;
            const double now=ms_since(live.begin);
            if(!live.first_ms) {
                live.first_ms=now;
                first_result_ms=ms_since(total_begin);
                info(stage,"first result after "+ms(now)+" (since stage start), "+ms(ms_since(total_begin))+" since launch");
            }
            if(opt.log_every && live.done%Integer(opt.log_every)==0) {
                std::ostringstream timing;
                timing<<" | elapsed_s="<<now/1000;
                progress_detail::write_eta(timing,now/1000,live.done.convert_to<long double>(),Integer(live.total-live.done).convert_to<long double>());
                info(stage,record_text+timing.str());
            }
            if(opt.log_every!=1 && live.total>0 && live.done>=live.next_milestone) {
                const double rate=now>0?double(live.done)/(now/1000.0):0;
                std::ostringstream timing;
                timing<<" elapsed_s="<<now/1000;
                progress_detail::write_eta(timing,now/1000,live.done.convert_to<long double>(),Integer(live.total-live.done).convert_to<long double>());
                info(stage,"progress "+str(live.done)+"/"+str(live.total)+" ("+std::to_string(int(100*double(live.done)/double(live.total)))
                     +"%) rate="+str(std::llround(rate))+"/s"+timing.str());
                live.next_milestone=live.done+std::max(Integer(1),Integer(live.total/10));
            }
        };

        std::map<std::string,Integer> counts;
        std::vector<std::pair<std::string,Number>> amps;Real iter_mass=0;
        if(opt.mode==Mode::shot && opt.shots>0) {
            need_distribution();
            Stage s("shot","sample "+str(opt.shots)+" shots (seed="+seed_text+")",counted_total(opt.shots));
            telemetry.phase("sampling");
            const auto sample_start=Clock::now();
            const auto output_before=output_ms;
            auto sampler=compiled->sampling().sampler(*distribution,opt.seed);
            MemoryTrack memory;info("shot","sampler ready | "+memory_str(memory.start));
            Live live;live.total=opt.shots;live.next_milestone=std::max(Integer(1),Integer(opt.shots/10));
            const auto result=sampler.sample(opt.shots,[&](const Integer& index,const Integer& key) {
                OutputTimer output(output_ms);
                const auto out=outcome(program,key);
                const auto n_out=++counts[out];
                const double at=ms_since(live.begin);
                const bool logged=opt.log_every && (live.done+1)%Integer(opt.log_every)==0;
                std::string mem_text;if(logged || records || report_csv)mem_text=memory.step();
                if(records)*records<<index<<','<<key<<','<<key_bits(key,program.qubits)<<','<<out<<','<<at<<','<<memory.csv()<<'\n'<<std::flush;
                if(report_csv)*report_csv<<index<<','<<key<<','<<key_bits(key,program.qubits)<<','<<csv_field(out)<<','<<n_out<<','<<counts.size()
                    <<','<<fixed3(at)<<','<<fixed3(ms_since(total_begin))<<','<<memory.csv_full()<<'\n';
                std::string text;
                if(logged)
                    text="shot "+str(index)+"/"+str(opt.shots)+" -> "+out+"  (qubits "+key_bits(key,program.qubits)+", seen "+str(n_out)
                         +"x, distinct "+std::to_string(counts.size())+", t="+ms(at)+") | "+mem_text;
                live_step(live,"shot",text);
                s.completed();
            });
            query_compute_ms+=std::max(0.0,ms_since(sample_start)-(output_ms-output_before));
            info("shot",memory.summary());
            run_ms=s.elapsed();probability_queries=result.probability_queries;
            info("shot","shots="+str(result.shots)+" distinct outcomes="+std::to_string(counts.size())
                 +" probability queries="+str(result.probability_queries)
                 +" rate="+str(std::llround(double(result.shots)/std::max(1e-9,s.elapsed()/1000.0)))+"/s");
        }
        if(opt.mode==Mode::iter) {
            telemetry.phase("amplitude");
            // Keys: explicit --key list, else the range [start, end):
            //   start = --start (default 0); end = --end, else start+limit (--limit/--end -1 = 2^n).
            const Integer domain=Integer(1)<<unsigned(program.qubits);
            auto parse_key=[&](const std::string& flag,const std::string& b,bool allow_domain)->Integer{
                Integer key=0;
                if(b.size()==program.qubits && b.find_first_not_of("01")==std::string::npos) {
                    for(char c:b){key<<=1;if(c=='1')++key;}
                } else if(!b.empty() && b.find_first_not_of("0123456789")==std::string::npos) {
                    key=Integer(b);
                } else throw std::invalid_argument(flag+" "+b+": expected "+std::to_string(program.qubits)+" bits (q[n-1]..q[0]) or a decimal index");
                if(key>domain || (key==domain && !allow_domain))
                    throw std::invalid_argument(flag+" "+b+" outside the "+std::to_string(program.qubits)+"-qubit register");
                return key;
            };
            std::vector<Integer> explicit_keys;
            for(const auto& b:opt.keys)explicit_keys.push_back(parse_key("--key",b,false));
            if(!opt.keys_file.empty()) {
                // Strictly decimal: a line such as 0011 is index 11, never a bit string.
                Stage s("iter","read keys from "+opt.keys_file);
                std::ifstream in(opt.keys_file);
                if(!in)throw std::runtime_error("cannot read --keys-file "+opt.keys_file);
                std::string line;std::size_t line_no=0,read=0;
                while(std::getline(in,line)) {
                    ++line_no;
                    if(const auto hash=line.find('#');hash!=std::string::npos)line.erase(hash);
                    const auto b=line.find_first_not_of(" \t\r");
                    if(b==std::string::npos)continue;
                    const auto e=line.find_last_not_of(" \t\r");
                    const std::string text=line.substr(b,e-b+1);
                    const std::string where="--keys-file "+opt.keys_file+":"+std::to_string(line_no);
                    if(text.find_first_not_of("0123456789")!=std::string::npos)
                        throw std::invalid_argument(where+": '"+text+"' is not a decimal key");
                    const Integer key(text);
                    if(key>=domain)throw std::invalid_argument(where+": key "+text+" outside the "+std::to_string(program.qubits)+"-qubit register");
                    explicit_keys.push_back(key);++read;
                }
                info("iter","read "+std::to_string(read)+" keys from "+opt.keys_file+" ("+std::to_string(line_no)+" lines)");
                if(!read && opt.keys.empty())warn("iter","--keys-file "+opt.keys_file+" holds no keys");
            }
            const Integer first=opt.start.empty()?Integer(0):parse_key("--start",opt.start,true);
            Integer total;
            const bool listed=!opt.keys.empty() || !opt.keys_file.empty();
            if(listed)total=Integer(explicit_keys.size());
            else if(!opt.end.empty()) {
                const Integer last=opt.end=="-1"?domain:parse_key("--end",opt.end,true);
                if(last<first)throw std::invalid_argument("--end "+opt.end+" is before --start "+opt.start);
                total=last-first;
            } else if(opt.limit<0)total=domain-first;
            else {
                total=opt.limit;
                if(first+total>domain)throw std::invalid_argument((opt.start.empty()?std::string():"--start "+opt.start+" + ")
                                                                 +"--limit "+str(opt.limit)+" exceeds 2^"+std::to_string(program.qubits));
            }
            if(!listed && (!opt.start.empty() || !opt.end.empty()))
                info("iter","key range ["+str(first)+", "+str(first+total)+") of 2^"+std::to_string(program.qubits));
            std::size_t batch_size=opt.batch;
            if(!batch_size) {
                batch_size=16;
#ifdef CARRIER_QASM_LANES
                batch_size=FloatLanes::preferred();
#endif
#ifdef CARRIER_QASM_GPU
                if(is_gpu_backend(ComputeExecutor::selected()))batch_size=32;
#endif
            }
            const auto total_keys=str(total);
            const auto native_total=counted_total(total);
            Stage s("iter","amplitude iteration over "+total_keys+" keys (batch "+std::to_string(batch_size)+", first batch 1)",
                    native_total,native_total?std::string_view{}:std::string_view(total_keys));
            MemoryTrack memory;info("iter","iteration start 0/"+total_keys+" keys | "+memory_str(memory.start));
            Live live;live.total=total;live.next_milestone=std::max(Integer(1),Integer(total/10));
            const bool keep=total<=Integer(opt.keep_amplitudes);
            if(!keep)info("iter","results stream only: "+str(total)+" keys > --keep "+std::to_string(opt.keep_amplitudes)+" (not kept for the summary)");
            for(Integer index=0;index<total;) {
                const std::size_t count=index==0?1:std::min(Integer(batch_size),Integer(total-index)).convert_to<std::size_t>();
                std::vector<Integer> batch;batch.reserve(count);
                for(std::size_t i=0;i<count;++i)batch.push_back(!listed?Integer(first+index+i):explicit_keys[std::size_t(index+i)]);
                trace("iter","submit batch of "+std::to_string(count)+" keys starting at index "+str(index));
                const auto started=Clock::now();
                const auto values=compiled->amplitudes(batch);
                const double batch_ms=ms_since(started);
                query_compute_ms+=batch_ms;
                OutputTimer output(output_ms);
                debug("iter","batch of "+std::to_string(count)+" amplitudes in "+ms(batch_ms)+" | "+memory_str(memory_now(),&memory.last));
                for(std::size_t i=0;i<count;++i) {
                    const auto c=values[i].complex();
                    const Real p=c.real*c.real+c.imag*c.imag;iter_mass+=p;
                    const auto bits=key_bits(batch[i],program.qubits);
                    const double at=ms_since(live.begin);
                    const bool logged=opt.log_every && (live.done+1)%Integer(opt.log_every)==0;
                    std::string mem_text;if(logged || records || report_csv)mem_text=memory.step();
                    if(records)*records<<index+i<<','<<batch[i]<<','<<bits<<','<<real_str(c.real,opt.precision)<<','<<real_str(c.imag,opt.precision)
                        <<','<<real_str(p,opt.precision)<<','<<count<<','<<at<<','<<memory.csv()<<'\n'<<std::flush;
                    std::string text;
                    if(logged)
                        text="iter "+str(index+i+1)+"/"+str(total)+" key="+str(batch[i])+" |"+bits+"> amp="+real_str(c.real,opt.precision)
                             +(c.imag<0?"-":"+")+real_str(c.imag<0?Real(-c.imag):c.imag,opt.precision)+"i p="+real_str(p,opt.precision)
                             +" sum_p="+real_str(iter_mass,opt.precision)+" (batch "+std::to_string(count)+" in "+ms(batch_ms)+") | "+mem_text;
                    live_step(live,"iter",text);
                    if(report_csv)*report_csv<<index+i<<','<<batch[i]<<','<<bits<<','<<real_str(c.real,opt.precision)<<','
                        <<real_str(c.imag,opt.precision)<<','<<real_str(p,opt.precision)<<','<<real_str(iter_mass,opt.precision)<<','<<count
                        <<','<<fixed3(batch_ms)<<','<<fixed3(at)<<','<<fixed3(ms_since(total_begin))<<','<<memory.csv_full()<<'\n';
                    if(keep)amps.emplace_back(bits,values[i]);
                }
                index+=count;
                if(native_total) s.completed(count);
                else s.completed_decimal(index);
            }
            run_ms=s.elapsed();
            info("iter",memory.summary());
            info("iter","completed "+total_keys+"/"+total_keys+" keys, sum |amp|^2="+real_str(iter_mass,opt.precision)
                 +" rate="+str(std::llround(double(total)/std::max(1e-9,s.elapsed()/1000.0)))+"/s");
        }

        std::vector<std::pair<std::string,Real>> exact;
        if(opt.probabilities) {
            const auto k=program.measurements.size();
            if(k>opt.max_exact_bits) warn("back","--probabilities skipped: "+std::to_string(k)+" measured bits > --max-exact-bits "+std::to_string(opt.max_exact_bits));
            else {
                need_distribution();
                telemetry.phase("marginals");
                Stage s("back","exact marginals over "+std::to_string(k)+" measured bits ("+std::to_string(std::size_t(1)<<k)+" patterns)",std::size_t(1)<<k);
                Integer mask=0;for(const auto& m:program.measurements)bit_set(mask,unsigned(m.qubit));
                std::map<std::string,Real> acc;std::size_t roundoff=0;
                for(std::size_t pattern=0;pattern<(std::size_t(1)<<k);++pattern) {
                    Integer key=0;
                    for(std::size_t b=0;b<k;++b)if((pattern>>b)&1)bit_set(key,unsigned(program.measurements[b].qubit));
                    const Real pr=distribution->marginal(mask,key);
                    s.completed();
                    trace("back","marginal "+key_bits(key,program.qubits)+" = "+real_str(pr,opt.precision));
                    // Contraction round-off (e.g. 1e-223 at 100 digits) is not a reachable outcome.
                    if(pr>std::numeric_limits<Real>::epsilon()*16)acc[outcome(program,key)]+=pr;
                    else if(pr!=0){++roundoff;debug("back","drop round-off marginal "+key_bits(key,program.qubits)+" = "+real_str(pr,4));}
                }
                exact.assign(acc.begin(),acc.end());
                std::stable_sort(exact.begin(),exact.end(),[](auto& a,auto& b){return a.second>b.second;});
                probabilities_ms=s.elapsed();
                info("back","nonzero outcomes: "+std::to_string(exact.size())+(roundoff?" ("+std::to_string(roundoff)+" round-off entries dropped)":""));
            }
        }
#ifdef CARRIER_QASM_GPU
        if(is_gpu_backend(ComputeExecutor::selected())) {
            const auto g=ComputeExecutor::statistics();
            info("back","GPU adapter="+g.adapter+" dispatches="+std::to_string(g.dispatches)+" jobs="+std::to_string(g.jobs)
                 +" upload="+std::to_string(g.upload_bytes)+"B download="+std::to_string(g.download_bytes)+"B");
            debug("back","GPU frontier batches="+std::to_string(g.frontier_batches)+" shots="+std::to_string(g.frontier_shots)
                  +" sliced queries="+std::to_string(g.sliced_queries)+" key batches="+std::to_string(g.sliced_key_batches)
                  +" phase stream blocks="+std::to_string(g.phase_stream_blocks));
        }
#endif

        std::uint64_t gpu_dispatches=0,hybrid_cpu_lanes=0;
        std::string gpu_adapter;
#ifdef CARRIER_QASM_GPU
        {
            const auto g=ComputeExecutor::statistics();
            gpu_dispatches=g.dispatches;
            hybrid_cpu_lanes=g.hybrid_cpu_lanes;
            gpu_adapter=g.adapter;
        }
#endif
        const bool cpu_observed=telemetry.cpu_seen() || hybrid_cpu_lanes!=0;
        const char* observed=gpu_dispatches?(cpu_observed?"cpu_and_gpu":"gpu_dispatch_observed"):"cpu_no_gpu_dispatch";
        const auto summary_started=Clock::now();
        // ------------------------------------------------------------ summary (stdout)
        if(opt.mode==Mode::shot && opt.shots>0) {
            std::vector<std::pair<std::string,Integer>> sorted(counts.begin(),counts.end());
            std::stable_sort(sorted.begin(),sorted.end(),[](auto& a,auto& b){return a.second>b.second;});
            o<<"\ncounts (shots="<<opt.shots<<", seed="<<seed_text<<"):\n";
            std::size_t shown=0;
            for(const auto& [k,c]:sorted) {
                if(opt.top && shown++>=opt.top){o<<"  ... "<<sorted.size()-opt.top<<" more outcomes\n";break;}
                o<<"  "<<k<<"  "<<c<<"  ("<<std::fixed<<std::setprecision(4)<<double(c)/double(opt.shots)<<")\n"<<std::defaultfloat;
            }
        }
        if(!exact.empty()) {
            o<<"\nprobabilities:\n";std::size_t shown=0;
            for(const auto& [k,p]:exact) {
                if(opt.top && shown++>=opt.top){o<<"  ... "<<exact.size()-opt.top<<" more outcomes\n";break;}
                o<<"  "<<k<<"  "<<real_str(p,opt.precision)<<"\n";
            }
        }
        if(opt.mode==Mode::iter) {
            o<<"\namplitudes (key written q["<<program.qubits-1<<"]..q[0], sum |amp|^2 = "<<real_str(iter_mass,opt.precision)<<"):\n";
            for(const auto& [k,v]:amps){const auto c=v.complex();o<<"  "<<k<<"  "<<real_str(c.real,opt.precision)<<(c.imag<0?" - ":" + ")<<real_str(c.imag<0?Real(-c.imag):c.imag,opt.precision)<<"i\n";}
        }
        o<<std::flush;
        if(!opt.json.empty()) {
            std::ofstream j(opt.json);if(!j)throw std::runtime_error("cannot write "+opt.json);
            j<<"{\n  \"file\": \""<<json_escape(opt.input)<<"\",\n  \"flavor\": \""<<CARRIER_QASM_FLAVOR<<"\",\n  \"mode\": \""<<(opt.mode==Mode::shot?"shot":"iter")
             <<"\",\n  \"qubits\": "<<program.qubits
             <<",\n  \"clbits\": "<<program.clbits<<",\n  \"primitives\": "<<program.gates.size()<<",\n  \"compiled_operations\": "<<circuit.operations().size()
             <<",\n  \"shots\": "<<(opt.mode==Mode::shot?opt.shots:Integer(0))<<",\n  \"seed\": "<<(opt.seed?str(*opt.seed):std::string("null"))<<",\n  \"counts\": {";
            bool first=true;for(const auto& [k,c]:counts){j<<(first?"":",")<<"\n    \""<<k<<"\": "<<c;first=false;}
            j<<"\n  },\n  \"probabilities\": {";first=true;
            for(const auto& [k,p]:exact){j<<(first?"":",")<<"\n    \""<<k<<"\": "<<real_str(p,opt.precision);first=false;}
            j<<"\n  },\n  \"amplitudes\": {";first=true;
            for(const auto& [k,v]:amps){const auto c=v.complex();j<<(first?"":",")<<"\n    \""<<k<<"\": ["<<real_str(c.real,opt.precision)<<", "<<real_str(c.imag,opt.precision)<<"]";first=false;}
            j<<"\n  }\n}\n";
            info("back","JSON written to "+opt.json);
        }
        if(opt.report) {
            report_csv->flush();
            if(!*report_csv)throw std::runtime_error("failed writing "+report_csv_path.string());
            report_csv.reset();
            info("back","CSV written to "+report_csv_path.string());
            // counts.csv: per-outcome summary of the shots and/or exact probabilities.
            const bool have_counts=opt.mode==Mode::shot || !exact.empty();
            if(have_counts) {
                std::map<std::string,std::pair<std::optional<Integer>,std::optional<Real>>> rows;
                for(const auto& [k,c]:counts)rows[k].first=c;
                for(const auto& [k,p]:exact)rows[k].second=p;
                std::vector<std::pair<std::string,std::pair<std::optional<Integer>,std::optional<Real>>>> sorted(rows.begin(),rows.end());
                std::stable_sort(sorted.begin(),sorted.end(),[](auto& a,auto& b){
                    const auto& x=a.second;const auto& y=b.second;
                    if(x.first.value_or(Integer(0))!=y.first.value_or(Integer(0)))return x.first.value_or(Integer(0))>y.first.value_or(Integer(0));
                    return x.second.value_or(Real(0))>y.second.value_or(Real(0));});
                std::ofstream cc(counts_csv_path);if(!cc)throw std::runtime_error("cannot write "+counts_csv_path.string());
                cc<<"outcome,count,frequency,probability\n";
                for(const auto& [k,v]:sorted) {
                    cc<<csv_field(k)<<',';
                    if(v.first){std::ostringstream f;f<<std::setprecision(std::max(opt.precision,1))<<double(*v.first)/double(opt.shots);cc<<*v.first<<','<<f.str();}else cc<<',';
                    cc<<',';if(v.second)cc<<real_str(*v.second,opt.precision);
                    cc<<'\n';
                }
                cc.flush();if(!cc)throw std::runtime_error("failed writing "+counts_csv_path.string());
                info("back","CSV written to "+counts_csv_path.string());
            }

            const auto mem=memory_now();
            std::ofstream md(report_md_path);if(!md)throw std::runtime_error("cannot write "+report_md_path.string());
            const auto input_name=std::filesystem::path(opt.input).filename().string();
            const std::string run_at=local_time_str();
            md<<"# "<<input_name<<" — SymbolicInfo Q result\n\n";
            md<<"Simulated by **SymbolicInfo Q** in "<<precision_short()<<" precision on "
              <<(opt.machine.empty()?machine_str():opt.machine)<<".\n\n";
            md<<"| item | value |\n|---|---|\n";
            md<<"| program | SymbolicInfo Q |\n| file | `"<<input_name<<"` |\n| run at | "<<run_at<<" |\n";
            md<<"| machine | "<<(opt.machine.empty()?machine_str():opt.machine)<<" |\n";
            md<<"| numeric precision | "<<precision_str()<<" |\n";
            md<<"| integers | boost `cpp_int` (arbitrary precision) |\n";
            md<<"| build commit | `"<<CARRIER_BUILD_COMMIT<<"` ("<<CARRIER_BUILD_WORKTREE<<") |\n";
            md<<"| build flavor | "<<CARRIER_QASM_FLAVOR<<" "<<CARRIER_BUILD_CONFIG<<" |\n";
            md<<"| backend | "<<opt.backend<<" |\n| observed execution | "<<observed<<" |\n| mode | "<<(opt.mode==Mode::shot?"shot":"iter")<<" |\n";
            if(opt.mode==Mode::shot)md<<"| shots | "<<opt.shots<<" |\n| seed | "<<seed_text<<" |\n";
            md<<"| qubits | "<<program.qubits<<" |\n| clbits | "<<program.clbits<<" |\n";
            {
                const auto& widths=st.layer_widths;
                const std::size_t widest=widths.empty()?0:*std::max_element(widths.begin(),widths.end());
                md<<"| gate layers (time slots) | **"<<st.gate_layers<<"**"
                  <<(program.measurements.empty()?std::string():" (+1 measurement slot = "+std::to_string(st.gate_layers+1)+")")<<" |\n";
                md<<"| gates | "<<st.top_level_calls<<" QASM gate applications, at most "<<widest<<" in one slot |\n";
            }
            md<<"| lowered primitives | "<<program.gates.size()<<" ("<<multi<<" multi-qubit, primitive depth "<<program.depth()<<") |\n";
            md<<"| compiled operations | "<<circuit.operations().size()<<" ("<<histogram_str(kinds)<<") |\n";
            {
                std::string order;for(auto r=program.classical.rbegin();r!=program.classical.rend();++r)
                    order+=(order.empty()?"":" ")+r->name+"["+std::to_string(r->size-1)+"..0]";
                md<<"| bit order | "<<order<<" |\n";
            }
            md<<"\nGate layers count time slots of the circuit as written: every gate application (after register\n"
                "broadcast; a user-defined gate is one gate, `id` included) occupies its qubits for one slot and is\n"
                "placed in the earliest slot where all of them are free. Barriers and measurements take no slot.\n";

            md<<"\n## Files\n\n| file | role |\n|---|---|\n";
            md<<"| `"<<input_name<<"` | OpenQASM input circuit simulated in this run |\n";
            if(!opt.keys_file.empty())md<<"| `"<<std::filesystem::path(opt.keys_file).filename().string()
                <<"` | key list for amplitude iteration (`--keys-file`), one decimal basis-state index per line |\n";
            md<<"| `README.md` | this summary: run settings, machine, file roles, timing, results, license |\n";
            md<<"| `run_metadata.csv` | build provenance, backend counters, and measured phase timings |\n";
            md<<"| `gauss_phase.csv` | Gauss plan adoption, rank, term count and sums per query kind |\n";
            md<<"| `contraction_plans.csv` | executed or prepared plans and representation counts at plan input |\n";
            md<<"| `slice_payloads.csv` | Deferred × Representation slice counts before and after Middle rewrites |\n";
            md<<"| `representation_counts.csv` | Per-phase adaptive factor outputs, strict Walsh adoptions, and Middle decisions |\n";
            md<<"| `stages.csv` | stage start/end events and elapsed time, including planner scopes |\n";
            md<<"| `result.csv` | "<<(opt.mode==Mode::shot?"every shot in draw order":"every computed amplitude in iteration order")
              <<", with timing and process memory per record |\n";
            if(have_counts)md<<"| `counts.csv` | one row per measured outcome: shot count, frequency"<<(exact.empty()?"":" and exact Born probability")<<" |\n";
            if(!opt.records.empty())md<<"| `"<<opt.records<<"` | `--records` stream (same records, compact columns) |\n";
            if(!opt.json.empty())md<<"| `"<<opt.json<<"` | `--json` result dump |\n";
            if(logger.file)md<<"| log file | `--log-file` text log |\n";

            md<<"\n### Columns\n\n";
            if(opt.mode==Mode::shot)
                md<<"`result.csv`: `shot` draw index · `key` basis-state index (bit i = q[i]) · `qubits` key written q[n-1]..q[0] · "
                    "`outcome` classical bits in bit order · `outcome_seen` times this outcome has been drawn so far · "
                    "`distinct_outcomes` distinct outcomes so far · `elapsed_ms` since sampling started · `since_launch_ms` since program start · "
                    "memory columns.\n\n";
            else
                md<<"`result.csv`: `index` position in the key list · `key` basis-state index (bit i = q[i]) · `qubits` key written q[n-1]..q[0] · "
                    "`re`, `im` amplitude <key|psi> · `probability` |amp|^2 · `sum_probability` running sum · `batch_size`, `batch_ms` "
                    "amplitude batch that produced the record · `elapsed_ms` since iteration started · `since_launch_ms` since program start · "
                    "memory columns.\n\n";
            md<<"Memory columns (bytes): `rss` resident set · `footprint` physical footprint (macOS phys_footprint, the Activity Monitor figure) · "
                "`peak` process peak RSS · `*_delta` change since the previous record · `gpu_arena`, `gpu_retained` GPU sliced-query buffers (0 on CPU).\n\n";
            if(have_counts)md<<"`counts.csv`: `outcome` · `count` shots · `frequency` count/shots · `probability` exact Born probability (empty unless `--probabilities`).\n\n";

            md<<"\n## Command\n\n```sh\n"<<opt.command_line<<"\n```\n";
            md<<"\n## Timing and memory\n\n| stage | time |\n|---|---|\n";
            md<<"| front (parse + lower) | "<<ms(front_ms)<<" |\n| dynamics (enqueue) | "<<ms(dynamics_ms)<<" |\n";
            md<<"| middle (compile) | "<<ms(middle_ms)<<" |\n";
            if(distribution)md<<"| back (Born distribution) | "<<ms(distribution_ms)<<" |\n";
            if(opt.mode==Mode::shot && opt.shots>0)md<<"| shot sampling | "<<ms(run_ms)<<" |\n";
            if(opt.mode==Mode::iter)md<<"| amplitude iteration | "<<ms(run_ms)<<" |\n";
            if(!exact.empty())md<<"| exact probabilities | "<<ms(probabilities_ms)<<" |\n";
            md<<"| **total** | **"<<ms(ms_since(total_begin))<<"** |\n\n";
            md<<"Process peak RSS "<<bytes_str(mem.peak)<<", footprint at end "<<bytes_str(mem.footprint)
              <<". Per-record memory is in `result.csv`.\n";
            md<<"\n## Results\n\n";
            const std::size_t top=opt.top?opt.top:std::numeric_limits<std::size_t>::max();
            if(opt.mode==Mode::iter) {
                md<<"Amplitudes <key|psi>, key written q["<<program.qubits-1<<"]..q[0]; sum |amp|^2 = "<<real_str(iter_mass,opt.precision)<<".\n";
                if(!amps.empty()) {
                    md<<"\n| key | re | im | probability |\n|---|---|---|---|\n";
                    std::size_t shown=0;
                    for(const auto& [k,v]:amps) {
                        if(shown++>=top){md<<"\n… "<<amps.size()-top<<" more rows in `result.csv`.\n";break;}
                        const auto c=v.complex();
                        md<<"| `"<<k<<"` | "<<real_str(c.real,opt.precision)<<" | "<<real_str(c.imag,opt.precision)<<" | "
                          <<real_str(c.real*c.real+c.imag*c.imag,opt.precision)<<" |\n";
                    }
                } else md<<"\nAmplitudes were not kept for the summary (more keys than --keep); see `result.csv`.\n";
            }
            if(opt.mode==Mode::shot && opt.shots>0) {
                md<<"Distinct outcomes: "<<counts.size()<<", probability queries: "<<probability_queries
                  <<", rate "<<std::llround(double(opt.shots)/std::max(1e-9,run_ms/1000.0))<<"/s.\n";
                std::vector<std::pair<std::string,Integer>> sorted(counts.begin(),counts.end());
                std::stable_sort(sorted.begin(),sorted.end(),[](auto& a,auto& b){return a.second>b.second;});
                md<<"\n| outcome | count | frequency |\n|---|---|---|\n";
                std::size_t shown=0;
                for(const auto& [k,c]:sorted) {
                    if(shown++>=top){md<<"\n… "<<sorted.size()-top<<" more outcomes in `counts.csv`.\n";break;}
                    md<<"| `"<<k<<"` | "<<c<<" | "<<std::fixed<<std::setprecision(4)<<double(c)/double(opt.shots)<<std::defaultfloat<<" |\n";
                }
            }
            if(!exact.empty()) {
                md<<"\n### Exact probabilities\n\n| outcome | probability |\n|---|---|\n";
                std::size_t shown=0;
                for(const auto& [k,p]:exact) {
                    if(shown++>=top){md<<"\n… "<<exact.size()-top<<" more outcomes in `counts.csv`.\n";break;}
                    md<<"| `"<<k<<"` | "<<real_str(p,opt.precision)<<" |\n";
                }
            }
            md<<"\n## License\n\nThe data in this directory (circuit, CSV results, logs and this README) is licensed under the "
                "PolyForm Noncommercial License 1.0.0: https://polyformproject.org/licenses/noncommercial/1.0.0/\n\n"
                "Required Notice: Copyright "<<run_at.substr(0,4)<<" Jihyeon Yoon\n";
            md.flush();if(!md)throw std::runtime_error("failed writing "+report_md_path.string());
            info("back","README written to "+report_md_path.string());
        }
        output_ms+=ms_since(summary_started);
        metric("backend_observed",observed);
        metric("gpu_adapter",gpu_adapter);
        metric("gpu_dispatches",gpu_dispatches);
        metric("hybrid_cpu_lanes",hybrid_cpu_lanes);
        metric("cpu_contraction_observed",cpu_observed?1:0);
        metric("parse_lower_ms",fixed3(front_ms));
        metric("enqueue_ms",fixed3(dynamics_ms));
        metric("compile_ms",fixed3(middle_ms));
        metric("born_contraction_ms",fixed3(distribution_ms));
        metric("query_compute_ms",fixed3(query_compute_ms));
        metric("marginal_phase_ms",fixed3(probabilities_ms));
        metric("output_ms",fixed3(output_ms));
        if(first_result_ms)metric("first_result_ms",fixed3(*first_result_ms));
        metric("total_ms",fixed3(ms_since(total_begin)));
        metric("peak_rss_bytes",memory_now().peak);
        metric("status","completed");
        if(metadata.is_open()) {
            metadata.flush();
            plans.flush();
            stages.flush();
            telemetry.finish_counts();
            if(!metadata || !plans || !stages || !slice_payloads || !representation_counts || !gauss)throw std::runtime_error("failed writing run telemetry");
        }
        info("env","total "+ms(ms_since(total_begin))+" | "+memory_str(memory_now()));
        return 0;
    } catch(const QasmError& e) {
        if(metadata.is_open()) metadata<<"status,failed\n";
        logger.write(QasmLogLevel::error,"qasm",e.what());
        if(logger.out!=&std::cerr)std::cerr<<"carrier_qasm: "<<e.what()<<"\n";
        return 1;
    } catch(const std::exception& e) {
        if(metadata.is_open()) metadata<<"status,failed\n";
        logger.write(QasmLogLevel::error,"run",e.what());
        if(logger.out!=&std::cerr)std::cerr<<"carrier_qasm: "<<e.what()<<"\n";
        return 1;
    }
}
