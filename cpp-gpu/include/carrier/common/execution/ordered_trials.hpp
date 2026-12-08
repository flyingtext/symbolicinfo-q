#pragma once
#include "carrier/common/execution/parallel.hpp"
#include <algorithm>
#include <exception>
#include <optional>
#include <type_traits>
#include <vector>
namespace carrier {
inline thread_local unsigned compiler_parallel_depth=0;
struct CompilerParallelScope {
    bool active;
    explicit CompilerParallelScope(bool enabled):active(enabled){if(active)++compiler_parallel_depth;}
    ~CompilerParallelScope(){if(active)--compiler_parallel_depth;}
};
// Speculative work owns its result/error. Only ordered consumption exposes it;
// a later failing candidate cannot override an earlier successful candidate.
template<class T> struct OrderedTrial {
    std::optional<T> value;
    std::exception_ptr error;
    template<class F> void evaluate(F&& f) {
        try { value.emplace(f()); } catch (...) { error=std::current_exception(); }
    }
    T take() {
        if(error)std::rethrow_exception(error);
        return std::move(value.value());
    }
};
// The visitor returns true to stop. A bounded window limits speculative memory.
// Nested work uses the existing cooperative pool, never a second thread pool.
template<class Evaluate,class Visit>
void ordered_trials(std::size_t count,std::size_t width,optimization::Policy policy,
                    Evaluate evaluate,Visit visit) {
    using T=std::invoke_result_t<Evaluate,std::size_t>;
    width=std::max(std::size_t(1),width);
    if(width==1) {
        for(std::size_t i=0;i<count;++i)if(visit(i,[&]{return evaluate(i);}))return;
        return;
    }
    for(std::size_t begin=0;begin<count;) {
        const auto size=std::min(width,count-begin);
        std::vector<OrderedTrial<T>> trials(size);
        Parallel::for_each_cooperative(size,1,[&](std::size_t i){
            CompilerParallelScope scope(size>1);
            trials[i].evaluate([&]{return evaluate(begin+i);});
        },policy);
        for(std::size_t i=0;i<size;++i)
            if(visit(begin+i,[&]{return trials[i].take();}))return;
        begin+=size;
    }
}
// 0044 controls compiler parallelism; 0023 is the shared pool serial switch.
inline std::size_t compile_parallel_width(optimization::Policy policy,bool substantial) {
    return !compiler_parallel_depth && substantial && policy.enabled("0044") && policy.enabled("0023")
        ?std::min(std::size_t(4),Parallel::concurrency()):1;
}
}
