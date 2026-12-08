#include "contraction/deferred/back/worker-completion-notification/strategy.hpp"
#include "contraction/deferred/back/cooperative-owner/command.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace carrier {
namespace {
thread_local bool worker=false;
std::size_t configured_threads() {
    const char* text=std::getenv("CARRIER_THREADS");
    if (!text) return std::max(1u,std::thread::hardware_concurrency());
    std::size_t n=0;
    for (const char* p=text;*p;++p) {
        if (*p<'0' || *p>'9' || n>(std::numeric_limits<std::size_t>::max()-(*p-'0'))/10)
            throw std::invalid_argument("CARRIER_THREADS must be a positive integer");
        n=n*10+(*p-'0');
    }
    if (!n) throw std::invalid_argument("CARRIER_THREADS must be positive");
    return n;
}
struct Group {
    std::function<void(std::size_t)> operation;
    std::size_t count, grain;
    std::atomic<std::size_t> next{0};
    std::size_t remaining;
    std::mutex mutex;
    std::condition_variable done;
    std::exception_ptr error;
    optimization::CompletionNotification completion;
    Group(std::size_t n,std::size_t g,const std::function<void(std::size_t)>& f,const optimization::Policy& policy)
        : operation(f),count(n),grain(g),remaining(n),completion(policy) {}
    void run() {
        std::size_t completed=0;std::exception_ptr first_failure;
        for (;;) {
            const auto begin=next.fetch_add(grain);
            if (begin>=count) break;
            const auto end=begin+std::min(grain,count-begin);
            std::exception_ptr failure;
            try { for (auto i=begin;i<end;++i) operation(i); }
            catch (...) { failure=std::current_exception(); }
            completed+=end-begin;
            if(failure && !first_failure)first_failure=failure;
        }
        if(completed)completion.finish(remaining,completed,error,first_failure,mutex,done);
    }
};
class Pool {
public:
    const std::size_t size=configured_threads();
    std::atomic<std::size_t> active{0};
    Pool() {
        if (size==1) return;
        try {
            for (std::size_t i=0;i<size;++i) threads.emplace_back([this] {
                worker=true;
                for (;;) {
                    std::function<void()> task;
                    {
                        std::unique_lock lock(mutex);
                        ready.wait(lock,[&]{return stopping || !queue.empty();});
                        if (stopping && queue.empty()) return;
                        task=std::move(queue.front()); queue.pop_front();
                    }
                    active.fetch_add(1);
                    task();
                    active.fetch_sub(1);
                }
            });
        } catch (...) { stop(); throw; }
    }
    ~Pool() { stop(); }
    void submit(const std::shared_ptr<Group>& group,std::size_t tasks) {
        // Allocation failures must not leave live tasks referencing caller storage.
        try {
            std::lock_guard lock(mutex);
            for (std::size_t i=0;i<tasks;++i) queue.emplace_back([group]{group->run();});
        } catch (...) {
            ready.notify_all();
            group->run();
            std::unique_lock lock(group->mutex);
            group->done.wait(lock,[&]{return group->remaining==0;});
            throw;
        }
        ready.notify_all();
    }
private:
    std::vector<std::thread> threads;
    std::deque<std::function<void()>> queue;
    std::mutex mutex;
    std::condition_variable ready;
    bool stopping=false;
    void stop() {
        { std::lock_guard lock(mutex); stopping=true; }
        ready.notify_all();
        for (auto& thread:threads) if (thread.joinable()) thread.join();
    }
};
Pool& pool() { static Pool instance; return instance; }
}
bool Parallel::worker_thread() noexcept {return worker;}
std::size_t Parallel::concurrency() { return pool().size; }
void Parallel::for_each(std::size_t count,std::size_t grain,const std::function<void(std::size_t)>& operation,optimization::Policy policy) {
    execute(count,grain,operation,false,policy);
}
void Parallel::for_each_cooperative(std::size_t count,std::size_t grain,const std::function<void(std::size_t)>& operation,optimization::Policy policy) {
    execute(count,grain,operation,true,policy);
}
void Parallel::execute(std::size_t count,std::size_t grain,const std::function<void(std::size_t)>& operation,bool caller_helps,optimization::Policy policy) {
    optimization::CooperativeOwner{}.execute<Group>([]()->auto&{return pool();},worker,count,grain,operation,caller_helps,policy);
}
} // namespace carrier
