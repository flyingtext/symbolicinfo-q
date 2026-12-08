#pragma once
#include "carrier/common/execution/run_telemetry.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <iostream>
#include <iomanip>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <sstream>
#include <utility>
namespace carrier {
namespace progress_detail {
using Clock=std::chrono::steady_clock;
struct Entry {std::string stage;Clock::time_point start;std::size_t done=0,total=0;std::string detail;boost::multiprecision::cpp_int wide_total,wide_done;bool wide=false;};
struct State {
    std::atomic<bool> enabled{false};std::mutex mutex;std::size_t next=0;
    std::map<std::size_t,Entry> active;
    std::ostream* output=&std::cerr;
    bool detailed=true;
};
inline State& state(){static State value;return value;}
inline void write_eta(std::ostream& line,long double elapsed,long double done,long double remaining) {
    line<<" eta_s=";
    if(remaining<=0) {line<<0;return;}
    const auto estimate=done>0?elapsed*(remaining/done):0;
    if(done>0 && std::isfinite(estimate)) line<<estimate;
    else line<<"unknown";
}
inline void emit(std::size_t id,const Entry& e,const char* status) {
    // Callers hold State::mutex; buffer so the line reaches stderr in one write
    // (libc++ on Apple lacks std::osyncstream).
    std::ostringstream line;
    const auto elapsed=std::chrono::duration<double>(Clock::now()-e.start).count();
    line<<"progress id="<<id<<" stage="<<e.stage<<" status="<<status
        <<" elapsed_s="<<elapsed;
    if(e.wide) {
        line<<" completed="<<e.wide_done<<" total="<<e.wide_total
            <<" progress="<<e.wide_done<<'/'<<e.wide_total;
        const boost::multiprecision::cpp_int remaining=e.wide_total-e.wide_done;
        write_eta(line,elapsed,e.wide_done.convert_to<long double>(),remaining.convert_to<long double>());
    } else if(e.total) {
        line<<" completed="<<e.done<<" total="<<e.total<<" progress="<<e.done<<'/'<<e.total;
        write_eta(line,elapsed,e.done,e.total>e.done?e.total-e.done:0);
    } else {
        line<<" eta_s=unknown";
    }
    if(!e.detail.empty())line<<" detail="<<std::quoted(e.detail);
    line<<'\n';*state().output<<line.str()<<std::flush;
}
}
// Opt-in per executable: ordinary library callers remain silent and thread-free.
class ProgressScope final {
    std::size_t id_=0;int exceptions_=std::uncaught_exceptions();
public:
    explicit ProgressScope(std::string_view stage,std::size_t total=0,bool enabled=true,std::string_view detail={},
                           std::string_view wide_total={}) {
        auto& s=progress_detail::state();
        if(!enabled || (!s.enabled.load(std::memory_order_relaxed) && !RunTelemetry::capture()))return;
        std::lock_guard lock(s.mutex);id_=++s.next;
        auto [it,inserted]=s.active.emplace(id_,progress_detail::Entry{std::string(stage),progress_detail::Clock::now(),0,total,std::string(detail),wide_total.empty()?0:boost::multiprecision::cpp_int(std::string(wide_total)),0,!wide_total.empty()});
        (void)inserted;
        RunTelemetry::stage(id_,stage,"start",0);
        if(s.detailed && s.enabled.load(std::memory_order_relaxed))progress_detail::emit(id_,it->second,"start");
    }
    ProgressScope(const ProgressScope&)=delete;ProgressScope& operator=(const ProgressScope&)=delete;
    void completed(std::size_t amount=1) {
        if(!id_)return;
        auto& s=progress_detail::state();std::lock_guard lock(s.mutex);auto& entry=s.active.at(id_);const auto previous=entry.done;entry.done+=amount;
        const auto stride=std::max(std::size_t(1),entry.total/10+(entry.total%10!=0));
        if(s.detailed && s.enabled.load(std::memory_order_relaxed) && (entry.done==entry.total || previous/stride!=entry.done/stride))progress_detail::emit(id_,entry,"advanced");
    }
    void completed_decimal(const boost::multiprecision::cpp_int& count) {
        if(!id_)return;
        auto& s=progress_detail::state();
        std::lock_guard lock(s.mutex);
        s.active.at(id_).wide_done=count;
    }
    // Each worker publishes completed jobs at most once per second.
    class Batch {
        const ProgressScope& scope_;
        std::size_t pending_=0;
        progress_detail::Clock::time_point next_{};
    public:
        explicit Batch(const ProgressScope& scope):scope_(scope) {}
        void completed() {
            if(!scope_.id_)return;
            ++pending_;
            const auto now=progress_detail::Clock::now();
            if(now>=next_) {
                flush();
                next_=now+std::chrono::seconds(1);
            }
        }
        void flush() {
            if(!pending_)return;
            auto& s=progress_detail::state();
            std::lock_guard lock(s.mutex);
            s.active.at(scope_.id_).wide_done+=std::exchange(pending_,0);
        }
    };
    ~ProgressScope() {
        if(!id_)return;
        try {auto& s=progress_detail::state();std::lock_guard lock(s.mutex);auto it=s.active.find(id_);
            const auto elapsed=progress_detail::Clock::now()-it->second.start;
            const bool failed=std::uncaught_exceptions()>exceptions_;
            const auto status=failed?"failed":"done";
            RunTelemetry::stage(id_,it->second.stage,status,std::chrono::duration<double,std::milli>(elapsed).count());
            if(s.enabled.load(std::memory_order_relaxed) && (s.detailed || failed || elapsed>=std::chrono::seconds(5)))
                progress_detail::emit(id_,it->second,status);
            s.active.erase(it);
        } catch(...) {} // Diagnostics must not replace the original exception.
    }
    template<class F> static auto run(const char* stage,F&& f) {
        ProgressScope scope(stage);return std::forward<F>(f)();
    }
    template<class F> static void note(const char* stage,F&& fields) {
        auto& s=progress_detail::state();if(!s.enabled.load(std::memory_order_relaxed))return;
        std::lock_guard lock(s.mutex);std::ostringstream line;
        line<<"progress stage="<<stage<<" status=selected";fields(line);line<<'\n';*s.output<<line.str()<<std::flush;
    }
};
// One reporter owns the sink and optional heartbeat for the duration of a run.
class ProgressReporter final {
    bool previous_, previous_detail_;
    std::ostream* previous_output_;
    std::condition_variable timer_;
    bool stopping_=false;
    std::thread heartbeat_;
public:
    explicit ProgressReporter(bool enabled=true,std::ostream& output=std::cerr,
                              bool detailed=true,std::chrono::seconds interval={}) {
        auto& state=progress_detail::state();
        {
            std::lock_guard lock(state.mutex);
            previous_=state.enabled.exchange(enabled,std::memory_order_relaxed);
            previous_output_=std::exchange(state.output,&output);
            previous_detail_=std::exchange(state.detailed,detailed);
        }
        if(enabled && interval.count()>0) {
            try {
                heartbeat_=std::thread([this,interval] {
                    auto& state=progress_detail::state();
                    std::unique_lock lock(state.mutex);
                    while(!timer_.wait_for(lock,interval,[this]{return stopping_;})) {
                        const auto now=progress_detail::Clock::now();
                        for(const auto& [id,entry]:state.active) {
                            if(now-entry.start<interval) continue;
                            try {progress_detail::emit(id,entry,"running");}
                            catch(...) {} // Diagnostics must not stop execution.
                        }
                    }
                });
            } catch(...) {} // Stage events remain available without a heartbeat.
        }
    }
    ProgressReporter(const ProgressReporter&)=delete;
    ProgressReporter& operator=(const ProgressReporter&)=delete;
    ~ProgressReporter() {
        auto& state=progress_detail::state();
        if(heartbeat_.joinable()) {
            {
                std::lock_guard lock(state.mutex);
                stopping_=true;
            }
            timer_.notify_one();
            heartbeat_.join();
        }
        std::lock_guard lock(state.mutex);
        state.output=previous_output_;
        state.detailed=previous_detail_;
        state.enabled.store(previous_,std::memory_order_relaxed);
    }
};
}
