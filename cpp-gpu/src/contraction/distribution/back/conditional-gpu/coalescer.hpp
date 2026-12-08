#pragma once
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <vector>
namespace carrier::optimization {
// Waiting callers hand off ownership directly; no auxiliary pool task can be
// starved by callers waiting for the GPU. Only compatible rows are combined.
class ConditionalGpuCoalescer {
    struct Request {
        std::vector<Real> input;
        std::uint32_t width;
        bool lazy,leader=false,done=false;
        std::vector<std::array<Real,4>> result;
        std::exception_ptr error;
        std::condition_variable ready;
    };
    std::mutex mutex_;
    std::deque<std::shared_ptr<Request>> pending_;
    std::size_t active_=0;
    void handoff() {
        for(const auto& request:pending_) {
            if(active_==2)break;
            if(!request->leader){++active_;request->leader=true;request->ready.notify_one();}
        }
    }
public:
    template<class Execute>
    std::vector<std::array<Real,4>> execute(std::span<const Real> input,std::uint32_t width,bool lazy,Execute run) {
        auto request=std::make_shared<Request>();request->input.assign(input.begin(),input.end());request->width=width;request->lazy=lazy;
        std::unique_lock lock(mutex_);pending_.push_back(request);
        handoff();
        request->ready.wait(lock,[&]{return request->leader||request->done;});
        if(!request->done) {
            std::vector<std::shared_ptr<Request>> batch;
            std::vector<Real> merged;
            try {
                batch.push_back(request);
                std::size_t cells=request->input.size();
                for(const auto& candidate:pending_)if((!candidate->leader) && candidate->width==width && candidate->lazy==lazy &&
                    (candidate->input.size()<=1048576 && cells<=1048576-candidate->input.size())) {
                    batch.push_back(candidate);cells+=candidate->input.size();
                }
                merged.reserve(cells);for(const auto& item:batch)merged.insert(merged.end(),item->input.begin(),item->input.end());
            } catch(...) {
                request->error=std::current_exception();request->done=true;
                pending_.erase(std::find(pending_.begin(),pending_.end(),request));--active_;handoff();
                lock.unlock();std::rethrow_exception(request->error);
            }
            for(const auto& item:batch)pending_.erase(std::find(pending_.begin(),pending_.end(),item));
            lock.unlock();
            std::exception_ptr failure;
            try {
                auto result=run(merged,width,lazy);std::size_t offset=0;
                if(result.size()!=merged.size()/width)throw std::logic_error("conditional GPU batch shape");
                for(const auto& item:batch) {
                    const auto rows=item->input.size()/width;
                    if(offset>result.size() || rows>result.size()-offset)throw std::logic_error("conditional GPU result slice shape");
                    item->result.assign(result.begin()+offset,result.begin()+offset+rows);offset+=rows;
                }
            } catch(...){failure=std::current_exception();}
            lock.lock();
            for(const auto& item:batch){item->error=failure;item->done=true;item->ready.notify_one();}
            --active_;handoff();
        }
        lock.unlock();
        if(request->error)std::rethrow_exception(request->error);
        return std::move(request->result);
    }
};
}
