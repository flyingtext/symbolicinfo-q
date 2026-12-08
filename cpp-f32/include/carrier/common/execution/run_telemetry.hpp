#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <ostream>
#include <string_view>

namespace carrier {
// An opt-in sink owned by the CLI. Library users pay no factor inspection
// or file I/O unless a run has installed a sink.
class RunTelemetry final {
public:
    RunTelemetry(std::ostream* plans,std::ostream* stages,std::ostream* slices,std::ostream* counts,std::ostream* gauss=nullptr)
        : plans_(plans),stages_(stages),slices_(slices),counts_(counts),gauss_(gauss) {
        if(gauss_) *gauss_<<"query,r_T,m_T,gauss_sums,adopted,reason,imaginary_mantissa_max\n";
        if(slices_) *slices_<<"phase,snapshot,stage,walsh,dd,factor,affine,other,total\n"<<std::flush;
        if(counts_) *counts_<<"phase,factor_sparse,factor_walsh,factor_dd,walsh_strictly_smaller_adopted,"
                              "middle_applied,middle_not_applicable,middle_not_profitable,middle_budget_exceeded\n"<<std::flush;
        if(stages_) *stages_<<"scope_id,phase,stage,status,elapsed_ms\n"<<std::flush;
        if(plans_) *plans_<<"phase,plan,order,order_id,order_candidates,width,intermediate_tensor_log2,cuts,slices,work_items,"
                              "steps,input_sparse,input_walsh,input_dd,input_dense,input_gf2_unit_affine\n"<<std::flush;
        previous_=active_.exchange(this);
    }
    ~RunTelemetry() {
        active_.store(previous_);
        if(gauss_) for(std::size_t i=0;i<gauss_totals_.size();++i) if(gauss_totals_[i].seen) {
            const auto& entry=gauss_totals_[i];
            *gauss_<<gauss_names_[i]<<",,,"<<entry.sums<<",1,query_total,"<<entry.imaginary<<'\n';
        }
        write_counts();
    }
    RunTelemetry(const RunTelemetry&)=delete;
    RunTelemetry& operator=(const RunTelemetry&)=delete;

    static RunTelemetry* capture() {
        auto* run=active_.load(std::memory_order_relaxed);
        return run && run->plans_?run:nullptr;
    }
    static void gauss_decision(std::string_view query,std::size_t rank,std::size_t terms,
                               bool adopted,std::string_view reason) {
        if(auto* run=capture();run && run->gauss_) {
            std::lock_guard lock(run->mutex_);
            *run->gauss_<<query<<','<<rank<<','<<terms<<",0,"<<adopted<<','<<reason<<",0\n"<<std::flush;
        }
    }
    static void gauss_query(std::string_view query,std::size_t sums,long double imaginary=0) {
        if(auto* run=capture();run && run->gauss_) {
            std::lock_guard lock(run->mutex_);
            for(std::size_t i=0;i<gauss_names_.size();++i)if(gauss_names_[i]==query) {
                auto& entry=run->gauss_totals_[i];
                entry.sums+=sums;
                if(imaginary>entry.imaginary)entry.imaginary=imaginary;
                entry.seen=true;
            }
        }
    }
    static void cpu_contraction() {
        if(auto* run=capture();run && run->query_phase_.load(std::memory_order_relaxed))
            run->cpu_seen_.store(true,std::memory_order_relaxed);
    }
    static void stage(std::size_t id,std::string_view name,std::string_view status,double elapsed_ms) {
        if(auto* run=capture();run && run->stages_) {
            std::lock_guard lock(run->mutex_);
            *run->stages_<<id<<','<<run->phase_<<','<<name<<','<<status<<','<<elapsed_ms<<'\n'<<std::flush;
        }
    }
    bool cpu_seen() const {return cpu_seen_.load(std::memory_order_relaxed);}
    void phase(std::string_view phase) {
        std::lock_guard lock(mutex_);
        if(phase_!=phase) write_counts();
        phase_=phase;
        query_phase_.store(phase!="compile",std::memory_order_relaxed);
    }
    template<class Fields>
    void plan(Fields fields) {
        std::lock_guard lock(mutex_);
        *plans_<<phase_<<',';
        fields(*plans_);
        *plans_<<'\n'<<std::flush;
    }

    enum class Counter {
        factor_sparse, factor_walsh, factor_dd, walsh_strictly_smaller_adopted,
        middle_applied, middle_not_applicable, middle_not_profitable, middle_budget_exceeded,
        size
    };
    static void increment(Counter counter) {
        if(auto* run=capture();run && run->counts_)
            run->counters_[static_cast<std::size_t>(counter)].fetch_add(1,std::memory_order_relaxed);
    }
    template<class Factor>
    static Factor factor_result(Factor result) {
        using Backend=decltype(result.backend());
        switch(result.backend()) {
        case Backend::sparse: increment(Counter::factor_sparse);break;
        case Backend::walsh: increment(Counter::factor_walsh);break;
        case Backend::dd: increment(Counter::factor_dd);break;
        }
        return result;
    }
    void finish_counts() {
        write_counts();
        counts_=nullptr;
    }
    bool records_slices() const {return slices_!=nullptr;}
    void slice_payloads(std::string_view stage,std::size_t walsh,std::size_t dd,std::size_t factor,
                        std::size_t affine,std::size_t other) {
        std::lock_guard lock(mutex_);
        *slices_<<phase_<<','<<++slice_snapshot_<<','<<stage<<','<<walsh<<','<<dd<<','<<factor<<','
                <<affine<<','<<other<<','<<walsh+dd+factor+affine+other<<'\n'<<std::flush;
    }

private:
    // Call at phase boundaries after the synchronous worker batches have joined.
    void write_counts() {
        if(!counts_) return;
        *counts_<<phase_;
        for(auto& counter:counters_) *counts_<<','<<counter.exchange(0,std::memory_order_relaxed);
        *counts_<<'\n'<<std::flush;
    }
    inline static std::atomic<RunTelemetry*> active_{nullptr};
    RunTelemetry* previous_;
    std::ostream* plans_;
    std::ostream* stages_;
    std::ostream* slices_;
    std::ostream* counts_;
    std::ostream* gauss_;
    struct GaussTotal {std::size_t sums=0;long double imaginary=0;bool seen=false;};
    inline static constexpr std::array<std::string_view,3> gauss_names_{"amplitude","marginal","sampling_split"};
    std::array<GaussTotal,3> gauss_totals_{};
    std::array<std::atomic<std::size_t>,static_cast<std::size_t>(Counter::size)> counters_{};
    std::size_t slice_snapshot_=0;
    std::mutex mutex_;
    std::string_view phase_="compile";
    std::atomic<bool> cpu_seen_{false},query_phase_{false};
};
}
