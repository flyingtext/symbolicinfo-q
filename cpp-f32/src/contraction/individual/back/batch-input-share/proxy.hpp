#pragma once
#include <span>
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/float_lanes.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
namespace carrier::optimization {
// The proxy borrows the session-owned program; the session mutex covers its lifetime.
template<std::size_t Width,class Program>
class BatchInputProxy final : public StageAction<Semantic::individual,Engine::contraction> {
    using Lanes=FloatBatchLanes<Width>;
    Program& program_;
    bool enabled_,had_previous_=false;
    ContractionPlan::FloatBatchStats* stats_;
public:
    BatchInputProxy(Program& program,const Policy& policy,ContractionPlan::FloatBatchStats* stats)
        :program_(program),enabled_(policy.enabled("0169")),stats_(stats) {}
    void allocate(const std::vector<std::size_t>& sizes,std::size_t cells,std::size_t budget,bool session,std::size_t inputs) {
        program_.cache.resize(sizes.size());program_.changed.resize(sizes.size());
        std::size_t remaining=std::min(budget/sizeof(Lanes)-cells,std::size_t(8*1024*1024)/sizeof(Lanes));
        program_.workspace_bytes=cells*sizeof(Lanes);
        if(enabled_ && session)for(std::size_t node=0;node<sizes.size();++node) {
            if(node>=inputs && program_.skip[node-inputs])continue;
            if(sizes[node]<=remaining){program_.cache[node].cells.resize(sizes[node]);remaining-=sizes[node];program_.workspace_bytes+=sizes[node]*sizeof(Lanes);}
        }
    }
    template<class Steps,class Identity>
    void begin(std::size_t lanes,std::size_t inputs,const Steps& steps,Identity identity) {
        had_previous_=program_.committed;
        auto& changed=program_.changed;
        for(std::size_t i=0;i<inputs;++i) {
            changed[i]=!enabled_ || !program_.committed || program_.previous.size()!=lanes;
            if(!changed[i])for(std::size_t lane=0;lane<lanes;++lane)changed[i]|=program_.previous[lane][i]!=identity(lane,i);
        }
        for(std::size_t s=0;s<steps.size();++s){changed[inputs+s]=0;for(auto input:steps[s].inputs)changed[inputs+s]|=changed[input];}
        for(std::size_t node=0;node<changed.size();++node)if(changed[node])program_.cache[node].valid=false;
        program_.committed=false;
    }
    template<class Views,class Exponents>
    bool restore(std::size_t node,Views& values,Exponents& exponents) {
        const auto& cached=program_.cache[node];if(!enabled_ || !cached.valid)return false;
        if(stats_)++stats_->reused_nodes;
        values[node]=std::span<Lanes>(program_.cache[node].cells);exponents[node]=cached.exponents;return true;
    }
    template<class Views,class Exponents>
    void retain(std::size_t node,const Views& values,const Exponents& exponents) {
        if(stats_)++stats_->evaluated_nodes;
        auto& cached=program_.cache[node];
        if(!enabled_ || cached.cells.empty() || (had_previous_ && program_.changed[node]))return;
        std::copy(values[node].begin(),values[node].end(),cached.cells.begin());cached.exponents=exponents[node];cached.valid=true;
    }
    template<class Identity,class Read>
    bool extract(std::size_t input,std::size_t lanes,std::span<Lanes> values,Identity identity,Read read) {
        auto& cached=program_.cache[input];cached.floating=false;
        std::fill(values.begin(),values.end(),Lanes{});
        for(std::size_t lane=0;lane<lanes;++lane) {
            std::size_t source=lane;
            if(enabled_){source=0;while(source<lane && identity(source,input)!=identity(lane,input))++source;}
            for(std::size_t key=0;key<values.size();++key) {
                if(source<lane){values[key].real[lane]=values[key].real[source];values[key].imag[lane]=values[key].imag[source];continue;}
                const auto value=read(lane,input,key);if(stats_)++stats_->input_reads;
                if(value.is_integer()){const auto& integer=std::get<Integer>(value.value());if(integer < -1 || integer > 1)return false;}
                else cached.floating=true;
                const auto z=value.complex();values[key].real[lane]=z.real;values[key].imag[lane]=z.imag;
            }
        }
        return true;
    }
    template<class Identity>
    void commit(std::size_t lanes,std::size_t inputs,Identity identity) {
        if(!enabled_)return;
        program_.previous.resize(lanes);
        for(std::size_t lane=0;lane<lanes;++lane){auto& row=program_.previous[lane];row.resize(inputs);for(std::size_t i=0;i<inputs;++i)row[i]=identity(lane,i);}
        program_.committed=true;
    }
};
}
