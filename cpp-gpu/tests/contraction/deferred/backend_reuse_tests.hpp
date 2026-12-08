#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include <future>
#include <source_location>
#include <map>
#include <stdexcept>
#include <cstdlib>
namespace carrier {
inline void backend_reuse_regression() {
    const auto require=[](bool ok,std::source_location where=std::source_location::current()){if(!ok)throw std::runtime_error("backend reuse regression at "+std::to_string(where.line()));};
    DenseComputeJob job;job.dimension=2;job.values={{1,0},{2,0},{4,0}};job.offsets={0};job.projections={0,1};
    auto result=ComputeExecutor::dense(std::span(&job,1));require(result && result->at(0).at(0)==Complex{3,0});
    const auto before=ComputeExecutor::statistics();
    result=ComputeExecutor::dense(std::span(&job,1));
    require(result && result->at(0).at(0)==Complex{3,0});
    require(ComputeExecutor::statistics().upload_bytes-before.upload_bytes==job.values.size()*sizeof(Complex));
    job.projections={1,2};result=ComputeExecutor::dense(std::span(&job,1));
    require(result && result->at(0).at(0)==Complex{6,0});
    const auto chain=[](unsigned length,unsigned value) {
        DenseComputeGraph graph;graph.constants={{Real(value),0},{1,0},{0,0}};graph.cells=3+length;
        for(unsigned i=0;i<length;++i)graph.steps.push_back({2,0,3+i,{0},i?std::vector<std::uint32_t>{2+i,2}:std::vector<std::uint32_t>{0,1}});
        graph.roots={{2+length,1}};return graph;
    };
    auto graph=chain(97,2);auto merged=ComputeExecutor::graph(graph);
    require(merged && merged->at(0).at(0)==Complex{3,0});
#ifndef _WIN32
    const char* env=std::getenv("CARRIER_GPU_SEPARATE_PASSES");const std::optional<std::string> saved=env?std::optional<std::string>(env):std::nullopt;
    setenv("CARRIER_GPU_SEPARATE_PASSES","1",1);auto separate=ComputeExecutor::graph(graph);
    if(saved)setenv("CARRIER_GPU_SEPARATE_PASSES",saved->c_str(),1);else unsetenv("CARRIER_GPU_SEPARATE_PASSES");
    require(separate==merged);
#endif
    std::vector<std::future<void>> workers;
    for(unsigned i=0;i<8;++i)workers.push_back(std::async(std::launch::async,[&,i]{
        for(unsigned repeat=0;repeat<3;++repeat) {
            const auto g=chain(3+i*17,i+1);auto r=ComputeExecutor::graph(g);
            require(r && r->at(0).at(0)==Complex{Real(i+2),0});
            auto j=job;j.values[1]={Real(i+1),0};r=ComputeExecutor::dense(std::span(&j,1));
            require(r && r->at(0).at(0)==Complex{Real(i+5),0});
            ConditionedComputeGraph sliced;sliced.cells=1;sliced.cut_count=2;
            sliced.constants={{1,0},{1,0},{1,0},{1,0}};sliced.key_count=i+1;sliced.constant_rows.assign(i+1,0);
            ConditionedInput input;input.size=1;input.constant_size=4;input.projection={{0},{0}};input.cuts={{0,0},{1,1}};
            sliced.inputs={input};sliced.roots={0};
            auto values=ComputeExecutor::sliced_many(sliced);require(values && values->size()==i+1);
            for(const auto& value:*values)require(value==Complex{4,0});
            if(i%2==0) {
                std::vector<std::array<Complex,2>> state(3,{{Complex{1,0},Complex{0,0}}});
                PhaseComputeLayer layer;layer.spectrum={{0,{0,0}}};
                layer.output.resize(3,{Complex{1,0},Complex{0,0},Complex{0,0},Complex{1,0}});
                std::vector<PhaseComputeLayer> layers(17,layer);
                auto phase=ComputeExecutor::phase_layers(state,layers);
                require(phase && phase->size()==8 && phase->front()==Complex{1,0});
                for(std::size_t k=1;k<phase->size();++k)require((*phase)[k]==Complex{});
            } else {
                const std::vector<std::uint32_t> t{0,0,0};const std::vector<Real> p{0,1};
                auto samples=ComputeExecutor::sample_table(1,t,p,{},4099+i,true,std::uint64_t(42),true);
                require(samples && *samples==std::vector<std::uint32_t>({0,4099+i}));
            }
        }
    }));
    for(auto& worker:workers)worker.get();
    for(unsigned rows:{1u,65u,3u,65u,1u}) {
        std::vector<Real> coefficients(rows*4,Real(0));
        for(unsigned row=0;row<rows;++row)coefficients[row*4]=Real(1);
        auto first=ComputeExecutor::conditional_pairs(coefficients,4,false);
        require(first && first->size()==rows);
        const auto before=ComputeExecutor::statistics();
        auto again=ComputeExecutor::conditional_pairs(coefficients,4,false);
        require(again==first);
        require(ComputeExecutor::statistics().upload_bytes-before.upload_bytes==coefficients.size()*sizeof(Real));
        for(const auto& interval:*again)for(unsigned branch=0;branch<2;++branch)
            require(interval[branch*2]<=Real(1) && interval[branch*2+1]>=Real(1));
    }
#ifndef _WIN32
    const char* read_env=std::getenv("CARRIER_PHASE_READBACK_KIB");const std::optional<std::string> read_saved=read_env?std::optional<std::string>(read_env):std::nullopt;
    setenv("CARRIER_PHASE_READBACK_KIB","3",1);
    for(unsigned width:{11u,12u}) {
        std::vector<std::array<Complex,2>> state(width,{{Complex{1,0},Complex{0,0}}});
        PhaseComputeLayer layer;layer.spectrum={{0,{0,0}}};
        layer.output.resize(width,{Complex{1,0},Complex{0,0},Complex{0,0},Complex{1,0}});
        for(bool reuse:{false,true}) {
            auto policy=optimization::Policy{}.with("0146",reuse);
            for(unsigned repeat=0;repeat<2;++repeat) {
                const auto r=ComputeExecutor::phase_layers(state,std::span(&layer,1),{},false,policy);
                require(r && r->size()==(1u<<width));
                require(r->front()==Complex{1,0});
                for(std::size_t i=1;i<r->size();++i)require((*r)[i]==Complex{});
            }
        }
    }
    if(read_saved)setenv("CARRIER_PHASE_READBACK_KIB",read_saved->c_str(),1);else unsetenv("CARRIER_PHASE_READBACK_KIB");
#endif
    const std::vector<std::uint32_t> topology{0,0,0};const std::vector<Real> probabilities{0,1};
    const auto sampling_before=ComputeExecutor::statistics();
    const auto samples=ComputeExecutor::sample_table(1,topology,probabilities,{},4099,true,std::uint64_t(42),true);
    require(samples && *samples==std::vector<std::uint32_t>({0,4099}));
    require(ComputeExecutor::statistics().download_bytes-sampling_before.download_bytes==20);
    // Large theoretical outcome space: exercise both prefix-only and suffix paths.
    const std::vector<std::uint32_t> wide_topology(70*3,0);
    for(Real probability:{Real(1),Real(0.5f)}) {
        const std::vector<Real> p{0,probability};
        const auto raw=ComputeExecutor::sample_table(70,wide_topology,p,{},4099,true,std::uint64_t(42),false);
        require(bool(raw));
        const auto before=ComputeExecutor::statistics();
        const auto packed=ComputeExecutor::sample_table(70,wide_topology,p,{},4099,true,std::uint64_t(42),true);
        require(bool(packed));
        const auto decode=[](const std::vector<std::uint32_t>& rows,bool raw=false) {
            std::map<std::array<std::uint32_t,3>,std::uint32_t> counts;
            for(std::size_t i=0;i<rows.size();i+=4)counts[{rows[i],rows[i+1],rows[i+2]}]+=raw?1:rows[i+3];
            return counts;
        };
        require(decode(*packed)==decode(*raw,true));
        const auto bytes=ComputeExecutor::statistics().download_bytes-before.download_bytes;
        if(probability==Real(1))require(bytes==132);
        else {require(packed->size()>32);require(bytes==4+packed->size()*4);}
    }

}
}
