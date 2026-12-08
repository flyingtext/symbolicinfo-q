#include "backend_reuse_tests.hpp"
#include "../../../examples/support/random_ensemble.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
#include <chrono>
#include <bit>
#include "carrier/representation/distribution/middle/decision_sampling_table.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <future>
#include <cstdlib>
#include "carrier/common/execution/parallel.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
#include <source_location>
#include "carrier/common/numeric/exact_complex.hpp"
using namespace carrier;
namespace {
void check(bool ok,const std::source_location where=std::source_location::current()) {if(!ok) throw std::runtime_error("WebGPU differential check failed at line "+std::to_string(where.line()));}
Complex mul(Complex a,Complex b) {return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};}
std::vector<Complex> reference(const DenseComputeJob& job) {
    std::vector<Complex> result(job.dimension/2);
    for(std::uint32_t k=0;k<job.dimension;++k) {
        Complex value{1,0};
        for(std::size_t i=0;i<job.offsets.size();++i)
            value=mul(value,job.values[job.offsets[i]+job.projections[i*job.dimension+k]]);
        const auto axis=job.eliminated_axis;
        const auto out=(k&((1u<<axis)-1))|((k>>(axis+1))<<axis);
        result[out].real+=value.real;result[out].imag+=value.imag;
    }
    return result;
}
void close(const std::vector<Complex>& a,const std::vector<Complex>& b) {
    check(a.size()==b.size());
    for(std::size_t i=0;i<a.size();++i) {
        check(std::abs(a[i].real-b[i].real)<=2e-5f*(1+std::abs(b[i].real)));
        check(std::abs(a[i].imag-b[i].imag)<=2e-5f*(1+std::abs(b[i].imag)));
    }
}
DenseComputeJob job(unsigned axes,unsigned eliminated,unsigned count) {
    DenseComputeJob j;j.dimension=1u<<axes;j.eliminated_axis=eliminated;
    std::mt19937 rng(42+axes+eliminated);
    for(unsigned input=0;input<count;++input) {
        j.offsets.push_back(j.values.size());
        const auto local_dimension=1u<<(axes-input%axes);
        for(unsigned k=0;k<local_dimension;++k)
            j.values.push_back({static_cast<float>(rng()%1024)/1024-0.5f,static_cast<float>(rng()%1024)/1024-0.5f});
        for(unsigned k=0;k<j.dimension;++k) j.projections.push_back(k&(local_dimension-1));
    }
    return j;
}
void quadratic_phase_equivalence() {
#ifndef _WIN32
    const char* old=std::getenv("CARRIER_PHASE_QUADRATIC");
    const std::optional<std::string> saved=old?std::optional<std::string>(old):std::nullopt;
    const char* old_chunk=std::getenv("CARRIER_PHASE_CHUNK_MIB");
    const std::optional<std::string> saved_chunk=old_chunk?std::optional<std::string>(old_chunk):std::nullopt;
    for(unsigned width:{1u,6u,8u,19u,20u}) {
        std::vector<std::array<Complex,2>> input(width,{{Complex{0.71f,0.02f},Complex{0.69f,-0.03f}}});
        std::array<PhaseComputeLayer,2> layers;
        for(auto& layer:layers) {
            layer.output.resize(width,{Complex{0.9f,0},Complex{0,-0.4358899f},Complex{0,-0.4358899f},Complex{0.9f,0}});
            layer.spectrum={{0,{0.13f,0.01f}},{1,{0.007f,-0.003f}},{1,{-0.002f,0.001f}}};
            for(unsigned i=0;i<width;++i) {
                layer.spectrum.push_back({1u<<i,{0.003f*(i+1),0.0001f}});
                for(unsigned j=i+1;j<width;++j)
                    layer.spectrum.push_back({(1u<<i)|(1u<<j),{0.001f*float(int(i)-int(j)),0.00002f}});
            }
        }
        for(unsigned count:{1u,2u}) {
            const auto span=std::span<const PhaseComputeLayer>(layers.data(),count);
            unsetenv("CARRIER_PHASE_CHUNK_MIB");
            setenv("CARRIER_PHASE_QUADRATIC","0",1);
            const auto expected=ComputeExecutor::phase_layers(input,span);check(bool(expected));
            // Cross-buffer single-layer in-place FWHT and quadratic generation.
            setenv("CARRIER_PHASE_CHUNK_MIB","1",1);
            const auto chunked=ComputeExecutor::phase_layers(input,span);check(bool(chunked));
            check(*chunked==*expected);
            setenv("CARRIER_PHASE_QUADRATIC","1",1);
            const auto actual=ComputeExecutor::phase_layers(input,span);check(bool(actual));
            if((width==19 || width==20) && count==1) {
                if(width==20) unsetenv("CARRIER_PHASE_CHUNK_MIB");
                const std::array<std::uint32_t,3> keys{0,37,(1u<<width)-1};
                ComputeExecutor::phase_layers(input,span,std::span<const std::uint32_t>(keys),true);
                const auto before=ComputeExecutor::statistics();
                auto changed=layers[0];changed.spectrum[1].second.real+=0.017f;
                const auto linear=ComputeExecutor::phase_layers(input,std::span(&changed,1),std::span<const std::uint32_t>(keys),true);
                const auto after=ComputeExecutor::statistics();
                check(after.phase_pair_table_hits==before.phase_pair_table_hits+1);
                check(after.phase_workspace_allocations==before.phase_workspace_allocations);
                check(after.phase_specializations==before.phase_specializations);
                setenv("CARRIER_PHASE_QUADRATIC","0",1);
                const auto oracle=ComputeExecutor::phase_layers(input,std::span(&changed,1),std::span<const std::uint32_t>(keys));
                for(std::size_t k=0;k<keys.size();++k) {
                    check(std::abs((*linear)[k].real-(*oracle)[k].real)<2e-6f);
                    check(std::abs((*linear)[k].imag-(*oracle)[k].imag)<2e-6f);
                }
                for(auto& [mask,value]:changed.spectrum) if(std::popcount(mask)==2) {value.imag+=0.002f;break;}
                const auto pair_oracle=ComputeExecutor::phase_layers(input,std::span(&changed,1),std::span<const std::uint32_t>(keys));
                setenv("CARRIER_PHASE_QUADRATIC","1",1);
                const auto pair_before=ComputeExecutor::statistics();
                const auto pair=ComputeExecutor::phase_layers(input,std::span(&changed,1),std::span<const std::uint32_t>(keys),true);
                check(ComputeExecutor::statistics().phase_pair_table_hits==pair_before.phase_pair_table_hits);
                for(std::size_t k=0;k<keys.size();++k) {
                    check(std::abs((*pair)[k].real-(*pair_oracle)[k].real)<2e-6f);
                    check(std::abs((*pair)[k].imag-(*pair_oracle)[k].imag)<2e-6f);
                }
                if(width==20) {
                    const char* old_tables=std::getenv("CARRIER_PHASE_TABLES");
                    const std::optional<std::string> saved_tables=old_tables?std::optional<std::string>(old_tables):std::nullopt;
                    setenv("CARRIER_PHASE_TABLES","0",1);
                    const auto no_tables=ComputeExecutor::phase_layers(input,std::span(&changed,1),std::span<const std::uint32_t>(keys),true);
                    for(std::size_t k=0;k<keys.size();++k) {
                        check(std::abs((*no_tables)[k].real-(*pair_oracle)[k].real)<2e-6f);
                        check(std::abs((*no_tables)[k].imag-(*pair_oracle)[k].imag)<2e-6f);
                    }
                    if(saved_tables) setenv("CARRIER_PHASE_TABLES",saved_tables->c_str(),1);else unsetenv("CARRIER_PHASE_TABLES");
                    changed.spectrum.push_back({7,{0.017f,-0.003f}});
                    const auto general_oracle=ComputeExecutor::phase_layers(input,std::span(&changed,1),std::span<const std::uint32_t>(keys));
                    const auto general=ComputeExecutor::phase_layers(input,std::span(&changed,1),std::span<const std::uint32_t>(keys),true);
                    for(std::size_t k=0;k<keys.size();++k) {
                        check(std::abs((*general)[k].real-(*general_oracle)[k].real)<2e-6f);
                        check(std::abs((*general)[k].imag-(*general_oracle)[k].imag)<2e-6f);
                    }
                }
            }

            if(width==20) setenv("CARRIER_PHASE_CHUNK_MIB","1",1);
            for(std::size_t k=0;k<actual->size();++k) {
                check(std::abs((*actual)[k].real-(*expected)[k].real)<2e-6f);
                check(std::abs((*actual)[k].imag-(*expected)[k].imag)<2e-6f);
            }
        }
    }
    if(saved_chunk) setenv("CARRIER_PHASE_CHUNK_MIB",saved_chunk->c_str(),1);else unsetenv("CARRIER_PHASE_CHUNK_MIB");
    if(saved) setenv("CARRIER_PHASE_QUADRATIC",saved->c_str(),1);else unsetenv("CARRIER_PHASE_QUADRATIC");
#endif
}
void phase_tiles_deferred_cache() {
#ifndef _WIN32
    struct Environment {
        std::vector<std::pair<std::string,std::optional<std::string>>> saved;
        Environment() {for(auto name:{"CARRIER_PHASE_TILE_CELLS","CARRIER_PHASE_TABLES","CARRIER_PHASE_DEFER_AXES","CARRIER_PHASE_QUADRATIC","CARRIER_PHASE_CHUNK_MIB","CARRIER_PHASE_CACHE_MIB","CARRIER_PHASE_GATHER","CARRIER_PHASE_GATHER_FUSED","CARRIER_PHASE_GATHER_REUSE"}) {
            const char* value=std::getenv(name);saved.push_back({name,value?std::optional<std::string>(value):std::nullopt});
        }}
        ~Environment() {for(const auto& [name,value]:saved) {if(value) setenv(name.c_str(),value->c_str(),1);else unsetenv(name.c_str());}}
    } environment;
    setenv("CARRIER_PHASE_GATHER","0",1);
    setenv("CARRIER_PHASE_CACHE_MIB","32",1);
    setenv("CARRIER_PHASE_CHUNK_MIB","1",1);
    setenv("CARRIER_PHASE_DEFER_AXES","2",1);
    // Point-first requests exercise deferred axes, including both chunk axes.
    for(unsigned width:{10u,14u,19u,20u}) for(unsigned count:{1u,2u}) {
        std::vector<std::array<Complex,2>> input(width,{{Complex{0.71f,0.02f},Complex{0.69f,-0.03f}}});
        std::vector<PhaseComputeLayer> layers(count);
        for(auto& layer:layers) {
            layer.output.resize(width,{Complex{0.9f,0},Complex{0,-0.4358899f},Complex{0,-0.4358899f},Complex{0.9f,0}});
            // A general matrix on one deferred axis, RX on the other.
            layer.output[width-1]={Complex{0.8f,0.1f},Complex{0.3f,-0.2f},Complex{-0.3f,-0.2f},Complex{0.8f,-0.1f}};
            layer.spectrum={{0,{0.13f,0.01f}}};
            for(unsigned i=0;i<width;++i) {
                layer.spectrum.push_back({1u<<i,{0.003f*(i+1),0.0001f}});
                for(unsigned j=i+1;j<width;++j) layer.spectrum.push_back({(1u<<i)|(1u<<j),{0.001f*float(int(i)-int(j)),0.00002f}});
            }
        }
        const std::array<std::uint32_t,6> keys{(1u<<width)-1,0,1u<<(width-1),1u<<(width-2),17,17};
        setenv("CARRIER_PHASE_QUADRATIC","0",1);
        const auto oracle=ComputeExecutor::phase_layers(input,layers);check(bool(oracle));
        for(auto tile:{"128","256","512"}) for(auto tables:{"0","1"}) {
            layers.back().spectrum.push_back({0,{0,0}}); // Distinct cold cache key.
            setenv("CARRIER_PHASE_TILE_CELLS",tile,1);setenv("CARRIER_PHASE_TABLES",tables,1);
            setenv("CARRIER_PHASE_QUADRATIC","1",1);
            const auto before=ComputeExecutor::statistics();
            const auto point=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));check(bool(point));
            const auto after=ComputeExecutor::statistics();
            check(after.dispatches>before.dispatches);
            check(after.download_bytes-before.download_bytes==4*keys.size()*sizeof(Complex));
            for(std::size_t i=0;i<keys.size();++i) close({(*point)[i]},{(*oracle)[keys[i]]});
            const auto again=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));
            check(again && *again==*point);check(ComputeExecutor::statistics().dispatches==after.dispatches);
            setenv("CARRIER_PHASE_GATHER","1",1);
            const auto gather_before=ComputeExecutor::statistics();
            const auto gathered=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));check(bool(gathered));
            const auto gather_after=ComputeExecutor::statistics();
            check(gather_after.download_bytes-gather_before.download_bytes==keys.size()*sizeof(Complex));
            for(std::size_t i=0;i<keys.size();++i) close({(*gathered)[i]},{(*oracle)[keys[i]]});
            // Only the final two axes execute when a partial state is promoted.
            const auto full=ComputeExecutor::phase_layers(input,layers);check(bool(full));close(*full,*oracle);
            check(ComputeExecutor::statistics().dispatches-gather_after.dispatches==(width>=19?(1u<<(width-17)):2));
            const auto complete_gather=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));
            check(complete_gather && complete_gather->size()==keys.size());
            for(std::size_t i=0;i<keys.size();++i) check((*complete_gather)[i]==(*full)[keys[i]]);
            setenv("CARRIER_PHASE_GATHER","0",1);
        }
        // Different suffix lengths must agree with the independent FWHT
        // oracle. Exercise direct fused, generic gather, and CPU completion.
        for(unsigned axes:{0u,1u,3u,5u,7u,8u,10u}) {
            layers.back().spectrum.push_back({0,{0,0}});
            const auto setting=std::to_string(axes);setenv("CARRIER_PHASE_DEFER_AXES",setting.c_str(),1);
            setenv("CARRIER_PHASE_GATHER","0",1);
            const auto copied=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));check(bool(copied));
            for(std::size_t i=0;i<keys.size();++i) close({(*copied)[i]},{(*oracle)[keys[i]]});
            setenv("CARRIER_PHASE_GATHER","1",1);setenv("CARRIER_PHASE_GATHER_REUSE","1",1);
            for(auto fused:{"0","1"}) {
                setenv("CARRIER_PHASE_GATHER_FUSED",fused,1);
                const auto dispatch_before=ComputeExecutor::statistics().dispatches;
                const auto gathered=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));check(bool(gathered));
                if(width<=19 && std::string_view(fused)=="1") check(ComputeExecutor::statistics().dispatches==dispatch_before+1);
                for(std::size_t i=0;i<keys.size();++i) close({(*gathered)[i]},{(*oracle)[keys[i]]});
                const auto allocations=ComputeExecutor::statistics().phase_gather_allocations;
                const auto again=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));
                check(again && *again==*gathered);
                check(ComputeExecutor::statistics().phase_gather_allocations==allocations);
            }
        }
        // Promote 10 deferred axes to 3 without touching previously finished axes.
        setenv("CARRIER_PHASE_GATHER","0",1);setenv("CARRIER_PHASE_DEFER_AXES","3",1);
        const auto promote_before=ComputeExecutor::statistics();
        const auto promoted=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));check(bool(promoted));
        std::size_t expected_steps=0;const auto chunks=width>17?(1u<<(width-17)):1;
        for(unsigned axis=width-10;axis<width-3;++axis) expected_steps+=axis<17?chunks:chunks/2;
        check(ComputeExecutor::statistics().dispatches-promote_before.dispatches==expected_steps);
        for(std::size_t i=0;i<keys.size();++i) close({(*promoted)[i]},{(*oracle)[keys[i]]});
        setenv("CARRIER_PHASE_DEFER_AXES","2",1);
        // Higher-degree FWHT path also defers only the final layer's mixers.
        layers.back().spectrum.push_back({7,{0.017f,0}});
        const auto points=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));
        const auto full=ComputeExecutor::phase_layers(input,layers);check(points && full);
        for(std::size_t i=0;i<keys.size();++i) close({(*points)[i]},{(*full)[keys[i]]});
        auto other=layers;other.back().spectrum[0].second.real+=0.07f;
        check(bool(ComputeExecutor::phase_layers(input,other,std::span<const std::uint32_t>(keys))));
        const auto before=ComputeExecutor::statistics();
        const auto restored=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));
        check(bool(restored));check(ComputeExecutor::statistics().dispatches==before.dispatches);
        setenv("CARRIER_PHASE_CACHE_MIB","0",1);
        auto third=other;third.back().spectrum[0].second.real+=0.08f;
        check(bool(ComputeExecutor::phase_layers(input,third,std::span<const std::uint32_t>(keys))));
        const auto evicted=ComputeExecutor::statistics();
        check(bool(ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys))));
        check(ComputeExecutor::statistics().dispatches>evicted.dispatches);
        setenv("CARRIER_PHASE_CACHE_MIB","32",1);
    }
#endif
}
void phase_chunk_boundaries() {
#ifndef _WIN32
    constexpr unsigned width=19;
    std::vector<std::array<Complex,2>> input(width,{{Complex{0.71f,0.02f},Complex{0.69f,-0.03f}}});
    std::array<PhaseComputeLayer,2> layers;
    for(auto& layer:layers) {
        layer.output.resize(width,{Complex{0.9f,0},Complex{0,-0.4358899f},Complex{0,-0.4358899f},Complex{0.9f,0}});
        layer.spectrum={{0,{0.13f,0.01f}},{1,{-0.07f,0}},{(1u<<18)|3,{0.11f,0}},
                        {(1u<<17)-1,{0.03f,0}},{1u<<17,{0.05f,0}}};
    }
    const char* old=std::getenv("CARRIER_PHASE_CHUNK_MIB");
    const std::optional<std::string> saved=old?std::optional<std::string>(old):std::nullopt;
    unsetenv("CARRIER_PHASE_CHUNK_MIB");
    const auto expected=ComputeExecutor::phase_layers(input,layers);check(bool(expected));
    setenv("CARRIER_PHASE_CHUNK_MIB","1",1);
    const auto actual=ComputeExecutor::phase_layers(input,layers);check(bool(actual));
    for(std::size_t k=0;k<actual->size();++k) {
        check(std::abs((*actual)[k].real-(*expected)[k].real)<2e-8f);
        check(std::abs((*actual)[k].imag-(*expected)[k].imag)<2e-8f);
    }
    const std::array<std::uint32_t,5> keys{(1u<<19)-1,0,1u<<17,(1u<<17)-1,1u<<17};
    const auto selected=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));
    check(bool(selected));
    for(std::size_t i=0;i<keys.size();++i) check((*selected)[i]==(*actual)[keys[i]]);
    if(saved) setenv("CARRIER_PHASE_CHUNK_MIB",saved->c_str(),1);else unsetenv("CARRIER_PHASE_CHUNK_MIB");
#endif
}
void phase_upload_windows() {
    // 16 MiB spectrum crosses the upload window. Unsorted, duplicate masks
    // exercise accumulation on both sides of the boundary and clearing on reuse.
    constexpr std::uint32_t width=21,boundary=1u<<20;
    std::vector<std::array<Complex,2>> input(width,{{Complex{1,0},Complex{1,0}}});
    std::array<PhaseComputeLayer,2> layers;
    for(auto& layer:layers) layer.output.resize(width,{Complex{1,0},Complex{0,0},Complex{0,0},Complex{1,0}});
    layers[0].spectrum={{boundary,{0.17f,0}},{0,{0.1f,0}},{boundary-1,{-0.03f,0}},{boundary,{0.04f,0}}};
    layers[1].spectrum={{boundary+1,{-0.07f,0}},{1,{0.02f,0}}};
    const auto result=ComputeExecutor::phase_layers(input,layers);
    check(result && result->size()==(1u<<width));
    const std::array<std::uint32_t,4> keys{boundary+1,0,boundary+1,boundary-1};
    const auto before=ComputeExecutor::statistics();
    const auto selected=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));
    check(selected && selected->size()==keys.size());
    for(std::size_t i=0;i<keys.size();++i) check((*selected)[i]==(*result)[keys[i]]);
    const auto after=ComputeExecutor::statistics();
    check(after.dispatches==before.dispatches && after.upload_bytes==before.upload_bytes);
    check(after.download_bytes-before.download_bytes==keys.size()*sizeof(Complex));
    auto changed=layers;changed[1].spectrum[0].second.real+=0.13f;
    const auto different=ComputeExecutor::phase_layers(input,changed,std::span<const std::uint32_t>(keys));
    check(different && (*different)[0]!=(*selected)[0]);
    const auto restored=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(keys));
    check(restored && *restored==*selected);
#ifndef _WIN32
    const char* old_gather=std::getenv("CARRIER_PHASE_GATHER");
    const std::optional<std::string> saved_gather=old_gather?std::optional<std::string>(old_gather):std::nullopt;
    setenv("CARRIER_PHASE_GATHER","1",1);
    std::vector<std::uint32_t> many_keys((1u<<20)+3);
    for(std::size_t i=0;i<many_keys.size();++i) many_keys[i]=keys[i%keys.size()];
    const auto gathered=ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(many_keys));check(bool(gathered));
    for(std::size_t i=0;i<many_keys.size();++i) check((*gathered)[i]==(*result)[many_keys[i]]);
    if(saved_gather) setenv("CARRIER_PHASE_GATHER",saved_gather->c_str(),1);else unsetenv("CARRIER_PHASE_GATHER");
#endif
    const std::array<std::uint32_t,1> invalid{1u<<width};
    bool rejected=false;
    try {ComputeExecutor::phase_layers(input,layers,std::span<const std::uint32_t>(invalid));}
    catch(const std::out_of_range&) {rejected=true;}
    check(rejected);
    for(const auto key:{0u,1u,2u,boundary-1,boundary,boundary+1,(1u<<width)-1}) {
        double angle=0;
        for(const auto& layer:layers) for(const auto& [mask,value]:layer.spectrum)
            angle+=(std::popcount(mask&key)%2?-1:1)*double(value.real);
        check(std::abs((*result)[key].real-std::cos(angle))<2e-5);
        check(std::abs((*result)[key].imag-std::sin(angle))<2e-5);
    }
}
}
int main(int argc,char** argv) {
    try {
        if(argc>1 && std::string_view(argv[1])=="--cpu-only") {
            ComputeExecutor::select(ComputeBackend::cpu);
            const auto j=job(3,1,2);check(!ComputeExecutor::dense(std::span(&j,1)));
            ComputeExecutor::select(ComputeBackend::webgpu);
            bool rejected=false;try{ComputeExecutor::initialize();}catch(const std::runtime_error&){rejected=true;}
            check(rejected);
            ComputeExecutor::select(ComputeBackend::hybrid);rejected=false;
            try {ComputeExecutor::dense(std::span(&j,1));} catch(const std::runtime_error&) {rejected=true;}
            check(rejected);std::cout<<"CPU-only fallback and explicit GPU rejection passed\n";return 0;
        }
        const auto requested_backend=argc>1 && std::string_view(argv[1])=="--hybrid"?ComputeBackend::hybrid:ComputeBackend::gpu;
        check(parse_compute_backend("cpu")==ComputeBackend::cpu);
        check(parse_compute_backend("gpu")==ComputeBackend::gpu);
        check(parse_compute_backend("webgpu")==ComputeBackend::gpu);
        check(parse_compute_backend("hybrid")==ComputeBackend::hybrid);
        check(parse_compute_backend("auto")==ComputeBackend::automatic);
        bool invalid_backend=false;try {parse_compute_backend("unknown");} catch(const std::invalid_argument&) {invalid_backend=true;}check(invalid_backend);
        ComputeExecutor::select(requested_backend);
        std::string adapter;
        try {adapter=ComputeExecutor::initialize();}
        catch(const GpuUnavailable& e) {std::cerr<<"GPU unavailable: "<<e.what()<<'\n';return 77;}
        std::cout<<"adapter="<<adapter<<'\n';
        backend_reuse_regression();
        phase_upload_windows();
        phase_chunk_boundaries();
        quadratic_phase_equivalence();
        phase_tiles_deferred_cache();
        // Execution sizes are limited by device buffers, not old job/step/shot quotas.
        const auto tiny=job(1,0,1);const auto tiny_expected=reference(tiny);
        std::vector<DenseComputeJob> big_batch(257,tiny);
        const auto big_values=ComputeExecutor::dense(big_batch);check(bool(big_values));check(big_values->size()==257);
        for(const auto& value:*big_values) close(value,tiny_expected);
        const auto wide_job=job(17,0,1);const auto wide_values=ComputeExecutor::dense(std::span(&wide_job,1));
        check(bool(wide_values));close(wide_values->front(),reference(wide_job));
        DenseComputeGraph long_graph;long_graph.constants={{0.25f,0},{0.75f,0}};long_graph.cells=3;long_graph.roots={{2,1}};
        long_graph.steps.assign(1025,DenseGraphStep{2,0,2,{0},{0,1}});
        const auto long_value=ComputeExecutor::graph(long_graph);check(bool(long_value));close(long_value->front(),{{1,0}});
        const std::vector<std::uint32_t> one_topology{0,0,0};const std::vector<Real> one_probability{0,1};
        const auto lots_of_shots=ComputeExecutor::sample_table(1,one_topology,one_probability,{},65537,true,std::uint64_t(42),true);
        check(bool(lots_of_shots));check(*lots_of_shots==std::vector<std::uint32_t>({0,65537}));
        // GPU conditional intervals enclose exact rational answers, including
        // cancellation/subnormal values; one tile handles independent pairs.
        std::vector<Real> walsh_rows;
        for(Real a:{0.0f,0.5f,-0.3f,1e-38f,1e10f}) for(Real b:{0.0f,-0.5f,0.2f,1e-38f,1e10f})
            walsh_rows.insert(walsh_rows.end(),{a,b,b,-a});
        auto intervals=ComputeExecutor::conditional_pairs(walsh_rows,4,false);check(bool(intervals));
        for(std::size_t row=0;row<intervals->size();++row) {
            const auto a=*ExactComplex::from(Number(Complex{walsh_rows[row*4],walsh_rows[row*4+1]}));
            const auto b=*ExactComplex::from(Number(Complex{walsh_rows[row*4+2],walsh_rows[row*4+3]}));
            for(std::size_t branch=0;branch<2;++branch) {
                const auto mass=branch?(a-b).norm():(a+b).norm();
                check(*exact_decimal((*intervals)[row][branch*2])<=mass);
                check(*exact_decimal((*intervals)[row][branch*2+1])>=mass);
            }
        }
        std::vector<Real> large_conditional(262148,0.0f);
        for(std::size_t i=0;i<large_conditional.size();i+=4) large_conditional[i]=0.5f;
        const auto large_intervals=ComputeExecutor::conditional_pairs(large_conditional,4,false);
        check(bool(large_intervals));check(large_intervals->size()==65537);
        for(const auto& interval:*large_intervals) for(unsigned branch=0;branch<2;++branch)
            check(interval[branch*2]<=0.25f && interval[branch*2+1]>=0.25f);
        // Lazy and Walsh-diagonal circuits share product-pair lowering. Check
        // seeded outcomes and actual dispatch, including ambiguous exact fallback.
        auto lazy_session=Carrier::quantum(3).session();
        lazy_session.gate("h",{0});lazy_session.gate("ry",{1},{0.7f});lazy_session.gate("ry",{2},{0.9f});
        lazy_session.walsh_filter({{0,1},{1,0.0001f},{2,0.0002f},{4,0.0003f}});
        const auto lazy_distribution=lazy_session.compile().distribution();
        ComputeExecutor::select(ComputeBackend::cpu);
        ConditionalSampler lazy_cpu(lazy_distribution,Integer(37));const auto expected_lazy=lazy_cpu.sample(33);
        ComputeExecutor::select(requested_backend);
        const auto conditional_before=ComputeExecutor::statistics().conditional_batches;
        ConditionalSampler lazy_gpu(lazy_distribution,Integer(37));const auto actual_lazy=lazy_gpu.sample(33);
        check(expected_lazy.counts==actual_lazy.counts);
        check(ComputeExecutor::statistics().conditional_batches>conditional_before);
        // Split projections above 11 bits, all slice assignments, exponent scaling,
        // persistent uploads, and scalar-only readback on the full GPU executor.
        ConditionedComputeGraph sliced;
        sliced.cut_count=2;
        ConditionedInput si;si.output=0;si.size=4096;si.constant_size=16384;
        for(unsigned i=0;i<2048;++i) si.projection.low.push_back(i);
        si.projection.high={0,2048};si.cuts={{0,12},{1,13}};
        sliced.inputs.push_back(si);
        for(unsigned i=0;i<16384;++i) sliced.constants.push_back({Real(int(i%7)-3)*1e-25f,Real(int(i%5)-2)*1e-25f});
        unsigned offset=4096,dimension=4096,node=0;
        while(dimension>1) {
            ConditionedStep step;step.output=offset;step.size=dimension/2;step.axis=0;
            ConditionedOperand operand;operand.node=node;
            for(unsigned i=0;i<std::min(2048u,dimension);++i) operand.projection.low.push_back(i);
            for(unsigned i=0;i<std::max(1u,dimension/2048);++i) operand.projection.high.push_back(i*2048);
            step.inputs.push_back(std::move(operand));sliced.steps.push_back(std::move(step));
            offset+=dimension/2;dimension/=2;++node;
        }
        sliced.cells=offset;sliced.roots={node};
        Complex oracle{};for(auto value:sliced.constants) {oracle.real+=value.real;oracle.imag+=value.imag;}
        auto before_sliced=ComputeExecutor::statistics();
        auto sliced_value=ComputeExecutor::sliced(sliced);check(bool(sliced_value));
        check(std::abs(sliced_value->real-oracle.real)<1e-29f && std::abs(sliced_value->imag-oracle.imag)<1e-29f);
        auto after_sliced=ComputeExecutor::statistics();
        check(after_sliced.sliced_queries==before_sliced.sliced_queries+1);
        check(after_sliced.sliced_assignments==before_sliced.sliced_assignments+4);
        check(after_sliced.download_bytes-before_sliced.download_bytes==16);
        check(ComputeExecutor::sliced(sliced)==sliced_value);
        const auto warm_cache=ComputeExecutor::statistics();
        check(warm_cache.sliced_cache_hits>after_sliced.sliced_cache_hits);
        check(ComputeExecutor::sliced(sliced)==sliced_value);
        check(ComputeExecutor::statistics().upload_bytes==warm_cache.upload_bytes);
        sliced.constants[0].real=1e-20f;
        auto changed_sliced=ComputeExecutor::sliced(sliced);check(bool(changed_sliced));
        check(std::abs(changed_sliced->real-(oracle.real+1e-20f+3e-25f))<1e-25f);
        auto async_sliced=std::async(std::launch::async,[&]{return ComputeExecutor::sliced(sliced);});
        check(ComputeExecutor::sliced(sliced)==changed_sliced);check(async_sliced.get()==changed_sliced);
        std::int64_t boundary_exponent=0;
        auto boundary_mantissa=ComputeExecutor::sliced(sliced,&boundary_exponent);check(bool(boundary_mantissa));
        check(std::ldexp(boundary_mantissa->real,int(boundary_exponent))==changed_sliced->real);
        check(std::ldexp(boundary_mantissa->imag,int(boundary_exponent))==changed_sliced->imag);
        check(boundary_exponent<0);
        // A single readback returns distinct keys, including a duplicate key.
        auto multi=sliced;multi.key_count=3;
        const auto row=sliced.constants;
        multi.constants.insert(multi.constants.end(),row.begin(),row.end());
        multi.constants.insert(multi.constants.end(),row.begin(),row.end());
        multi.constants[row.size()].real+=1e-20f;
        auto many=ComputeExecutor::sliced_many(multi);check(bool(many));check(many->size()==3);
        check((*many)[0]==(*many)[2]);
        check(std::abs((*many)[1].real-(*many)[0].real-1e-20f)<1e-25f);
        check(ComputeExecutor::sliced_many(multi)==many);
        // Cut-independent scalar roots are retained once across all lanes and
        // omit their dispatch entirely on a warm call.
        ConditionedComputeGraph uniform;uniform.cut_count=2;uniform.key_count=3;uniform.cells=1;
        ConditionedInput scalar;scalar.size=1;scalar.constant_size=1;scalar.projection.low={0};scalar.projection.high={0};
        uniform.inputs={scalar};uniform.constants={{2,0},{2,0},{2,0}};uniform.roots={0};
        auto uniform_values=ComputeExecutor::sliced_many(uniform);check(bool(uniform_values));
        for(auto v:*uniform_values) check(v.real==8 && v.imag==0);
        const auto skipped=ComputeExecutor::statistics().sliced_skipped_dispatches;
        check(ComputeExecutor::sliced_many(uniform)==uniform_values);
        check(ComputeExecutor::statistics().sliced_skipped_dispatches>skipped);
        uniform.constants[1]={3,0};auto varied=ComputeExecutor::sliced_many(uniform);
        check(bool(varied));check((*varied)[0].real==8 && (*varied)[1].real==12 && (*varied)[2].real==8);
        // Explicit deduplicated rows retain immutable constants across queries.
        auto compact=uniform;compact.constants={{2,0},{3,0}};compact.constant_rows={0,1,0};
        const auto compact_before=ComputeExecutor::statistics();
        check(ComputeExecutor::sliced_many(compact)==varied);
        const auto compact_after=ComputeExecutor::statistics();
        check(compact_after.sliced_plan_builds==compact_before.sliced_plan_builds);
        check(compact_after.sliced_plan_hits==compact_before.sliced_plan_hits+1);
        check(compact_after.sliced_constant_upload_bytes==compact_before.sliced_constant_upload_bytes);
        compact.constants[1]={5,0};
        auto compact_changed=ComputeExecutor::sliced_many(compact);check(bool(compact_changed));
        check((*compact_changed)[0].real==8 && (*compact_changed)[1].real==20);
        check(ComputeExecutor::statistics().sliced_constant_upload_bytes==compact_after.sliced_constant_upload_bytes+sizeof(Complex));
        auto invalid_rows=compact;invalid_rows.constant_rows[1]=2;
        // Five jobs exercise both slots, changing topology, row counts and constants.
        const std::vector<ConditionedComputeGraph> pipeline{multi,uniform,compact,multi,compact};
        std::vector<std::vector<Complex>> serial;
        for(const auto& graph:pipeline) serial.push_back(*ComputeExecutor::sliced_many(graph));
        const auto pipelined=ComputeExecutor::sliced_pipeline(pipeline);check(bool(pipelined));
        check(pipelined->size()==serial.size());
        for(std::size_t i=0;i<serial.size();++i) close((*pipelined)[i],serial[i]);
        check(ComputeExecutor::statistics().sliced_pending_peak==2);
        auto concurrent_pipeline=std::async(std::launch::async,[&]{return ComputeExecutor::sliced_pipeline(pipeline);});
        close(*ComputeExecutor::sliced_many(multi),serial.front());
        check(concurrent_pipeline.get()==pipelined);
        auto broken=pipeline;broken[1].key_count=0;
        bool pipeline_rejected=false;
        try {ComputeExecutor::sliced_pipeline(broken);}catch(const std::invalid_argument&) {pipeline_rejected=true;}
        check(pipeline_rejected);
        close(*ComputeExecutor::sliced_many(multi),serial.front());
        bool rows_rejected=false;try{ComputeExecutor::sliced_many(invalid_rows);}catch(const std::invalid_argument&){rows_rejected=true;}check(rows_rejected);
        invalid_rows=compact;invalid_rows.constants[0].real=std::numeric_limits<float>::infinity();
        rows_rejected=false;try{ComputeExecutor::sliced_many(invalid_rows);}catch(const std::invalid_argument&){rows_rejected=true;}check(rows_rejected);
        // Overlapping root dependencies A(a,b) B(b,c) C(c,d): 12 table rows
        // replace 16 assignments, then the device contracts b and c as well.
        ConditionedComputeGraph outer_graph;outer_graph.cells=3;outer_graph.cut_count=4;
        for(unsigned i=0;i<3;++i) {
            ConditionedInput input;input.output=i;input.size=1;input.constant=i*4;input.constant_size=4;
            input.projection={{0},{0}};input.cuts={{i,0},{i+1,1}};outer_graph.inputs.push_back(input);outer_graph.roots.push_back(i);
            for(unsigned k=0;k<4;++k) outer_graph.constants.push_back({0.5f+0.125f*k,0.125f*Real(i)});
        }
        ConditionedOuterPlan outer;outer.cells=19;outer.inputs={0,1,2};outer.offsets={0,4,8};outer.sizes={4,4,4};outer.roots={6};
        outer.steps={
            {12,2,0,{{0,{{0,1,2,3},{0}}}}},
            {14,2,0,{{3,{{0,1,0,1},{0}}},{1,{{0,1,2,3},{0}}}}},
            {16,2,0,{{4,{{0,1,0,1},{0}}},{2,{{0,1,2,3},{0}}}}},
            {18,1,0,{{5,{{0,1},{0}}}}}
        };
        outer_graph.outer=outer;
        auto outer_oracle=[](const ConditionedComputeGraph& g) {
            std::vector<Complex> answers(g.key_count);
            for(unsigned key=0;key<g.key_count;++key) for(unsigned assignment=0;assignment<16;++assignment) {
                Complex value{1,0};
                for(unsigned root=0;root<3;++root) {
                    const auto row=g.constant_rows.empty()?key*12+root*4:g.constant_rows[key*3+root];
                    value=mul(value,g.constants[row+((assignment>>root)&3)]);
                }
                answers[key].real+=value.real;answers[key].imag+=value.imag;
            }
            return answers;
        };
        auto outer_before=ComputeExecutor::statistics();
        auto outer_value=ComputeExecutor::sliced_many(outer_graph);check(bool(outer_value));close(*outer_value,outer_oracle(outer_graph));
        auto outer_after=ComputeExecutor::statistics();
        check(outer_after.sliced_outer_queries==outer_before.sliced_outer_queries+1);
        check(outer_after.sliced_executed_lanes==outer_before.sliced_executed_lanes+12);
        check(ComputeExecutor::sliced_many(outer_graph)==outer_value);
        check(ComputeExecutor::statistics().sliced_skipped_dispatches>outer_after.sliced_skipped_dispatches);
        outer_graph.key_count=3;outer_graph.constant_rows={0,4,8,0,12,8,0,4,8};
        for(unsigned k=0;k<4;++k) outer_graph.constants.push_back({1.0f+0.25f*k,-0.125f});
        outer_value=ComputeExecutor::sliced_many(outer_graph);check(bool(outer_value));close(*outer_value,outer_oracle(outer_graph));
        check((*outer_value)[0]==(*outer_value)[2]);
        // Three queries require only 4 + 8 + 4 unique root rows.
        const auto patterns_before=ComputeExecutor::statistics();
        outer_graph.constant_rows={0,12,8,0,4,8,0,12,8};
        outer_value=ComputeExecutor::sliced_many(outer_graph);check(bool(outer_value));close(*outer_value,outer_oracle(outer_graph));
        check(ComputeExecutor::statistics().sliced_executed_lanes-patterns_before.sliced_executed_lanes<=16);
        outer_graph.constants[13].imag=0.5f;
        outer_value=ComputeExecutor::sliced_many(outer_graph);check(bool(outer_value));close(*outer_value,outer_oracle(outer_graph));
        // This query formerly allocated >64 MiB of dependency actions across
        // all waves and failed before submission. Only current-wave metadata
        // may be resident; the accumulated result and repeated cache hits agree.
        ConditionedComputeGraph streamed;streamed.cut_count=18;streamed.cells=65;
        streamed.constants={{1,0}};streamed.roots={0};
        for(unsigned i=0;i<65;++i) {
            ConditionedInput input;input.output=i;input.size=1;input.constant_size=1;
            input.projection={{0},{0}};streamed.inputs.push_back(input);
        }
        const auto stream_before=ComputeExecutor::statistics();
        const auto stream_value=ComputeExecutor::sliced(streamed);check(bool(stream_value));
        check(stream_value->real==262144.0f && stream_value->imag==0.0f);
        const auto stream_after=ComputeExecutor::statistics();
        check(stream_after.sliced_batches>stream_before.sliced_batches);
        check(stream_after.sliced_executed_lanes-stream_before.sliced_executed_lanes+
              stream_after.hybrid_cpu_lanes-stream_before.hybrid_cpu_lanes==262144);
        check(stream_after.download_bytes==stream_before.download_bytes+16);
        check(ComputeExecutor::sliced(streamed)==stream_value);
        // The old 256-key quota is unrelated to shader/device capabilities.
        auto many_keys=streamed;many_keys.cut_count=0;many_keys.key_count=257;
        many_keys.constant_rows.assign(many_keys.inputs.size()*many_keys.key_count,0);
        const auto key_values=ComputeExecutor::sliced_many(many_keys);check(bool(key_values));
        check(key_values->size()==257);
        for(const auto& value:*key_values) check(value.real==1.0f && value.imag==0.0f);
        // Outer root tables cross a submission boundary too. Descriptors are
        // indexed relative to the wave, while root caches persist across waves.
        ConditionedComputeGraph streamed_outer;streamed_outer.cut_count=17;streamed_outer.cells=2;
        streamed_outer.roots={0,1};streamed_outer.constants.assign(65536,{0.5f,0});
        streamed_outer.constants.insert(streamed_outer.constants.end(),2,Complex{1,0});
        ConditionedInput left;left.size=1;left.constant_size=65536;left.projection={{0},{0}};
        for(unsigned bit=0;bit<16;++bit) left.cuts.push_back({bit,bit});
        auto right=left;right.output=1;right.constant=65536;right.constant_size=2;right.cuts={{16,0}};
        streamed_outer.inputs={left,right};
        ConditionedOuterPlan streamed_plan;streamed_plan.inputs={0,1};streamed_plan.offsets={0,65536};streamed_plan.sizes={65536,2};streamed_plan.cells=65538;
        for(unsigned root=0;root<2;++root) {
            auto source=root;
            for(unsigned dimension=streamed_plan.sizes[root];dimension>1;dimension/=2) {
                ConditionedProjection identity;
                for(unsigned i=0;i<std::min(2048u,dimension);++i) identity.low.push_back(i);
                for(unsigned i=0;i<std::max(1u,dimension/2048);++i) identity.high.push_back(i*2048);
                ConditionedStep reduction;reduction.output=streamed_plan.cells;reduction.size=dimension/2;reduction.axis=0;
                reduction.inputs.push_back({source,std::move(identity)});
                source=2+streamed_plan.steps.size();streamed_plan.steps.push_back(std::move(reduction));streamed_plan.cells+=dimension/2;
            }
            streamed_plan.roots.push_back(source);
        }
        streamed_outer.outer=std::move(streamed_plan);
        const auto outer_stream_before=ComputeExecutor::statistics();
        const auto outer_stream_value=ComputeExecutor::sliced(streamed_outer);check(bool(outer_stream_value));
        check(outer_stream_value->real==65536.0f && outer_stream_value->imag==0.0f);
        const auto outer_stream_after=ComputeExecutor::statistics();
        check(outer_stream_after.sliced_outer_queries==outer_stream_before.sliced_outer_queries+1);
        check(outer_stream_after.sliced_batches>outer_stream_before.sliced_batches);
        check(outer_stream_after.sliced_executed_lanes-outer_stream_before.sliced_executed_lanes+
              outer_stream_after.hybrid_cpu_lanes-outer_stream_before.hybrid_cpu_lanes==65538);
        streamed_outer.constants[0].real=1.0f;
        const auto outer_stream_changed=ComputeExecutor::sliced(streamed_outer);check(bool(outer_stream_changed));
        check(outer_stream_changed->real==65537.0f && outer_stream_changed->imag==0.0f);
        // Hybrid ownership must cover every assignment once, including complex
        // interference, distinct keys, and cancellation across CPU/GPU ranges.
        ConditionedComputeGraph mixed;mixed.cells=2;mixed.cut_count=18;mixed.key_count=3;
        mixed.constants={{1,0},{0,1},{0.5f,0},{0,-0.25f},{-1,0},{0,-1}};
        ConditionedInput ma;ma.size=1;ma.constant_size=2;ma.projection={{0},{0}};ma.cuts={{0,0}};
        auto mb=ma;mb.output=1;mb.constant=2;mb.cuts={{1,0}};
        mixed.inputs={ma,mb};mixed.roots={0,1};mixed.constant_rows={0,2,4,2,0,2};
        const auto mixed_before=ComputeExecutor::statistics();
        const auto mixed_value=ComputeExecutor::sliced_many(mixed);check(bool(mixed_value));
        close(*mixed_value,{{49152,16384},{-49152,-16384},{49152,16384}});
        const auto mixed_after=ComputeExecutor::statistics();
        check(mixed_after.sliced_executed_lanes-mixed_before.sliced_executed_lanes+
              mixed_after.hybrid_cpu_lanes-mixed_before.hybrid_cpu_lanes==3*262144);
        if(Parallel::concurrency()>1 && requested_backend==ComputeBackend::hybrid)
            check(mixed_after.hybrid_cpu_lanes>mixed_before.hybrid_cpu_lanes);
        if(requested_backend==ComputeBackend::gpu) check(mixed_after.hybrid_cpu_lanes==0);
        std::array<ConditionedComputeGraph,3> mixed_pipeline{mixed,mixed,mixed};
        const auto mixed_results=ComputeExecutor::sliced_pipeline(mixed_pipeline);check(bool(mixed_results));
        for(const auto& result:*mixed_results) close(result,*mixed_value);
        // A common tensor scale cannot represent a product 1e-60 followed by
        // multiplication by 1e30. The CPU participant must keep per-cell scales.
        ConditionedComputeGraph tiny_hybrid;tiny_hybrid.cells=12;tiny_hybrid.cut_count=18;
        tiny_hybrid.constants={{std::ldexp(1.0f,-100),0},{1,0},{0,0},{0,0},
                               {std::ldexp(1.0f,-100),0},{0,0},{1,0},{1,0},{std::ldexp(1.0f,100),0}};
        ConditionedInput ta;ta.size=4;ta.constant_size=4;ta.projection={{0,1,2,3},{0}};
        auto tb=ta;tb.output=4;tb.constant=4;
        ConditionedInput tc;tc.output=8;tc.constant=8;tc.size=1;tc.constant_size=1;tc.projection={{0},{0}};
        tiny_hybrid.inputs={ta,tb,tc};tiny_hybrid.steps={{9,2,0,{{0,{{0,1,2,3},{0}}},{1,{{0,1,2,3},{0}}}}},
                                                   {11,1,0,{{3,{{0,1},{0}}}}}};tiny_hybrid.roots={4,2};
        const auto tiny_value=ComputeExecutor::sliced(tiny_hybrid);check(bool(tiny_value));
        const double restored_expected=std::ldexp(1.0,-82);
        check(std::abs(double(tiny_value->real)-restored_expected)<restored_expected*2e-5 && tiny_value->imag==0);
        // Queue callers may occupy every pool worker while the GPU owner starts
        // CPU participants. The cooperative caller must still make progress.
        Parallel::for_each(Parallel::concurrency(),1,[&](std::size_t) {
            const auto value=ComputeExecutor::sliced(streamed);check(bool(value));
            check(value->real==262144.0f && value->imag==0.0f);
        });
        // Per-cell scaling must preserve roots with widely separated exponents.
        for(unsigned k=0;k<4;++k) {
            outer_graph.constants[k].real*=1e30f;outer_graph.constants[k].imag*=1e30f;
            outer_graph.constants[k+8].real*=1e-30f;outer_graph.constants[k+8].imag*=1e-30f;
        }
        outer_value=ComputeExecutor::sliced_many(outer_graph);check(bool(outer_value));close(*outer_value,outer_oracle(outer_graph));
        auto malformed_outer=outer_graph;malformed_outer.outer->steps[0].output=0;
        bool outer_rejected=false;try{ComputeExecutor::sliced_many(malformed_outer);}catch(const std::invalid_argument&){outer_rejected=true;}check(outer_rejected);
        // Native session lowering must actually select the device outer executor.
        std::vector<AdaptiveFactor> outer_factors;
        for(int c=0;c<4;++c) for(int a=0;a<3;++a) for(int b=a+1;b<3;++b) {
            Factor f{{c*3+a,c*3+b},{}};for(int k=0;k<4;++k) f.entries[k]=0.5f+0.125f*k;outer_factors.emplace_back(f);
        }
        outer_before=ComputeExecutor::statistics();ContractionPlan::FloatSession outer_session;
        auto lowered_outer=ContractionPlan::floating_sum(outer_factors,1,1<<20,nullptr,&outer_session);check(bool(lowered_outer));
        close({lowered_outer->complex()},{{57.19140625f,0}});
        check(ComputeExecutor::statistics().sliced_outer_queries==outer_before.sliced_outer_queries+1);
        // More boundary variants than the resident pool can retain: eviction
        // must invalidate device tables without losing the prepared topology.
        ConditionedComputeGraph eviction;eviction.cells=1;eviction.inputs={scalar};eviction.roots={0};
        eviction.inputs[0].constant_size=1u<<20;eviction.constants.resize(1u<<20,Complex{0.25f,0.125f});
        const auto eviction_before=ComputeExecutor::statistics();
        for(unsigned variant=0;variant<6;++variant) {
            eviction.constants[0]={Real(variant+1),0};
            const auto value=ComputeExecutor::sliced(eviction);check(bool(value));check(value->real==Real(variant+1));
            const auto uploaded=ComputeExecutor::statistics().sliced_constant_upload_bytes;
            check(ComputeExecutor::sliced(eviction)==value);
            check(ComputeExecutor::statistics().sliced_constant_upload_bytes==uploaded);
        }
        check(ComputeExecutor::statistics().sliced_plan_builds==eviction_before.sliced_plan_builds+1);
        auto bad_sliced=sliced;bad_sliced.steps[0].output=0;
        bool sliced_rejected=false;try{ComputeExecutor::sliced(bad_sliced);}catch(const std::invalid_argument&){sliced_rejected=true;}check(sliced_rejected);
                // User regression: 30q / depth10 must execute the entire sliced graph on GPU.
        auto random_session=Carrier::quantum(30).session();
        for(const auto& gate:demo::random_ensemble(30,10,42,1)) random_session.gate(gate.name,gate.targets,gate.angles);
        const auto random_snapshot=random_session.compile();
        const auto random_before=ComputeExecutor::statistics();
        const auto random_value=random_snapshot.amplitude(0).complex();
        const auto random_after=ComputeExecutor::statistics();
        check(random_after.sliced_queries==random_before.sliced_queries+1);
        check(random_after.sliced_assignments>random_before.sliced_assignments);
        check(random_after.sliced_memo_nodes>random_before.sliced_memo_nodes);
        check(random_after.sliced_batches>random_before.sliced_batches);
        check(random_after.download_bytes-random_before.download_bytes==16);
        // Reference generated by Rust random_demo with the identical gate/angle stream.
        check(std::abs(random_value.real-(-2.650859824e-5f))<2e-10f);
        check(std::abs(random_value.imag-3.178592306e-5f)<2e-10f);
        const auto repeated=random_snapshot.amplitudes({Integer(0),Integer(0)});
        check(repeated.size()==2 && repeated[0]==repeated[1]);
        check(std::abs(repeated[0].complex().real-random_value.real)<2e-10f);
        check(ComputeExecutor::statistics().sliced_queries==random_after.sliced_queries+1);
                DenseComputeGraph graph;
        graph.constants={{0.2f,0.1f},{0.3f,0.2f},{0.4f,-0.1f},{0.1f,0.2f},
                         {0.6f,0.0f},{0.5f,0.0f},{0.4f,0.0f},{0.3f,0.0f}};
        graph.cells=12;
        graph.steps={{4,0,8,{0,4},{0,1,2,3,0,1,2,3}},
                     {2,0,10,{8},{0,1}},{2,0,11,{8},{0,1}},{2,0,8,{0},{0,1}}};
        graph.roots={{10,1},{11,1},{8,1}};
        DenseComputeJob first{4,0,graph.constants,{0,4},{0,1,2,3,0,1,2,3}};
        auto first_result=reference(first);
        Complex total{first_result[0].real+first_result[1].real,first_result[0].imag+first_result[1].imag};
        const auto graph_before=ComputeExecutor::statistics();
        auto graph_result=ComputeExecutor::graph(graph);check(graph_result.has_value());
        close((*graph_result)[0],{total});close((*graph_result)[1],{total});close((*graph_result)[2],{{0.5f,0.3f}});
        check(ComputeExecutor::statistics().download_bytes-graph_before.download_bytes==24);
        const auto resident=ComputeExecutor::statistics();
        graph_result=ComputeExecutor::graph(graph);check(graph_result.has_value());
        check(ComputeExecutor::statistics().upload_bytes==resident.upload_bytes);
        graph.constants[0]={0.4f,0.1f};
        graph_result=ComputeExecutor::graph(graph);check(graph_result.has_value());
        check(ComputeExecutor::statistics().upload_bytes==resident.upload_bytes+sizeof(Complex));
        close((*graph_result)[2],{{0.7f,0.3f}});
        auto bad_graph=graph;bad_graph.steps[0].output=0;
        bool graph_rejected=false;try{ComputeExecutor::graph(bad_graph);}catch(const std::invalid_argument&){graph_rejected=true;}check(graph_rejected);
        std::vector<std::pair<Factor,std::vector<std::size_t>>> components;
        for(std::size_t bit=0;bit<70;++bit)
            components.push_back({Factor{{0},{{0,bit==63?0.0f:0.25f},{1,0.75f}}},{bit}});
        auto table=DecisionSamplingTable::compile(components,70);check(bool(table));auto view=table->gpu_view();
        std::vector<Real> uniforms(65*70);std::mt19937 rng(11);
        for(auto& value:uniforms) value=static_cast<Real>(rng()>>8)*0x1p-24f;
        auto sampled=ComputeExecutor::sample_table(70,view.topology,view.probabilities,uniforms,65);check(sampled.has_value());
        for(std::size_t shot=0;shot<65;++shot) {
            Integer key=0;std::size_t draw=0;
            for(std::size_t bit=70;bit-->0;) {
                auto branch=table->branch(bit,key);
                if(branch.probability==0 || (branch.probability!=1 && uniforms[shot*70+draw++]>=branch.probability))
                    boost::multiprecision::bit_set(key,bit);
            }
            Integer actual;import_bits(actual,sampled->begin()+shot*4,sampled->begin()+shot*4+3,32,false);
            check(actual==key);check((*sampled)[shot*4+3]==1);
        }
        // Sudoku's Rust-compatible RNG assigns one draw to every bit, even
        // when a branch is forced. The legacy packed-draw mode stays unchanged.
        auto indexed=ComputeExecutor::sample_table(70,view.topology,view.probabilities,uniforms,65,true);
        check(indexed.has_value());
        for(std::size_t shot=0;shot<65;++shot) {
            Integer key=0;
            for(std::size_t bit=70;bit-->0;) {
                const auto branch=table->branch(bit,key);
                if(uniforms[shot*70+(69-bit)]>=branch.probability) boost::multiprecision::bit_set(key,bit);
            }
            Integer actual;import_bits(actual,indexed->begin()+shot*4,indexed->begin()+shot*4+3,32,false);
            check(actual==key);
        }
        // GPU SplitMix64 includes modulo-u64 wrap and forced-bit positions.
        // Check raw and compact output against a CPU oracle, including a highly
        // duplicated distribution and a broad one with almost all unique keys.
        auto sampling_oracle=[&](const auto& table,std::size_t shots,std::uint64_t seed) {
            std::map<Integer,std::size_t> result;
            for(std::size_t shot=0;shot<shots;++shot) {
                std::uint64_t state=seed+std::uint64_t(shot)*70*0x9e3779b97f4a7c15ULL;
                Integer key=0;
                for(std::size_t bit=70;bit-- > 0;) {
                    state+=0x9e3779b97f4a7c15ULL;auto z=state;
                    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;z^=z>>31;
                    const Real draw=Real(z>>40)*0x1p-24f;
                    if(draw>=table->branch(bit,key).probability) boost::multiprecision::bit_set(key,bit);
                }
                ++result[key];
            }
            return result;
        };
        std::vector<std::pair<Factor,std::vector<std::size_t>>> few_components;
        for(std::size_t bit=0;bit<70;++bit)
            few_components.push_back({Factor{{0},{{0,bit==0 || bit==32 || bit==69?0.25f:0.0f},{1,0.75f}}},{bit}});
        auto few=DecisionSamplingTable::compile(few_components,70);check(bool(few));
        for(const auto& source:{table,few}) for(auto seed:{std::uint64_t(0),UINT64_MAX,std::uint64_t(0xfedcba9876543210ULL)}) {
            auto view=source->gpu_view();const auto expected=sampling_oracle(source,4099,seed);
            const auto before=ComputeExecutor::statistics();
            auto rows=ComputeExecutor::sample_table(70,view.topology,view.probabilities,{},4099,true,seed,true);
            check(bool(rows));std::map<Integer,std::size_t> actual;
            for(std::size_t i=0;i<rows->size();i+=4) {
                Integer key;import_bits(key,rows->begin()+i,rows->begin()+i+3,32,false);
                actual[key]+=(*rows)[i+3];
            }
            check(actual==expected);
            const auto after=ComputeExecutor::statistics();
            check(after.dispatches-before.dispatches==3);
            if(source==few) check(after.download_bytes-before.download_bytes<256);
            auto raw=ComputeExecutor::sample_table(70,view.topology,view.probabilities,{},65,true,seed);
            check(bool(raw));actual.clear();
            for(std::size_t i=0;i<65;++i) {Integer key;import_bits(key,raw->begin()+i*4,raw->begin()+i*4+3,32,false);++actual[key];}
            check(actual==sampling_oracle(source,65,seed));
        }
        std::vector<TensorTrain::Core> bell_cores;
        for(unsigned pair=0;pair<35;++pair) {
            bell_cores.emplace_back(TensorTrain::GatherCore{1,2,{0,1},{Number(0.70710677f),Number(0.70710677f)}});
            bell_cores.emplace_back(TensorTrain::GatherCore{2,1,{0,0,0,0},{1,0,0,1}});
        }
        auto bell_distribution=Carrier::quantum(TensorTrain(std::move(bell_cores))).session().compile().distribution();
        ComputeExecutor::select(ComputeBackend::cpu);
        ConditionalSampler cpu_sampler(bell_distribution,Integer(17));const auto cpu_samples=cpu_sampler.sample(65);
        if(!bell_distribution.sampling_table()) throw std::runtime_error("Bell distribution did not publish sampling table");
        ComputeExecutor::select(requested_backend);
        const auto sampling_before=ComputeExecutor::statistics().dispatches;
        ConditionalSampler gpu_sampler(bell_distribution,Integer(17));const auto gpu_samples=gpu_sampler.sample(65);
        if(gpu_samples.counts!=cpu_samples.counts) throw std::runtime_error("Bell GPU shot mismatch");
        if(ComputeExecutor::statistics().dispatches<=sampling_before) throw std::runtime_error("Bell sampler did not dispatch GPU");
        ConditionalSampler split_sampler(bell_distribution,Integer(17));auto part=split_sampler.sample(17);const auto tail=split_sampler.sample(48);
        for(const auto& [key,count]:tail.counts) part.counts[key]+=count;
        check(part.counts==gpu_samples.counts);
        std::vector<DenseComputeJob> jobs;
        for(unsigned axes=1;axes<=10;++axes)
            for(unsigned eliminated=0;eliminated<axes;++eliminated) jobs.push_back(job(axes,eliminated,3));
        const auto result=ComputeExecutor::dense(jobs);check(result.has_value());
        for(std::size_t i=0;i<jobs.size();++i) close((*result)[i],reference(jobs[i]));
        // Buffer reuse after growth, and calls from concurrent sampling workers.
        std::vector<std::future<void>> workers;
        for(unsigned i=0;i<8;++i) workers.push_back(std::async(std::launch::async,[&,i] {
            const auto& j=jobs[i*3];auto output=ComputeExecutor::dense(std::span(&j,1));
            check(output.has_value());close((*output)[0],reference(j));
        }));
        for(auto& worker:workers) worker.get();
        auto invalid=jobs.front();invalid.projections[0]=1000000;
        bool rejected=false;try{ComputeExecutor::dense(std::span(&invalid,1));}catch(const std::invalid_argument&){rejected=true;}check(rejected);
        invalid=jobs.front();invalid.values[0].real=std::numeric_limits<float>::infinity();
        rejected=false;try{ComputeExecutor::dense(std::span(&invalid,1));}catch(const std::invalid_argument&){rejected=true;}check(rejected);
        // Real integration boundary: arbitrary precision factors must stay exact.
        Integer huge=Integer(1)<<200;
        AdaptiveFactor a(Factor{{0},{{0,huge},{1,1}}}), b(Factor{{0},{{0,1},{1,1}}});
        const auto before=ComputeExecutor::statistics().dispatches;
        auto exact=DenseContraction::apply({a,b},0,RepresentationPolicy{false,false,0,0});
        check(exact.has_value());check(exact->at(0)==Number(Integer(huge+1)));
        check(ComputeExecutor::statistics().dispatches==before);
        AdaptiveFactor x(Factor{{0,1},{{0,0.25f},{1,0.5f},{2,Complex{0.2f,0.1f}},{3,-0.5f}}});
        AdaptiveFactor y(Factor{{0},{{0,0.7f},{1,0.3f}}});
        ComputeExecutor::select(ComputeBackend::cpu);
        auto cpu=DenseContraction::apply({x,y},0,RepresentationPolicy{false,false,0,0});
        ComputeExecutor::select(requested_backend);
        auto gpu=DenseContraction::apply({x,y},0,RepresentationPolicy{false,false,0,0});
        check(cpu && gpu);for(unsigned k=0;k<2;++k) close({gpu->at(k).complex()},{cpu->at(k).complex()});
        check(ComputeExecutor::statistics().dispatches==before+1);
        // End-to-end elimination DAG: eight independent nodes share one dispatch.
        std::vector<AdaptiveFactor> factors;ContractionPlan::Scopes scopes;
        std::set<Integer> retained;
        for(unsigned group=0;group<8;++group) {
            Factor left{{Integer(group*2),Integer(group*2+1)},{{0,0.25f},{1,0.5f},{2,-0.5f},{3,0.25f}}};
            Factor right{{Integer(group*2)},{{0,0.3f},{1,0.7f}}};
            scopes.push_back(left.variables);scopes.push_back(right.variables);
            factors.emplace_back(left);factors.emplace_back(right);retained.insert(Integer(group*2+1));
        }
        ComputeExecutor::select(ComputeBackend::cpu);
        auto cpu_plan=ContractionPlan::compile(scopes,retained).execute(factors,{false,false,0,0});
        ComputeExecutor::select(requested_backend);
        const auto dispatch_before=ComputeExecutor::statistics().dispatches;
        auto plan=ContractionPlan::compile(scopes,retained);
        auto gpu_plan=plan.execute(factors,{false,false,0,0});
        check(ComputeExecutor::statistics().dispatches==dispatch_before+1);
        check(cpu_plan.size()==gpu_plan.size());
        for(std::size_t i=0;i<cpu_plan.size();++i) for(unsigned k=0;k<2;++k)
            close({gpu_plan[i].at(k).complex()},{cpu_plan[i].at(k).complex()});
        (void)plan.execute(factors,{false,false,0,0});
        check(ComputeExecutor::statistics().dispatches==dispatch_before+1);
        // Eligible auto batch dispatch, and small-job CPU fallback.
        ComputeExecutor::select(ComputeBackend::automatic);
        check(!ComputeExecutor::dense(std::span(&jobs[0],1)));
        std::vector<DenseComputeJob> batch(16,job(14,7,3));
        const auto start=std::chrono::steady_clock::now();
        auto batched=ComputeExecutor::dense(batch);check(batched.has_value());
        const auto ms=std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-start).count();
        for(std::size_t i=0;i<batch.size();++i) close((*batched)[i],reference(batch[i]));
        // Auto dispatch through the actual contraction DAG at its work threshold.
        factors.clear();scopes.clear();retained.clear();
        for(unsigned group=0;group<16;++group) {
            std::vector<Integer> scope;
            for(unsigned axis=0;axis<10;++axis) {
                scope.emplace_back(group*10+axis);
                if(axis) retained.insert(scope.back());
            }
            for(unsigned input=0;input<16;++input) {
                Factor factor{scope,{}};
                for(unsigned k=0;k<1024;++k) factor.entries.emplace(Integer(k),0.9f+static_cast<float>((k+input)%13)*0.001f);
                factors.emplace_back(factor);scopes.push_back(scope);
            }
        }
        auto reference_plan=ContractionPlan::compile(scopes,retained);
        auto automatic_plan=ContractionPlan::compile(scopes,retained);
        ComputeExecutor::select(ComputeBackend::cpu);
        const auto cpu_start=std::chrono::steady_clock::now();
        cpu_plan=reference_plan.execute(factors,{false,false,0,0});
        const auto cpu_ms=std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-cpu_start).count();
        ComputeExecutor::select(ComputeBackend::automatic);
        const auto auto_before=ComputeExecutor::statistics().dispatches;
        const auto gpu_start=std::chrono::steady_clock::now();
        gpu_plan=automatic_plan.execute(factors,{false,false,0,0});
        const auto gpu_ms=std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-gpu_start).count();
        check(ComputeExecutor::statistics().dispatches==auto_before+1);
        check(cpu_plan.size()==gpu_plan.size());
        for(std::size_t i=0;i<cpu_plan.size();++i) for(unsigned k=0;k<512;++k)
            close({gpu_plan[i].at(k).complex()},{cpu_plan[i].at(k).complex()});
        std::cout<<"auto_plan_cpu_ms="<<cpu_ms<<" auto_plan_gpu_ms="<<gpu_ms<<" (single verification run)\n";
        const auto stats=ComputeExecutor::statistics();
        std::cout<<"55 mixed-shape jobs, 8 concurrent calls, integer fallback, integration and 16-job batch passed\n"
                 <<"dispatches="<<stats.dispatches<<" jobs="<<stats.jobs<<" batch_ms="<<ms<<'\n';
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
