#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "contraction/individual/back/phase-stream/command.hpp"
#include "representation/deferred/front/auto-diagonal/strategy.hpp"
#include "contraction/individual/back/cpu-product-table/strategy.hpp"
#include "contraction/deferred/back/multi-phase/command.hpp"
#include "contraction/deferred/back/phase-lowering-cache/proxy.hpp"
#include "contraction/deferred/back/rx-arithmetic/strategy.hpp"
#include "contraction/individual/back/compensated/strategy.hpp"
#include "contraction/deferred/middle/phase-hoist/command.hpp"
#include "contraction/individual/back/phase-result-cache/proxy.hpp"
#include "contraction/individual/back/cpu-mode/strategy.hpp"
#include "contraction/deferred/back/uniform-input/strategy.hpp"
#include "contraction/individual/back/phase-release/strategy.hpp"
#include "contraction/individual/back/rx-distance/strategy.hpp"
#include "contraction/deferred/back/cpu-axis-tile/strategy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include <cmath>
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <string_view>
#include "carrier/common/execution/compute_backend.hpp"
namespace carrier {
namespace {
Complex add(const Complex& a,const Complex& b) {return {Real(a.real+b.real),Real(a.imag+b.imag)};}
Complex mul(const Complex& a,const Complex& b) {
    return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};
}
void mix_axes(std::vector<Complex>& state,const std::vector<std::array<Complex,4>>& matrices,const optimization::Policy& policy) {
    const auto kernel=optimization::rx_kernel(policy);
    std::vector<unsigned char> rx(matrices.size());
    for(std::size_t q=0;q<matrices.size();++q) {
        const auto& m=matrices[q];
        rx[q]=kernel.accepts(m);
    }
    optimization::transform_axes(state,matrices.size(),[&](std::size_t q,Complex& x,Complex& y) {
        const auto a=x,b=y;const auto& m=matrices[q];
        if(rx[q]) {
            kernel.apply(m,x,y);
        } else {x=add(mul(m[0],a),mul(m[1],b));y=add(mul(m[2],a),mul(m[3],b));}
    },policy);
}

}
void DiagonalMixerKernel::apply_diagonal(const Layer& layer,std::vector<Complex>& state,const Complex* uniform_input) const {
    const auto size=state.size();
    // Degree-two Walsh phases need only small local tables, not a dense spectrum.
    const char* quadratic_setting=std::getenv("CARRIER_PHASE_QUADRATIC");
    bool quadratic=!quadratic_setting || std::string_view(quadratic_setting)!="0";
    auto check_degree=[&](const auto& terms) {
        for(const auto& [mask,value]:terms) { (void)value;
            if(std::popcount(detail::index(mask))>2) quadratic=false;
        }
    };
    layer.numeric_phase.each([&](const Integer& m,const Real&){Integer bits=m;unsigned degree=0;while(bits!=0 && degree<=2){++degree;bits&=bits-1;}if(degree>2)quadratic=false;});
    check_degree(layer.phase.angles);check_degree(layer.phase.exact_angles);check_degree(layer.log_scales);
    if(quadratic) {
        std::vector<Complex> linear(width_),pairs(width_*width_);Complex constant{};
        auto put=[&](const Integer& mask,Complex value) {
            auto bits=detail::index(mask);
            if(!bits) {constant=add(constant,value);return;}
            const auto i=std::countr_zero(bits);bits&=bits-1;
            if(!bits) linear[i]=add(linear[i],value);
            else {const auto j=std::countr_zero(bits);pairs[i*width_+j]=add(pairs[i*width_+j],value);}
        };
        layer.numeric_phase.each([&](const Integer& m,const Real& a){put(m,{a,0});});
        for(const auto& [mask,a]:layer.phase.angles) put(mask,{a,0});
        for(const auto& [mask,a]:layer.phase.exact_angles) put(mask,{a.evaluate(optimizations_),0});
        for(const auto& [mask,a]:layer.log_scales) put(mask,{0,a});
        const auto low=std::min<std::size_t>(8,width_),tile=std::size_t(1)<<low;
        auto signed_add=[](Complex& a,const Complex& b,bool negative) {
            if(negative) {a.real-=b.real;a.imag-=b.imag;}else {a.real+=b.real;a.imag+=b.imag;}
        };
        std::vector<Complex> local(tile);
        for(std::size_t k=0;k<tile;++k) for(std::size_t i=0;i<low;++i)
            for(std::size_t j=i+1;j<low;++j) signed_add(local[k],pairs[i*width_+j],((k>>i)^(k>>j))&1);
        const char* table_setting=std::getenv("CARRIER_PHASE_TABLES");
        const bool tables=width_>=low+4 && (!table_setting || std::string_view(table_setting)!="0");
        const auto split=low+(width_-low)/2;
        std::vector<Complex> left,right;
        auto build_table=[&](std::size_t begin,std::size_t end,std::size_t fields) {
            const auto rows=std::size_t(1)<<(end-begin),stride=fields+1;
            std::vector<Complex> result(rows*stride);
            for(std::size_t row=0;row<rows;++row) {
                auto& energy=result[row*stride];
                for(std::size_t i=begin;i<end;++i) {
                    signed_add(energy,linear[i],(row>>(i-begin))&1);
                    for(std::size_t j=i+1;j<end;++j)
                        signed_add(energy,pairs[i*width_+j],((row>>(i-begin))^(row>>(j-begin)))&1);
                }
                for(std::size_t i=0;i<fields;++i) for(std::size_t j=begin;j<end;++j)
                    signed_add(result[row*stride+1+i],pairs[i*width_+j],(row>>(j-begin))&1);
            }
            return result;
        };
        if(tables) {left=build_table(low,split,low);right=build_table(split,width_,split);}
        Parallel::for_each_cooperative(size/tile,16,[&](std::size_t block) {
            const auto base=block*tile;Complex high=constant;std::array<Complex,8> fields;
            if(tables) {
                const auto l=(block&((std::size_t(1)<<(split-low))-1))*(low+1),r=(base>>split)*(split+1);
                high=add(high,add(left[l],right[r]));
                for(std::size_t i=low;i<split;++i) signed_add(high,right[r+1+i],(base>>i)&1);
                for(std::size_t i=0;i<low;++i) fields[i]=add(linear[i],add(left[l+1+i],right[r+1+i]));
            } else {
            for(std::size_t i=low;i<width_;++i) {
                signed_add(high,linear[i],(base>>i)&1);
                for(std::size_t j=i+1;j<width_;++j) signed_add(high,pairs[i*width_+j],((base>>i)^(base>>j))&1);
            }
            for(std::size_t i=0;i<low;++i) {
                fields[i]=linear[i];
                for(std::size_t j=low;j<width_;++j) signed_add(fields[i],pairs[i*width_+j],(base>>j)&1);
            }
            }
            for(std::size_t k=0;k<tile;++k) {
                auto angle=add(high,local[k]);
                for(std::size_t i=0;i<low;++i) signed_add(angle,fields[i],(k>>i)&1);
                using std::cos;using std::sin;using std::exp;
                const Real scale=angle.imag==0?Real(1):Real(exp(angle.imag));
                state[base+k]=mul(uniform_input?*uniform_input:state[base+k],{Real(scale*cos(angle.real)),Real(scale*sin(angle.real))});
            }
        },optimizations_);
        return;
    }
    std::vector<Complex> spectrum(size);
    layer.numeric_phase.add_spectrum(spectrum);
    for(const auto& [mask,a]:layer.phase.angles) spectrum[detail::index(mask)].real+=a;
    for(const auto& [mask,a]:layer.phase.exact_angles) spectrum[detail::index(mask)].real+=a.evaluate(optimizations_);
    for(const auto& [mask,a]:layer.log_scales) spectrum[detail::index(mask)].imag+=a;
    optimization::transform_axes(spectrum,width_,[](std::size_t,Complex& x,Complex& y) {
        const auto a=x,b=y;x=add(a,b);y={Real(a.real-b.real),Real(a.imag-b.imag)};
    },optimizations_);
    Parallel::for_each_cooperative(size,1024,[&](std::size_t key) {
        using std::cos;using std::sin;using std::exp;
        const auto& v=spectrum[key];const Real scale=v.imag==0?Real(1):Real(exp(v.imag));
        state[key]=mul(uniform_input?*uniform_input:state[key],{Real(scale*cos(v.real)),Real(scale*sin(v.real))});
    },optimizations_);
}
std::vector<Complex> DiagonalMixerKernel::product_input() const {
    return optimization::product_boundary(optimizations_).execute(input_);
}
std::vector<Complex> DiagonalMixerKernel::initial_phase() const {
    if(const auto product=optimization::uniform_input(input_,optimizations_)) {
        std::vector<Complex> state(std::size_t(1)<<width_);
        apply_diagonal(layers_.front(),state,&*product);return state;
    }
    auto state=product_input();apply_diagonal(layers_.front(),state);return state;
}
void DiagonalMixerKernel::prepare_input() const {
    std::call_once(input_once_,[&] {
        phased_=initial_phase();
        input_ready_.store(true,std::memory_order_release);
    });
}
std::shared_ptr<const std::vector<PhaseComputeLayer>> DiagonalMixerKernel::gpu_layers() const {
    return gpu_lowering_->get([&]{return optimization::lower_phase_layers(layers_,optimizations_);});
}

void DiagonalMixerKernel::prepare_output() const {
    if(block_width_) throw std::length_error("streamed phase plan supports amplitude queries only");
    std::call_once(output_once_,[&] {
        const auto backend=ComputeExecutor::selected();
        if(backend!=ComputeBackend::cpu && width_<32) {
            const auto& layers=gpu_layers();
            if(auto gpu=ComputeExecutor::phase_layers(input_,*layers,{},false,optimizations_)) {
                result_=std::move(*gpu);output_ready_.store(true,std::memory_order_release);return;
            }
        }
        if(repeated_diagonal_) {
            // One bounded table, local to this evaluation: no stale parameters,
            // request-key pruning, shared mutation, or cache growth with depth.
            std::vector<Complex> diagonal(std::size_t(1)<<width_);
            const Complex one{1,0};apply_diagonal(layers_.front(),diagonal,&one);
            auto state=product_input();
            for(const auto& layer:layers_) {
                for(std::size_t key=0;key<state.size();++key)state[key]=mul(state[key],diagonal[key]);
                mix_axes(state,layer.output,optimizations_);
            }
            result_=std::move(state);output_ready_.store(true,std::memory_order_release);return;
        }
        const bool prepared=input_ready_.load(std::memory_order_acquire);
        auto state=optimization::initial_output(prepared,phased_,[&]{prepare_input();},[&]{return initial_phase();},optimizations_);
        optimization::execute_phase_layers(state,layers_,optimizations_,
            [&](const auto& layer,auto& values){apply_diagonal(layer,values);},
            [&](auto& values,const auto& matrices){mix_axes(values,matrices,optimizations_);});
        result_=std::move(state);output_ready_.store(true,std::memory_order_release);
    });
}
const std::vector<Complex>& DiagonalMixerKernel::amplitudes() const {
    prepare_output();return result_;
}
Number DiagonalMixerKernel::evaluate(const Integer& key) const {
    const auto reduction=optimization::phase_reduction(optimizations_);
    if(key<0 || (key>>width_)!=0) throw std::out_of_range("amplitude key outside quantum register");
    if(block_width_) return evaluate_streamed({key}).front();
    if(ComputeExecutor::selected()!=ComputeBackend::cpu && width_<32) {
        const std::uint32_t index=key.convert_to<std::uint32_t>();
        if(auto gpu=ComputeExecutor::phase_layers(input_,*gpu_layers(),std::span(&index,1),false,optimizations_)) return Number(gpu->front());
    }
    if(layers_.size()>1) prepare_output();
    if(output_ready_.load(std::memory_order_acquire)) return Number(result_[detail::index(key)]);
    prepare_input();const auto out=detail::index(key);
    const auto weights=optimization::distance_weights(layers_[0].output,optimizations_);
    // Factor the local boundary into a reusable low-bit table and one high
    // product per tile. Each worker accumulates a bounded, compensated sum;
    // a pairwise reduction avoids a register-sized sequential float sum.
    const auto low_width=std::min<std::size_t>(width_,8),tile=std::size_t(1)<<low_width;
    std::vector<Complex> low(tile,Complex{1,0});
    std::vector<unsigned char> distances(tile);
    if(!weights.empty()) for(std::size_t i=0;i<tile;++i) distances[i]=std::popcount((out&(tile-1))^i);
    if(weights.empty()) for(std::size_t i=0;i<tile;++i) for(std::size_t q=0;q<low_width;++q)
        low[i]=mul(low[i],layers_[0].output[q][2*((out>>q)&1)+((i>>q)&1)]);
    constexpr std::size_t block=4096;
    std::vector<Complex> partial((phased_.size()+block-1)/block,Complex{0,0});
    Parallel::for_each_cooperative(partial.size(),1,[&](std::size_t b) {
        Complex sum{0,0},correction{0,0};
        const auto end=std::min(phased_.size(),(b+1)*block);
        for(std::size_t first=b*block;first<end;first+=tile) {
            Complex high{1,0};
            const auto distance=weights.empty()?0:std::popcount((out^first)>>low_width);
            if(weights.empty()) for(std::size_t q=low_width;q<width_;++q)
                high=mul(high,layers_[0].output[q][2*((out>>q)&1)+((first>>q)&1)]);
            for(std::size_t i=0;i<tile && first+i<end;++i) {
                const auto value=mul(phased_[first+i],weights.empty()?mul(high,low[i]):weights[distance+distances[i]]);
                reduction.accumulate(sum,correction,value);
            }
        }
        partial[b]=sum;
    },optimizations_);
    reduction.reduce(partial);
    return Number(partial.front());
}
// Contract fixed upper assignments independently; only block-local masks reach WebGPU.
std::vector<Number> DiagonalMixerKernel::evaluate_streamed(const std::vector<Integer>& keys) const {
    return streamed_results_->evaluate(keys,[&](const auto& requested){return evaluate_stream_blocks(requested);});
}
std::vector<Number> DiagonalMixerKernel::evaluate_stream_blocks(const std::vector<Integer>& keys) const {
    return optimization::PhaseStream{}.execute(*this,keys);
}
std::vector<Number> DiagonalMixerKernel::evaluate_many(const std::vector<Integer>& keys) const {
    for(const auto& key:keys) if(key<0 || (key>>width_)!=0) throw std::out_of_range("amplitude key outside quantum register");
    std::vector<Number> values(keys.size());if(keys.empty()) return values;
    if(block_width_) return evaluate_streamed(keys);
    if(ComputeExecutor::selected()!=ComputeBackend::cpu && width_<32) {
        std::vector<std::uint32_t> indices;indices.reserve(keys.size());
        for(const auto& key:keys) indices.push_back(key.convert_to<std::uint32_t>());
        if(auto gpu=ComputeExecutor::phase_layers(input_,*gpu_layers(),std::span<const std::uint32_t>(indices),false,optimizations_)) {
            for(std::size_t i=0;i<keys.size();++i) values[i]=Number((*gpu)[i]);
            return values;
        }
    }
    if(keys.size()==1) {values[0]=evaluate(keys[0]);return values;}
    return evaluate_points(keys);
}
}
