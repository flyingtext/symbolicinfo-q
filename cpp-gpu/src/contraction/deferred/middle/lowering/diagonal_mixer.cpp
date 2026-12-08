#include "carrier/contraction/deferred/middle/lowering/diagonal_mixer.hpp"
#include "representation/deferred/front/auto-diagonal/strategy.hpp"
namespace carrier {
circuit::Rewrite lower_diagonal_mixer(const CarrierSlice& source,std::size_t cells) {
    circuit::Rewrite result;
    if(!source.context().policy.enabled("0101") || source.origin().family!="diagonal-product-mixer" || !source.boundary().parameters.empty()){result.outcome=circuit::Outcome::no_rule;return result;}
    const auto& ops=std::get<OperationSlicePayload>(source.payload()).operations;
    const auto width=source.boundary().inputs.size();
    if(width>cells/4){result.outcome=circuit::Outcome::cell_budget;return result;}
    const auto policy=source.context().policy;
    DiagonalMixerSlicePayload value;value.input.assign(width,mixer_identity());
    std::vector<Integer> rows(width);for(std::size_t q=0;q<width;++q)rows[q]=Integer(1)<<q;
    auto closed=[&]{for(std::size_t q=0;q<width;++q)if(rows[q]!=(Integer(1)<<q))return false;return true;};
    bool remapped=false;
    auto transform=[&](Integer mask){if(!remapped)return mask;Integer mapped=0;while(mask!=0){const auto q=boost::multiprecision::lsb(mask);mapped^=rows.at(q);mask&=mask-1;}return mapped;};
    bool mixing=false;
    auto diagonal=[&]() -> DiagonalMixerLayer& {
        if(value.layers.empty() || mixing){DiagonalMixerLayer layer;layer.numeric_phase.configure(Integer(width),policy);layer.output.assign(width,mixer_identity());value.layers.push_back(std::move(layer));mixing=false;}
        return value.layers.back();
    };
    const auto cx=Gate::cx(0,1,policy).matrix();
    for(const auto& op:ops){
        if(const auto* phase=std::get_if<PhasePolynomial>(&op)){
            auto& layer=diagonal();
            for(const auto& [mask,a]:phase->angles)layer.numeric_phase.add(transform(mask),a);
            for(const auto& [mask,a]:phase->exact_angles){auto& target=layer.phase.exact_angles[transform(mask)];target=target+a;}
            value.phase_work+=phase->angles.size()+phase->exact_angles.size();
        }else if(const auto* gate=std::get_if<Gate>(&op)){
            if(gate->targets().size()==2 && gate->matrix()==cx){remapped=true;diagonal();rows[detail::index(gate->targets()[1])]^=rows[detail::index(gate->targets()[0])];}
            else if(gate->diagonal()){
                auto& layer=diagonal();if(!optimization::lower_diagonal(*gate,layer,rows,policy))return result;++value.phase_work;
            }else if(gate->targets().size()==1){
                if(!closed())return result;
                const auto q=detail::index(gate->targets()[0]);MixerMatrix m;
                for(std::size_t i=0;i<4;++i)m[i]=gate->matrix()[i].complex();
                if(value.layers.empty())value.input[q]=mixer_product(m,value.input[q]);
                else {mixing=true;value.layers.back().output[q]=mixer_product(m,value.layers.back().output[q]);}
            }else return result;
        }else return result;
    }
    if(!closed())return result;
    value.fallback=std::make_shared<const std::vector<QuantumOperation>>(ops);
    // Progress is the number of unlowered operators, not an exponential dense table.
    result.before=ops.size()+1;result.after=0;
    result.replacement=CarrierSlice::diagonal_mixer(source.boundary(),std::move(value),source.context(),source.scale(),source.residual(),source.origin());
    result.outcome=circuit::Outcome::applied;return result;
}
}
