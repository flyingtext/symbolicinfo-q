#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include <bit>
#include "contraction/deferred/back/phase-table/kernel.hpp"
namespace carrier::optimization {
template<class Spectrum,class Cache>
void prepare_quadratic_phase(std::vector<Complex>& local,const Spectrum& spectrum,std::size_t width,unsigned tile_bits,bool tables_enabled,std::size_t split,std::size_t left_offset,std::size_t right_offset,Cache& phase_pair_cache,ComputeStatistics& stats,const Policy& policy){
                    const auto constant=width*6+1,linear=constant+1,pairs=linear+width,table=pairs+width*width;
                    for(const auto& [mask,value]:spectrum) {
                        auto index=constant;
                        if(mask) {const auto i=std::countr_zero(mask);const auto rest=mask&(mask-1);
                            index=rest?pairs+i*width+std::countr_zero(rest):linear+i;}
                        local[index].real+=value.real;local[index].imag+=value.imag;
                    }
                    if(phase_pair_cache.restore(local,pairs,table,width,tile_bits,tables_enabled,policy)) {
                        ++stats.phase_pair_table_hits;
                    } else {
                        const auto low=std::size_t(tile_bits);
                        for(std::size_t key=0;key<(std::size_t(1)<<low);++key)
                            for(std::size_t i=0;i<low;++i) for(std::size_t j=i+1;j<low;++j) {
                                const auto value=local[pairs+i*width+j];const Real sign=((key>>i)^(key>>j))&1?-1:1;
                                local[table+key].real+=sign*value.real;local[table+key].imag+=sign*value.imag;
                            }
                        if(tables_enabled) build_phase_pair_tables(local,width,pairs,tile_bits,split,left_offset,right_offset);
                        phase_pair_cache.remember(local,pairs,table,width,tile_bits,tables_enabled,policy);
                    }
                    if(tables_enabled) add_phase_table_fields(local,linear,width,tile_bits,split,left_offset,right_offset);
}
}
