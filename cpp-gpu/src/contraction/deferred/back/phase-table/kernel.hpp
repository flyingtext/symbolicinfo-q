#pragma once
#include "carrier/common/execution/compute_backend.hpp"
namespace carrier::optimization {
inline void build_phase_pair_tables(std::vector<Complex>& local,std::size_t width,std::size_t pairs,unsigned tile_bits,std::size_t split,std::size_t left_offset,std::size_t right_offset){
                        auto signed_add=[](Complex& a,Complex b,bool negative) {
                            if(negative) {a.real-=b.real;a.imag-=b.imag;}else {a.real+=b.real;a.imag+=b.imag;}
                        };
                        auto build_pairs=[&](std::size_t begin,std::size_t end,std::size_t fields,std::size_t offset) {
                            const auto rows=std::size_t(1)<<(end-begin),stride=fields+1;
                            for(std::size_t row=0;row<rows;++row) {
                                for(std::size_t i=begin;i<end;++i) for(std::size_t j=i+1;j<end;++j)
                                    signed_add(local[offset+row*stride],local[pairs+i*width+j],((row>>(i-begin))^(row>>(j-begin)))&1);
                                for(std::size_t i=0;i<fields;++i) for(std::size_t j=begin;j<end;++j)
                                    signed_add(local[offset+row*stride+1+i],local[pairs+i*width+j],(row>>(j-begin))&1);
                            }
                        };
                        build_pairs(tile_bits,split,tile_bits,left_offset);build_pairs(split,width,split,right_offset);
}
inline void add_phase_table_fields(std::vector<Complex>& local,std::size_t linear,std::size_t width,unsigned tile_bits,std::size_t split,std::size_t left_offset,std::size_t right_offset){
                        auto add_fields=[&](std::size_t begin,std::size_t end,std::size_t fields,std::size_t offset) {
                            for(std::size_t row=0;row<(std::size_t(1)<<(end-begin));++row)
                                for(std::size_t i=begin;i<end;++i) {
                                    const Real sign=(row>>(i-begin))&1?-1:1;
                                    auto& energy=local[offset+row*(fields+1)];
                                    energy.real+=sign*local[linear+i].real;energy.imag+=sign*local[linear+i].imag;
                                }
                        };
                        add_fields(tile_bits,split,tile_bits,left_offset);add_fields(split,width,split,right_offset);
}
}
