#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <bit>
#include <cstring>
#include <unordered_map>
namespace carrier::optimization {
class GpuConstantPool final : public StageAction<Semantic::deferred,Engine::contraction> {
 struct Row {std::size_t offset,size;};
 std::unordered_map<std::size_t,std::vector<Row>> rows;
    std::uint32_t intern(std::span<const Complex> row,std::size_t limit) {
        std::size_t hash=row.size();
        for(auto z:row) for(auto bits:{std::bit_cast<std::uint32_t>(z.real),std::bit_cast<std::uint32_t>(z.imag)}) hash=(hash^bits)*std::size_t(1099511628211ULL);
        auto& choices=rows[hash];
        for(auto r:choices) if(r.size==row.size() && std::memcmp(constants.data()+r.offset,row.data(),row.size_bytes())==0) return r.offset;
        if(row.size()>limit-constants.size()) throw GpuUnavailable("GPU resident constant pool full");
        const auto offset=constants.size();constants.insert(constants.end(),row.begin(),row.end());choices.push_back({offset,row.size()});return offset;
    }
public:
 std::vector<Complex> constants;
 std::size_t uploaded=0;
 std::uint32_t epoch=0;
 void reset(){constants.clear();rows.clear();uploaded=0;++epoch;}
 std::vector<std::uint32_t> prepare(const ConditionedComputeGraph& graph,const std::vector<std::uint32_t>& sources,std::size_t limit) {
  if(!graph.optimizations.enabled("0093")){
   reset();if(graph.constants.size()>limit)throw GpuUnavailable("GPU uncached constants exceed device storage limit");
   constants=graph.constants;return sources;
  }
    if(constants.size()>limit) {reset();}
    std::vector<std::uint32_t> rows;
    for(unsigned attempt=0;;++attempt) {
        try {
            rows.clear();std::unordered_map<std::uint64_t,std::uint32_t> translated;
            for(std::size_t i=0;i<sources.size();++i) {
                const auto len=graph.inputs[i%graph.inputs.size()].constant_size;
                const std::uint64_t id=(std::uint64_t(sources[i])<<32)|len;
                auto found=translated.find(id);
                if(found==translated.end()) found=translated.emplace(id,intern(std::span(graph.constants).subspan(sources[i],len),limit)).first;
                rows.push_back(found->second);
            }
            break;
        } catch(const GpuUnavailable&) {
            if(attempt) throw;
            reset();
        }
    }
  return rows;
 }
 template<class Write> std::size_t upload(Write write) {
  if(uploaded==constants.size())return 0;
  const auto bytes=(constants.size()-uploaded)*sizeof(Complex);
  write(uploaded*sizeof(Complex),constants.data()+uploaded,bytes);uploaded=constants.size();return bytes;
 }
};
class ChangedGraphConstants final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
 template<class Write> static std::size_t upload(std::vector<Complex>& previous,const std::vector<Complex>& current,const Policy& policy,Write write) {
  std::size_t first=0,last=current.size();
  if(policy.enabled("0093") && previous.size()==last){
   while(first<last && previous[first]==current[first])++first;
   while(last>first && previous[last-1]==current[last-1])--last;
  }
  const auto bytes=(last-first)*sizeof(Complex);
  if(bytes)write(first*sizeof(Complex),current.data()+first,bytes);
  previous=current;return bytes;
 }
};
}
