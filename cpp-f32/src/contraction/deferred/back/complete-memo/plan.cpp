#include "contraction/deferred/back/gray-worker-workspace/strategy.hpp"
#include "contraction/deferred/back/complete-memo/strategy.hpp"
#include "carrier/contraction/deferred/back/float_conditioning_memo.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>
namespace carrier {
FloatConditioningMemo FloatConditioningMemo::compile(const std::vector<Node>& nodes,std::size_t cuts,
                                      std::size_t workers,std::size_t budget,optimization::Policy policy) {
    if(!workers) throw std::invalid_argument("slice memo requires at least one worker");
    const optimization::ConditioningSchedule schedule(policy);
    const optimization::NumericBitOperations bits(policy);
    FloatConditioningMemo result;result.optimizations_=policy;result.tables_.resize(nodes.size());result.order_.resize(cuts);
    std::vector<Integer> costs(cuts);
    for(std::size_t bit=0;bit<cuts;++bit) for(const auto& node:nodes)
        if(bits.test(node.dependencies,bit)) costs[bit]+=node.work;
    result.order_=schedule.order(costs);
    const Integer assignments=Integer(1)<<cuts;
    const Integer chunk=(assignments+workers-1)/workers;
    std::vector<optimization::MemoChoice> choices;
    for(std::size_t i=0;i<nodes.size();++i) {
        auto& table=result.tables_[i];table.direct_bits=policy.enabled("0024");const auto& node=nodes[i];
        for(std::size_t bit=0;bit<cuts;++bit) if(bits.test(node.dependencies,bit)) table.bits.push_back(bit);
        const Integer row=Integer(node.cells)*sizeof(Complex)+sizeof(std::int64_t)+1;
        // Contiguous Gray runs keep expensive high-position dependencies fixed.
        Integer visits=schedule.visits(node.dependencies,result.order_,chunk);
        if(row<=budget-result.bytes_) {table.slots=1;result.bytes_+=row.convert_to<std::size_t>();}
        else visits=chunk;
        result.work_+=visits*node.work;
        const Integer slots=Integer(1)<<table.bits.size();
        const Integer extra=(slots-1)*row;
        // Include row restore traffic; don't reserve a table that cannot save work.
        const Integer saved=(visits-slots)*node.work-chunk*node.cells;
        if(table.slots && slots>1 && saved>0 && extra<=budget)
            choices.push_back({i,slots.convert_to<std::size_t>(),extra.convert_to<std::size_t>(),saved});
    }
    for(const auto& choice:optimization::complete_memo(policy).execute({std::move(choices),budget-result.bytes_})) {
        auto& table=result.tables_[choice.node];table.slots=choice.slots;table.complete=true;
        result.bytes_+=choice.bytes;result.work_-=choice.saved;
    }
    return result;
}
}
