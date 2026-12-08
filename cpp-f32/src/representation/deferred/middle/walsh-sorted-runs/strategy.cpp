#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "representation/deferred/middle/walsh-sorted-runs/strategy.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <queue>
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier::optimization {
namespace {
std::map<Integer,Number> multiply(SparseProductRequest request,bool sorted) {
    const NumberProduct product(request.policy);
    const auto& left=request.left;const auto& right=request.right;
    if(request.sorted_runs)*request.sorted_runs=0;
    std::map<Integer,Number> result;
    using tensor_detail::add;
    if (!sorted || Integer(left.size())*right.size()<4096) {
        for(const auto& [a,x]:left) for(const auto& [b,y]:right)
            add(result,a^b,product(*x,*y));
    } else {
        for(std::size_t start=0;start<left.size();) {
            const auto count=std::min(Parallel::concurrency(),left.size()-start);
            std::vector<std::vector<std::pair<Integer,Number>>> products(count);
            Parallel::for_each(count,1,[&](std::size_t i) {
                const auto& [a,x]=left[start+i]; auto& row=products[i]; row.reserve(right.size());
                for(const auto& [b,y]:right) row.emplace_back(a^b,product(*x,*y));
                std::stable_sort(row.begin(),row.end(),[](const auto& x,const auto& y){return x.first<y.first;});
            },request.policy);
            std::vector<std::pair<Integer,Number>> run;
            run.reserve(count*right.size());
            using Cursor=std::pair<std::size_t,std::size_t>;
            auto later=[&](Cursor a,Cursor b){
                const auto& x=products[a.first][a.second].first;const auto& y=products[b.first][b.second].first;
                return x!=y?x>y:a.first>b.first;
            };
            std::priority_queue<Cursor,std::vector<Cursor>,decltype(later)> queue(later);
            for(std::size_t i=0;i<products.size();++i)if(!products[i].empty())queue.emplace(i,0);
            while(!queue.empty()) {
                auto [row,offset]=queue.top();queue.pop();run.push_back(std::move(products[row][offset]));
                if(++offset<products[row].size())queue.emplace(row,offset);
            }
            for(std::size_t i=0;i<run.size();) {
                auto end=i+1;while(end<run.size()&&run[end].first==run[i].first)++end;
                auto found=result.lower_bound(run[i].first);
                Number value=found!=result.end()&&found->first==run[i].first?found->second:Number(0);
                for(auto j=i;j<end;++j)if(!run[j].second.is_zero())value=value.is_zero()?run[j].second:value+run[j].second;
                if(found!=result.end()&&found->first==run[i].first){if(value.is_zero())result.erase(found);else found->second=std::move(value);}
                else if(!value.is_zero())result.emplace_hint(found,run[i].first,std::move(value));
                i=end;
            }
            if(request.sorted_runs)++*request.sorted_runs;
            start+=count;
        }
    }
    return result;
}
}
std::map<Integer,Number> SortedRuns::execute(SparseProductRequest request) const {return multiply(request,true);}
std::map<Integer,Number> OrderedMapProducts::execute(SparseProductRequest request) const {return multiply(request,false);}
}
