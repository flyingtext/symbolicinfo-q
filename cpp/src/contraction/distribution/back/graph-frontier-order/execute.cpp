#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <bit>
#include "carrier/common/execution/workspace_budget.hpp"
namespace carrier {
namespace {
Complex add(const Complex& a,const Complex& b) {return {Real(a.real+b.real),Real(a.imag+b.imag)};}
Complex mul(const Complex& a,const Complex& b) {return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
Real norm(const Complex& a) {return a.real*a.real+a.imag*a.imag;}
}
Integer ChainPhasePlan::sample(const std::function<bool(std::size_t,const Real&)>& choose) const {
    return sample_batch(1,[&](std::size_t,std::size_t q,const Real& p){return choose(q,p);}).front();
}
std::vector<Integer> ChainPhasePlan::sample_batch(std::size_t count,
    const std::function<bool(std::size_t,std::size_t,const Real&)>& choose,PrefixCache* cache) const {
    if(!count)return {};
    const auto desired=std::min(count,parallelism());
    if(!scratch_bytes_ || desired>std::numeric_limits<std::size_t>::max()/scratch_bytes_)
        throw std::overflow_error("chain scratch size overflow");
    auto lease=WorkspaceBudget::try_reserve(desired*scratch_bytes_,scratch_bytes_,optimizations_);
    if(!lease)throw std::runtime_error("numeric workspace budget is already reserved by concurrent requests");
    const auto capacity=lease.bytes()/scratch_bytes_;
    if(count<=capacity)return sample_batch_unreserved(count,choose,cache);
    std::vector<Integer> result;result.reserve(count);
    for(std::size_t offset=0;offset<count;) {
        const auto size=std::min(capacity,count-offset);
        auto keys=sample_batch_unreserved(size,[&](std::size_t i,std::size_t q,const Real& p){return choose(offset+i,q,p);},cache);
        for(auto& key:keys)result.push_back(std::move(key));offset+=size;
    }
    return result;
}
Integer ChainPhasePlan::sample_frontier(const std::function<bool(std::size_t,const Real&)>& choose) const {
    return sample_batch(1,[&](std::size_t,std::size_t q,const Real& p){return choose(q,p);}).front();
}
std::unique_ptr<ChainPhasePlan::PrefixCache> ChainPhasePlan::prefix_cache(std::size_t capacity) const {
    if(frontier_.empty() || !capacity)return {};
    const auto budget=WorkspaceBudget::automatic(optimizations_);
    if(table_bytes_>=budget || scratch_bytes_>(budget-table_bytes_)/capacity)return {};
    const auto spare=budget-table_bytes_-scratch_bytes_*capacity;
    const auto limit=std::min<std::size_t>(8*1024*1024,spare/2);
    if(limit<4096)return {};
    auto lease=WorkspaceBudget::try_reserve(limit,4096,optimizations_);
    if(!lease)return {};
    return std::unique_ptr<PrefixCache>(new PrefixCache(this,std::move(lease)));
}
std::vector<Integer> ChainPhasePlan::sample_batch_unreserved(std::size_t count,
    const std::function<bool(std::size_t,std::size_t,const Real&)>& choose,PrefixCache* cache) const {
    if(cache && cache->owner!=this)throw std::invalid_argument("prefix cache belongs to another plan");
    std::vector<Integer> keys(count);
    if(count && !components_.empty())Parallel::for_each_cooperative(components_.size(),1,[&](std::size_t i){prepare_component(components_[i]);},optimizations_);
    if(frontier_.empty()) {
        Parallel::for_each(count,1,[&](std::size_t i){keys[i]=sample_unreserved([&](std::size_t q,const Real& p){return choose(i,q,p);});},optimizations_);
        return keys;
    }
    // Bound every wave by the same workspace allowance as independent shots.

    if(!count)return keys;
    const optimization::NumericBitOperations bits(optimizations_);
    struct Group {std::vector<std::size_t> shots;std::vector<Complex> work,branches;};
    std::vector<Group> groups(1);
    for(std::size_t i=0;i<count;++i)groups[0].shots.push_back(i);
    groups[0].work.push_back({1,0});
    auto advance=[&](const FrontierStep& step,Group& group,Group& child) {
        auto& work=group.work;auto& branches=group.branches;
        const auto position=std::size_t(&step-frontier_.data());
        const bool cacheable=cache && position<8 && !step.phases.empty() &&
            work.size()*(std::size_t(1)<<step.input.size())>=256;
        std::pair<std::size_t,Integer> key;
        std::shared_ptr<const PrefixCache::State> hit;
        if(cacheable) {
            key={position,keys[group.shots.front()]};
            std::lock_guard lock(cache->mutex);
            if(auto it=cache->entries.find(key);it!=cache->entries.end())hit=it->second;
        }
        std::array<Real,2> masses;
        if(hit){branches=hit->branches;masses=hit->mass;}
        else {
            masses=[&]() -> std::array<Real,2> {
        for(const auto& input:step.input) {
            const auto size=work.size();work.resize(2*size);
            Parallel::for_each_cooperative(size,4096,[&](std::size_t i){
                const auto value=work[i];work[i+size]=mul(value,input[1]);work[i]=mul(value,input[0]);
            },optimizations_);
        }
        const auto size=work.size(),half=size/2,bit=std::size_t(1)<<step.position;
        branches.resize(size);std::array<Real,32> left{},right{};
        auto lane_work=[&](std::size_t lane) {
            for(std::size_t i=lane;i<half;i+=left.size()) {
                const auto low=(i&(bit-1))|((i&~(bit-1))<<1),high=low|bit;
                auto a=work[low],b=work[high];
                for(const auto& [mask,rotation]:step.phases) {
                    const bool odd=(std::popcount(low&mask)%2)!=0;
                    const bool high_odd=odd^((mask&bit)!=0);
                    a=mul(a,{rotation.real,odd?Real(-rotation.imag):rotation.imag});
                    b=mul(b,{rotation.real,high_odd?Real(-rotation.imag):rotation.imag});
                }
                const auto& m=step.output;
                const auto lo=add(mul(m[0],a),mul(m[1],b));
                const auto hi=add(mul(m[2],a),mul(m[3],b));
                branches[i]=lo;branches[i+half]=hi;left[lane]+=norm(lo);right[lane]+=norm(hi);
            }
        };
        if(half>=4096)Parallel::for_each_cooperative(left.size(),1,lane_work,optimizations_);
        else for(std::size_t lane=0;lane<left.size();++lane)lane_work(lane);
        Real a=0,b=0;for(std::size_t lane=0;lane<left.size();++lane){a+=left[lane];b+=right[lane];}
                return {a,b};
            }();
            if(cacheable) {
                const auto bytes=branches.size()*sizeof(Complex)+sizeof(PrefixCache::State)+sizeof(key)+
                    8*sizeof(void*)+key.second.backend().size()*sizeof(boost::multiprecision::limb_type);
                std::lock_guard lock(cache->mutex);
                if(cache->entries.size()<64 && bytes<=cache->limit-cache->used && !cache->entries.contains(key)) {
                    // Admit before allocating; concurrent misses cannot multiply
                    // the bounded cache's temporary ownership.
                    auto value=std::make_shared<const PrefixCache::State>(PrefixCache::State{branches,masses});
                    cache->entries.emplace(std::move(key),std::move(value));cache->used+=bytes;
                }
            }
        }
        const Real a=masses[0],b=masses[1];const auto half=branches.size()/2;
        (void)Number(Real(a+b));if(a+b<=0)throw std::domain_error("zero frontier sampling mass");
        auto select=[&](std::vector<Complex>& target,bool high) {
            const Real mass=high?b:a;
            if(mass<=0)throw std::domain_error("selected an impossible frontier branch");
            const Real scale=1/sqrt(mass);target.resize(half);
            const auto offset=high?half:0;
            for(std::size_t i=0;i<half;++i)target[i]={Real(branches[i+offset].real*scale),Real(branches[i+offset].imag*scale)};
        };
        if(group.shots.size()==1) {
            const auto shot=group.shots.front();const bool high=choose(shot,step.qubit,Real(a/(a+b)));
            if(high)bits.set(keys[shot],step.qubit);select(work,high);return;
        }
        std::vector<std::size_t> low_shots,high_shots;
        const Real probability=a/(a+b);
        for(auto shot:group.shots) {
            if(choose(shot,step.qubit,probability)){high_shots.push_back(shot);bits.set(keys[shot],step.qubit);}
            else low_shots.push_back(shot);
        }
        if(low_shots.empty()){group.shots=std::move(high_shots);select(work,true);}
        else {
            if(!high_shots.empty()) {
                child.shots=std::move(high_shots);select(child.work,true);
            }
            group.shots=std::move(low_shots);select(work,false);
        }
    };
    for(std::size_t position=0;position<frontier_.size();++position) {
        if(groups.size()==count) {
            // After prefixes separate, run each remaining trajectory to completion
            // without a worker-pool barrier or allocation at every register bit.
            Parallel::for_each_cooperative(groups.size(),1,[&](std::size_t i) {
                Group unused;
                for(std::size_t j=position;j<frontier_.size();++j)advance(frontier_[j],groups[i],unused);
            },optimizations_);
            break;
        }
        const auto& step=frontier_[position];
        std::vector<Group> children(groups.size());
        Parallel::for_each_cooperative(groups.size(),1,[&](std::size_t group_index) {
        advance(step,groups[group_index],children[group_index]);
        },optimizations_);
        for(auto& child:children)if(!child.shots.empty())groups.push_back(std::move(child));
    }
    return keys;
}

}
