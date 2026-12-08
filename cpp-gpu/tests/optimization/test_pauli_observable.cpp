#include "carrier/contraction/distribution/middle/observable.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <iostream>
#include <source_location>
#include <cmath>
#include <future>
using namespace carrier;
void require(bool value,std::source_location where=std::source_location::current()){if(!value)throw std::runtime_error("observable contraction test failed at line "+std::to_string(where.line()));}

// Independent dense density oracle, deliberately confined to three test qubits.
// It checks mixed-state input replacement without the observable compiler.
struct DensityOracle {
    unsigned n=3,d=8;std::vector<Number> rho=std::vector<Number>(64);
    DensityOracle(){rho[0]=1;}
    void apply(const QuantumOperation& op){
        std::vector<Number> u(d*d);
        if(auto g=std::get_if<Gate>(&op)){
            auto width=g->targets().size(),local=std::size_t(1)<<width;
            for(unsigned col=0;col<d;++col){unsigned sub=0,cleared=col;
                for(unsigned j=0;j<width;++j){unsigned q=detail::index(g->targets()[j]);sub|=((col>>q)&1)<<j;cleared&=~(1u<<q);}
                for(unsigned row=0;row<local;++row){unsigned full=cleared;for(unsigned j=0;j<width;++j)full|=((row>>j)&1)<<detail::index(g->targets()[j]);u[full*d+col]=g->matrix()[row*local+sub];}
            }
        }else{
            const auto& p=std::get<PhasePolynomial>(op);
            for(unsigned x=0;x<d;++x){Number v=1;
                for(const auto& [mask,c]:p.trigonometric_terms()){
                    Integer bits=mask&Integer(x);bool odd=false;while(bits!=0){odd=!odd;bits&=bits-1;}
                    v=v*Number(odd?Complex{c.real,-c.imag}:c);
                }u[x*d+x]=v;
            }
        }
        std::vector<Number> temp(d*d),next(d*d);
        for(unsigned a=0;a<d;++a)for(unsigned b=0;b<d;++b)for(unsigned k=0;k<d;++k)temp[a*d+b]=temp[a*d+b]+u[a*d+k]*rho[k*d+b];
        for(unsigned a=0;a<d;++a)for(unsigned b=0;b<d;++b)for(unsigned k=0;k<d;++k)next[a*d+b]=next[a*d+b]+temp[a*d+k]*conjugate(u[b*d+k]);
        rho=std::move(next);
    }
    void reset(unsigned mask,unsigned basis){
        std::vector<Number> next(d*d);
        for(unsigned a=0;a<d;++a)for(unsigned b=0;b<d;++b)if((a&mask)==basis && (b&mask)==basis)
            for(unsigned input=0;input<d;++input)if((input&~mask)==0)next[a*d+b]=next[a*d+b]+rho[((a&~mask)|input)*d+((b&~mask)|input)];
        rho=std::move(next);
    }
    Real parity(unsigned mask)const{Number result;for(unsigned x=0;x<d;++x){unsigned bits=x&mask;bool odd=false;while(bits){odd=!odd;bits&=bits-1;}result=result+(odd?-rho[x*d+x]:rho[x*d+x]);}return result.complex().real;}
};
void boundary_checks(){
    ObservablePlan plan(QuantumCircuit(3));require(plan.supported());DensityOracle oracle;
    std::vector<Integer> masks{0,1,2,4,3,5,6,7,1};
    const double tolerance=std::numeric_limits<Real>::digits<=11?.04:3e-5;
    auto check=[&]{auto result=plan.parities(masks,false);require(bool(result));for(std::size_t i=0;i<masks.size();++i)require(std::abs(static_cast<double>((*result)[i]-oracle.parity(masks[i].convert_to<unsigned>())))<tolerance);};
    std::vector<QuantumOperation> block{
        GateLibrary::make("ry",{0},{Real(.3125)}),GateLibrary::make("rx",{1},{Real(.1875)}),
        GateLibrary::make("ry",{2},{Real(-.25)}),
        PhasePolynomial{{{3,Real(-.125)},{5,Real(.1875)},{7,Real(.0625)}}},
        GateLibrary::make("ry",{1},{Real(.375)}),GateLibrary::make("rz",{0},{Real(.25)})};
    for(unsigned token=0;token<3;++token){
        if(token){require(plan.compact(false));check();require(plan.replace_inputs(5,token==1?Integer(4):Integer(0)));oracle.reset(5,token==1?4:0);}
        require(plan.append(block));for(const auto& op:block)oracle.apply(op);check();
        auto before=plan.statistics();check();require(plan.statistics().cache_hits>before.cache_hits || plan.statistics().frontier_cells>0);
    }
    require(plan.statistics().compactions>=2);
    require(plan.statistics().frontier_cells==64);
    auto before=plan.parities(masks,false);
    std::vector<QuantumOperation> unsupported{QuantumFilter{Predicate::subcube(1,0)}};
    require(!plan.append(unsupported));require(!plan.replace_inputs(8));require(!plan.replace_inputs(1,2));
    require(plan.parities(masks,false)==before);require(!plan.parities({-1},false));require(!plan.parities({8},false));
    // OFF and budget rejection must not manufacture a truncated answer.
    ObservablePlan disabled(QuantumCircuit(3),optimization::Policy{}.with("0185",false));require(!disabled.supported());
    ObservablePlan tiny(QuantumCircuit(3),{},2);auto identity=tiny.parities({0},false);require(bool(identity));
    require(tiny.append(block));require(!tiny.parities({1,2,4},false));require(tiny.statistics().budget_misses==1);
    require(tiny.parities({0},false)==identity);
    // Same source cache must be invalidated by a changed numerical angle/basis.
    for(unsigned i=0;i<3;++i){
        auto c=QuantumCircuit(1,i%2).appended(GateLibrary::make("ry",{0},{Real(.25*(i+1))}));
        auto v=observable_parities(c,{1},{},false);require(bool(v));
        require(std::abs(static_cast<double>(v->front())-(i%2?-1:1)*std::cos(.25*(i+1)))<tolerance);
    }
    // Exact symbolic Clifford phase, and global phase, must preserve Y signs.
    PhasePolynomial phase;phase.exact_angles[1]=SymbolicReal::pi()*SymbolicReal::rational(Rational(1,4));phase.angles[0]=Real(.3125);
    auto c=QuantumCircuit(1).appended(Gate::h(0)).appended(phase).appended(GateLibrary::make("rx",{0},{Real(.5)}));
    auto v=observable_parities(c,{1},{},false);require(bool(v));require(std::abs(static_cast<double>(v->front())+std::sin(.5))<tolerance);
}


void frontier_checks(bool gpu){
    const double tolerance=std::numeric_limits<Real>::digits<=11?.025:5e-5;
    for(unsigned n:{5u,6u,8u}){
        auto circuit=QuantumCircuit(n);
        for(unsigned q=0;q<n;++q)circuit=circuit.appended(GateLibrary::make("ry",{Integer(q)},{Real(.25)}));
        ObservablePlan plan(circuit);
        const Integer last=Integer(1)<<(n-1),pair=last|Integer(1);
        std::vector<QuantumOperation> update{PhasePolynomial{{{pair,Real(-.1875)}}},GateLibrary::make("rx",{0},{Real(.5)})};
        for(unsigned token=0;token<8;++token){
            if(token){require(plan.replace_inputs(1));std::vector<QuantumOperation> input{GateLibrary::make("ry",{0},{Real(.25)})};require(plan.append(input));}
            require(plan.append(update));auto result=plan.parities({0,1,last,pair},gpu);require(bool(result));
            double z=std::cos(.25),x=std::sin(.25),c=std::cos(.5),s=std::sin(.5)*std::sin(.375);
            std::vector<double> expected{1,c*z+s*x*z,z,c*z*z+s*x};
            for(unsigned i=0;i<expected.size();++i)require(std::abs(static_cast<double>((*result)[i])-expected[i])<tolerance);
        }
        require(plan.statistics().frontier_cells==(std::size_t(1)<<(2*n)));
        require(plan.statistics().budget_misses==0);
    }
}

void repeated_checks(bool gpu){
    for(unsigned n:{3u,8u}){
        ObservablePlan batched{QuantumCircuit(n)},serial{QuantumCircuit(n)};
        const Integer last=Integer(1)<<(n-1);
        const std::vector<Integer> masks{0,1,last}; // Odd output count exercises f16 packing.
        const std::vector<QuantumOperation> prefix{GateLibrary::make("ry",{0},{Real(.25)})};
        const std::vector<QuantumOperation> block{GateLibrary::make("ry",{Integer(n-1)},{Real(.375)}),
            PhasePolynomial{{{last|Integer(1),Real(-.1875)}}},GateLibrary::make("rx",{0},{Real(.5)})};
        for(unsigned token=0;token<3;++token){
            require(batched.replace_inputs(1));require(serial.replace_inputs(1));
            require(batched.append(prefix));require(serial.append(prefix));
            require(!batched.repeated_parities(block,masks,4097,gpu));
            require(!batched.repeated_parities(block,{Integer(1)<<n},4,gpu));
            const auto before=batched.statistics();
            auto result=batched.repeated_parities(block,masks,4,gpu);require(bool(result));
            std::vector<Real> expected;
            for(unsigned i=0;i<4;++i){require(serial.append(block));auto values=serial.parities(masks,gpu);require(bool(values));expected.insert(expected.end(),values->begin(),values->end());}
            require(*result==expected);
            const auto after=batched.statistics();
            if(gpu){require(after.gpu_batches==before.gpu_batches+1);require(after.gpu_readbacks==before.gpu_readbacks+1);}
            auto current=batched.parities(masks,gpu),reference=serial.parities(masks,gpu);require(current==reference);
        }
        auto no_ops=batched.repeated_parities({},masks,2,gpu);auto one=batched.parities(masks,gpu);
        require(bool(no_ops) && bool(one));require(no_ops->size()==one->size()*2);
        for(std::size_t i=0;i<no_ops->size();++i)require((*no_ops)[i]==(*one)[i%one->size()]);
    }
}

int main(int argc,char** argv){try{
    const bool gpu_test=argc>1 && std::string(argv[1])=="--gpu";
    ComputeExecutor::select(ComputeBackend::cpu);
    boundary_checks();frontier_checks(false);repeated_checks(false);
    QuantumCircuit circuit(4,5);
    for(unsigned q=0;q<4;++q)circuit=circuit.appended(GateLibrary::make("ry",{q},{Real(.25)}));
    for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::cx(q,q+1));
    for(unsigned q=0;q<4;++q)circuit=circuit.appended(GateLibrary::make("rx",{q},{Real(.5)}));
    auto result=observable_parities(circuit,{0,1,2,4,8});require(bool(result));
    require((*result)[0]==1);
    double prefix=1;
    for(unsigned q=0;q<4;++q) {
        prefix*=std::cos(.25)*((5>>q)&1?-1:1);
        require(std::abs(static_cast<double>((*result)[q+1])-prefix*std::cos(.5))<.005);
    }
    require(!observable_parities(circuit,{1},optimization::Policy{}.with("0185",false)));
    require(!observable_parities(circuit,{-1}));require(!observable_parities(circuit,{16}));
    auto filtered=circuit.appended(QuantumFilter{Predicate::subcube(1,0)});
    require(!observable_parities(filtered,{1}));
    auto controlled=circuit.appended(ControlledGate({0},Gate::x(1)));
    require(!observable_parities(controlled,{1}));
    require(!observable_parities(circuit.appended(GateLibrary::make("ccx",{0,1,2})),{1}));
    // A complex input boundary must preserve Y contributions.
    auto complex=QuantumCircuit(2).appended(GateLibrary::make("rx",{0},{Real(.6)}))
        .appended(Gate::cx(1,0)).appended(GateLibrary::make("rx",{0},{Real(.3)}));
    auto observed=observable_parities(complex,{1});require(bool(observed));
    require(std::abs(static_cast<double>(observed->front())-std::cos(.9))<.005);
    // Explicit OFF path remains the independent probability query.
    auto policy=optimization::Policy{}.with("0185",false);
    auto distribution=ContractionEngine(policy).distribution(complex);
    require(std::abs(static_cast<double>(observed->front()-distribution.parity_expectation(1)))<.005);
    auto conditional=ContractionEngine().distribution(complex).conditioned(Predicate::subcube(1,0));
    require(std::abs(static_cast<double>(conditional.parity_expectation(1))-1)<.005);
    QuantumCircuit wide(14);
    for(unsigned q=0;q<14;++q)wide=wide.appended(Gate::h(q));
    wide=wide.appended(Gate::cx(0,1));
    for(unsigned q=0;q<14;++q)wide=wide.appended(GateLibrary::make("ry",{q},{Real(.3)}));
    require(!observable_parities(wide,{(Integer(1)<<14)-1})); // bounded term growth, no truncation
    auto huge=QuantumCircuit(1);for(unsigned i=0;i<4097;++i)huge=huge.appended(Gate::x(0));
    require(!observable_parities(huge,{1}));
    if(gpu_test){
        ComputeExecutor::select(ComputeBackend::gpu);frontier_checks(true);repeated_checks(true);
        auto c=QuantumCircuit(3).appended(GateLibrary::make("rx",{0},{Real(.25)}))
            .appended(GateLibrary::make("ry",{2},{Real(.375)}))
            .appended(PhasePolynomial{{{5,Real(.1875)}}})
            .appended(GateLibrary::make("ry",{0},{Real(.125)}));
        ObservablePlan retained(c);std::vector<Integer> mixed{0,1,2,4,3,5,6,7,1};
        auto cpu=retained.parities(mixed,false),gpu=retained.parities(mixed,true);require(bool(cpu)&&bool(gpu));
        for(std::size_t i=0;i<mixed.size();++i)require(std::abs(static_cast<double>((*cpu)[i]-(*gpu)[i]))<.015);
        auto first=retained.statistics();auto again=retained.parities(mixed,true);require(again==gpu);
        auto second=retained.statistics();require(second.gpu_readbacks==first.gpu_readbacks+1);
        // The second request changes the schedule to gather-only; the third
        // reuses both metadata and numerical buffers without re-uploading them.
        retained.parities(mixed,true);require(retained.statistics().gpu_uploads==second.gpu_uploads);
        require(retained.compact(true));
        require(retained.replace_inputs(1));std::vector<QuantumOperation> suffix{GateLibrary::make("ry",{0},{Real(.5)})};require(retained.append(suffix));
        cpu=retained.parities(mixed,false);gpu=retained.parities(mixed,true);require(bool(cpu)&&bool(gpu));
        for(std::size_t i=0;i<mixed.size();++i)require(std::abs(static_cast<double>((*cpu)[i]-(*gpu)[i]))<.015);

        for(unsigned n:{1u,2u,8u,64u}){
            QuantumCircuit qnn(n);std::vector<Integer> masks{0};
            for(unsigned q=0;q<n;++q){qnn=qnn.appended(GateLibrary::make("ry",{Integer(q)},{Real(.17)}));masks.push_back(Integer(1)<<q);}
            for(unsigned q=1;q<n;++q)qnn=qnn.appended(Gate::cx(Integer(q-1),Integer(q)));
            for(unsigned q=0;q<n;++q)qnn=qnn.appended(GateLibrary::make("rx",{Integer(q)},{Real(.31)}));
            masks.push_back(1);ComputeExecutor::select(ComputeBackend::cpu);auto cpu=observable_parities(qnn,masks);
            ComputeExecutor::select(ComputeBackend::gpu);const auto before=ComputeExecutor::statistics().dispatches;
            auto gpu=observable_parities(qnn,masks);require(bool(cpu) && bool(gpu));require(ComputeExecutor::statistics().dispatches>before);
            for(std::size_t i=0;i<masks.size();++i)require(std::abs(double((*cpu)[i]-(*gpu)[i]))<.015);
        }
        // Batched ordered prefixes, odd-half padding, retained device results,
        // independent overlapping tickets and repeated collection.
        for(unsigned width:{1u,7u,64u,4096u}){
            const unsigned rows=width==4096?2:65;std::vector<Real> z(rows*width),r(z.size()),expected(z.size());
            for(unsigned b=0;b<rows;++b){Real prefix=1;for(unsigned q=0;q<width;++q){auto at=b*width+q;z[at]=Real(q%11==3?0:(b%2?-.9:.9));r[at]=Real(.25+.01*(q%5));prefix*=z[at];expected[at]=prefix*r[at];}}
            auto before=ComputeExecutor::statistics();auto first=ComputeExecutor::submit_observable_prefix(z,r,width);
            require(bool(first));require(ComputeExecutor::statistics().download_bytes==before.download_bytes);
            auto second=ComputeExecutor::submit_observable_prefix(z,r,width);
            auto reading=std::async(std::launch::async,[&]{return ComputeExecutor::collect_observable_prefix(second);});
            auto a=ComputeExecutor::collect_observable_prefix(first),b=reading.get();require(a==expected && b==expected);
            auto bytes=ComputeExecutor::statistics().download_bytes;require(ComputeExecutor::collect_observable_prefix(first)==expected);require(ComputeExecutor::statistics().download_bytes==bytes);
            require(ComputeExecutor::statistics().dispatches-before.dispatches==2);
        }
        for(unsigned i=0;i<8;++i){std::vector<Real> z(7,Real(.5)),r(7,Real(i+1));auto result=ComputeExecutor::observable_prefix(z,r);require(bool(result));require(result->back()==Real(Real(1./128)*Real(i+1)));}
        bool rejected=false;try{std::vector<Real> z(3,Real(1));ComputeExecutor::submit_observable_prefix(z,z,2);}catch(const std::invalid_argument&){rejected=true;}require(rejected);
        // General complex circuits now use the batched resident observable DAG.
        const auto before=ComputeExecutor::statistics().dispatches;
        auto fallback=observable_parities(complex,{1});require(bool(fallback));
        require(ComputeExecutor::statistics().dispatches>before);
        require(std::abs(double(fallback->front()-observed->front()))<.005);
    }
    std::cout<<"observable contraction checks passed\n";
}catch(const GpuUnavailable& e){std::cerr<<e.what()<<'\n';return 77;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
