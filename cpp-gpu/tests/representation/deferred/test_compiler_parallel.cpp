#include "carrier/representation/deferred/middle/decision_diagram.hpp"
#include "carrier/representation/deferred/middle/tensor_train.hpp"
#include "carrier/common/execution/ordered_trials.hpp"
#include "carrier/common/circuit/registry.hpp"
#include "carrier/contraction/deferred/middle/lowering/component_algebra.hpp"
#include "structure_test_support.hpp"
#include <atomic>
#include <chrono>
#include <thread>

void same_graph(const SliceGraph& a,const SliceGraph& b) {
    check(a.boundary()==b.boundary());check(a.nodes().size()==b.nodes().size());
    for(std::size_t i=0;i<a.nodes().size();++i) {
        const auto& x=a.nodes()[i];const auto& y=b.nodes()[i];
        check(x.id==y.id);check(x.after==y.after);check(x.slice.boundary()==y.slice.boundary());
        check(x.slice.payload().index()==y.slice.payload().index());
        check(x.slice.origin().family==y.slice.origin().family);
        check(x.slice.origin().operations==y.slice.origin().operations);
        check(x.slice.origin().layer==y.slice.origin().layer);
        check(local_slice_matrix(x.slice,65536)==local_slice_matrix(y.slice,65536));
    }
}
int main(){try {
    const auto serial=optimization::Policy{}.with("0044",false);
    // Exercise deep DD construction, compaction and import on pool workers.
    const Integer deep_key = (Integer(1) << 1499) | 1;
    const auto deep_train = TensorTrain::basis(1500, deep_key);
    Parallel::for_each(2, 1, [&](std::size_t i) {
        const auto policy = optimization::Policy{}.with("0019", i == 0);
        const auto diagram = DecisionDiagram::from_train(deep_train, 262144, policy);
        const auto summed = diagram.summed(1499);
        check(diagram.at(deep_key) == Number(1));
        check(diagram.at(1) == Number(0));
        check(summed.at(1) == Number(1));
        check(summed.at(0) == Number(0));
    });
    // Real simultaneous work and deterministic consumption, including late failure.
    std::atomic<unsigned> active{0},peak{0};std::vector<std::size_t> visited;
    ordered_trials(8,compile_parallel_width({},true),{},[&](std::size_t i){
        auto now=++active;auto previous=peak.load();while(previous<now && !peak.compare_exchange_weak(previous,now)){}
        // Hold each trial until another one overlaps it (bounded), so the check
        // observes real simultaneity rather than how fast pool threads wake up.
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
        while(Parallel::concurrency()>1 && peak<2 && std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
        --active;
        if(i==3)throw std::runtime_error("speculative failure");return i;
    },[&](std::size_t i,auto take){check(take()==i);visited.push_back(i);return i==2;});
    check(visited==std::vector<std::size_t>({0,1,2}));
    if(Parallel::concurrency()>1)check(peak>1);
    bool failed=false;
    try {ordered_trials(4,4,{},[](std::size_t i){if(i==1)throw std::runtime_error("ordered error");return i;},[](std::size_t,auto take){take();return false;});}
    catch(const std::runtime_error& e){failed=std::string(e.what())=="ordered error";}check(failed);
    check(compile_parallel_width(serial,true)==1);
    {CompilerParallelScope scope(true);check(compile_parallel_width({},true)==1);}
    std::vector<QuantumOperation> ops;std::vector<std::size_t> ends;
    for(unsigned layer=0;layer<8;++layer) {
        for(unsigned k=0;k<4;++k){
            ops.emplace_back(GateLibrary::make("ry",{Integer(layer%3)},{Real(0.11)}));
            ops.emplace_back(Gate::cx(layer%3,(layer+1)%3));
            ops.push_back(GateLibrary::deferred("rz",{Integer((layer+1)%3)},{Real(0.07)}));
            ops.emplace_back(GateLibrary::make("rx",{Integer((layer+2)%3)},{Real(0.19)}));
        }
        ends.push_back(ops.size());
    }
    const auto circuit=QuantumCircuit(3).with_operations(ops).with_layer_ends(ends);
    auto front=CircuitSliceFront::prepare(circuit);auto serial_front=CircuitSliceFront::prepare(circuit,serial);
    same_graph(front.graph,serial_front.graph);
    SliceOptimizer parallel(front.graph),baseline(serial_front.graph),resumed(front.graph);
    auto p=parallel.resume({10000,65536}),s=baseline.resume({10000,65536});
    check(p.complete && s.complete);check(p.attempts==s.attempts);check(p.replacements==s.replacements);
    check(parallel.rounds()==baseline.rounds());same_graph(parallel.graph(),baseline.graph());
    check(resumed.resume({0,65536}).attempts==0);
    check(resumed.resume({100,65536},[]{return true;}).cancelled);
    std::size_t attempts=0;while(!resumed.complete()){auto step=resumed.resume({1,65536});attempts+=step.attempts;check(attempts<10000);}
    check(attempts==p.attempts);same_graph(parallel.graph(),resumed.graph());
    // Independent reference multiplication validates the full open circuit.
    const auto expected=local_slice_matrix(CarrierSlice::operations(boundary(3),ops),65536);
    const auto actual=local_slice_matrix(CarrierSlice::composite(parallel.graph()),65536);
    check(actual.size()==expected.size());for(std::size_t i=0;i<actual.size();++i)near(actual[i],expected[i]);
    SliceOptimizer limited(front.graph);check(!limited.resume({10000,0}).complete);
    check(limited.resume({10000,0}).attempts==0);check(limited.resume({10000,65536}).complete);
    same_graph(parallel.graph(),limited.graph());
    // A two-node merge invalidates positional speculative results.
    auto tensor_chain=[&](optimization::Policy policy) {
        SliceBoundary outer;outer.inputs.push_back({0,0});outer.outputs.push_back({8,0});
        std::vector<SliceNode> nodes;
        const auto matrix=GateLibrary::make("ry",{0},{Real(0.17)}).matrix();
        for(unsigned i=0;i<8;++i){
            SliceBoundary b;b.inputs.push_back({Integer(i),0});b.outputs.push_back({Integer(i+1),0});
            Factor f{{Integer(i),Integer(i+1)},{}};
            for(unsigned x=0;x<2;++x)for(unsigned y=0;y<2;++y)f.entries.emplace(Integer(x|(y<<1)),matrix[y*2+x]);
            nodes.push_back({Integer(i),CarrierSlice::tensor(b,std::move(f),{policy}),i?std::vector<Integer>{Integer(i-1)}:std::vector<Integer>{}});
        }
        return SliceGraph(outer,std::move(nodes),{policy});
    };
    auto original_chain=tensor_chain({});SliceOptimizer chain(original_chain),serial_chain(tensor_chain(serial));
    check(chain.resume({10000,65536}).complete);check(serial_chain.resume({10000,65536}).complete);
    check(chain.graph().nodes().size()<original_chain.nodes().size());same_graph(chain.graph(),serial_chain.graph());
    auto before_chain=local_slice_matrix(CarrierSlice::composite(original_chain),65536);
    auto after_chain=local_slice_matrix(CarrierSlice::composite(chain.graph()),65536);
    for(std::size_t i=0;i<before_chain.size();++i)near(before_chain[i],after_chain[i]);
    SliceOptimizer interrupted(front.graph);unsigned polls=0;
    auto interrupted_progress=interrupted.resume({10000,65536},[&]{return ++polls>3;});
    check(interrupted_progress.cancelled && interrupted_progress.attempts==3);
    check(interrupted.resume({10000,65536}).complete);same_graph(parallel.graph(),interrupted.graph());
    // Large competing rules: selected rule/family/scanned prefix stay identical.
    std::vector<QuantumOperation> large;
    for(unsigned i=0;i<180;++i){large.emplace_back(GateLibrary::make("ry",{0},{Real(0.13)}));large.emplace_back(Gate::cx(0,1));large.push_back(GateLibrary::deferred("rz",{1},{Real(0.09)}));}
    std::size_t a=0,b=0;auto ca=circuit::Registry::recognize(large,2,{},&a),cb=circuit::Registry::recognize(large,2,serial,&b);
    check(bool(ca)==bool(cb));check(a==b);if(ca){check(ca->family==cb->family);check(ca->wires==cb->wires);check(ca->selected==cb->selected);}
    auto ra=circuit::Registry::rewrite(CarrierSlice::operations(boundary(2),large),65536);
    auto rb=circuit::Registry::rewrite(CarrierSlice::operations(boundary(2),large,{serial}),65536);
    check(ra.rule==rb.rule);check(ra.outcome==rb.outcome);check(ra.replacement && rb.replacement);
    check(local_slice_matrix(*ra.replacement,65536)==local_slice_matrix(*rb.replacement,65536));
    // Independent components retain deterministic factor ordering and entries.
    std::vector<QuantumOperation> disjoint;
    for(unsigned k=0;k<16;++k)for(unsigned q=0;q<6;++q)disjoint.emplace_back(GateLibrary::make("ry",{Integer(q)},{Real(0.03*(q+1))}));
    auto x=lower_component_algebra(CarrierSlice::operations(boundary(6),disjoint),65536);
    auto y=lower_component_algebra(CarrierSlice::operations(boundary(6),disjoint,{serial}),65536);
    check(x.replacement && y.replacement);
    const auto& xf=std::get<FactorizedSlicePayload>(x.replacement->payload()).factors;
    const auto& yf=std::get<FactorizedSlicePayload>(y.replacement->payload()).factors;
    check(xf.size()==yf.size());for(std::size_t i=0;i<xf.size();++i){check(xf[i].variables==yf[i].variables);check(xf[i].entries==yf[i].entries);}
    std::cout<<"parallel compiler: ordered exceptions, real concurrency, serial equivalence, layers, resume and budgets passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
