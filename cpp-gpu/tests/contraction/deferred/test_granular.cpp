#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/deferred/back/layer_plan.hpp"
#include "carrier/contraction/deferred/middle/lifting/factor_network_compiler.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/dynamics/deferred/front/factor_network_session.hpp"
#include <atomic>
#include <future>
#include <complex>
#include <iostream>
#include <source_location>
using namespace carrier;
namespace {
std::atomic<unsigned> checks = 0;
void check(bool x, std::source_location where = std::source_location::current()) {
    ++checks;
    if (!x)
        throw std::runtime_error("granular check failed at line " + std::to_string(where.line()));
}
void near(Number a, Number b) {
    auto d = (a - b).complex();
    auto z = b.complex();
    check(abs(d.real) + abs(d.imag) < Real(0.00002) * (1 + abs(z.real) + abs(z.imag)));
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    check(caught);
}
AdaptiveFactor combine(const FactorNetworkResult &result) {
    AdaptiveFactor a(Factor{{}, {{0, 1}}});
    for (const auto &f : result.materialized())
        a = a.multiplied(f);
    return a;
}
} // namespace
int main() {
    try {
        // Two gate layers, with complex interference across the open boundary.
        auto layer_circuit = QuantumCircuit(3)
                                 .appended(Gate::h(0))
                                 .appended(Gate::h(1))
                                 .appended(Gate::cx(0, 2))
                                 .appended(Gate::phase(1, Real(0.37)));
        // Isolate the layer planner from optional regional gate contraction.
        const auto layer_policy=optimization::Policy{}.with("0076",false);
        LayerPlan layers(FactorGraph::ket_open(layer_circuit,layer_policy));
        LayerPlan partial(FactorGraph::ket_open(layer_circuit,layer_policy), 4, true);
        check(partial.statistics().compiled_carriers == 2);
        check(layers.statistics().layers == 2);
        check(layers.cached_carriers() == layers.statistics().layers);
        check(layers.cached_message(0).report.cache_hits == 1);
        for (Integer key = 0; key < 8; ++key) {
            auto prepared = FactorContraction(layers.graph())
                                .with_observations(layers.graph().observations({Predicate::subcube(7, key)}))
                                .contracted()
                                .result();
            auto expected = FactorContraction(FactorGraph::ket(layer_circuit, key)).contracted().result();
            near(prepared, expected);
            near(FactorContraction(partial.graph())
                     .with_observations(partial.graph().observations({Predicate::subcube(7, key)}))
                     .contracted()
                     .result(),
                 expected);
            LayerPlan pinned(FactorGraph::ket(layer_circuit, key));
            near(FactorContraction(pinned.graph()).contracted().result(), expected);
        }
        auto cached = std::async(std::launch::async, [&] { return layers.cached_message(0); });
        check(layers.cached_message(0).report.cache_hits == 1);
        check(cached.get().report.cache_hits == 1);
        for (std::size_t depth :
             {std::size_t(0), std::size_t(1), std::size_t(9), std::size_t(10), std::size_t(11)}) {
            auto staged = Carrier::quantum(3).session();
            auto flat = QuantumCircuit(3);
            for (std::size_t d = 0; d < depth; ++d) {
                if (d % 3 != 1) {
                    staged.gate(Gate::h(0)).gate(Gate::cx(0, 2));
                    flat = flat.appended(Gate::h(0)).appended(Gate::cx(0, 2));
                }
                staged.end_layer();
            }
            auto snapshot = staged.compile();
            check(snapshot.circuit().input_layer_count() == depth);
            const auto stats = snapshot.layer_statistics();
            check(stats.layers == depth);
            check(stats.carriers == depth);
            check(stats.compiled_carriers == depth);
            for (Integer key = 0; key < 8; ++key)
                near(snapshot.amplitude(key),
                     FactorContraction(FactorGraph::ket(flat, key)).contracted().result());
            auto fork = snapshot.session();
            fork.end_layer();
            auto next = fork.compile();
            check(next.layer_statistics().carriers == depth + 1);
            check(snapshot.layer_statistics().carriers == depth);
        }

        // Public-API regression: compile succeeds, then lazy layer preparation
        // used to reject a DD produced by required mixed Factor/Walsh arithmetic.
        struct Rotation { const char* name; unsigned a, b; double angle; };
        const Rotation rotations[] = {
            {"rxx",1,2,-1.2694691731943886}, {"ryy",1,2,-1.2694691731943886},
            {"rz",3,3,1.686506132986218}, {"rzz",0,1,-1.0924930263015646},
            {"rzz",1,2,0.040710564960544815}, {"ryy",0,1,-1.8381882778775887},
            {"rxx",1,2,0.8523986277208269}, {"ryy",1,2,0.8523986277208269}
        };
        // Independent dense Pauli rotations; no engine gate matrices or phase alignment.
        std::vector<std::complex<double>> oracle(16); oracle[0]=1;
        for (const auto& op : rotations) {
            const std::string name=op.name;
            const auto previous=oracle;
            const unsigned mask=(1u<<op.a) | (1u<<op.b);
            for(unsigned k=0;k<16;++k) {
                const bool odd=bool(k&(1u<<op.a)) != bool(k&(1u<<op.b));
                if(name=="rz" || name=="rzz") {
                    const bool negative=name=="rz"?bool(k&(1u<<op.a)):odd;
                    oracle[k]=previous[k]*std::exp(std::complex<double>(0,-op.angle/2*(negative?-1:1)));
                } else {
                    const double sign=name=="ryy" && !odd?-1:1;
                    oracle[k]=std::cos(op.angle/2)*previous[k]
                        -std::complex<double>(0,sign*std::sin(op.angle/2))*previous[k^mask];
                }
            }
        }
        for (const auto& policy : {optimization::Policy{}, optimization::Policy{}.with("0140",false),
                                  optimization::Policy{}.with("0050",false), optimization::Policy{}.with("0049",false)}) {
            for (bool marked : {true,false}) {
                auto session=Carrier::quantum(4).with_optimizations(policy).session();
                for(const auto& op:rotations) {
                    std::vector<Integer> qs{op.a}; if(std::string(op.name)!="rz")qs.push_back(op.b);
                    session.gate(op.name,qs,{Real(op.angle)});
                }
                if(marked)session.end_layer();
                const auto state=session.compile();
                std::vector<Integer> keys;for(unsigned k=0;k<16;++k)keys.emplace_back(k);
                const auto batch=state.amplitudes(keys);
                std::vector<std::future<std::vector<Number>>> concurrent;
                if(marked)for(unsigned worker=0;worker<4;++worker)
                    concurrent.push_back(std::async(std::launch::async,[&]{return state.amplitudes(keys);}));
                for(auto& task:concurrent) {
                    const auto values=task.get();
                    for(unsigned k=0;k<16;++k)near(values[k],batch[k]);
                }
                double norm=0;
                for(unsigned k=0;k<16;++k) {
                    const Number expected(Complex{Real(oracle[k].real()),Real(oracle[k].imag())});
                    near(batch[k],expected);near(state.amplitude(k),expected);
                    const auto value=batch[k].complex();
                    const double re=static_cast<double>(value.real),im=static_cast<double>(value.imag);
                    norm+=re*re+im*im;
                }
                check(std::abs(norm-1)<0.00005);
                if(marked)for(bool defer:{true,false}) {
                    LayerPlan prepared(FactorGraph::ket_open(state.circuit().layer_source(),policy),
                                       LayerPlan::unlimited_scope,defer,policy);
                    for(unsigned k=0;k<16;++k) {
                        const auto value=FactorContraction(prepared.graph())
                            .with_observations(prepared.graph().observations({Predicate::subcube(15,k)}))
                            .contracted().result();
                        near(value,Number(Complex{Real(oracle[k].real()),Real(oracle[k].imag())}));
                    }
                    check(prepared.statistics().layers>0);
                }
            }
        }
        Factor wide;
        for (unsigned i = 0; i < 17; ++i)
            wide.variables.emplace_back(i);
        wide.spectrum = std::map<Integer, Number>{{0, Number(Real(1) / Real(131072))}};
        FactorNetworkOptions wide_options;
        wide_options.workspace_bytes = 512 * 1024 * 1024;
        auto wide_session = FactorNetwork({AdaptiveFactor(wide)}).session(wide_options);
        auto wide_result = wide_session.compile(LayerPlan::unlimited_scope);
        near(wide_result.amplitude(), 1);
        check(wide_result.report.leaf_work > 65536);
        FactorNetworkOptions on;
        on.mode = FactorNetworkMode::enabled;
        on.force_conditioning = true;
        on.min_work = 1;
        on.max_depth = 3;
        // Open-boundary chain: each region returns a two-entry message, without fixing separator bits.
        FactorNetworkOptions open;
        open.mode = FactorNetworkMode::enabled;
        open.target_factors = 4;
        open.max_depth = 6;
        std::vector<AdaptiveFactor> chain;
        for (unsigned i = 0; i < 24; ++i)
            chain.emplace_back(Factor{{Integer(i), Integer(i + 1)},
                                      {{0, Real(0.75)}, {1, Real(0.25)}, {2, Real(0.25)}, {3, Real(0.75)}}});
        auto message = FactorNetwork(chain, {Integer(24)}).session(open).compile();
        auto message_value = combine(message);
        near(message_value.at(0), 1);
        near(message_value.at(1), 1);
        check(message.report.regions > 0);
        check(message.report.max_boundary <= 2);
        check(message.report.splits == message.report.regions);
        check(message.report.message_units > 0);
        const Integer high = Integer(1) << 80;
        FactorNetwork source({AdaptiveFactor(Factor{{0, high}, {{0, 1}, {1, -1}, {2, 2}, {3, 3}}})}, {high});
        auto partial_session = source.session();
        near(combine(partial_session.compile(2)).at(1), 5);
        check(partial_session.compile(2).report.cache_hits == 1);
        partial_session.condition(0, false);
        near(combine(partial_session.compile(2)).at(1), 2);
        partial_session.rollback();
        near(combine(partial_session.compile(2)).at(1), 5);
        auto session = source.session(on);
        auto result = session.compile();
        auto tensor = combine(result);
        check(tensor.variables() == std::vector<Integer>{high});
        near(tensor.at(0), 0);
        near(tensor.at(1), 5);
        check(result.report.splits > 0);
        check(result.report.carriers >= 3);
        rejects([&] { result.amplitude(); });
        check(session.compile().report.cache_hits == 1);
        auto low = session.fork();
        low.condition(0, false);
        auto upper = session.fork();
        upper.condition(0, true);
        near(combine(low.compile()).at(1), 2);
        near(combine(upper.compile()).at(1), 3);
        near(combine(session.compile()).at(1), 5);
        near(combine(low.rollback().compile()).at(1), 5);
        rejects([&] { session.condition(high, true); });
        rejects([&] { session.condition(99, true); });
        auto async = std::async(std::launch::async, [&] { return session.compile(); });
        near(combine(session.compile()).at(1), 5);
        near(combine(async.get()).at(1), 5);
        for (unsigned trial = 0; trial < 12; ++trial) {
            Factor f{{0, 1, 2, 3, 4, 5}, {}};
            Number expected = 0;
            for (unsigned k = 0; k < 64; ++k) {
                Number z =
                    Complex{Real(int((k + trial) % 11) - 5) / 8, Real(int((3 * k + trial) % 7) - 3) / 16};
                f.entries.emplace(k, z);
                expected = expected + z;
            }
            FactorNetwork c({AdaptiveFactor(f)});
            auto split = c.session(on).compile();
            near(split.amplitude(), expected);
            check(split.report.splits > 0);
            auto off = on;
            off.mode = FactorNetworkMode::disabled;
            near(c.session(off).compile().amplitude(), expected);
        }
        Factor identical{{0, 1, 2, 3, 4, 5, 6, 7}, {}};
        for (unsigned k = 0; k < 256; ++k)
            identical.entries.emplace(k, Real(0.5));
        auto automatic = on;
        automatic.mode = FactorNetworkMode::automatic;
        auto shared = FactorNetwork({AdaptiveFactor(identical)}).session(automatic).compile();
        near(shared.amplitude(), 128);
        check(shared.report.shared_children > 0);
        check(shared.report.walsh_factors + shared.report.dd_factors > 0);
        Factor pruned = identical;
        for (unsigned k = 1; k < 256; k += 2)
            pruned.entries.erase(k);
        auto pruned_result = FactorNetwork({AdaptiveFactor(pruned)}).session(on).compile();
        near(pruned_result.amplitude(), 64);
        check(pruned_result.report.zero_children > 0);
        auto attempt = FactorNetworkCompiler::attempt({AdaptiveFactor(pruned)}, {}, automatic, {});
        check(bool(attempt));
        near(attempt->amplitude(), 64);
        auto tiny = on;
        tiny.workspace_bytes = 8;
        rejects([&] { FactorNetwork({AdaptiveFactor(identical)}).session(tiny).compile(); });
        auto too_deep = on;
        too_deep.max_depth = 99;
        rejects([&] { source.session(too_deep).compile(); });
        // Cancellation must happen before squaring child amplitudes.
        Factor interference{{0, 1, 2, 3, 4, 5}, {}};
        for (unsigned k = 0; k < 64; ++k)
            interference.entries.emplace(k, Real(k & 1 ? -0.5 : 0.5));
        auto cancelled = FactorNetwork({AdaptiveFactor(interference)}).session(on).compile();
        check(cancelled.amplitude().is_zero());
        auto q = Carrier::quantum(2).session();
        q.gate("h", {0}).gate("cx", {0, 1});
        auto quantum = q.compile();
        for (Integer k = 0; k < 4; ++k)
            near(quantum.factor_network(k).session(on).compile().amplitude(), quantum.amplitude(k));
        rejects([&] { quantum.factor_network(4); });
#if __has_include("carrier/common/numeric/float_lanes.hpp")
        // Each child is below float32's smallest subnormal; their coherent sum is not.
        // Keeping mantissa/exponent until the parent is therefore observable.
        std::vector<AdaptiveFactor> underflow;
        underflow.emplace_back(Factor{{0, 1, 2},
                                      {{0, Real(1)},
                                       {1, Real(1)},
                                       {2, Real(1)},
                                       {3, Real(1)},
                                       {4, Real(1)},
                                       {5, Real(1)},
                                       {6, Real(1)},
                                       {7, Real(1)}}});
        for (unsigned i = 0; i < 3; ++i)
            underflow.emplace_back(Factor{{}, {{0, Real(0.0000000000000005)}}});
        auto scaled = FactorNetwork(underflow).session(on, RepresentationPolicy{false, false, 0, 4}).compile();
        check(scaled.amplitude().complex().real > 0);
        check(scaled.exponent < 0);
#endif
        std::cout << checks << " granular checks passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
