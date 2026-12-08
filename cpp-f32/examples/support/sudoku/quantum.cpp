#include "quantum.hpp"
#include "carrier/common/execution/parallel.hpp"
#ifdef CARRIER_SUDOKU_WEBGPU
#include "carrier/common/execution/compute_backend.hpp"
#endif
#include <numeric>
namespace carrier::demo::sudoku {
namespace {
void report(const Progress &p, const std::string &label, std::size_t completed = 0, std::size_t total = 0) {
    if (p)
        p(label, completed, total);
}
TensorTrain initial_state(const CostCircuit &c, bool relative, const Progress &progress) {
    std::vector<TensorTrain::Core> cores;
    std::size_t next = 0, occupied = 0;
    double log_count = 0;
    auto ordered = c.domains;
    std::sort(ordered.begin(), ordered.end(),
              [](const auto &a, const auto &b) { return a.offset < b.offset; });
    for (const auto &d : ordered) {
        if (d.offset < next || d.offset > c.n || d.bits > c.n - d.offset)
            throw std::invalid_argument("overlapping or out-of-range QAOA domains");
        while (next < d.offset) {
            cores.emplace_back(TensorTrain::DenseCore{1, 1, {1, 1}});
            ++next;
        }
        Factor factor;
        for (std::size_t q = 0; q < d.bits; ++q)
            factor.variables.emplace_back(q);
        for (std::size_t k = 0; k < d.values; ++k)
            factor.entries.emplace(Integer(k), Number(1));
        auto local = TensorTrain::from_diagram(DecisionDiagram::from_sparse(factor));
        cores.insert(cores.end(), local.cores().begin(), local.cores().end());
        next += d.bits;
        occupied += d.bits;
        log_count += std::log2(double(d.values));
        report(progress, "prepare compact domain state", cores.size(), c.n);
    }
    while (next < c.n) {
        cores.emplace_back(TensorTrain::DenseCore{1, 1, {1, 1}});
        ++next;
    }
    log_count += double(c.n - occupied);
    if (!relative && !cores.empty()) {
        const Real amplitude = Real(std::exp2(-0.5 * log_count));
        if (amplitude == 0)
            throw ResourceLimit("normalized domain amplitude underflows; use shot sampling");
        std::visit(
            [&](auto &core) {
                if constexpr (requires { core.values; })
                    for (auto &v : core.values)
                        v = v * Number(amplitude);
                else
                    for (auto &v : core.weights)
                        v = v * Number(amplitude);
            },
            cores[0]);
    }
    return TensorTrain(std::move(cores));
}
} // namespace
Domain::Domain(std::size_t offset, std::size_t bits, std::size_t values)
    : offset(offset), bits(bits), values(values) {
    if (bits > 8 || !values || values > (std::size_t(1) << bits) || offset > unlimited - bits)
        throw std::invalid_argument("invalid compact domain (1..=256 values, at most 8 bits)");
    if (!restricted())
        return;
    for (std::size_t target = bits; target-- > 0;) {
        const auto prefixes = std::size_t(1) << (bits - target - 1), half = std::size_t(1) << target;
        std::vector<double> angles(prefixes);
        for (std::size_t p = 0; p < prefixes; ++p) {
            auto start = p * 2 * half;
            auto zero = values > start ? std::min(values - start, half) : 0;
            auto one = values > start + half ? std::min(values - start - half, half) : 0;
            angles[p] = zero + one ? 2 * std::atan2(std::sqrt(double(one)), std::sqrt(double(zero))) : 0;
        }
        for (std::size_t width = 1; width < prefixes; width *= 2)
            for (std::size_t start = 0; start < prefixes; start += 2 * width)
                for (std::size_t i = 0; i < width; ++i) {
                    auto a = angles[start + i], b = angles[start + i + width];
                    angles[start + i] = a + b;
                    angles[start + i + width] = a - b;
                }
        for (std::size_t mask = 0; mask < prefixes; ++mask)
            if (angles[mask] != 0) {
                Board controls;
                for (std::size_t bit = 0; bit < bits - target - 1; ++bit)
                    if ((mask >> bit) & 1)
                        controls.push_back(offset + target + 1 + bit);
                rotations.push_back({offset + target, std::move(controls), angles[mask] / double(prefixes)});
            }
    }
}
void Domain::prepare(CarrierSession &s, bool inverse) const {
    auto apply = [&](const Rotation &r) {
        for (auto q : r.controls)
            s.gate("cx", {Integer(q), Integer(r.target)});
        s.gate("ry", {Integer(r.target)}, {Real(inverse ? -r.angle : r.angle)});
        for (auto q = r.controls.rbegin(); q != r.controls.rend(); ++q)
            s.gate("cx", {Integer(*q), Integer(r.target)});
    };
    if (inverse)
        for (auto r = rotations.rbegin(); r != rotations.rend(); ++r)
            apply(*r);
    else
        for (const auto &r : rotations)
            apply(r);
}
void Domain::mix(CarrierSession &s, double beta) const {
    prepare(s, true);
    const auto dimension = std::size_t(1) << bits;
    const double phase = -2 * beta / double(dimension);
    s.gate("gphase", {}, {Real(phase)});
    for (std::size_t mask = 1; mask < dimension; ++mask) {
        const auto pivot = std::countr_zero(mask);
        Board controls;
        for (std::size_t bit = pivot + 1; bit < bits; ++bit)
            if ((mask >> bit) & 1) {
                controls.push_back(bit);
                s.gate("cx", {Integer(offset + bit), Integer(offset + pivot)});
            }
        s.gate("rz", {Integer(offset + pivot)}, {Real(-2 * phase)});
        for (auto bit = controls.rbegin(); bit != controls.rend(); ++bit)
            s.gate("cx", {Integer(offset + *bit), Integer(offset + pivot)});
    }
    prepare(s, false);
}
CostCircuit CostCircuit::sparse(const Encoding &e, const Progress &progress) {
    CostCircuit c;
    c.n = e.qubits;
    std::vector<const Choice *> choices(e.base.size());
    for (const auto &d : e.choices) {
        choices[d.cell] = &d;
        c.domains.emplace_back(d.offset, d.bits, d.values.size());
    }
    auto indicator = [&](std::size_t cell, std::size_t value) {
        std::vector<std::pair<Integer, Real>> out;
        if (auto d = choices[cell]) {
            auto it = std::find(d->values.begin(), d->values.end(), value);
            if (it == d->values.end())
                return out;
            auto code = std::size_t(it - d->values.begin()), count = std::size_t(1) << d->bits;
            for (std::size_t mask = 0; mask < count; ++mask)
                out.emplace_back(Integer(mask) << d->offset,
                                 (std::popcount(mask & code) % 2 ? -1.0f : 1.0f) / Real(count));
        } else if (e.base[cell] == value)
            out.emplace_back(Integer(0), 1.0f);
        return out;
    };
    auto add = [&](const Integer &mask, Real value) { c.terms[mask] += value; };
    const auto n = e.shape.n;
    const Real penalty = Real(6 * n * n * (n - 1) + 4);
    for (const auto &d : e.choices)
        if (d.values.size() != (std::size_t(1) << d.bits)) {
            add(0, penalty);
            for (auto v : d.values)
                for (auto [mask, x] : indicator(d.cell, v))
                    add(mask, -penalty * x);
        }
    for (std::size_t a = 0; a < e.base.size(); ++a) {
        report(progress, "Building pair constraints", a, e.base.size());
        for (std::size_t b = 0; b < a; ++b) {
            if (!e.shape.peers(a, b))
                continue;
            if (!choices[a] && !choices[b] && (!e.base[a] || e.base[a] != e.base[b]))
                continue;
            const Real weight = 4.0f * Real((a / n == b / n) + (a % n == b % n) +
                                            (a / n / e.shape.rows == b / n / e.shape.rows &&
                                             a % n / e.shape.cols == b % n / e.shape.cols));
            for (std::size_t v = 1; v <= n; ++v) {
                auto left = indicator(a, v);
                if (left.empty())
                    continue;
                auto right = indicator(b, v);
                for (const auto &[ma, ca] : left)
                    for (const auto &[mb, cb] : right)
                        add(Integer(ma ^ mb), weight * ca * cb);
            }
        }
    }
    std::erase_if(c.terms, [](const auto &p) { return p.second == 0; });
    return c;
}
Real CostCircuit::uniform_energy() const {
    Real result = 0;
    for (const auto &[mask, coefficient] : terms) {
        Integer remaining = mask;
        Real mean = 1;
        for (const auto &d : domains) {
            auto local = ((mask >> d.offset) & ((Integer(1) << d.bits) - 1)).convert_to<std::size_t>();
            if (!local)
                continue;
            remaining ^= Integer(local) << d.offset;
            int sum = 0;
            for (std::size_t code = 0; code < d.values; ++code)
                sum += std::popcount(code & local) % 2 ? -1 : 1;
            mean *= Real(sum) / Real(d.values);
            if (mean == 0)
                break;
        }
        if (remaining == 0)
            result += coefficient * mean;
    }
    return result;
}
Carrier CostCircuit::prepare(const Angles &angles, bool relative, const Progress &progress) const {
    for (auto a : angles)
        for (auto v : a)
            if (!std::isfinite(v))
                throw std::invalid_argument("nonfinite QAOA angle");
    report(progress, "initialize QAOA state");
    auto session = Carrier::quantum(initial_state(*this, relative, progress)).session();
    std::vector<bool> restricted(n);
    for (const auto &d : domains)
        if (d.restricted())
            for (std::size_t q = d.offset; q < d.offset + d.bits; ++q)
                restricted[q] = true;
    for (auto [gamma, beta] : angles) {
        if (gamma != 0) {
            std::map<Integer, Real> phases;
            for (const auto &[mask, c] : terms)
                phases.emplace(mask, -gamma * c);
            report(progress, "build cost phases", 0, phases.size());
            session.walsh_phase(std::move(phases));
        }
        if (beta != 0) {
            for (std::size_t q = 0; q < n; ++q)
                if (!restricted[q])
                    session.gate("rx", {Integer(q)}, {2 * beta});
            for (const auto &d : domains)
                if (d.restricted()) {
                    report(progress, "mix valid cell codes", d.offset, n);
                    d.mix(session, double(beta));
                }
        }
    }
    report(progress, "compile QAOA circuit");
    return session.compile();
}
ShotSampler::ShotSampler(const CostCircuit &c, const Angles &angles, SamplingBackend backend,
                         std::size_t max_nodes, const Progress &progress)
    : n_(c.n), cache_limit_(max_nodes ? max_nodes : unlimited) {
    try {
        const auto state = c.prepare(angles, true, progress);
        const auto &circuit = state.circuit();
        auto dd = DecisionDiagram::from_train(*circuit.initial_state(), cache_limit_);
        for (std::size_t i = 0; i < circuit.operations().size(); ++i) {
            report(progress, "Compiling sampling DD", i, circuit.operations().size());
            const auto &op = circuit.operations()[i];
            if (auto gate = std::get_if<Gate>(&op))
                dd = dd.acted(*gate, cache_limit_);
            else if (auto phase = std::get_if<PhasePolynomial>(&op)) {
                for (const auto &[mask, z] : phase->trigonometric_terms()) {
                    std::map<Integer, Number> values;
                    if (mask == 0)
                        values.emplace(0, Number(z));
                    else {
                        values.emplace(0, Number(z.real));
                        values.emplace(mask, Number(Complex{0, z.imag}));
                    }
                    dd = dd.multiplied(DecisionDiagram::from_walsh(
                                           WalshSpectrum(dd.variables(), std::move(values)), cache_limit_),
                                       cache_limit_);
                }
            } else if (auto diagonal = std::get_if<WalshDiagonal>(&op))
                dd = dd.multiplied(DecisionDiagram::from_walsh(
                                       WalshSpectrum(dd.variables(), diagonal->coefficients), cache_limit_),
                                   cache_limit_);
            else
                throw std::logic_error("unexpected filter in Sudoku QAOA");
            if (dd.nodes() > cache_limit_)
                throw ConversionLimit();
        }
        nodes_ = dd.nodes();
        dd = dd.rescaled();
        if (backend == SamplingBackend::walsh) {
            walsh_ = std::make_shared<WalshBranch>();
            const auto spectrum = dd.walsh(cache_limit_);
            for (const auto &[mask, z] : spectrum.coefficients())
                walsh_->modes.emplace(mask, z.complex());
            retained_ = walsh_->modes.size();
        } else {
            // Keep product-domain boundaries when compilation leaves no gates.
            // A global DD-to-train conversion can merge those boundaries.
            if (circuit.operations().empty())
                table_ = DecisionSamplingTable::from_train(*circuit.initial_state());
            else
                table_ = DecisionSamplingTable::from_train(TensorTrain::from_diagram(dd));
            if (!table_)
                dag_ = DecisionSamplingDag::compile(dd, std::min<std::size_t>(cache_limit_, 65536), state.optimizations());
        }
        report(progress, "Sampler ready", nodes_, nodes_);
    } catch (const ConversionLimit &) {
        throw ResourceLimit("DD/Walsh work node budget exceeded");
    }
}
std::array<std::shared_ptr<ShotSampler::WalshBranch>, 2> ShotSampler::split_eager(WalshBranch &branch,
                                                                                  std::size_t bit) {
    if (branch.ready && branch.child[0])
        return branch.child;
    std::map<Integer, std::array<Complex, 2>> pairs;
    const Integer flag = Integer(1) << bit;
    for (const auto &[mask, z] : branch.modes) {
        Integer low = mask & ~flag;
        pairs[low][boost::multiprecision::bit_test(mask, bit)] = z;
    }
    std::array<std::shared_ptr<WalshBranch>, 2> children{std::make_shared<WalshBranch>(),
                                                         std::make_shared<WalshBranch>()};
    double mass[2]{};
    for (const auto &[mask, z] : pairs)
        for (unsigned b = 0; b < 2; ++b) {
            const Real sign = b ? -1.0f : 1.0f;
            Complex v{z[0].real + sign * z[1].real, z[0].imag + sign * z[1].imag};
            mass[b] += double(v.real) * v.real + double(v.imag) * v.imag;
            if (v.real != 0 || v.imag != 0)
                children[b]->modes.emplace_hint(children[b]->modes.end(), mask, v);
        }
    if (!(mass[0] + mass[1] > 0))
        throw std::runtime_error("zero Walsh sampling state");
    branch.low = Real(mass[0] / (mass[0] + mass[1]));
    branch.ready = true;
    for (auto &child : children) {
        Real scale = 0;
        for (const auto &[mask, z] : child->modes) {
            (void)mask;
            scale = std::max({scale, std::abs(z.real), std::abs(z.imag)});
        }
        if (scale > 0)
            for (auto &[mask, z] : child->modes) {
                (void)mask;
                z.real /= scale;
                z.imag /= scale;
            }
    }
    const auto count = children[0]->modes.size() + children[1]->modes.size();
    if (count <= cache_limit_ - std::min(cache_limit_, retained_)) {
        retained_ += count;
        branch.child = children;
    }
    return children;
}
std::pair<bool, std::shared_ptr<ShotSampler::WalshBranch>> ShotSampler::choose(WalshBranch &branch,
                                                                               std::size_t bit, Real draw) {
    if (branch.ready) {
        const bool high = draw >= branch.low;
        if (branch.child[high])
            return {high, branch.child[high]};
    }
    if (branch.modes.size() <= 4096) {
        const auto children = split_eager(branch, bit);
        const bool high = draw >= branch.low;
        return {high, children[high]};
    }
    std::vector<WalshPair> local_pairs;
    std::vector<double> local_suffix;
    std::vector<std::size_t> local_ranked;
    auto *pairs = &branch.pairs;
    auto *suffix = &branch.suffix;
    auto *ranked = &branch.ranked;
    if (pairs->empty()) {
        std::map<Integer, std::array<Complex, 2>> grouped;
        const Integer flag = Integer(1) << bit;
        for (const auto &[mask, z] : branch.modes)
            grouped[mask & ~flag][boost::multiprecision::bit_test(mask, bit)] = z;
        for (const auto &[mask, z] : grouped) {
            const double r = double(std::abs(z[0].real)) + std::abs(z[1].real);
            const double i = double(std::abs(z[0].imag)) + std::abs(z[1].imag);
            local_pairs.push_back({mask, z, 2.00001 * (r * r + i * i)});
        }
        for (std::size_t i = 0; i < local_pairs.size(); ++i)
            local_ranked.push_back(i);
        if (local_pairs.size() >= 32)
            std::sort(local_ranked.begin(), local_ranked.end(), [&](auto a, auto b) {
                return local_pairs[a].bound != local_pairs[b].bound
                           ? local_pairs[a].bound > local_pairs[b].bound
                           : a < b;
            });
        local_suffix.resize(local_pairs.size() + 1);
        for (std::size_t i = local_pairs.size(); i-- > 0;)
            local_suffix[i] = std::nextafter(local_suffix[i + 1] + local_pairs[local_ranked[i]].bound,
                                             std::numeric_limits<double>::infinity());
        if (local_pairs.size() <= cache_limit_ - std::min(cache_limit_, retained_)) {
            retained_ += local_pairs.size();
            branch.pairs = std::move(local_pairs);
            branch.suffix = std::move(local_suffix);
            branch.ranked = std::move(local_ranked);
        } else {
            pairs = &local_pairs;
            suffix = &local_suffix;
            ranked = &local_ranked;
        }
    }
    bool high = false;
    if (branch.ready)
        high = draw >= branch.low;
    else {
        double mass[2]{};
        const bool early = pairs->size() >= 32 && ++branch.decisions <= 2;
        bool decided = false;
        for (std::size_t i = 0; i < pairs->size(); ++i) {
            const auto &z = (*pairs)[(*ranked)[i]].value;
            for (unsigned b = 0; b < 2; ++b) {
                const Real sign = b ? -1.0f : 1.0f;
                const Complex v{z[0].real + sign * z[1].real, z[0].imag + sign * z[1].imag};
                mass[b] += double(v.real) * v.real + double(v.imag) * v.imag;
            }
            const double remainder = (*suffix)[i + 1], total = mass[0] + mass[1] + remainder;
            if (early && total > 0 && i + 1 < pairs->size()) {
                // Expand beyond the rounded float32 threshold. Near a decision
                // boundary all terms are evaluated, with no probabilistic pruning.
                const Real lower =
                    std::nextafter(Real(mass[0] / total), -std::numeric_limits<Real>::infinity());
                const Real upper = std::nextafter(Real((mass[0] + remainder) / total),
                                                  std::numeric_limits<Real>::infinity());
                if (draw < lower) {
                    high = false;
                    decided = true;
                    break;
                }
                if (draw >= upper) {
                    high = true;
                    decided = true;
                    break;
                }
            }
        }
        if (!decided) {
            if (!(mass[0] + mass[1] > 0))
                throw std::runtime_error("zero Walsh sampling state");
            branch.low = Real(mass[0] / (mass[0] + mass[1]));
            branch.ready = true;
            high = draw >= branch.low;
        }
    }
    if (branch.child[high])
        return {high, branch.child[high]};
    auto child = std::make_shared<WalshBranch>();
    Real scale = 0;
    const Real sign = high ? -1.0f : 1.0f;
    for (const auto &pair : *pairs) {
        const auto &z = pair.value;
        Complex value{z[0].real + sign * z[1].real, z[0].imag + sign * z[1].imag};
        if (value.real != 0 || value.imag != 0)
            child->modes.emplace_hint(child->modes.end(), pair.mask, value);
        scale = std::max({scale, std::abs(value.real), std::abs(value.imag)});
    }
    if (scale > 0)
        for (auto &[mask, z] : child->modes) {
            z.real /= scale;
            z.imag /= scale;
        }
    if (child->modes.size() <= cache_limit_ - std::min(cache_limit_, retained_)) {
        retained_ += child->modes.size();
        branch.child[high] = child;
    }
    return {high, child};
}
std::map<Integer, std::size_t> ShotSampler::sample(std::size_t shots, std::uint64_t seed,
                                                   const Progress &progress) {
    std::map<Integer, std::size_t> counts;
#ifdef CARRIER_SUDOKU_WEBGPU
    if (table_ && n_ > 0 && n_ <= 65536 && ComputeExecutor::selected() != ComputeBackend::cpu) {
        const auto view = table_->gpu_view();
        const auto batch = std::min<std::size_t>(65536, 4194304 / ((n_ + 31) / 32 + 1));
        for (std::size_t start = 0; start < shots; start += batch) {
            const auto count = std::min(batch, shots - start);
            const auto batch_seed = seed + std::uint64_t(start) * std::uint64_t(n_) * 0x9e3779b97f4a7c15ULL;
            if (auto keys = ComputeExecutor::sample_table(n_, view.topology, view.probabilities, {}, count,
                                                          true, batch_seed, true)) {
                const auto words = (n_ + 31) / 32;
                for (std::size_t offset = 0; offset < keys->size(); offset += words + 1) {
                    Integer key;
                    import_bits(key, keys->begin() + offset, keys->begin() + offset + words, 32, false);
                    counts[key] += (*keys)[offset + words];
                }
                report(progress, "Sampling", start + count, shots);
            } else {
                counts.clear();
                break;
            }
        }
        if (!counts.empty() || shots == 0)
            return counts;
    }
#endif
    if (table_ || (dag_ && dag_->ordered())) {
        // Immutable prepared probabilities can be shared by all workers. Every
        // shot retains its indexed RNG stream, including forced branches.
        Integer fixed = 0;
        auto cursor = dag_ ? dag_->root() : 0;
        bool deterministic = true;
        for (std::size_t bit = n_; bit-- > 0;) {
            const auto step = table_ ? DecisionSamplingDag::Step{table_->branch(bit, fixed).probability, 0, 0}
                                     : dag_->step(bit, cursor);
            if (step.probability != 0 && step.probability != 1) {
                deterministic = false;
                break;
            }
            const bool high = step.probability == 0;
            if (high)
                boost::multiprecision::bit_set(fixed, bit);
            cursor = high ? step.high : step.low;
        }
        if (deterministic) {
            if (shots)
                counts.emplace(fixed, shots);
            report(progress, "Sampling", shots, shots);
            return counts;
        }
        constexpr std::size_t lanes = 32, wave = 8192;
        for (std::size_t start = 0; start < shots; start += wave) {
            const auto count = std::min(wave, shots - start);
            std::vector<Integer> keys(count);
            auto group = [&](std::size_t index) {
                const auto first = index * lanes, size = std::min(lanes, count - first);
                std::array<Random, lanes> random;
                std::array<std::size_t, lanes> nodes;
                for (std::size_t lane = 0; lane < size; ++lane) {
                    random[lane] = Random{seed + std::uint64_t(start + first + lane) * std::uint64_t(n_) *
                                                     0x9e3779b97f4a7c15ULL};
                    nodes[lane] = dag_ ? dag_->root() : 0;
                }
                for (std::size_t bit = n_; bit-- > 0;)
                    for (std::size_t lane = 0; lane < size; ++lane) {
                        auto &key = keys[first + lane];
                        const auto step =
                            table_ ? DecisionSamplingDag::Step{table_->branch(bit, key).probability, 0, 0}
                                   : dag_->step(bit, nodes[lane]);
                        const bool high = random[lane].unit() >= step.probability;
                        if (high)
                            boost::multiprecision::bit_set(key, bit);
                        nodes[lane] = high ? step.high : step.low;
                    }
            };
            const auto groups = (count + lanes - 1) / lanes;
            if (count >= 2048)
                Parallel::for_each(groups, 1, group);
            else
                for (std::size_t i = 0; i < groups; ++i)
                    group(i);
            for (const auto &key : keys)
                ++counts[key];
            report(progress, "Sampling", start + count, shots);
        }
        return counts;
    }
    for (std::size_t shot = 0; shot < shots; ++shot) {
        Random rng{seed + std::uint64_t(shot) * std::uint64_t(n_) * 0x9e3779b97f4a7c15ULL};
        Integer key = 0;
        auto walsh = walsh_;
        for (std::size_t bit = n_; bit-- > 0;) {
            const auto draw = rng.unit();
            Real low;
            if (walsh) {
                auto [high, child] = choose(*walsh, bit, draw);
                if (high)
                    boost::multiprecision::bit_set(key, bit);
                walsh = std::move(child);
                continue;
            } else if (table_)
                low = table_->branch(bit, key).probability;
            else {
                const auto id = std::make_pair(bit, key);
                auto it = prefix_.find(id);
                if (it != prefix_.end())
                    low = it->second;
                else {
                    const Integer mask = ((Integer(1) << n_) - 1) ^ ((Integer(1) << (bit + 1)) - 1);
                    low = dag_->probability_zero(bit, mask, key);
                    if (prefix_.size() < cache_limit_)
                        prefix_.emplace(id, low);
                }
            }
            const bool high = draw >= low;
            if (high)
                boost::multiprecision::bit_set(key, bit);
        }
        ++counts[key];
        if ((shot + 1) % 32 == 0 || shot + 1 == shots)
            report(progress, "Sampling", shot + 1, shots);
    }
    return counts;
}
} // namespace carrier::demo::sudoku
