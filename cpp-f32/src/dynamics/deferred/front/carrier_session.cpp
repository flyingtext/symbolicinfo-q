#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/dynamics/front/session_compiler.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"

namespace carrier {
namespace detail {
struct SessionCore {
    explicit SessionCore(const Carrier& source) : current(std::make_shared<const Carrier>(source)) {}
    std::mutex mutex;
    std::mutex compilation; // Serializes publication/rollback, never enqueue or reads.
    std::shared_ptr<const Carrier> current;
    std::vector<SessionOperation> pending;
};
}
CarrierSession::CarrierSession(const Carrier& source) {
    (void)source.dynamics().design(); core_ = std::make_shared<detail::SessionCore>(source);
}
void CarrierSession::enqueue(SessionOperation operation) {
    std::lock_guard lock(core_->mutex);
    if(auto* gate=std::get_if<Gate>(&operation)) *gate=gate->with_matrix_sharing(core_->current->optimizations().enabled("0162"));
    core_->pending.push_back(std::move(operation));
}
Carrier CarrierSession::snapshot() const { std::lock_guard lock(core_->mutex); return *core_->current; }
std::vector<SessionOperation> CarrierSession::pending() const { std::lock_guard lock(core_->mutex); return core_->pending; }
Carrier CarrierSession::compile() {
    std::lock_guard compilation(core_->compilation);
    std::shared_ptr<const Carrier> source;
    std::vector<SessionOperation> operations;
    {std::lock_guard lock(core_->mutex);source=core_->current;operations=core_->pending;}
    auto result=SessionCompiler::compile(*source,operations);
    auto published=std::make_shared<const Carrier>(result);
    {std::lock_guard lock(core_->mutex);
     std::vector<SessionOperation> remaining(core_->pending.begin()+operations.size(),core_->pending.end());
     core_->current=std::move(published);core_->pending.swap(remaining);}
    return result;
}
Number CarrierSession::amplitude(const Integer& key) {
    const auto before=snapshot();
    AmplitudeEvaluator::validate(before.circuit(),key);
    return compile().amplitude(key);
}
Number CarrierSession::amplitude(std::string_view bits) {
    const auto before=snapshot();
    return amplitude(AmplitudeEvaluator::parse(before.circuit(),bits));
}
SampleResult CarrierSession::sample(Integer shots, std::optional<Integer> seed, WeightSemantics semantics) {
    if (shots<0 || (seed && *seed<0)) throw std::invalid_argument("negative sampling argument");
    // Compile a stable prefix, then sample the returned immutable snapshot.
    return compile().sample(std::move(shots),std::move(seed),semantics);
}
CarrierSession& CarrierSession::rollback() { std::lock_guard compilation(core_->compilation); std::lock_guard lock(core_->mutex); core_->pending.clear(); return *this; }
CarrierSession CarrierSession::fork() const { return CarrierSession(snapshot()); }
SessionBatch CarrierSession::batch() { return SessionBatch(core_); }
void SessionBatch::active() const { if (!core_) throw std::logic_error("batch is published or moved from"); }
void SessionBatch::enqueue(SessionOperation operation) {
    active();
    if(auto* gate=std::get_if<Gate>(&operation)) *gate=gate->with_matrix_sharing(optimization_policy().enabled("0162"));
    pending_.push_back(std::move(operation));
}
std::vector<SessionOperation> SessionBatch::pending() const { active(); return pending_; }
SessionBatch& SessionBatch::rollback() { active(); pending_.clear(); return *this; }
void SessionBatch::publish() {
    active();
    auto core = core_;
    { std::lock_guard lock(core->mutex);
      auto staged = core->pending;
      staged.insert(staged.end(), pending_.begin(), pending_.end());
      core->pending.swap(staged); }
    pending_.clear(); core_.reset();
}
Carrier SessionBatch::compile() {
    active();std::lock_guard compilation(core_->compilation);
    std::shared_ptr<const Carrier> source;
    {std::lock_guard lock(core_->mutex);source=core_->current;}
    auto result=SessionCompiler::compile(*source,pending_);
    auto published=std::make_shared<const Carrier>(result);
    {std::lock_guard lock(core_->mutex);core_->current=std::move(published);}
    pending_.clear();return result;
}
} // namespace carrier

namespace carrier {
optimization::Policy CarrierSession::optimization_policy() const {
    std::lock_guard lock(core_->mutex);return core_->current->optimizations();
}
optimization::Policy SessionBatch::optimization_policy() const {
    active();std::lock_guard lock(core_->mutex);return core_->current->optimizations();
}
}
