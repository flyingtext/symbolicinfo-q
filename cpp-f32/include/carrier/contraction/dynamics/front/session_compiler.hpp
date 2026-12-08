#pragma once
#include "carrier/carrier.hpp"
#include "carrier/representation/deferred/front/session_operation.hpp"

namespace carrier {
class SessionCompiler final {
public:
    static Carrier compile(const Carrier& source, const std::vector<SessionOperation>& operations);
};
} // namespace carrier
