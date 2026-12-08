#pragma once
#include <bitset>
#include <span>
#include <string_view>
namespace carrier::optimization {
// Snapshot-owned immutable choices. Registry changes live in policy.cpp;
// adding a module does not change the public layout or rebuild every caller.
class Policy final {
public:
    enum class Choice { inherit, off, on };
    static std::span<const std::string_view> integrated_ids() noexcept;
    static bool integrated(std::string_view id) noexcept;
    Policy with(std::string_view id,bool enabled) const;
    Policy with_defaults(const Policy& defaults) const;
    Choice choice(std::string_view id) const;
    bool enabled(std::string_view id,bool inherited=true) const;
    bool operator==(const Policy&) const = default;
private:
    static unsigned index(std::string_view id);
    // Document IDs 0000..0185; spare capacity through 0191; the withdrawn 0149 is never registered.
    std::bitset<192> explicit_, values_;
};
}
