#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>
namespace carrier {
// Device-local buffers/programs owned by the same service as circuit execution.
struct ResidentBuffer {std::size_t bytes=0; virtual ~ResidentBuffer()=default;};
struct ResidentProgram {virtual ~ResidentProgram()=default;};
struct ResidentDispatch {
    std::shared_ptr<ResidentProgram> program;
    std::array<std::shared_ptr<ResidentBuffer>,3> buffers;
    std::array<std::uint32_t,64> parameters{};
    std::array<std::uint32_t,3> groups{1,1,1};
};
class ResidentCompute final {
public:
    static std::shared_ptr<ResidentBuffer> allocate(std::size_t bytes);
    static void upload(const std::shared_ptr<ResidentBuffer>&,std::size_t offset,std::span<const std::byte>);
    static std::vector<std::byte> download(const std::shared_ptr<ResidentBuffer>&,std::size_t offset,std::size_t bytes);
    static std::shared_ptr<ResidentProgram> program(const std::string& wgsl,const std::string& entry);
    // One metadata upload and one queue submission, without host synchronization.
    static void submit(std::span<const ResidentDispatch>);
};
}
