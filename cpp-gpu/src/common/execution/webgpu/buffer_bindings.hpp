#pragma once
#include <webgpu/webgpu.hpp>
#include <webgpu/webgpu-raii.hpp>
#include <span>
#include <vector>
namespace carrier::webgpu_detail {
// One cached binding set, for buffer-only layouts. The bind group retains its
// resources, so cached raw handles remain valid until the group is replaced.
class BufferBindings {
    wgpu::raii::BindGroup group_;
    WGPUBindGroupLayout layout_=nullptr;
    struct Entry {std::uint32_t binding;WGPUBuffer buffer;std::uint64_t offset,size;bool operator==(const Entry&)const=default;};
    std::vector<Entry> entries_;
public:
    void reset(){group_={};layout_=nullptr;entries_.clear();}
    wgpu::raii::BindGroup& get(wgpu::Device device,wgpu::BindGroupLayout layout,std::span<const wgpu::BindGroupEntry> entries) {
        bool same=bool(group_) && layout_==WGPUBindGroupLayout(layout) && entries_.size()==entries.size();
        for(std::size_t i=0;same && i<entries.size();++i) {
            const auto& e=entries[i];same=entries_[i]==Entry{e.binding,e.buffer,e.offset,e.size};
        }
        if(!same) {
            wgpu::BindGroupDescriptor descriptor=wgpu::Default;
            descriptor.layout=layout;descriptor.entryCount=entries.size();descriptor.entries=entries.data();
            auto next=device.createBindGroup(descriptor);
            entries_.clear();for(const auto& e:entries)entries_.push_back({e.binding,e.buffer,e.offset,e.size});
            layout_=layout;group_=std::move(next);
        }
        return group_;
    }
};
}
