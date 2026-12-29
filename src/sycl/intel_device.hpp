#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <stdexcept>

namespace tintero::intel {

inline sycl::device select_device(bool cpu) {
    if (cpu) return sycl::device(sycl::cpu_selector_v);
    for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (d.get_info<sycl::info::device::vendor_id>() == 0x8086) return d;
    }
    throw std::runtime_error("No Intel GPU visible to SYCL. Check sycl-ls or use --cpu for validation.");
}

inline bool supports_subgroup32(const sycl::device& device) {
    if (!device.is_gpu()) return false;
    const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
    return std::find(sizes.begin(), sizes.end(), 32) != sizes.end();
}

inline void rethrow_async(sycl::exception_list errors) {
    for (auto e : errors) std::rethrow_exception(e);
}

inline sycl::queue make_queue(bool cpu) {
    const auto device = select_device(cpu);
    if (!device.has(sycl::aspect::usm_device_allocations))
        throw std::runtime_error("SYCL device lacks device USM allocations");
    return sycl::queue(device, rethrow_async, sycl::property::queue::in_order{});
}

} // namespace tintero::intel
