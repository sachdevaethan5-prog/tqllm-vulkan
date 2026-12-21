#include "vk_device.hpp"
#include "vk_shaders.hpp"
#include "debug.hpp"
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <new>

namespace tqllm::vk {

void check(VkResult r, const char * what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string("Vulkan: ") + what + " failed (VkResult " + std::to_string(int(r)) + ")");
}

namespace {
// Wait for a fence by polling it for up to 5 ms before blocking. A decode step waits on one fence per layer (41 a
// step for Qwen4); a blocking vkWaitForFences on the Windows AMD driver wakes the thread late, ~0.8 ms a wait on an
// RX 6600 against 64 ms of GPU work in an 8-row verify pass.
VkResult wait_fence(VkDevice device, VkFence fence) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
    for (;;) {
        const VkResult r = vkGetFenceStatus(device, fence);
        if (r != VK_NOT_READY) return r;
        if (std::chrono::steady_clock::now() > until) return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
    }
}
constexpr size_t kStaging = size_t(64) << 20;
constexpr uint32_t kSetsPerPool = 1024;
constexpr uint32_t kQueries = 1024;
}

Device::Device(int index) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "tqllm";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    if (!n) throw std::runtime_error("Vulkan: no physical device (is the user in the render group?)");
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance_, &n, devs.data());
    if (const char * e = std::getenv("TQLLM_VK_DEVICE")) index = std::atoi(e);
    if (index >= int(n)) throw std::runtime_error("Vulkan: device index " + std::to_string(index) + " of " + std::to_string(n));
    if (index < 0) {
        index = 0;
        for (uint32_t i = 0; i < n; ++i) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { index = int(i); break; }
        }
    }
    phys_ = devs[index];
    VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &sub;
    vkGetPhysicalDeviceProperties2(phys_, &props);
    name_ = props.properties.deviceName;
    subgroup_ = sub.subgroupSize;
    ts_period_ = props.properties.limits.timestampPeriod;
    if (subgroup_ != 64 && subgroup_ != 32)
        throw std::runtime_error("Vulkan: subgroup size " + std::to_string(subgroup_) + " (the shaders need 32 or 64)");
    if (!(sub.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) || !(sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT))
        throw std::runtime_error("Vulkan: device has no subgroup arithmetic in compute shaders");
    vkGetPhysicalDeviceMemoryProperties(phys_, &mem_);

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, qf.data());
    family_ = UINT32_MAX;
    for (uint32_t i = 0; i < qn; ++i)  // prefer the universal queue: its timestamps are valid and it is the fastest path
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { family_ = i; break; }
    if (family_ == UINT32_MAX)
        for (uint32_t i = 0; i < qn; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family_ = i; break; }
    if (family_ == UINT32_MAX) throw std::runtime_error("Vulkan: no compute queue");
    // a transfer-only family (AMD's SDMA engines): expert uploads on it run while the compute queue works
    if (!debug_on("sync_uploads"))
        for (uint32_t i = 0; i < qn; ++i)
            if ((qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
                xfamily_ = i;
                break;
            }

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 have{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    have.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(phys_, &have);
    if (!f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess || !f12.shaderInt8 || !have.features.shaderInt16)
        throw std::runtime_error("Vulkan: device lacks 8/16-bit storage or int8/int16 shader types");
    VkPhysicalDeviceVulkan12Features w12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    w12.storageBuffer8BitAccess = VK_TRUE; w12.shaderInt8 = VK_TRUE;
    if (!f12.timelineSemaphore) xfamily_ = UINT32_MAX;
    if (xfamily_ != UINT32_MAX) w12.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceVulkan11Features w11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    w11.storageBuffer16BitAccess = VK_TRUE; w11.pNext = &w12;
    VkPhysicalDeviceFeatures2 want{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    want.features.shaderInt16 = VK_TRUE;
    want.pNext = &w11;
    // packed int8 dot products (RDNA2+, Turing+): the batch-8 matmuls quantize activations to int8 when accelerated
    std::vector<const char *> exts;
    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR wdot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR};
    {
        const char * e = std::getenv("TQLLM_VK_INT_DOT");
        uint32_t en = 0;
        vkEnumerateDeviceExtensionProperties(phys_, nullptr, &en, nullptr);
        std::vector<VkExtensionProperties> ep(en);
        vkEnumerateDeviceExtensionProperties(phys_, nullptr, &en, ep.data());
        bool has = false;
        for (const auto & x : ep) has = has || std::strcmp(x.extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0;
        bool has_info = false;
        for (const auto & x : ep) has_info = has_info || std::strcmp(x.extensionName, VK_AMD_SHADER_INFO_EXTENSION_NAME) == 0;
        // expert uploads read straight from the model's pages in memory (no staging copy), on the transfer queue
        bool has_host = false;
        for (const auto & x : ep) has_host = has_host || std::strcmp(x.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0;
        if (has_host && xfamily_ != UINT32_MAX && !debug_on("staged_uploads")) {
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2.pNext = &hp;
            vkGetPhysicalDeviceProperties2(phys_, &p2);
            if (hp.minImportedHostPointerAlignment) import_align_ = size_t(hp.minImportedHostPointerAlignment);
            exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
            host_import_ = true;
        }
        if (has_info && debug_on("shader_info")) {  // per-pipeline registers / LDS / scratch, and a disassembly on request
            exts.push_back(VK_AMD_SHADER_INFO_EXTENSION_NAME);
            shader_info_ = true;
        }
        if (has && !(e && std::atoi(e) == 0)) {
            VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR fdot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR};
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &fdot;
            vkGetPhysicalDeviceFeatures2(phys_, &f2);
            VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR pdot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2.pNext = &pdot;
            vkGetPhysicalDeviceProperties2(phys_, &p2);
            if (fdot.shaderIntegerDotProduct && pdot.integerDotProduct4x8BitPackedSignedAccelerated) {
                int_dot_ = true;
                exts.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
                wdot.shaderIntegerDotProduct = VK_TRUE;
                w12.pNext = &wdot;
            }
        }
    }
    const float prio = 1.f;
    VkDeviceQueueCreateInfo qci[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
    qci[0].queueFamilyIndex = family_; qci[0].queueCount = 1; qci[0].pQueuePriorities = &prio;
    qci[1].queueFamilyIndex = xfamily_; qci[1].queueCount = 1; qci[1].pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &want; dci.queueCreateInfoCount = xfamily_ != UINT32_MAX ? 2u : 1u; dci.pQueueCreateInfos = qci;
    dci.enabledExtensionCount = uint32_t(exts.size()); dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    check(vkCreateDevice(phys_, &dci, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, family_, 0, &queue_);
    if (host_import_) {
        host_ptr_props_ = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(vkGetDeviceProcAddr(device_, "vkGetMemoryHostPointerPropertiesEXT"));
        host_import_ = host_ptr_props_ != nullptr;
    }
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pci.queueFamilyIndex = family_;
    check(vkCreateCommandPool(device_, &pci, nullptr, &cmd_pool_), "vkCreateCommandPool");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(device_, &fci, nullptr, &fence_), "vkCreateFence");
    for (auto & f : batch_fence_) check(vkCreateFence(device_, &fci, nullptr, &f), "vkCreateFence(batch)");
    VkCommandBufferAllocateInfo bcai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    bcai.commandPool = cmd_pool_; bcai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; bcai.commandBufferCount = 2;
    check(vkAllocateCommandBuffers(device_, &bcai, batch_cmd_), "vkAllocateCommandBuffers(batch)");
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = kQueries;
    check(vkCreateQueryPool(device_, &qpi, nullptr, &queries_), "vkCreateQueryPool");
    if (xfamily_ != UINT32_MAX) {
        vkGetDeviceQueue(device_, xfamily_, 0, &xqueue_);
        VkCommandPoolCreateInfo xpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        xpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; xpi.queueFamilyIndex = xfamily_;
        check(vkCreateCommandPool(device_, &xpi, nullptr, &xpool_), "vkCreateCommandPool(transfer)");
        VkCommandBufferAllocateInfo xai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        xai.commandPool = xpool_; xai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; xai.commandBufferCount = kXPieces;
        check(vkAllocateCommandBuffers(device_, &xai, xcmd_), "vkAllocateCommandBuffers(transfer)");
        for (auto & f : xfence_) check(vkCreateFence(device_, &fci, nullptr, &f), "vkCreateFence(transfer)");
        VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE; sti.initialValue = 0;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        sci.pNext = &sti;
        check(vkCreateSemaphore(device_, &sci, nullptr, &copy_sem_), "vkCreateSemaphore(timeline)");
        // write-combined (uncached) where the device has it: the CPU only writes these, and a cached write first reads the
        // line, a third more memory traffic on a copy that shares the memory bus with the transfer itself
        for (auto & b : xstage_) {
            try {
                b = make(kXPiece, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            } catch (const std::exception &) {
                b = host_buffer(kXPiece);
            }
        }
    }
    staging_ = host_buffer(kStaging);
    staging2_ = host_buffer(kStaging);
}

Device::~Device() {
    if (!device_) { if (instance_) vkDestroyInstance(instance_, nullptr); return; }
    vkDeviceWaitIdle(device_);
    while (!live_.empty()) { Buffer b = live_.back(); release(b); }
    for (auto & p : pipelines_) {
        vkDestroyPipeline(device_, p->pipeline, nullptr);
        vkDestroyPipelineLayout(device_, p->layout, nullptr);
        vkDestroyDescriptorSetLayout(device_, p->set_layout, nullptr);
        vkDestroyShaderModule(device_, p->module, nullptr);
    }
    vkDestroyQueryPool(device_, queries_, nullptr);
    for (const auto & r : host_regions_) {
        vkDestroyBuffer(device_, r.buffer, nullptr);
        vkFreeMemory(device_, r.memory, nullptr);
    }
    if (xqueue_) {
        for (auto f : xfence_) vkDestroyFence(device_, f, nullptr);
        vkFreeCommandBuffers(device_, xpool_, kXPieces, xcmd_);
        vkDestroyCommandPool(device_, xpool_, nullptr);
        vkDestroySemaphore(device_, copy_sem_, nullptr);
    }
    for (auto f : batch_fence_) vkDestroyFence(device_, f, nullptr);
    vkDestroyFence(device_, fence_, nullptr);
    vkFreeCommandBuffers(device_, cmd_pool_, 2, batch_cmd_);
    vkDestroyCommandPool(device_, cmd_pool_, nullptr);
    vkDestroyDevice(device_, nullptr);
    vkDestroyInstance(instance_, nullptr);
}

uint32_t Device::memory_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) const {
    for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mem_.memoryTypes[i].propertyFlags & want) == want && !(mem_.memoryTypes[i].propertyFlags & avoid))
            return i;
    for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mem_.memoryTypes[i].propertyFlags & want) == want) return i;
    throw std::runtime_error("Vulkan: no memory type with the asked properties");
}

Buffer Device::make(size_t bytes, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, bool map) {
    Buffer b;
    b.bytes = bytes;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<size_t>(bytes, 16);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    const uint32_t fams[2] = {family_, xfamily_};
    if (xfamily_ != UINT32_MAX) {  // the transfer queue writes expert slots and reads staging: both families use every buffer
        bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2;
        bci.pQueueFamilyIndices = fams;
    }
    check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, b.buffer, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memory_type(req.memoryTypeBits, want, avoid);
    const VkResult r = vkAllocateMemory(device_, &mai, nullptr, &b.memory);
    if (r != VK_SUCCESS) {
        vkDestroyBuffer(device_, b.buffer, nullptr);
        throw std::runtime_error("Vulkan: cannot allocate " + std::to_string(bytes >> 20) + " MiB (" +
                                 ((want & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "device" : "host") + " memory, " +
                                 std::to_string(device_bytes_ >> 20) + " MiB device memory in use)");
    }
    check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), "vkBindBufferMemory");
    if (map) check(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "vkMapMemory");
    if (want & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) device_bytes_ += req.size;
    live_.push_back(b);
    return b;
}

Buffer Device::device_buffer(size_t bytes) {
    // device-local without host visibility: the 256 MiB BAR window stays free for host buffers that want it
    return make(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
}
Buffer Device::host_buffer(size_t bytes) {
    // host-cached where the device has it: the host reads these (results, MoE activations) and an uncached read-modify-write
    // costs a bus round trip per access
    for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i) {
        const auto f = mem_.memoryTypes[i].propertyFlags;
        const auto want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if ((f & want) == want && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return make(bytes, want, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    }
    return make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
}
Buffer Device::view(const Buffer & b, size_t offset, size_t bytes) {
    if (offset + bytes > b.bytes) throw std::out_of_range("Vulkan view past the buffer");
    Buffer v = b;
    v.base = b.base + offset;
    v.bytes = bytes;
    v.mapped = b.mapped ? static_cast<char *>(b.mapped) + offset : nullptr;
    v.view = true;
    return v;
}
void Device::release(Buffer & b) {
    if (b.view) { b = Buffer{}; return; }
    if (!b.buffer) return;
    for (size_t i = 0; i < live_.size(); ++i)
        if (live_[i].buffer == b.buffer) { live_.erase(live_.begin() + long(i)); break; }
    if (b.mapped) vkUnmapMemory(device_, b.memory);
    vkDestroyBuffer(device_, b.buffer, nullptr);
    vkFreeMemory(device_, b.memory, nullptr);
    b = Buffer{};
}

VkCommandBuffer Device::begin_once() {
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cmd_pool_; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(device_, &cai, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    return cmd;
}
void Device::end_once(VkCommandBuffer cmd) {
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    submit(cmd);
    vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
}
void Device::submit(VkCommandBuffer cmd, bool wait) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    if (!wait) { check(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit"); return; }
    check(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
    check(wait_fence(device_, fence_), "vkWaitForFences");
    check(vkResetFences(device_, 1, &fence_), "vkResetFences");
}

void Device::upload(const Buffer & dst, size_t offset, const void * src, size_t bytes) {
    if (offset + bytes > dst.bytes) throw std::out_of_range("Vulkan upload past the buffer");
    if (dst.mapped) { std::memcpy(static_cast<char *>(dst.mapped) + offset, src, bytes); return; }
    wait_batches();
    const char * p = static_cast<const char *>(src);
    for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(kStaging, bytes - done);
        std::memcpy(staging_.mapped, p + done, n);
        VkCommandBuffer cmd = begin_once();
        VkBufferCopy c{0, dst.base + offset + done, n};
        vkCmdCopyBuffer(cmd, staging_.buffer, dst.buffer, 1, &c);
        end_once(cmd);
        done += n;
    }
}
int Device::host_region(const void * p, size_t bytes) const {
    const char * c = static_cast<const char *>(p);
    auto it = std::upper_bound(host_regions_.begin(), host_regions_.end(), c,
                               [](const char * v, const HostRegion & r) { return v < r.begin; });
    if (it == host_regions_.begin()) return -1;
    --it;
    return c + bytes <= it->begin + it->bytes ? int(it - host_regions_.begin()) : -1;
}

size_t Device::import_host(const std::vector<std::pair<const void *, size_t>> & ranges) {
    if (!host_import_ || !xqueue_) return 0;
    // whole aligned pages, overlapping or touching ranges merged (each page imported once), cut into pieces of at most 1 GiB
    const uintptr_t al = uintptr_t(import_align_);
    std::vector<std::pair<uintptr_t, uintptr_t>> pages;
    for (const auto & [p, n] : ranges) {
        if (!n) continue;
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        pages.push_back({a & ~(al - 1), (a + n + al - 1) & ~(al - 1)});
    }
    std::sort(pages.begin(), pages.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    for (const auto & r : pages) {
        if (!merged.empty() && r.first <= merged.back().second) merged.back().second = std::max(merged.back().second, r.second);
        else merged.push_back(r);
    }
    const uintptr_t piece = uintptr_t(1) << 30;
    const uint32_t fams[2] = {family_, xfamily_};
    // one piece as host memory of handle type `type`; false (nothing kept) when the driver refuses it
    auto import_one = [&](uintptr_t lo, size_t size, VkExternalMemoryHandleTypeFlagBits type) {
        void * base = reinterpret_cast<void *>(lo);
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (host_ptr_props_(device_, type, base, &hp) != VK_SUCCESS || !hp.memoryTypeBits) return false;
        VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        eb.handleTypes = type;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.pNext = &eb;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2;
        bci.pQueueFamilyIndices = fams;
        VkBuffer buf = VK_NULL_HANDLE;
        if (vkCreateBuffer(device_, &bci, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device_, buf, &req);
        const uint32_t bits = req.memoryTypeBits & hp.memoryTypeBits;
        uint32_t t = 0;
        while (t < 32 && !(bits & (1u << t))) ++t;
        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = type;
        imp.pHostPointer = base;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &imp;
        mai.allocationSize = size;
        mai.memoryTypeIndex = t;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (t == 32 || req.size > size || vkAllocateMemory(device_, &mai, nullptr, &mem) != VK_SUCCESS) {
            vkDestroyBuffer(device_, buf, nullptr);
            return false;
        }
        if (vkBindBufferMemory(device_, buf, mem, 0) != VK_SUCCESS) {
            vkDestroyBuffer(device_, buf, nullptr);
            vkFreeMemory(device_, mem, nullptr);
            return false;
        }
        const HostRegion r{static_cast<const char *>(base), size, buf, mem};
        host_regions_.insert(std::upper_bound(host_regions_.begin(), host_regions_.end(), r,
                                              [](const HostRegion & x, const HostRegion & y) { return x.begin < y.begin; }), r);
        return true;
    };
    // a private allocation, or (a file's mapped view) foreign memory: the first kind the driver takes is kept
    VkExternalMemoryHandleTypeFlagBits types[2] = {VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                                   VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT};
    int nt = 2;
    size_t done = 0;
    for (const auto & [lo0, hi] : merged)
        for (uintptr_t lo = lo0; lo < hi; lo += piece) {
            const size_t size = size_t(std::min(hi - lo, piece));
            bool ok = false;
            for (int k = 0; k < nt && !ok; ++k)
                if ((ok = import_one(lo, size, types[k])) && k == 1) { types[0] = types[1]; nt = 1; }
            if (!ok) {
                if (debug_on("profile")) {  // does the driver take private memory (a copy of the experts) instead?
                    void * probe = ::operator new(size_t(16) << 20, std::align_val_t(import_align_));
                    const bool priv = import_one(reinterpret_cast<uintptr_t>(probe), size_t(16) << 20, types[0]);
                    std::fprintf(stderr, "vk: a private allocation imports: %s\n", priv ? "yes" : "no");
                    if (priv) {
                        for (auto it = host_regions_.begin(); it != host_regions_.end(); ++it)
                            if (it->begin == static_cast<const char *>(probe)) {
                                vkDestroyBuffer(device_, it->buffer, nullptr);
                                vkFreeMemory(device_, it->memory, nullptr);
                                host_regions_.erase(it);
                                break;
                            }
                    }
                    ::operator delete(probe, std::align_val_t(import_align_));
                }
                std::fprintf(stderr, "vk: the driver would not import %zu MiB of host memory at %zu MiB (expert uploads after it are staged)\n",
                             size >> 20, done >> 20);
                return done;
            }
            if (nt == 2) nt = 1;  // the first kind worked
            done += size;
        }
    return done;
}

uint64_t Device::upload_async(const Buffer & dst, const std::vector<CopyOp> & ops) {
    if (ops.empty()) return 0;
    if (!xqueue_) {  // no transfer queue: the batched upload on the compute queue (ordered before the next submission)
        upload_batch(dst, ops, false);
        return 0;
    }
    for (const auto & op : ops)
        if (op.dst_offset + op.bytes > dst.bytes || op.bytes > kXPiece) throw std::out_of_range("Vulkan upload_async: region past the buffer or the staging size");
    // a ring entry whose last copy has finished, its command buffer begun
    auto take = [&]() {
        const int cur = xnext_;
        xnext_ = (xnext_ + 1) % kXPieces;
        if (xpending_[cur]) {
            check(wait_fence(device_, xfence_[cur]), "vkWaitForFences(transfer)");
            check(vkResetFences(device_, 1, &xfence_[cur]), "vkResetFences(transfer)");
            xpending_[cur] = false;
        }
        check(vkResetCommandBuffer(xcmd_[cur], 0), "vkResetCommandBuffer(transfer)");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(xcmd_[cur], &bi), "vkBeginCommandBuffer(transfer)");
        return cur;
    };
    // each submission also waits for the one before it, so the timeline only rises
    auto send = [&](int cur) {
        check(vkEndCommandBuffer(xcmd_[cur]), "vkEndCommandBuffer(transfer)");
        const uint64_t prev = copy_val_, next = ++copy_val_;
        VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ts.waitSemaphoreValueCount = 1; ts.pWaitSemaphoreValues = &prev;
        ts.signalSemaphoreValueCount = 1; ts.pSignalSemaphoreValues = &next;
        const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.pNext = &ts;
        si.waitSemaphoreCount = 1; si.pWaitSemaphores = &copy_sem_; si.pWaitDstStageMask = &stage;
        si.commandBufferCount = 1; si.pCommandBuffers = &xcmd_[cur];
        si.signalSemaphoreCount = 1; si.pSignalSemaphores = &copy_sem_;
        check(vkQueueSubmit(xqueue_, 1, &si, xfence_[cur]), "vkQueueSubmit(transfer)");
        xpending_[cur] = true;
    };
    // the regions inside imported host memory: copied in place
    std::vector<const CopyOp *> staged;
    staged.reserve(ops.size());
    if (!host_regions_.empty()) {
        std::vector<std::vector<VkBufferCopy>> per(host_regions_.size());
        bool any = false;
        for (const auto & op : ops) {
            const int r = host_region(op.src, op.bytes);
            if (r < 0) { staged.push_back(&op); continue; }
            per[size_t(r)].push_back(VkBufferCopy{size_t(static_cast<const char *>(op.src) - host_regions_[size_t(r)].begin),
                                                  dst.base + op.dst_offset, op.bytes});
            any = true;
        }
        if (any) {
            const int cur = take();
            for (size_t r = 0; r < per.size(); ++r)
                if (!per[r].empty()) vkCmdCopyBuffer(xcmd_[cur], host_regions_[r].buffer, dst.buffer, uint32_t(per[r].size()), per[r].data());
            send(cur);
        }
    } else
        for (const auto & op : ops) staged.push_back(&op);
    // the rest through the staging ring
    size_t i = 0;
    while (i < staged.size()) {
        const int cur = take();
        std::vector<VkBufferCopy> regions;
        size_t pos = 0, j = i;
        for (; j < staged.size() && pos + staged[j]->bytes <= kXPiece; ++j) {
            regions.push_back(VkBufferCopy{pos, dst.base + staged[j]->dst_offset, staged[j]->bytes});
            pos += staged[j]->bytes;
        }
        {
            const auto f0 = std::chrono::steady_clock::now();
            char * st = static_cast<char *>(xstage_[cur].mapped);
            const size_t n = j - i;
            const unsigned nt = pos >= (size_t(8) << 20) ? 4u : 1u;
            auto work = [&](unsigned k) {
                for (size_t r = k; r < n; r += nt) std::memcpy(st + regions[r].srcOffset, staged[i + r]->src, staged[i + r]->bytes);
            };
            if (nt == 1) work(0);
            else {
                std::vector<std::thread> th;
                for (unsigned k = 1; k < nt; ++k) th.emplace_back(work, k);
                work(0);
                for (auto & t : th) t.join();
            }
            fill_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - f0).count();
        }
        vkCmdCopyBuffer(xcmd_[cur], xstage_[cur].buffer, dst.buffer, uint32_t(regions.size()), regions.data());
        send(cur);
        i = j;
    }
    return copy_val_;
}

void Device::upload_batch(const Buffer & dst, const std::vector<CopyOp> & ops, bool wait) {
    if (ops.empty()) return;
    if (dst.mapped) {
        for (const auto & op : ops) {
            if (op.dst_offset + op.bytes > dst.bytes) throw std::out_of_range("Vulkan upload_batch past the buffer");
            std::memcpy(static_cast<char *>(dst.mapped) + op.dst_offset, op.src, op.bytes);
        }
        return;
    }
    for (const auto & op : ops) {
        if (op.dst_offset + op.bytes > dst.bytes) throw std::out_of_range("Vulkan upload_batch past the buffer");
    }
    // two staging buffers in turn: the CPU fills one while the copy out of the other runs; a big fill is split over 4 threads
    std::vector<VkBufferCopy> regions;
    regions.reserve(ops.size());
    std::vector<const CopyOp *> pend;
    pend.reserve(ops.size());
    size_t pos = 0;
    int cur = batch_next_;
    wait_batch(cur);
    auto fill = [&]() {
        if (pend.empty()) return;
        const auto f0 = std::chrono::steady_clock::now();
        struct Timed { const std::chrono::steady_clock::time_point & t; double & ms;
            ~Timed() { ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); } } timed{f0, fill_ms_};
        char * st = static_cast<char *>((cur ? staging2_ : staging_).mapped);
        size_t total = 0;
        for (auto * op : pend) total += op->bytes;
        const unsigned nt = total >= (size_t(8) << 20) ? 4u : 1u;
        auto work = [&](unsigned k) {
            // thread k copies bytes [total * k / nt, total * (k + 1) / nt) of the concatenated ops
            const size_t lo = total * k / nt, hi = total * (k + 1) / nt;
            size_t at = 0;
            for (size_t i = 0; i < pend.size() && at < hi; ++i) {
                const size_t n = pend[i]->bytes, a0 = std::max(lo, at), a1 = std::min(hi, at + n);
                if (a0 < a1)
                    std::memcpy(st + regions[i].srcOffset + (a0 - at), static_cast<const char *>(pend[i]->src) + (a0 - at), a1 - a0);
                at += n;
            }
        };
        if (nt == 1) work(0);
        else {
            std::vector<std::thread> th;
            for (unsigned k = 1; k < nt; ++k) th.emplace_back(work, k);
            work(0);
            for (auto & t : th) t.join();
        }
    };
    auto flush = [&](bool sync) {
        if (regions.empty()) return;
        fill();
        VkCommandBuffer cmd = batch_cmd_[cur];
        check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(batch)");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer(batch)");
        vkCmdCopyBuffer(cmd, (cur ? staging2_ : staging_).buffer, dst.buffer, uint32_t(regions.size()), regions.data());
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(batch)");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue_, 1, &si, batch_fence_[cur]), "vkQueueSubmit(batch)");
        batch_pending_[cur] = true;
        regions.clear();
        pend.clear();
        pos = 0;
        cur ^= 1;
        batch_next_ = cur;
        if (sync) wait_batches();
        else wait_batch(cur);  // the next fill reuses that one
    };
    for (const auto & op : ops) {
        if (!op.bytes) continue;
        if (op.bytes > kStaging) {
            flush(true);
            upload(dst, op.dst_offset, op.src, op.bytes);
            continue;
        }
        if (pos + op.bytes > kStaging) flush(false);
        regions.push_back(VkBufferCopy{pos, dst.base + op.dst_offset, op.bytes});
        pend.push_back(&op);
        pos += op.bytes;
    }
    flush(wait);
}
void Device::wait_batch(int i) {
    if (!batch_pending_[i]) return;
    check(wait_fence(device_, batch_fence_[i]), "vkWaitForFences(batch)");
    check(vkResetFences(device_, 1, &batch_fence_[i]), "vkResetFences(batch)");
    batch_pending_[i] = false;
}
void Device::download(const Buffer & src, size_t offset, void * dst, size_t bytes) {
    if (offset + bytes > src.bytes) throw std::out_of_range("Vulkan download past the buffer");
    if (src.mapped) { std::memcpy(dst, static_cast<const char *>(src.mapped) + offset, bytes); return; }
    wait_batches();
    char * p = static_cast<char *>(dst);
    for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(kStaging, bytes - done);
        VkCommandBuffer cmd = begin_once();
        VkBufferCopy c{src.base + offset + done, 0, n};
        vkCmdCopyBuffer(cmd, src.buffer, staging_.buffer, 1, &c);
        end_once(cmd);
        std::memcpy(p + done, staging_.mapped, n);
        done += n;
    }
}
void Device::fill_zero(const Buffer & dst) {
    if (dst.mapped) { std::memset(dst.mapped, 0, dst.bytes); return; }
    VkCommandBuffer cmd = begin_once();
    vkCmdFillBuffer(cmd, dst.buffer, dst.base, dst.view ? dst.bytes : VK_WHOLE_SIZE, 0);
    end_once(cmd);
}

const Pipeline & Device::pipeline(const std::string & name) {
    for (auto & p : pipelines_) if (p->name == name) return *p;
    const ShaderInfo * s = find_shader(name);
    if (!s) throw std::invalid_argument("Vulkan: no built-in shader " + name);
    auto p = std::make_unique<Pipeline>();
    p->name = name; p->buffers = s->buffers; p->push_bytes = s->push_bytes;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = s->words * 4; smi.pCode = s->code;
    check(vkCreateShaderModule(device_, &smi, nullptr, &p->module), "vkCreateShaderModule");
    std::vector<VkDescriptorSetLayoutBinding> bind(s->buffers);
    for (int i = 0; i < s->buffers; ++i)
        bind[i] = {uint32_t(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = uint32_t(bind.size()); dli.pBindings = bind.data();
    check(vkCreateDescriptorSetLayout(device_, &dli, nullptr, &p->set_layout), "vkCreateDescriptorSetLayout");
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, s->push_bytes};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1; pli.pSetLayouts = &p->set_layout;
    pli.pushConstantRangeCount = s->push_bytes ? 1 : 0; pli.pPushConstantRanges = &pr;
    check(vkCreatePipelineLayout(device_, &pli, nullptr, &p->layout), "vkCreatePipelineLayout");
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, p->module, "main", nullptr};
    cpi.layout = p->layout;
    check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpi, nullptr, &p->pipeline), "vkCreateComputePipelines");
    if (shader_info_) {
        auto info = reinterpret_cast<PFN_vkGetShaderInfoAMD>(vkGetDeviceProcAddr(device_, "vkGetShaderInfoAMD"));
        VkShaderStatisticsInfoAMD st{};
        size_t sz = sizeof(st);
        if (info && info(device_, p->pipeline, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_STATISTICS_AMD, &sz, &st) == VK_SUCCESS)
            std::fprintf(stderr, "vk shader %s: vgprs %u/%u sgprs %u/%u lds %u bytes scratch %u bytes\n", name.c_str(),
                         st.resourceUsage.numUsedVgprs, st.numAvailableVgprs, st.resourceUsage.numUsedSgprs, st.numAvailableSgprs,
                         unsigned(st.resourceUsage.ldsUsageSizeInBytes), unsigned(st.resourceUsage.scratchMemUsageInBytes));
        const char * want = debug_cstr("shader_info");
        if (info && want && name == want) {
            size_t n = 0;
            if (info(device_, p->pipeline, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &n, nullptr) == VK_SUCCESS && n) {
                std::vector<char> text(n);
                if (info(device_, p->pipeline, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &n, text.data()) == VK_SUCCESS) {
                    const std::string path = name + ".isa.txt";
                    if (FILE * f = std::fopen(path.c_str(), "wb")) { std::fwrite(text.data(), 1, n, f); std::fclose(f); }
                    std::fprintf(stderr, "vk shader %s: disassembly in %s\n", name.c_str(), path.c_str());
                }
            }
        }
    }
    pipelines_.push_back(std::move(p));
    return *pipelines_.back();
}

size_t Device::device_heap() const {
    size_t best = 0;
    for (uint32_t i = 0; i < mem_.memoryHeapCount; ++i)
        if (mem_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) best = std::max<size_t>(best, mem_.memoryHeaps[i].size);
    return best;
}
std::vector<uint64_t> Device::timestamps(uint32_t count) {
    std::vector<uint64_t> t(count);
    check(vkGetQueryPoolResults(device_, queries_, 0, count, count * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
          "vkGetQueryPoolResults");
    return t;
}

Graph::Graph(Device & d) : d_(d) {
    static std::atomic<uint64_t> next_id{1};
    id_ = next_id++;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = d_.cmd_pool_; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(d_.device_, &cai, &cmd_), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
    vkCmdResetQueryPool(cmd_, d_.queries_, 0, kQueries);
}
Graph::~Graph() {
    if (fence_) { if (pending_) wait_fence(d_.device_, fence_); vkDestroyFence(d_.device_, fence_, nullptr); }
    for (auto p : pools_) vkDestroyDescriptorPool(d_.device_, p, nullptr);
    vkFreeCommandBuffers(d_.device_, d_.cmd_pool_, 1, &cmd_);
}
VkDescriptorSet Graph::allocate(const Pipeline & p) {
    if (!pool_left_) {
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSetsPerPool * 8};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = kSetsPerPool; dpi.poolSizeCount = 1; dpi.pPoolSizes = &size;
        check(vkCreateDescriptorPool(d_.device_, &dpi, nullptr, &pool_), "vkCreateDescriptorPool");
        pools_.push_back(pool_);
        pool_left_ = kSetsPerPool;
    }
    if (p.buffers > 8) throw std::logic_error("Vulkan: more than 8 buffers in one dispatch");
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_; ai.descriptorSetCount = 1; ai.pSetLayouts = &p.set_layout;
    VkDescriptorSet set;
    check(vkAllocateDescriptorSets(d_.device_, &ai, &set), "vkAllocateDescriptorSets");
    --pool_left_;
    return set;
}
void Graph::dispatch(const Pipeline & p, const std::vector<Arg> & args, const void * push, uint32_t push_bytes, uint32_t gx,
                     uint32_t gy, uint32_t gz) {
    if (!open_) throw std::logic_error("Vulkan graph already finished");
    if (int(args.size()) != p.buffers) throw std::invalid_argument("Vulkan: " + p.name + " takes " + std::to_string(p.buffers) + " buffers");
    if (push_bytes != p.push_bytes) throw std::invalid_argument("Vulkan: " + p.name + " push constant size");
    if (!gx || !gy || !gz) return;
    if (dirty_) barrier();
    VkDescriptorSet set = allocate(p);
    std::vector<VkDescriptorBufferInfo> info(args.size());
    std::vector<VkWriteDescriptorSet> w(args.size());
    for (size_t i = 0; i < args.size(); ++i) {
        const auto & a = args[i];
        if (!a.b->buffer) throw std::invalid_argument("Vulkan: " + p.name + " buffer " + std::to_string(i) + " not allocated");
        info[i] = {a.b->buffer, a.offset, a.bytes ? a.bytes : VK_WHOLE_SIZE};
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, uint32_t(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info[i], nullptr};
    }
    vkUpdateDescriptorSets(d_.device_, uint32_t(w.size()), w.data(), 0, nullptr);
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    if (push_bytes) vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    vkCmdDispatch(cmd_, gx, gy, gz);
    ++dispatches_;
    dirty_ = true;
    if (profile_ && stamps_.size() + 1 < kQueries) {
        barrier();
        stamps_.push_back(p.name + label_);
        label_.clear();
        timestamp(uint32_t(stamps_.size()));
    }
}
void Graph::barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    dirty_ = false;
    ++barriers_;
}
void Graph::copy(const Buffer & src, size_t so, const Buffer & dst, size_t dst_off, size_t bytes) {
    if (dirty_) barrier();
    VkBufferCopy c{src.base + so, dst.base + dst_off, bytes};
    vkCmdCopyBuffer(cmd_, src.buffer, dst.buffer, 1, &c);
    dirty_ = true;
}
void Graph::timestamp(uint32_t index) {
    if (index >= kQueries) throw std::out_of_range("Vulkan timestamp index");
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d_.queries_, index);
}
void Graph::finish() {
    if (!open_) return;
    if (dirty_) barrier();
    check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
    open_ = false;
}
void Graph::submit_after(uint64_t copy) {
    finish();
    if (!fence_) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(d_.device_, &fci, nullptr, &fence_), "vkCreateFence");
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd_;
    VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (copy && d_.copy_sem_) {
        ts.waitSemaphoreValueCount = 1; ts.pWaitSemaphoreValues = &copy;
        si.waitSemaphoreCount = 1; si.pWaitSemaphores = &d_.copy_sem_; si.pWaitDstStageMask = &stage;
        si.pNext = &ts;
    }
    check(vkQueueSubmit(d_.queue_, 1, &si, fence_), "vkQueueSubmit(after copies)");
    pending_ = true;
}
void Graph::run() {
    finish();
    d_.submit(cmd_);
}
void Graph::submit() {
    finish();
    d_.submit(cmd_, false);
}
void Graph::submit_fenced() {
    finish();
    if (!fence_) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(d_.device_, &fci, nullptr, &fence_), "vkCreateFence");
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd_;
    check(vkQueueSubmit(d_.queue_, 1, &si, fence_), "vkQueueSubmit");
    pending_ = true;
}
void Graph::wait() {
    if (!pending_) return;
    check(wait_fence(d_.device_, fence_), "vkWaitForFences");
    check(vkResetFences(d_.device_, 1, &fence_), "vkResetFences");
    pending_ = false;
}

}  // namespace tqllm::vk
