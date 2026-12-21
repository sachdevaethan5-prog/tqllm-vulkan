#pragma once
// Thin Vulkan compute layer for the Vulkan backend: one device, one compute queue, storage buffers, compute pipelines
// built from SPIR-V compiled at build time (shaders/*.comp), and recorded command sequences ("graphs") that are
// submitted again and again (a decode step reads its position from a host-written buffer, so it is recorded once).
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

namespace tqllm::vk {

void check(VkResult r, const char * what);

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    size_t bytes = 0;
    void * mapped = nullptr;  // host-visible buffers only (a view: its first byte)
    size_t base = 0;          // a view (Device::view): its first byte in `buffer`, `bytes` long; release() frees nothing
    bool view = false;
};

struct Pipeline {
    std::string name;
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    int buffers = 0;
    uint32_t push_bytes = 0;
};

// One bound storage range of a dispatch.
struct Arg {
    const Buffer * b;
    size_t offset = 0, bytes = 0;  // bytes 0: to the end of the buffer
    Arg(const Buffer & buf) : b(&buf), offset(buf.base), bytes(buf.view ? buf.bytes : 0) {}
    Arg(const Buffer & buf, size_t off, size_t n) : b(&buf), offset(buf.base + off), bytes(n || !buf.view ? n : buf.bytes - off) {}
};

class Device;

// A recorded command sequence. Dispatches are separated by a compute -> compute memory barrier unless the caller
// groups independent dispatches with barrier(false) between them.
class Graph {
public:
    explicit Graph(Device & d);
    ~Graph();
    Graph(const Graph &) = delete;
    Graph & operator=(const Graph &) = delete;
    void dispatch(const Pipeline & p, const std::vector<Arg> & args, const void * push, uint32_t push_bytes, uint32_t gx,
                  uint32_t gy = 1, uint32_t gz = 1);
    void barrier();                                   // compute writes visible to the next dispatches
    // the next dispatch does not read what the dispatches since the last barrier write (no barrier before it)
    void parallel() { dirty_ = false; }
    void copy(const Buffer & src, size_t so, const Buffer & dst, size_t dst_off, size_t bytes);
    void timestamp(uint32_t index);                   // GPU clock into the device's query pool (profiling)
    void finish();                                    // ends recording
    void run();                                       // submit and wait
    // submit without waiting: a later run() on the same queue waits for it too (its first dispatch needs a barrier)
    void submit();
    // submit with the graph's own fence; wait() blocks until that submission is done
    void submit_fenced();
    void wait();
    // submit with the graph's fence once the copies up to `copy` (an upload_async value; 0: none) have landed; wait() blocks
    // until it is done
    void submit_after(uint64_t copy);
    size_t dispatches() const { return dispatches_; }
    size_t barriers() const { return barriers_; }  // barriers recorded so far
    uint64_t id() const { return id_; }            // unique per graph in the process
    // profiling: a timestamp after each of the first 1023 dispatches (each then waits for the one before it);
    // stamps() names the dispatch each timestamp closes
    void profile() { profile_ = true; timestamp(0); }
    const std::vector<std::string> & stamps() const { return stamps_; }
    // profiling: appended to the next dispatch's stamp name (e.g. a matrix shape)
    void label(std::string s) { if (profile_) label_ = std::move(s); }
private:
    Device & d_;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> pools_;
    uint32_t pool_left_ = 0;
    size_t dispatches_ = 0, barriers_ = 0;
    uint64_t id_ = 0;
    bool open_ = true, dirty_ = false, profile_ = false, pending_ = false;
    VkFence fence_ = VK_NULL_HANDLE;
    std::vector<std::string> stamps_;
    std::string label_;
    VkDescriptorSet allocate(const Pipeline & p);
};

class Device {
public:
    // index: which Vulkan physical device (-1: the first discrete GPU, else the first device)
    explicit Device(int index = -1);
    ~Device();
    Device(const Device &) = delete;
    Device & operator=(const Device &) = delete;
    Buffer device_buffer(size_t bytes);               // device-local storage buffer
    Buffer host_buffer(size_t bytes);                 // host-visible, coherent, mapped (readback / per-step inputs)
    void release(Buffer & b);
    // bytes [offset, offset + bytes) of b as a buffer of its own (binds, copies and uploads at that offset); b owns the memory
    static Buffer view(const Buffer & b, size_t offset, size_t bytes);
    void upload(const Buffer & dst, size_t offset, const void * src, size_t bytes);  // chunked through a staging buffer
    struct CopyOp { size_t dst_offset; const void * src; size_t bytes; };
    // copy all regions into staging and issue one batched transfer + compute barrier (async when wait=false; drains before next use)
    void upload_batch(const Buffer & dst, const std::vector<CopyOp> & ops, bool wait = true);
    // a transfer-only queue next to the compute queue: upload_async's copies run while the card computes
    bool async_copies() const { return xqueue_ != VK_NULL_HANDLE; }
    // copy all regions into dst on the transfer queue (its own ring of staging pieces; the CPU copy into staging overlaps the
    // GPU's work); returns the value Graph::submit_after waits for (0: nothing to copy). The caller keeps every slot a
    // running compute pass reads out of `ops`.
    uint64_t upload_async(const Buffer & dst, const std::vector<CopyOp> & ops);
    // let the transfer queue read these host ranges directly (VK_EXT_external_memory_host; the pages stay locked in memory):
    // upload_async copies a region inside one straight from it, with no staging copy. Returns the bytes imported.
    size_t import_host(const std::vector<std::pair<const void *, size_t>> & ranges);
    // import_host takes private memory (AMD on Windows will not take a file's mapped view): aligned host blocks the device
    // owns and frees after their imports
    bool host_import() const { return host_import_ && xqueue_; }
    char * host_block(size_t bytes);
    void drop_host_block(char * p);
    void download(const Buffer & src, size_t offset, void * dst, size_t bytes);
    void fill_zero(const Buffer & dst);
    const Pipeline & pipeline(const std::string & name);  // built-in shader by name (vk_shaders.hpp), built on first use
    std::string name() const { return name_; }
    uint32_t subgroup() const { return subgroup_; }
    // packed signed int8 dot products are enabled and hardware accelerated (VK_KHR_shader_integer_dot_product)
    bool int_dot() const { return int_dot_; }
    size_t device_bytes() const { return device_bytes_; }  // device-local bytes allocated by this process
    size_t device_heap() const;                             // the largest device-local heap
    double timestamp_ns() const { return ts_period_; }
    // milliseconds upload_batch spent copying into its staging buffers (the CPU side of an upload), since the last call
    double take_fill_ms() { const double v = fill_ms_; fill_ms_ = 0; return v; }
    std::vector<uint64_t> timestamps(uint32_t count);
private:
    friend class Graph;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t family_ = 0, subgroup_ = 0;
    bool int_dot_ = false, shader_info_ = false;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    // upload_batch's two staging buffers: one fills while the other's copy runs
    VkCommandBuffer batch_cmd_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence batch_fence_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool batch_pending_[2] = {false, false};
    int batch_next_ = 0;
    void wait_batch(int i);
    void wait_batches() { wait_batch(0); wait_batch(1); }
    // upload_async: the transfer queue, its two staging buffers and command buffers, and the copy timeline
    uint32_t xfamily_ = UINT32_MAX;
    VkQueue xqueue_ = VK_NULL_HANDLE;
    VkCommandPool xpool_ = VK_NULL_HANDLE;
    // a ring of small staging pieces: the card copies one while the CPU fills the next
    static constexpr int kXPieces = 8;
    static constexpr size_t kXPiece = size_t(16) << 20;
    VkCommandBuffer xcmd_[kXPieces] = {};
    VkFence xfence_[kXPieces] = {};
    bool xpending_[kXPieces] = {};
    int xnext_ = 0;
    Buffer xstage_[kXPieces];
    // import_host: host memory the transfer queue reads in place, sorted by `begin`
    struct HostRegion { const char * begin; size_t bytes; VkBuffer buffer; VkDeviceMemory memory; };
    std::vector<HostRegion> host_regions_;
    std::vector<std::pair<char *, size_t>> host_blocks_;
    bool host_import_ = false;
    size_t import_align_ = 4096;
    PFN_vkGetMemoryHostPointerPropertiesEXT host_ptr_props_ = nullptr;
    int host_region(const void * p, size_t bytes) const;
    VkSemaphore copy_sem_ = VK_NULL_HANDLE;
    uint64_t copy_val_ = 0;
    VkQueryPool queries_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_{};
    Buffer staging_, staging2_;
    std::string name_;
    size_t device_bytes_ = 0;
    double fill_ms_ = 0;
    double ts_period_ = 1.0;
    std::vector<std::unique_ptr<Pipeline>> pipelines_;
    std::vector<Buffer> live_;  // every buffer not yet released, freed with the device
    uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) const;
    Buffer make(size_t bytes, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, bool map);
    void submit(VkCommandBuffer cmd, bool wait = true);
    VkCommandBuffer begin_once();
    void end_once(VkCommandBuffer cmd);
};

}  // namespace tqllm::vk
