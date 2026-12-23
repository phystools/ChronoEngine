// chrono_win_queue.hpp — Sanctioned Windows Low-Latency Queue & Timer Layer
// SPDX-License-Identifier: MITNC-1.0
//
// 100% documented, OS-sanctioned user-mode interfaces (ZERO kernel hacks, ZERO unsigned drivers,
// ZERO Vulkan SDK headers required):
//   1. `ScopedWinHighResTimer`:
//      Dynamically loads `winmm.dll` (`timeBeginPeriod(1)` / `timeEndPeriod(1)`) to eliminate
//      Windows' default 15.625 ms (64 Hz) Sleep/wait timer quantum cleanly via RAII.
//   2. `VulkanComputeProbe` & `VulkanComputeQueue`:
//      Dynamically loads `vulkan-1.dll` (Windows) or `libvulkan.so.1` (Linux) with minimal
//      Khronos Vulkan 1.0 C-ABI typedefs to:
//        - Enumerate all physical GPUs and hardware `VK_QUEUE_COMPUTE_BIT` queue families
//        - Create a raw hardware compute `VkDevice` + `VkQueue`
//        - Allocate host-visible + coherent storage buffers (`VkBuffer` + `VkDeviceMemory`)
//        - Compile & dispatch raw SPIR-V compute shaders (`vkCreateShaderModule` ->
//          `vkCreateComputePipelines` -> `vkCmdDispatch` -> `vkQueueSubmit` -> `vkWaitForFences`)
//      Proves a 100% ROCm-free, CUDA-free, DirectML-free hardware compute queue on Windows!

#pragma once

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #define CHRONO_VKAPI_PTR __stdcall
#else
    #include <dlfcn.h>
    #define CHRONO_VKAPI_PTR
#endif

namespace chrono {
namespace winqueue {

inline void copy_cstr(char* dst, size_t cap, const char* src) {
    if (!dst || cap == 0u) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = std::strlen(src);
    if (n >= cap) n = cap - 1u;
    std::memcpy(dst, src, n);
    dst[n] = '\0';
}

// ============================================================================
// Part 1: Sanctioned Windows High-Resolution Multimedia Timer RAII Guard
// ============================================================================

class ScopedWinHighResTimer {
#ifdef _WIN32
    using TimePeriodFn = UINT (WINAPI*)(UINT);
    HMODULE      winmm_ = nullptr;
    TimePeriodFn p_end_ = nullptr;
    uint32_t     period_ms_ = 0u;
#endif
    bool         active_ = false;

public:
    explicit ScopedWinHighResTimer(uint32_t period_ms = 1u) {
        acquire(period_ms);
    }

    ~ScopedWinHighResTimer() { release(); }

    ScopedWinHighResTimer(const ScopedWinHighResTimer&) = delete;
    ScopedWinHighResTimer& operator=(const ScopedWinHighResTimer&) = delete;

    bool acquire(uint32_t period_ms = 1u) {
        release();
#ifdef _WIN32
        if (period_ms == 0u) period_ms = 1u;
        winmm_ = LoadLibraryA("winmm.dll");
        if (!winmm_) return false;
        auto p_begin = reinterpret_cast<TimePeriodFn>(GetProcAddress(winmm_, "timeBeginPeriod"));
        p_end_ = reinterpret_cast<TimePeriodFn>(GetProcAddress(winmm_, "timeEndPeriod"));
        if (!p_begin || !p_end_) {
            FreeLibrary(winmm_);
            winmm_ = nullptr;
            p_end_ = nullptr;
            return false;
        }
        if (p_begin(static_cast<UINT>(period_ms)) == 0u /*TIMERR_NOERROR*/) {
            period_ms_ = period_ms;
            active_ = true;
            return true;
        }
        FreeLibrary(winmm_);
        winmm_ = nullptr;
        p_end_ = nullptr;
        return false;
#else
        (void)period_ms;
        return false;
#endif
    }

    void release() {
#ifdef _WIN32
        if (active_ && p_end_) {
            p_end_(static_cast<UINT>(period_ms_));
        }
        if (winmm_) {
            FreeLibrary(winmm_);
        }
        winmm_ = nullptr;
        p_end_ = nullptr;
        period_ms_ = 0u;
#endif
        active_ = false;
    }

    bool active() const { return active_; }
};

// ============================================================================
// Part 2: Zero-Header Minimal Khronos Vulkan 1.0 C-ABI Definitions
// ============================================================================

using VkResult       = int32_t;
using VkFlags        = uint32_t;
using VkBool32       = uint32_t;
using VkDeviceSize   = uint64_t;
using VkStructureType = uint32_t;

// Dispatchable handles (pointer-sized)
using VkInstance       = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice         = struct VkDevice_T*;
using VkQueue          = struct VkQueue_T*;
using VkCommandBuffer  = struct VkCommandBuffer_T*;

// Non-dispatchable handles (always 64-bit per Vulkan spec)
using VkBuffer              = uint64_t;
using VkDeviceMemory        = uint64_t;
using VkShaderModule        = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkDescriptorPool      = uint64_t;
using VkDescriptorSet       = uint64_t;
using VkPipelineLayout      = uint64_t;
using VkPipeline            = uint64_t;
using VkPipelineCache       = uint64_t;
using VkCommandPool         = uint64_t;
using VkFence               = uint64_t;
using VkSemaphore           = uint64_t;
using VkBufferView          = uint64_t;

static constexpr VkResult kVkSuccess = 0;

static constexpr VkStructureType kVkSTypeApplicationInfo                = 0u;
static constexpr VkStructureType kVkSTypeInstanceCreateInfo             = 1u;
static constexpr VkStructureType kVkSTypeDeviceQueueCreateInfo          = 2u;
static constexpr VkStructureType kVkSTypeDeviceCreateInfo               = 3u;
static constexpr VkStructureType kVkSTypeSubmitInfo                     = 4u;
static constexpr VkStructureType kVkSTypeMemoryAllocateInfo             = 5u;
static constexpr VkStructureType kVkSTypeFenceCreateInfo                = 8u;
static constexpr VkStructureType kVkSTypeBufferCreateInfo               = 12u;
static constexpr VkStructureType kVkSTypeShaderModuleCreateInfo         = 16u;
static constexpr VkStructureType kVkSTypePipelineShaderStageCreateInfo  = 18u;
static constexpr VkStructureType kVkSTypeComputePipelineCreateInfo      = 29u;
static constexpr VkStructureType kVkSTypePipelineLayoutCreateInfo       = 30u;
static constexpr VkStructureType kVkSTypeDescriptorSetLayoutCreateInfo  = 32u;
static constexpr VkStructureType kVkSTypeDescriptorPoolCreateInfo       = 33u;
static constexpr VkStructureType kVkSTypeDescriptorSetAllocateInfo      = 34u;
static constexpr VkStructureType kVkSTypeWriteDescriptorSet             = 35u;
static constexpr VkStructureType kVkSTypeCommandPoolCreateInfo          = 39u;
static constexpr VkStructureType kVkSTypeCommandBufferAllocateInfo      = 40u;
static constexpr VkStructureType kVkSTypeCommandBufferBeginInfo         = 42u;

static constexpr VkFlags kVkQueueGraphicsBit         = 0x00000001u;
static constexpr VkFlags kVkQueueComputeBit          = 0x00000002u;
static constexpr VkFlags kVkQueueTransferBit         = 0x00000004u;

static constexpr uint32_t kVkPhysDevTypeOther         = 0u;
static constexpr uint32_t kVkPhysDevTypeIntegratedGpu = 1u;
static constexpr uint32_t kVkPhysDevTypeDiscreteGpu   = 2u;
static constexpr uint32_t kVkPhysDevTypeVirtualGpu    = 3u;
static constexpr uint32_t kVkPhysDevTypeCpu           = 4u;

static constexpr VkFlags kVkMemHeapDeviceLocalBit    = 0x00000001u;
static constexpr VkFlags kVkMemPropHostVisibleBit    = 0x00000002u;
static constexpr VkFlags kVkMemPropHostCoherentBit   = 0x00000004u;

static constexpr VkFlags kVkBufferUsageStorageBit    = 0x00000020u;
static constexpr uint32_t kVkSharingModeExclusive    = 0u;
static constexpr uint32_t kVkDescriptorTypeStorageBuf = 7u;
static constexpr VkFlags kVkShaderStageComputeBit    = 0x00000020u;
static constexpr uint32_t kVkPipelineBindPointCompute = 1u;
static constexpr uint32_t kVkCmdBufLevelPrimary      = 0u;
static constexpr VkFlags kVkCmdBufUsageOneTimeSubmit = 0x00000001u;
static constexpr VkFlags kVkCmdPoolResetCmdBufBit    = 0x00000002u;

static constexpr uint32_t kVkApiVersion1_0 = (1u << 22);

struct VkApplicationInfo {
    VkStructureType sType;
    const void*     pNext;
    const char*     pApplicationName;
    uint32_t        applicationVersion;
    const char*     pEngineName;
    uint32_t        engineVersion;
    uint32_t        apiVersion;
};

struct VkInstanceCreateInfo {
    VkStructureType          sType;
    const void*              pNext;
    VkFlags                  flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char* const*       ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char* const*       ppEnabledExtensionNames;
};

struct VkPhysicalDevicePropertiesRaw {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char     deviceName[256];
    uint8_t  pipelineCacheUUID[16];
    // Official struct tail (VkPhysicalDeviceLimits + VkPhysicalDeviceSparseProperties) is 532 bytes;
    // oversized scratch buffer guarantees zero stack corruption across all Vulkan 1.x implementations.
    uint8_t  limits_and_sparse_pad[1024];
};

struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
};

struct VkQueueFamilyProperties {
    VkFlags    queueFlags;
    uint32_t   queueCount;
    uint32_t   timestampValidBits;
    VkExtent3D minImageTransferGranularity;
};

struct VkMemoryType {
    VkFlags  propertyFlags;
    uint32_t heapIndex;
};

struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags      flags;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};

struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
};

struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
    uint32_t        queueCount;
    const float*    pQueuePriorities;
};

struct VkDeviceCreateInfo {
    VkStructureType                sType;
    const void*                    pNext;
    VkFlags                        flags;
    uint32_t                       queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t                       enabledLayerCount;
    const char* const*             ppEnabledLayerNames;
    uint32_t                       enabledExtensionCount;
    const char* const*             ppEnabledExtensionNames;
    const void*                    pEnabledFeatures;
};

struct VkBufferCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    VkDeviceSize    size;
    VkFlags         usage;
    uint32_t        sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};

struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkDeviceSize    allocationSize;
    uint32_t        memoryTypeIndex;
};

struct VkShaderModuleCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    size_t          codeSize;
    const uint32_t* pCode;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t    binding;
    uint32_t    descriptorType;
    uint32_t    descriptorCount;
    VkFlags     stageFlags;
    const void* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType                     sType;
    const void*                         pNext;
    VkFlags                             flags;
    uint32_t                            bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPipelineLayoutCreateInfo {
    VkStructureType              sType;
    const void*                  pNext;
    VkFlags                      flags;
    uint32_t                     setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t                     pushConstantRangeCount;
    const void*                  pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    VkFlags         stage;
    VkShaderModule  module;
    const char*     pName;
    const void*     pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    VkStructureType                 sType;
    const void*                     pNext;
    VkFlags                         flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    int32_t                         basePipelineIndex;
};

struct VkDescriptorPoolSize {
    uint32_t type;
    uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
    VkStructureType             sType;
    const void*                 pNext;
    VkFlags                     flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    VkStructureType              sType;
    const void*                  pNext;
    VkDescriptorPool             descriptorPool;
    uint32_t                     descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkWriteDescriptorSet {
    VkStructureType               sType;
    const void*                   pNext;
    VkDescriptorSet               dstSet;
    uint32_t                      dstBinding;
    uint32_t                      dstArrayElement;
    uint32_t                      descriptorCount;
    uint32_t                      descriptorType;
    const void*                   pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const VkBufferView*           pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkCommandPool   commandPool;
    uint32_t        level;
    uint32_t        commandBufferCount;
};

struct VkCommandBufferBeginInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    const void*     pInheritanceInfo;
};

struct VkSubmitInfo {
    VkStructureType        sType;
    const void*            pNext;
    uint32_t               waitSemaphoreCount;
    const VkSemaphore*     pWaitSemaphores;
    const VkFlags*         pWaitDstStageMask;
    uint32_t               commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t               signalSemaphoreCount;
    const VkSemaphore*     pSignalSemaphores;
};

struct VkFenceCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
};

// Function pointer typedefs
using PFN_vkGetInstanceProcAddr = void* (CHRONO_VKAPI_PTR*)(VkInstance, const char*);
using PFN_vkCreateInstance = VkResult (CHRONO_VKAPI_PTR*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void (CHRONO_VKAPI_PTR*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = VkResult (CHRONO_VKAPI_PTR*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void (CHRONO_VKAPI_PTR*)(VkPhysicalDevice, VkPhysicalDevicePropertiesRaw*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (CHRONO_VKAPI_PTR*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void (CHRONO_VKAPI_PTR*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkCreateDevice = VkResult (CHRONO_VKAPI_PTR*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice = void (CHRONO_VKAPI_PTR*)(VkDevice, const void*);
using PFN_vkGetDeviceQueue = void (CHRONO_VKAPI_PTR*)(VkDevice, uint32_t, uint32_t, VkQueue*);
using PFN_vkCreateBuffer = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
using PFN_vkDestroyBuffer = void (CHRONO_VKAPI_PTR*)(VkDevice, VkBuffer, const void*);
using PFN_vkGetBufferMemoryRequirements = void (CHRONO_VKAPI_PTR*)(VkDevice, VkBuffer, VkMemoryRequirements*);
using PFN_vkAllocateMemory = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
using PFN_vkFreeMemory = void (CHRONO_VKAPI_PTR*)(VkDevice, VkDeviceMemory, const void*);
using PFN_vkBindBufferMemory = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkMapMemory = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
using PFN_vkUnmapMemory = void (CHRONO_VKAPI_PTR*)(VkDevice, VkDeviceMemory);
using PFN_vkCreateShaderModule = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void (CHRONO_VKAPI_PTR*)(VkDevice, VkShaderModule, const void*);
using PFN_vkCreateDescriptorSetLayout = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
using PFN_vkDestroyDescriptorSetLayout = void (CHRONO_VKAPI_PTR*)(VkDevice, VkDescriptorSetLayout, const void*);
using PFN_vkCreatePipelineLayout = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void (CHRONO_VKAPI_PTR*)(VkDevice, VkPipelineLayout, const void*);
using PFN_vkCreateComputePipelines = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
using PFN_vkDestroyPipeline = void (CHRONO_VKAPI_PTR*)(VkDevice, VkPipeline, const void*);
using PFN_vkCreateDescriptorPool = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
using PFN_vkDestroyDescriptorPool = void (CHRONO_VKAPI_PTR*)(VkDevice, VkDescriptorPool, const void*);
using PFN_vkAllocateDescriptorSets = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
using PFN_vkUpdateDescriptorSets = void (CHRONO_VKAPI_PTR*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
using PFN_vkCreateCommandPool = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
using PFN_vkDestroyCommandPool = void (CHRONO_VKAPI_PTR*)(VkDevice, VkCommandPool, const void*);
using PFN_vkAllocateCommandBuffers = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkBeginCommandBuffer = VkResult (CHRONO_VKAPI_PTR*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkEndCommandBuffer = VkResult (CHRONO_VKAPI_PTR*)(VkCommandBuffer);
using PFN_vkCmdBindPipeline = void (CHRONO_VKAPI_PTR*)(VkCommandBuffer, uint32_t, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void (CHRONO_VKAPI_PTR*)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
using PFN_vkCmdDispatch = void (CHRONO_VKAPI_PTR*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
using PFN_vkCreateFence = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
using PFN_vkDestroyFence = void (CHRONO_VKAPI_PTR*)(VkDevice, VkFence, const void*);
using PFN_vkQueueSubmit = VkResult (CHRONO_VKAPI_PTR*)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
using PFN_vkWaitForFences = VkResult (CHRONO_VKAPI_PTR*)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);

// ============================================================================
// Part 3: C-ABI Probe Structs & VulkanComputeProbe
// ============================================================================

static constexpr uint32_t kMaxVulkanProbeDevices = 8u;

struct VulkanDeviceInfo {
    int32_t  device_index;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t device_type;
    uint32_t api_version;
    uint32_t driver_version;
    int32_t  compute_queue_family;
    uint32_t compute_queue_count;
    int32_t  has_dedicated_compute_queue;
    uint64_t device_local_vram_bytes;
    char     device_name[128];
};

struct VulkanProbeResult {
    int32_t          available;
    int32_t          loader_loaded;
    uint32_t         device_count;
    VulkanDeviceInfo devices[kMaxVulkanProbeDevices];
    char             error[128];
};

struct VulkanLoader {
#ifdef _WIN32
    HMODULE lib = nullptr;
#else
    void*   lib = nullptr;
#endif
    PFN_vkGetInstanceProcAddr                  p_gipa = nullptr;
    PFN_vkCreateInstance                       p_create_inst = nullptr;
    PFN_vkDestroyInstance                      p_destroy_inst = nullptr;
    PFN_vkEnumeratePhysicalDevices             p_enum_devs = nullptr;
    PFN_vkGetPhysicalDeviceProperties          p_dev_props = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties p_qf_props = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties    p_mem_props = nullptr;
    PFN_vkCreateDevice                         p_create_dev = nullptr;
    PFN_vkDestroyDevice                        p_destroy_dev = nullptr;
    PFN_vkGetDeviceQueue                       p_get_queue = nullptr;
    PFN_vkCreateBuffer                         p_create_buf = nullptr;
    PFN_vkDestroyBuffer                        p_destroy_buf = nullptr;
    PFN_vkGetBufferMemoryRequirements          p_buf_mem_req = nullptr;
    PFN_vkAllocateMemory                       p_alloc_mem = nullptr;
    PFN_vkFreeMemory                           p_free_mem = nullptr;
    PFN_vkBindBufferMemory                     p_bind_buf_mem = nullptr;
    PFN_vkMapMemory                            p_map_mem = nullptr;
    PFN_vkUnmapMemory                          p_unmap_mem = nullptr;
    PFN_vkCreateShaderModule                   p_create_shader = nullptr;
    PFN_vkDestroyShaderModule                  p_destroy_shader = nullptr;
    PFN_vkCreateDescriptorSetLayout            p_create_dsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout           p_destroy_dsl = nullptr;
    PFN_vkCreatePipelineLayout                 p_create_pl = nullptr;
    PFN_vkDestroyPipelineLayout                p_destroy_pl = nullptr;
    PFN_vkCreateComputePipelines               p_create_cp = nullptr;
    PFN_vkDestroyPipeline                      p_destroy_pipe = nullptr;
    PFN_vkCreateDescriptorPool                 p_create_dp = nullptr;
    PFN_vkDestroyDescriptorPool                p_destroy_dp = nullptr;
    PFN_vkAllocateDescriptorSets               p_alloc_ds = nullptr;
    PFN_vkUpdateDescriptorSets                 p_update_ds = nullptr;
    PFN_vkCreateCommandPool                    p_create_cmdpool = nullptr;
    PFN_vkDestroyCommandPool                   p_destroy_cmdpool = nullptr;
    PFN_vkAllocateCommandBuffers               p_alloc_cmdbuf = nullptr;
    PFN_vkBeginCommandBuffer                   p_begin_cmdbuf = nullptr;
    PFN_vkEndCommandBuffer                     p_end_cmdbuf = nullptr;
    PFN_vkCmdBindPipeline                      p_cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets                p_cmd_bind_ds = nullptr;
    PFN_vkCmdDispatch                          p_cmd_dispatch = nullptr;
    PFN_vkCreateFence                          p_create_fence = nullptr;
    PFN_vkDestroyFence                         p_destroy_fence = nullptr;
    PFN_vkQueueSubmit                          p_queue_submit = nullptr;
    PFN_vkWaitForFences                        p_wait_fences = nullptr;

    ~VulkanLoader() { close(); }

    void* sym(const char* name) const {
        if (!lib) return nullptr;
#ifdef _WIN32
        return reinterpret_cast<void*>(GetProcAddress(lib, name));
#else
        return dlsym(lib, name);
#endif
    }

    template <typename T>
    bool load_inst_sym(VkInstance inst, T& fn, const char* name) {
        void* p = (p_gipa && inst) ? p_gipa(inst, name) : nullptr;
        if (!p) p = sym(name);
        fn = reinterpret_cast<T>(p);
        return fn != nullptr;
    }

    bool open() {
        if (lib) return true;
#ifdef _WIN32
        const char* cands[] = { "C:\\Windows\\System32\\vulkan-1.dll", "vulkan-1.dll" };
        for (const char* c : cands) {
            lib = LoadLibraryA(c);
            if (lib) break;
        }
#elif defined(__APPLE__)
        const char* cands[] = { "libMoltenVK.dylib", "libvulkan.1.dylib", "libvulkan.dylib" };
        for (const char* c : cands) {
            lib = dlopen(c, RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
#else
        const char* cands[] = { "libvulkan.so.1", "libvulkan.so" };
        for (const char* c : cands) {
            lib = dlopen(c, RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
#endif
        if (!lib) return false;
        p_gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(sym("vkGetInstanceProcAddr"));
        p_create_inst = reinterpret_cast<PFN_vkCreateInstance>(
            p_gipa ? p_gipa(nullptr, "vkCreateInstance") : sym("vkCreateInstance"));
        return p_create_inst != nullptr;
    }

    bool load_instance_funcs(VkInstance inst) {
        bool ok =
            load_inst_sym(inst, p_destroy_inst, "vkDestroyInstance") &&
            load_inst_sym(inst, p_enum_devs, "vkEnumeratePhysicalDevices") &&
            load_inst_sym(inst, p_dev_props, "vkGetPhysicalDeviceProperties") &&
            load_inst_sym(inst, p_qf_props, "vkGetPhysicalDeviceQueueFamilyProperties") &&
            load_inst_sym(inst, p_mem_props, "vkGetPhysicalDeviceMemoryProperties") &&
            load_inst_sym(inst, p_create_dev, "vkCreateDevice") &&
            load_inst_sym(inst, p_destroy_dev, "vkDestroyDevice") &&
            load_inst_sym(inst, p_get_queue, "vkGetDeviceQueue") &&
            load_inst_sym(inst, p_create_buf, "vkCreateBuffer") &&
            load_inst_sym(inst, p_destroy_buf, "vkDestroyBuffer") &&
            load_inst_sym(inst, p_buf_mem_req, "vkGetBufferMemoryRequirements") &&
            load_inst_sym(inst, p_alloc_mem, "vkAllocateMemory") &&
            load_inst_sym(inst, p_free_mem, "vkFreeMemory") &&
            load_inst_sym(inst, p_bind_buf_mem, "vkBindBufferMemory") &&
            load_inst_sym(inst, p_map_mem, "vkMapMemory") &&
            load_inst_sym(inst, p_unmap_mem, "vkUnmapMemory") &&
            load_inst_sym(inst, p_create_shader, "vkCreateShaderModule") &&
            load_inst_sym(inst, p_destroy_shader, "vkDestroyShaderModule") &&
            load_inst_sym(inst, p_create_dsl, "vkCreateDescriptorSetLayout") &&
            load_inst_sym(inst, p_destroy_dsl, "vkDestroyDescriptorSetLayout") &&
            load_inst_sym(inst, p_create_pl, "vkCreatePipelineLayout") &&
            load_inst_sym(inst, p_destroy_pl, "vkDestroyPipelineLayout") &&
            load_inst_sym(inst, p_create_cp, "vkCreateComputePipelines") &&
            load_inst_sym(inst, p_destroy_pipe, "vkDestroyPipeline") &&
            load_inst_sym(inst, p_create_dp, "vkCreateDescriptorPool") &&
            load_inst_sym(inst, p_destroy_dp, "vkDestroyDescriptorPool") &&
            load_inst_sym(inst, p_alloc_ds, "vkAllocateDescriptorSets") &&
            load_inst_sym(inst, p_update_ds, "vkUpdateDescriptorSets") &&
            load_inst_sym(inst, p_create_cmdpool, "vkCreateCommandPool") &&
            load_inst_sym(inst, p_destroy_cmdpool, "vkDestroyCommandPool") &&
            load_inst_sym(inst, p_alloc_cmdbuf, "vkAllocateCommandBuffers") &&
            load_inst_sym(inst, p_begin_cmdbuf, "vkBeginCommandBuffer") &&
            load_inst_sym(inst, p_end_cmdbuf, "vkEndCommandBuffer") &&
            load_inst_sym(inst, p_cmd_bind_pipe, "vkCmdBindPipeline") &&
            load_inst_sym(inst, p_cmd_bind_ds, "vkCmdBindDescriptorSets") &&
            load_inst_sym(inst, p_cmd_dispatch, "vkCmdDispatch") &&
            load_inst_sym(inst, p_create_fence, "vkCreateFence") &&
            load_inst_sym(inst, p_destroy_fence, "vkDestroyFence") &&
            load_inst_sym(inst, p_queue_submit, "vkQueueSubmit") &&
            load_inst_sym(inst, p_wait_fences, "vkWaitForFences");
        return ok;
    }

    void close() {
        if (lib) {
#ifdef _WIN32
            FreeLibrary(lib);
#else
            dlclose(lib);
#endif
            lib = nullptr;
        }
    }
};

class VulkanComputeProbe {
public:
    static VulkanProbeResult probe() {
        VulkanProbeResult res{};
        VulkanLoader vk;
        if (!vk.open()) {
            copy_cstr(res.error, sizeof(res.error), "Failed to load vulkan-1.dll / libvulkan.so.1");
            return res;
        }
        res.loader_loaded = 1;

        VkApplicationInfo app{};
        app.sType = kVkSTypeApplicationInfo;
        app.pApplicationName = "ChronoVulkanProbe";
        app.applicationVersion = 1u;
        app.pEngineName = "Chrono";
        app.engineVersion = 1u;
        app.apiVersion = kVkApiVersion1_0;

        VkInstanceCreateInfo ici{};
        ici.sType = kVkSTypeInstanceCreateInfo;
        ici.pApplicationInfo = &app;

        VkInstance inst = nullptr;
        if (vk.p_create_inst(&ici, nullptr, &inst) != kVkSuccess || !inst) {
            copy_cstr(res.error, sizeof(res.error), "vkCreateInstance failed");
            return res;
        }
        if (!vk.load_instance_funcs(inst)) {
            if (vk.p_destroy_inst) vk.p_destroy_inst(inst, nullptr);
            copy_cstr(res.error, sizeof(res.error), "Failed to resolve core Vulkan symbols");
            return res;
        }

        uint32_t cnt = 0u;
        if (vk.p_enum_devs(inst, &cnt, nullptr) != kVkSuccess || cnt == 0u) {
            vk.p_destroy_inst(inst, nullptr);
            copy_cstr(res.error, sizeof(res.error), "No Vulkan physical devices found");
            return res;
        }

        std::vector<VkPhysicalDevice> pdevs(cnt, nullptr);
        if (vk.p_enum_devs(inst, &cnt, pdevs.data()) != kVkSuccess) {
            vk.p_destroy_inst(inst, nullptr);
            copy_cstr(res.error, sizeof(res.error), "vkEnumeratePhysicalDevices failed");
            return res;
        }

        const uint32_t out_cnt = (cnt < kMaxVulkanProbeDevices) ? cnt : kMaxVulkanProbeDevices;
        res.device_count = out_cnt;
        for (uint32_t i = 0u; i < out_cnt; ++i) {
            VkPhysicalDevicePropertiesRaw props{};
            vk.p_dev_props(pdevs[i], &props);

            VulkanDeviceInfo& di = res.devices[i];
            di.device_index = static_cast<int32_t>(i);
            di.vendor_id = props.vendorID;
            di.device_id = props.deviceID;
            di.device_type = props.deviceType;
            di.api_version = props.apiVersion;
            di.driver_version = props.driverVersion;
            di.compute_queue_family = -1;
            copy_cstr(di.device_name, sizeof(di.device_name), props.deviceName);

            uint32_t qf_cnt = 0u;
            vk.p_qf_props(pdevs[i], &qf_cnt, nullptr);
            if (qf_cnt > 0u) {
                std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
                vk.p_qf_props(pdevs[i], &qf_cnt, qfs.data());
                int32_t fallback_qf = -1;
                uint32_t fallback_cnt = 0u;
                for (uint32_t q = 0u; q < qf_cnt; ++q) {
                    if ((qfs[q].queueFlags & kVkQueueComputeBit) != 0u && qfs[q].queueCount > 0u) {
                        if (fallback_qf < 0) {
                            fallback_qf = static_cast<int32_t>(q);
                            fallback_cnt = qfs[q].queueCount;
                        }
                        if ((qfs[q].queueFlags & kVkQueueGraphicsBit) == 0u) {
                            di.compute_queue_family = static_cast<int32_t>(q);
                            di.compute_queue_count = qfs[q].queueCount;
                            di.has_dedicated_compute_queue = 1;
                            break;
                        }
                    }
                }
                if (di.compute_queue_family < 0 && fallback_qf >= 0) {
                    di.compute_queue_family = fallback_qf;
                    di.compute_queue_count = fallback_cnt;
                }
            }

            VkPhysicalDeviceMemoryProperties mp{};
            vk.p_mem_props(pdevs[i], &mp);
            uint64_t dev_local = 0ull;
            for (uint32_t h = 0u; h < mp.memoryHeapCount && h < 16u; ++h) {
                if ((mp.memoryHeaps[h].flags & kVkMemHeapDeviceLocalBit) != 0u) {
                    dev_local += mp.memoryHeaps[h].size;
                }
            }
            di.device_local_vram_bytes = dev_local;
        }

        vk.p_destroy_inst(inst, nullptr);
        res.available = (res.device_count > 0u) ? 1 : 0;
        return res;
    }
};

// ============================================================================
// Part 4: Standalone Minimal SPIR-V 1.0 Compute Shader + VulkanComputeQueue
// ============================================================================

// Build minimal valid SPIR-V 1.0 compute shader:
//   layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
//   layout(std430, set = 0, binding = 0) buffer Buf { float data[]; };
//   void main() { uint i = gl_GlobalInvocationID.x; data[i] = data[i] * 2.0 + 1.0; }
inline std::vector<uint32_t> build_spirv_affine_2x_plus_1_local64() {
    auto op = [](uint32_t word_count, uint32_t opcode) -> uint32_t {
        return (word_count << 16) | (opcode & 0xFFFFu);
    };
    // SSA IDs (1..27)
    constexpr uint32_t id_main          = 1u;
    constexpr uint32_t id_void          = 2u;
    constexpr uint32_t id_fn_void       = 3u;
    constexpr uint32_t id_u32           = 4u;
    constexpr uint32_t id_i32           = 5u;
    constexpr uint32_t id_f32           = 6u;
    constexpr uint32_t id_v3u32         = 7u;
    constexpr uint32_t id_ptr_in_v3u32  = 8u;
    constexpr uint32_t id_ptr_in_u32    = 9u;
    constexpr uint32_t id_arr_f32       = 10u;
    constexpr uint32_t id_ssbo_struct   = 11u;
    constexpr uint32_t id_ptr_uni_st    = 12u;
    constexpr uint32_t id_ptr_uni_f32   = 13u;
    constexpr uint32_t id_c_u32_0       = 14u;
    constexpr uint32_t id_c_i32_0       = 15u;
    constexpr uint32_t id_c_f32_2       = 16u;
    constexpr uint32_t id_c_f32_1       = 17u;
    constexpr uint32_t id_gl_gid        = 18u;
    constexpr uint32_t id_ssbo_var      = 19u;
    constexpr uint32_t id_entry_lbl     = 20u;
    constexpr uint32_t id_ptr_x         = 21u;
    constexpr uint32_t id_idx           = 22u;
    constexpr uint32_t id_ptr_elem      = 23u;
    constexpr uint32_t id_val           = 24u;
    constexpr uint32_t id_mul           = 25u;
    constexpr uint32_t id_add           = 26u;
    constexpr uint32_t id_bound         = 27u;

    std::vector<uint32_t> s;
    s.reserve(128);
    // SPIR-V 1.0 header
    s.push_back(0x07230203u); // Magic
    s.push_back(0x00010000u); // Version 1.0
    s.push_back(0x00000000u); // Generator
    s.push_back(id_bound);    // Bound
    s.push_back(0x00000000u); // Schema

    // OpCapability Shader (1)
    s.push_back(op(2, 17)); s.push_back(1u);
    // OpMemoryModel Logical (0) GLSL450 (1)
    s.push_back(op(3, 14)); s.push_back(0u); s.push_back(1u);
    // OpEntryPoint GLCompute (5) %main "main\0" %gl_gid
    s.push_back(op(6, 15)); s.push_back(5u); s.push_back(id_main);
    s.push_back(0x6E69616Du); s.push_back(0x00000000u); s.push_back(id_gl_gid);
    // OpExecutionMode %main LocalSize (17) 64 1 1
    s.push_back(op(6, 16)); s.push_back(id_main); s.push_back(17u); s.push_back(64u); s.push_back(1u); s.push_back(1u);

    // Decorations
    // OpDecorate %gl_gid BuiltIn (11) GlobalInvocationId (28)
    s.push_back(op(4, 71)); s.push_back(id_gl_gid); s.push_back(11u); s.push_back(28u);
    // OpDecorate %arr_f32 ArrayStride (6) 4
    s.push_back(op(4, 71)); s.push_back(id_arr_f32); s.push_back(6u); s.push_back(4u);
    // OpMemberDecorate %ssbo_struct 0 Offset (35) 0
    s.push_back(op(5, 72)); s.push_back(id_ssbo_struct); s.push_back(0u); s.push_back(35u); s.push_back(0u);
    // OpDecorate %ssbo_struct BufferBlock (3)
    s.push_back(op(3, 71)); s.push_back(id_ssbo_struct); s.push_back(3u);
    // OpDecorate %ssbo_var DescriptorSet (34) 0
    s.push_back(op(4, 71)); s.push_back(id_ssbo_var); s.push_back(34u); s.push_back(0u);
    // OpDecorate %ssbo_var Binding (33) 0
    s.push_back(op(4, 71)); s.push_back(id_ssbo_var); s.push_back(33u); s.push_back(0u);

    // Types & constants
    s.push_back(op(2, 19)); s.push_back(id_void);
    s.push_back(op(3, 33)); s.push_back(id_fn_void); s.push_back(id_void);
    s.push_back(op(4, 21)); s.push_back(id_u32); s.push_back(32u); s.push_back(0u);
    s.push_back(op(4, 21)); s.push_back(id_i32); s.push_back(32u); s.push_back(1u);
    s.push_back(op(3, 22)); s.push_back(id_f32); s.push_back(32u);
    s.push_back(op(4, 23)); s.push_back(id_v3u32); s.push_back(id_u32); s.push_back(3u);
    s.push_back(op(4, 32)); s.push_back(id_ptr_in_v3u32); s.push_back(1u /*Input*/); s.push_back(id_v3u32);
    s.push_back(op(4, 32)); s.push_back(id_ptr_in_u32); s.push_back(1u /*Input*/); s.push_back(id_u32);
    s.push_back(op(3, 29)); s.push_back(id_arr_f32); s.push_back(id_f32);
    s.push_back(op(3, 30)); s.push_back(id_ssbo_struct); s.push_back(id_arr_f32);
    s.push_back(op(4, 32)); s.push_back(id_ptr_uni_st); s.push_back(2u /*Uniform*/); s.push_back(id_ssbo_struct);
    s.push_back(op(4, 32)); s.push_back(id_ptr_uni_f32); s.push_back(2u /*Uniform*/); s.push_back(id_f32);
    s.push_back(op(4, 43)); s.push_back(id_u32); s.push_back(id_c_u32_0); s.push_back(0u);
    s.push_back(op(4, 43)); s.push_back(id_i32); s.push_back(id_c_i32_0); s.push_back(0u);
    s.push_back(op(4, 43)); s.push_back(id_f32); s.push_back(id_c_f32_2); s.push_back(0x40000000u); // 2.0f
    s.push_back(op(4, 43)); s.push_back(id_f32); s.push_back(id_c_f32_1); s.push_back(0x3F800000u); // 1.0f
    s.push_back(op(4, 59)); s.push_back(id_ptr_in_v3u32); s.push_back(id_gl_gid); s.push_back(1u /*Input*/);
    s.push_back(op(4, 59)); s.push_back(id_ptr_uni_st); s.push_back(id_ssbo_var); s.push_back(2u /*Uniform*/);

    // Function %main
    s.push_back(op(5, 54)); s.push_back(id_void); s.push_back(id_main); s.push_back(0u); s.push_back(id_fn_void);
    s.push_back(op(2, 248)); s.push_back(id_entry_lbl);
    // %ptr_x = OpAccessChain %ptr_in_u32 %gl_gid %c_u32_0
    s.push_back(op(5, 65)); s.push_back(id_ptr_in_u32); s.push_back(id_ptr_x); s.push_back(id_gl_gid); s.push_back(id_c_u32_0);
    // %idx = OpLoad %u32 %ptr_x
    s.push_back(op(4, 61)); s.push_back(id_u32); s.push_back(id_idx); s.push_back(id_ptr_x);
    // %ptr_elem = OpAccessChain %ptr_uni_f32 %ssbo_var %c_i32_0 %idx
    s.push_back(op(6, 65)); s.push_back(id_ptr_uni_f32); s.push_back(id_ptr_elem);
    s.push_back(id_ssbo_var); s.push_back(id_c_i32_0); s.push_back(id_idx);
    // %val = OpLoad %f32 %ptr_elem
    s.push_back(op(4, 61)); s.push_back(id_f32); s.push_back(id_val); s.push_back(id_ptr_elem);
    // %mul = OpFMul %f32 %val %c_f32_2
    s.push_back(op(5, 133)); s.push_back(id_f32); s.push_back(id_mul); s.push_back(id_val); s.push_back(id_c_f32_2);
    // %add = OpFAdd %f32 %mul %c_f32_1
    s.push_back(op(5, 129)); s.push_back(id_f32); s.push_back(id_add); s.push_back(id_mul); s.push_back(id_c_f32_1);
    // OpStore %ptr_elem %add
    s.push_back(op(3, 62)); s.push_back(id_ptr_elem); s.push_back(id_add);
    // OpReturn; OpFunctionEnd
    s.push_back(op(1, 253));
    s.push_back(op(1, 56));
    return s;
}

class VulkanComputeQueue {
    VulkanLoader     vk_{};
    VkInstance       inst_ = nullptr;
    VkPhysicalDevice pdev_ = nullptr;
    VkDevice         dev_ = nullptr;
    VkQueue          queue_ = nullptr;
    VkCommandPool    cmd_pool_ = 0ull;
    uint32_t         qf_index_ = 0u;
    std::string      device_name_;

    int32_t find_memory_type(uint32_t type_bits, VkFlags required) const {
        VkPhysicalDeviceMemoryProperties mp{};
        vk_.p_mem_props(pdev_, &mp);
        for (uint32_t i = 0u; i < mp.memoryTypeCount && i < 32u; ++i) {
            if (((type_bits & (1u << i)) != 0u) &&
                ((mp.memoryTypes[i].propertyFlags & required) == required)) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    }

public:
    VulkanComputeQueue() = default;
    ~VulkanComputeQueue() { shutdown(); }
    VulkanComputeQueue(const VulkanComputeQueue&) = delete;
    VulkanComputeQueue& operator=(const VulkanComputeQueue&) = delete;

    const std::string& device_name() const { return device_name_; }
    uint32_t compute_queue_family() const { return qf_index_; }

    bool init(int requested_device, std::string& out_err) {
        shutdown();
        if (!vk_.open()) {
            out_err = "Failed to load vulkan-1.dll / libvulkan.so.1";
            return false;
        }
        VkApplicationInfo app{};
        app.sType = kVkSTypeApplicationInfo;
        app.pApplicationName = "ChronoVulkanCompute";
        app.applicationVersion = 1u;
        app.pEngineName = "Chrono";
        app.engineVersion = 1u;
        app.apiVersion = kVkApiVersion1_0;

        VkInstanceCreateInfo ici{};
        ici.sType = kVkSTypeInstanceCreateInfo;
        ici.pApplicationInfo = &app;

        if (vk_.p_create_inst(&ici, nullptr, &inst_) != kVkSuccess || !inst_) {
            out_err = "vkCreateInstance failed";
            return false;
        }
        if (!vk_.load_instance_funcs(inst_)) {
            out_err = "Failed to resolve core Vulkan compute functions";
            shutdown();
            return false;
        }

        uint32_t cnt = 0u;
        if (vk_.p_enum_devs(inst_, &cnt, nullptr) != kVkSuccess || cnt == 0u) {
            out_err = "No Vulkan physical devices found";
            shutdown();
            return false;
        }
        std::vector<VkPhysicalDevice> pdevs(cnt, nullptr);
        if (vk_.p_enum_devs(inst_, &cnt, pdevs.data()) != kVkSuccess) {
            out_err = "vkEnumeratePhysicalDevices failed";
            shutdown();
            return false;
        }

        int chosen = requested_device;
        if (chosen < 0 || chosen >= static_cast<int>(cnt)) {
            chosen = 0;
            for (uint32_t i = 0u; i < cnt; ++i) {
                VkPhysicalDevicePropertiesRaw props{};
                vk_.p_dev_props(pdevs[i], &props);
                if (props.deviceType == kVkPhysDevTypeDiscreteGpu) {
                    chosen = static_cast<int>(i);
                    break;
                }
            }
        }
        pdev_ = pdevs[static_cast<size_t>(chosen)];
        VkPhysicalDevicePropertiesRaw props{};
        vk_.p_dev_props(pdev_, &props);
        device_name_ = props.deviceName;

        uint32_t qf_cnt = 0u;
        vk_.p_qf_props(pdev_, &qf_cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
        if (qf_cnt > 0u) vk_.p_qf_props(pdev_, &qf_cnt, qfs.data());

        int32_t picked_qf = -1;
        for (uint32_t q = 0u; q < qf_cnt; ++q) {
            if ((qfs[q].queueFlags & kVkQueueComputeBit) != 0u && qfs[q].queueCount > 0u) {
                if (picked_qf < 0) picked_qf = static_cast<int32_t>(q);
                if ((qfs[q].queueFlags & kVkQueueGraphicsBit) == 0u) {
                    picked_qf = static_cast<int32_t>(q);
                    break;
                }
            }
        }
        if (picked_qf < 0) {
            out_err = "Selected Vulkan device exposes no VK_QUEUE_COMPUTE_BIT queue family";
            shutdown();
            return false;
        }
        qf_index_ = static_cast<uint32_t>(picked_qf);

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = kVkSTypeDeviceQueueCreateInfo;
        qci.queueFamilyIndex = qf_index_;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType = kVkSTypeDeviceCreateInfo;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos = &qci;

        if (vk_.p_create_dev(pdev_, &dci, nullptr, &dev_) != kVkSuccess || !dev_) {
            out_err = "vkCreateDevice failed";
            shutdown();
            return false;
        }
        vk_.p_get_queue(dev_, qf_index_, 0u, &queue_);
        if (!queue_) {
            out_err = "vkGetDeviceQueue returned null";
            shutdown();
            return false;
        }

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = kVkSTypeCommandPoolCreateInfo;
        cpci.flags = kVkCmdPoolResetCmdBufBit;
        cpci.queueFamilyIndex = qf_index_;
        if (vk_.p_create_cmdpool(dev_, &cpci, nullptr, &cmd_pool_) != kVkSuccess || !cmd_pool_) {
            out_err = "vkCreateCommandPool failed";
            shutdown();
            return false;
        }
        return true;
    }

    // Execute a single-SSBO raw SPIR-V compute shader synchronously via VkFence.
    bool dispatch_ssbo_inplace(
        const uint32_t* spirv_words,
        size_t spirv_bytes,
        void* host_inout,
        size_t buf_bytes,
        uint32_t groups_x,
        uint32_t groups_y,
        uint32_t groups_z,
        double& out_elapsed_ms,
        std::string& out_err)
    {
        if (!dev_ || !queue_ || !cmd_pool_) {
            out_err = "VulkanComputeQueue not initialized";
            return false;
        }
        if (!spirv_words || spirv_bytes == 0u || (spirv_bytes & 3u) != 0u || !host_inout || buf_bytes == 0u) {
            out_err = "Invalid SPIR-V or SSBO buffer arguments";
            return false;
        }

        VkBuffer              buf = 0ull;
        VkDeviceMemory        mem = 0ull;
        VkShaderModule        shader = 0ull;
        VkDescriptorSetLayout dsl = 0ull;
        VkPipelineLayout      pl = 0ull;
        VkPipeline            pipe = 0ull;
        VkDescriptorPool      dp = 0ull;
        VkDescriptorSet       ds = 0ull;
        VkCommandBuffer       cmd = nullptr;
        VkFence               fence = 0ull;

        auto cleanup = [&]() {
            if (fence)  vk_.p_destroy_fence(dev_, fence, nullptr);
            if (dp)     vk_.p_destroy_dp(dev_, dp, nullptr);
            if (pipe)   vk_.p_destroy_pipe(dev_, pipe, nullptr);
            if (pl)     vk_.p_destroy_pl(dev_, pl, nullptr);
            if (dsl)    vk_.p_destroy_dsl(dev_, dsl, nullptr);
            if (shader) vk_.p_destroy_shader(dev_, shader, nullptr);
            if (buf)    vk_.p_destroy_buf(dev_, buf, nullptr);
            if (mem)    vk_.p_free_mem(dev_, mem, nullptr);
        };

        VkBufferCreateInfo bci{};
        bci.sType = kVkSTypeBufferCreateInfo;
        bci.size = static_cast<VkDeviceSize>(buf_bytes);
        bci.usage = kVkBufferUsageStorageBit;
        bci.sharingMode = kVkSharingModeExclusive;
        if (vk_.p_create_buf(dev_, &bci, nullptr, &buf) != kVkSuccess) {
            out_err = "vkCreateBuffer failed"; cleanup(); return false;
        }

        VkMemoryRequirements mr{};
        vk_.p_buf_mem_req(dev_, buf, &mr);
        int32_t mem_idx = find_memory_type(mr.memoryTypeBits, kVkMemPropHostVisibleBit | kVkMemPropHostCoherentBit);
        if (mem_idx < 0) {
            out_err = "No HOST_VISIBLE|HOST_COHERENT Vulkan memory type found"; cleanup(); return false;
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = kVkSTypeMemoryAllocateInfo;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(mem_idx);
        if (vk_.p_alloc_mem(dev_, &mai, nullptr, &mem) != kVkSuccess) {
            out_err = "vkAllocateMemory failed"; cleanup(); return false;
        }
        if (vk_.p_bind_buf_mem(dev_, buf, mem, 0ull) != kVkSuccess) {
            out_err = "vkBindBufferMemory failed"; cleanup(); return false;
        }

        void* mapped = nullptr;
        if (vk_.p_map_mem(dev_, mem, 0ull, static_cast<VkDeviceSize>(buf_bytes), 0u, &mapped) != kVkSuccess || !mapped) {
            out_err = "vkMapMemory (upload) failed"; cleanup(); return false;
        }
        std::memcpy(mapped, host_inout, buf_bytes);
        vk_.p_unmap_mem(dev_, mem);

        VkShaderModuleCreateInfo smci{};
        smci.sType = kVkSTypeShaderModuleCreateInfo;
        smci.codeSize = spirv_bytes;
        smci.pCode = spirv_words;
        if (vk_.p_create_shader(dev_, &smci, nullptr, &shader) != kVkSuccess) {
            out_err = "vkCreateShaderModule failed"; cleanup(); return false;
        }

        VkDescriptorSetLayoutBinding bind{};
        bind.binding = 0u;
        bind.descriptorType = kVkDescriptorTypeStorageBuf;
        bind.descriptorCount = 1u;
        bind.stageFlags = kVkShaderStageComputeBit;

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = kVkSTypeDescriptorSetLayoutCreateInfo;
        dslci.bindingCount = 1u;
        dslci.pBindings = &bind;
        if (vk_.p_create_dsl(dev_, &dslci, nullptr, &dsl) != kVkSuccess) {
            out_err = "vkCreateDescriptorSetLayout failed"; cleanup(); return false;
        }

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = kVkSTypePipelineLayoutCreateInfo;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &dsl;
        if (vk_.p_create_pl(dev_, &plci, nullptr, &pl) != kVkSuccess) {
            out_err = "vkCreatePipelineLayout failed"; cleanup(); return false;
        }

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = kVkSTypeComputePipelineCreateInfo;
        cpci.stage.sType = kVkSTypePipelineShaderStageCreateInfo;
        cpci.stage.stage = kVkShaderStageComputeBit;
        cpci.stage.module = shader;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        cpci.basePipelineIndex = -1;
        if (vk_.p_create_cp(dev_, 0ull, 1u, &cpci, nullptr, &pipe) != kVkSuccess) {
            out_err = "vkCreateComputePipelines failed"; cleanup(); return false;
        }

        VkDescriptorPoolSize pool_sz{ kVkDescriptorTypeStorageBuf, 1u };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = kVkSTypeDescriptorPoolCreateInfo;
        dpci.maxSets = 1u;
        dpci.poolSizeCount = 1u;
        dpci.pPoolSizes = &pool_sz;
        if (vk_.p_create_dp(dev_, &dpci, nullptr, &dp) != kVkSuccess) {
            out_err = "vkCreateDescriptorPool failed"; cleanup(); return false;
        }

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = kVkSTypeDescriptorSetAllocateInfo;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts = &dsl;
        if (vk_.p_alloc_ds(dev_, &dsai, &ds) != kVkSuccess) {
            out_err = "vkAllocateDescriptorSets failed"; cleanup(); return false;
        }

        VkDescriptorBufferInfo dbi{ buf, 0ull, static_cast<VkDeviceSize>(buf_bytes) };
        VkWriteDescriptorSet wds{};
        wds.sType = kVkSTypeWriteDescriptorSet;
        wds.dstSet = ds;
        wds.dstBinding = 0u;
        wds.descriptorCount = 1u;
        wds.descriptorType = kVkDescriptorTypeStorageBuf;
        wds.pBufferInfo = &dbi;
        vk_.p_update_ds(dev_, 1u, &wds, 0u, nullptr);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = kVkSTypeCommandBufferAllocateInfo;
        cbai.commandPool = cmd_pool_;
        cbai.level = kVkCmdBufLevelPrimary;
        cbai.commandBufferCount = 1u;
        if (vk_.p_alloc_cmdbuf(dev_, &cbai, &cmd) != kVkSuccess || !cmd) {
            out_err = "vkAllocateCommandBuffers failed"; cleanup(); return false;
        }

        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = kVkSTypeCommandBufferBeginInfo;
        cbbi.flags = kVkCmdBufUsageOneTimeSubmit;
        if (vk_.p_begin_cmdbuf(cmd, &cbbi) != kVkSuccess) {
            out_err = "vkBeginCommandBuffer failed"; cleanup(); return false;
        }
        vk_.p_cmd_bind_pipe(cmd, kVkPipelineBindPointCompute, pipe);
        vk_.p_cmd_bind_ds(cmd, kVkPipelineBindPointCompute, pl, 0u, 1u, &ds, 0u, nullptr);
        vk_.p_cmd_dispatch(cmd, groups_x, groups_y, groups_z);
        if (vk_.p_end_cmdbuf(cmd) != kVkSuccess) {
            out_err = "vkEndCommandBuffer failed"; cleanup(); return false;
        }

        VkFenceCreateInfo fci{};
        fci.sType = kVkSTypeFenceCreateInfo;
        if (vk_.p_create_fence(dev_, &fci, nullptr, &fence) != kVkSuccess) {
            out_err = "vkCreateFence failed"; cleanup(); return false;
        }

        VkSubmitInfo si{};
        si.sType = kVkSTypeSubmitInfo;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cmd;

        const auto t0 = std::chrono::steady_clock::now();
        if (vk_.p_queue_submit(queue_, 1u, &si, fence) != kVkSuccess) {
            out_err = "vkQueueSubmit failed"; cleanup(); return false;
        }
        // Safe 5-second timeout (5e9 ns) so WDDM can never deadlock
        if (vk_.p_wait_fences(dev_, 1u, &fence, 1u, 5000000000ull) != kVkSuccess) {
            out_err = "vkWaitForFences failed or timed out"; cleanup(); return false;
        }
        const auto t1 = std::chrono::steady_clock::now();
        out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        mapped = nullptr;
        if (vk_.p_map_mem(dev_, mem, 0ull, static_cast<VkDeviceSize>(buf_bytes), 0u, &mapped) != kVkSuccess || !mapped) {
            out_err = "vkMapMemory (readback) failed"; cleanup(); return false;
        }
        std::memcpy(host_inout, mapped, buf_bytes);
        vk_.p_unmap_mem(dev_, mem);

        cleanup();
        return true;
    }

    // End-to-end hardware compute self-test (count must be a multiple of 64, <= 4096)
    bool run_affine_selftest(uint32_t count, float& out_max_err, double& out_elapsed_ms, std::string& out_err) {
        if (count == 0u) count = 256u;
        if ((count & 63u) != 0u) count = ((count + 63u) / 64u) * 64u;
        if (count > 4096u) count = 4096u;

        std::vector<float> buf(count, 0.0f);
        std::vector<float> expected(count, 0.0f);
        for (uint32_t i = 0u; i < count; ++i) {
            float v = static_cast<float>(static_cast<int32_t>(i) - 128) * 0.125f;
            buf[i] = v;
            expected[i] = v * 2.0f + 1.0f;
        }
        const auto spirv = build_spirv_affine_2x_plus_1_local64();
        if (!dispatch_ssbo_inplace(
                spirv.data(),
                spirv.size() * sizeof(uint32_t),
                buf.data(),
                buf.size() * sizeof(float),
                count / 64u, 1u, 1u,
                out_elapsed_ms,
                out_err)) {
            return false;
        }
        float max_err = 0.0f;
        for (uint32_t i = 0u; i < count; ++i) {
            float d = std::fabs(buf[i] - expected[i]);
            if (d > max_err) max_err = d;
        }
        out_max_err = max_err;
        return true;
    }

    void shutdown() {
        if (dev_) {
            if (cmd_pool_ && vk_.p_destroy_cmdpool) vk_.p_destroy_cmdpool(dev_, cmd_pool_, nullptr);
            if (vk_.p_destroy_dev) vk_.p_destroy_dev(dev_, nullptr);
        }
        if (inst_ && vk_.p_destroy_inst) {
            vk_.p_destroy_inst(inst_, nullptr);
        }
        cmd_pool_ = 0ull;
        queue_ = nullptr;
        dev_ = nullptr;
        pdev_ = nullptr;
        inst_ = nullptr;
        qf_index_ = 0u;
        device_name_.clear();
        vk_.close();
    }
};

} // namespace winqueue
} // namespace chrono
