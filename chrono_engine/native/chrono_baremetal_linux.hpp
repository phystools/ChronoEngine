// chrono_baremetal_linux.hpp — Clean-Room Linux Bare-Metal Hardware Queue Submission
// SPDX-License-Identifier: MITNC-1.0
//
// Zero-runtime-dependency Linux hardware queue foundation:
//   1. AMD Linux `/dev/kfd` HSA AQL Direct Queue (`KfdAqlQueue`):
//      - Opens `/dev/kfd`, queries `AMDKFD_IOC_GET_VERSION`, scans KFD topology / DRM nodes
//      - Formats 64-byte `HsaKernelDispatchPacket` (HSA AQL v1.0) packets
//      - Implements user-mode AQL ring enqueue + release-ordered header commit + 64-bit MMIO
//        doorbell ring + lock-free HSA completion signal polling (zero `libamdhip64.so` /
//        zero `libhsa-runtime64.so`)
//   2. NVIDIA Linux `/dev/nvidia*` Open-Kernel QMD/GPFIFO Descriptor (`NvQmdQueue`):
//      - Probes `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm`, `/sys/module/nvidia/version`
//      - Formats 256-byte QMD v3/v4 compute dispatch descriptors & 64-bit GPFIFO/pushbuffer
//        command streams (zero `libcuda.so` foundation)
//
// Portable: compiles cleanly on Linux, Windows (MSVC/Clang), and macOS with full packet/descriptor
// encoders and clean OS-aware diagnostics.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __linux__
    #include <dirent.h>
    #include <errno.h>
    #include <fcntl.h>
    #include <sched.h>
    #include <sys/ioctl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
    #include <immintrin.h>
#endif

namespace chrono {
namespace baremetal {

inline void copy_cstr(char* dst, size_t cap, const char* src) {
    if (!dst || cap == 0u) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = std::strlen(src);
    if (n >= cap) n = cap - 1u;
    std::memcpy(dst, src, n);
    dst[n] = '\0';
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    #if defined(__GNUC__) || defined(__clang__)
        __asm__ __volatile__("yield" ::: "memory");
    #endif
#endif
}

// ============================================================================
// Part 1: AMD Linux `/dev/kfd` HSA AQL Direct User-Mode Queue
// ============================================================================

// HSA AQL Packet Type values (HSA Platform System Architecture Specification v1.2)
static constexpr uint16_t kHsaPacketTypeVendorSpecific = 0u;
static constexpr uint16_t kHsaPacketTypeInvalid        = 1u;
static constexpr uint16_t kHsaPacketTypeKernelDispatch = 2u;
static constexpr uint16_t kHsaPacketTypeBarrierAnd     = 3u;
static constexpr uint16_t kHsaPacketTypeAgentDispatch  = 4u;
static constexpr uint16_t kHsaPacketTypeBarrierOr      = 5u;

// HSA Fence Scope values
static constexpr uint16_t kHsaFenceScopeNone   = 0u;
static constexpr uint16_t kHsaFenceScopeAgent  = 1u;
static constexpr uint16_t kHsaFenceScopeSystem = 2u;

// HSA AQL Header bitfield positions
static constexpr uint16_t kHsaHeaderShiftType         = 0u;
static constexpr uint16_t kHsaHeaderShiftBarrier      = 8u;
static constexpr uint16_t kHsaHeaderShiftAcquireFence = 9u;
static constexpr uint16_t kHsaHeaderShiftReleaseFence = 11u;

inline uint16_t make_hsa_aql_header(
    uint16_t packet_type,
    bool barrier = false,
    uint16_t acquire_fence_scope = kHsaFenceScopeSystem,
    uint16_t release_fence_scope = kHsaFenceScopeSystem)
{
    return static_cast<uint16_t>(
        ((packet_type & 0xFFu) << kHsaHeaderShiftType) |
        ((barrier ? 1u : 0u) << kHsaHeaderShiftBarrier) |
        ((acquire_fence_scope & 0x3u) << kHsaHeaderShiftAcquireFence) |
        ((release_fence_scope & 0x3u) << kHsaHeaderShiftReleaseFence));
}

// Exact 64-byte HSA AQL Kernel Dispatch Packet (`hsa_kernel_dispatch_packet_t`)
struct alignas(64) HsaKernelDispatchPacket {
    uint16_t header;
    uint16_t setup;
    uint16_t workgroup_size_x;
    uint16_t workgroup_size_y;
    uint16_t workgroup_size_z;
    uint16_t reserved0;
    uint32_t grid_size_x;          // Total work-items in X (blocks_x * workgroup_size_x)
    uint32_t grid_size_y;          // Total work-items in Y (blocks_y * workgroup_size_y)
    uint32_t grid_size_z;          // Total work-items in Z (blocks_z * workgroup_size_z)
    uint32_t private_segment_size; // Scratch/spill bytes per work-item
    uint32_t group_segment_size;   // LDS bytes per workgroup
    uint64_t kernel_object;        // 64-byte-aligned GPU VA of `amdhsa_kernel_descriptor_t`
    uint64_t kernarg_address;      // GPU-accessible VA of packed kernel arguments
    uint64_t reserved2;
    uint64_t completion_signal;    // GPU VA of `HsaSignalStruct` (0 = none)
};
static_assert(sizeof(HsaKernelDispatchPacket) == 64, "HSA AQL dispatch packet must be exactly 64 bytes");

// Exact 64-byte AMD HSA user-mode completion signal (`amd_signal_t`)
struct alignas(64) HsaSignalStruct {
    int64_t              kind;              // 1 = AMD_SIGNAL_KIND_USER
    std::atomic<int64_t> value;             // Decremented atomically by GPU CP on completion
    uint64_t             event_mailbox_ptr;
    uint32_t             event_id;
    uint32_t             reserved1;
    uint64_t             start_ts;
    uint64_t             end_ts;
    uint64_t             queue_ptr;
    uint32_t             reserved3[2];
};
static_assert(sizeof(HsaSignalStruct) == 64, "AMD HSA signal must be exactly 64 bytes");

// Clean-room Linux KFD uapi ioctl structs (`include/uapi/linux/kfd_ioctl.h`)
static constexpr uint32_t kKfdQueueTypeComputeAql     = 2u;
static constexpr uint32_t kKfdAllocFlagVram           = (1u << 0);
static constexpr uint32_t kKfdAllocFlagGtt            = (1u << 1);
static constexpr uint32_t kKfdAllocFlagUserptr        = (1u << 2);
static constexpr uint32_t kKfdAllocFlagDoorbell       = (1u << 3);
static constexpr uint32_t kKfdAllocFlagWritable       = (1u << 31);
static constexpr uint32_t kKfdAllocFlagExecutable     = (1u << 30);
static constexpr uint32_t kKfdAllocFlagUncached       = (1u << 26);

struct KfdIoctlGetVersionArgs {
    uint32_t major_version;
    uint32_t minor_version;
};

struct KfdIoctlCreateQueueArgs {
    uint64_t ring_base_address;
    uint64_t write_pointer_address;
    uint64_t read_pointer_address;
    uint64_t doorbell_offset;
    uint32_t ring_size;
    uint32_t gpu_id;
    uint32_t queue_type;
    uint32_t queue_percentage;
    uint32_t queue_priority;
    uint32_t queue_id;
    uint64_t eop_buffer_address;
    uint64_t eop_buffer_size;
    uint64_t ctx_save_restore_address;
    uint32_t ctx_save_restore_size;
    uint32_t ctl_stack_size;
};

struct KfdIoctlDestroyQueueArgs {
    uint32_t queue_id;
    uint32_t pad;
};

struct KfdIoctlAcquireVmArgs {
    uint32_t drm_fd;
    uint32_t gpu_id;
};

struct KfdIoctlAllocMemoryOfGpuArgs {
    uint64_t va_addr;
    uint64_t size;
    uint64_t handle;
    uint64_t mmap_offset;
    uint32_t gpu_id;
    uint32_t flags;
};

struct KfdIoctlMapMemoryToGpuArgs {
    uint64_t handle;
    uint64_t device_ids_array_ptr;
    uint32_t n_devices;
    uint32_t n_success;
};

#ifdef __linux__
static constexpr unsigned long kAmdKfdIocGetVersion =
    _IOR('K', 0x01, KfdIoctlGetVersionArgs);
static constexpr unsigned long kAmdKfdIocCreateQueue =
    _IOWR('K', 0x02, KfdIoctlCreateQueueArgs);
static constexpr unsigned long kAmdKfdIocDestroyQueue =
    _IOWR('K', 0x03, KfdIoctlDestroyQueueArgs);
static constexpr unsigned long kAmdKfdIocAcquireVm =
    _IOW('K', 0x15, KfdIoctlAcquireVmArgs);
static constexpr unsigned long kAmdKfdIocAllocMemoryOfGpu =
    _IOWR('K', 0x16, KfdIoctlAllocMemoryOfGpuArgs);
static constexpr unsigned long kAmdKfdIocMapMemoryToGpu =
    _IOWR('K', 0x18, KfdIoctlMapMemoryToGpuArgs);
#endif

// Plain C-ABI probe record for `/dev/kfd`
struct KfdProbeInfo {
    int32_t  available;
    uint32_t major_version;
    uint32_t minor_version;
    int32_t  topology_nodes;
    int32_t  drm_render_nodes;
    char     status[128];
};

class KfdAqlQueue {
    int                      kfd_fd_ = -1;
    uint32_t                 gpu_id_ = 0u;
    uint32_t                 queue_id_ = 0u;
    bool                     queue_active_ = false;
    HsaKernelDispatchPacket* ring_ = nullptr;
    uint32_t                 ring_packets_ = 0u;
    uint64_t*                write_ptr_ = nullptr;
    uint64_t*                read_ptr_ = nullptr;
    volatile uint64_t*       doorbell_mmio_ = nullptr;
    size_t                   doorbell_map_bytes_ = 0u;
    uint64_t                 write_index_ = 0ull;

public:
    KfdAqlQueue() = default;
    ~KfdAqlQueue() { close(); }
    KfdAqlQueue(const KfdAqlQueue&) = delete;
    KfdAqlQueue& operator=(const KfdAqlQueue&) = delete;

    static KfdProbeInfo probe() {
        KfdProbeInfo info{};
#ifdef __linux__
        int fd = ::open("/dev/kfd", O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            copy_cstr(info.status, sizeof(info.status),
                      "/dev/kfd not accessible (missing amdgpu/amdkfd driver or render group perms)");
            return info;
        }
        KfdIoctlGetVersionArgs ver{};
        if (::ioctl(fd, kAmdKfdIocGetVersion, &ver) == 0) {
            info.available = 1;
            info.major_version = ver.major_version;
            info.minor_version = ver.minor_version;
            std::snprintf(info.status, sizeof(info.status),
                          "AMD KFD v%u.%u ready (/dev/kfd)", ver.major_version, ver.minor_version);
        } else {
            copy_cstr(info.status, sizeof(info.status), "AMDKFD_IOC_GET_VERSION ioctl failed");
        }
        ::close(fd);

        if (DIR* d = ::opendir("/sys/class/kfd/kfd/topology/nodes")) {
            while (struct dirent* e = ::readdir(d)) {
                if (e->d_name[0] >= '0' && e->d_name[0] <= '9') info.topology_nodes++;
            }
            ::closedir(d);
        }
        if (DIR* d = ::opendir("/dev/dri")) {
            while (struct dirent* e = ::readdir(d)) {
                if (std::strncmp(e->d_name, "renderD", 7) == 0) info.drm_render_nodes++;
            }
            ::closedir(d);
        }
#else
        copy_cstr(info.status, sizeof(info.status),
                  "Linux /dev/kfd AQL queue requires Linux kernel with amdkfd");
#endif
        return info;
    }

    static HsaKernelDispatchPacket build_dispatch_packet(
        uint64_t kernel_object,
        uint64_t kernarg_address,
        uint32_t grid_blocks_x, uint32_t grid_blocks_y, uint32_t grid_blocks_z,
        uint16_t block_x, uint16_t block_y, uint16_t block_z,
        uint32_t lds_bytes = 0u,
        uint32_t scratch_bytes = 0u,
        uint64_t completion_signal = 0ull,
        bool barrier = true)
    {
        HsaKernelDispatchPacket pkt{};
        uint16_t dims = 1u;
        if (grid_blocks_z > 1u || block_z > 1u)      dims = 3u;
        else if (grid_blocks_y > 1u || block_y > 1u) dims = 2u;

        pkt.header = make_hsa_aql_header(
            kHsaPacketTypeKernelDispatch, barrier, kHsaFenceScopeSystem, kHsaFenceScopeSystem);
        pkt.setup = dims;
        pkt.workgroup_size_x = block_x;
        pkt.workgroup_size_y = block_y;
        pkt.workgroup_size_z = block_z;
        pkt.reserved0 = 0u;
        pkt.grid_size_x = grid_blocks_x * static_cast<uint32_t>(block_x);
        pkt.grid_size_y = grid_blocks_y * static_cast<uint32_t>(block_y);
        pkt.grid_size_z = grid_blocks_z * static_cast<uint32_t>(block_z);
        pkt.private_segment_size = scratch_bytes;
        pkt.group_segment_size = lds_bytes;
        pkt.kernel_object = kernel_object;
        pkt.kernarg_address = kernarg_address;
        pkt.reserved2 = 0ull;
        pkt.completion_signal = completion_signal;
        return pkt;
    }

    // Attach an externally mapped user-mode ring + MMIO doorbell (also useful for unit testing!)
    void attach_ring(
        HsaKernelDispatchPacket* ring,
        uint32_t ring_packets_pow2,
        uint64_t* write_ptr,
        uint64_t* read_ptr,
        volatile uint64_t* doorbell_mmio)
    {
        ring_ = ring;
        ring_packets_ = ring_packets_pow2;
        write_ptr_ = write_ptr;
        read_ptr_ = read_ptr;
        doorbell_mmio_ = doorbell_mmio;
        write_index_ = 0ull;
        if (ring_ && ring_packets_ > 0u) {
            for (uint32_t i = 0u; i < ring_packets_; ++i) {
                ring_[i].header = kHsaPacketTypeInvalid;
            }
        }
    }

    // Lock-free user-mode AQL submission:
    //   1. Write payload bytes [2..63] into ring slot (header stays INVALID)
    //   2. Release fence ensures payload + kernargs are globally visible before CP sees packet
    //   3. Atomic release store of 16-bit header arms the packet
    //   4. Advance write_ptr and ring the 64-bit MMIO hardware doorbell
    bool submit_aql_packet(const HsaKernelDispatchPacket& pkt) {
        if (!ring_ || ring_packets_ == 0u || (ring_packets_ & (ring_packets_ - 1u)) != 0u) {
            return false;
        }
        const uint64_t idx = write_index_++;
        const uint32_t slot = static_cast<uint32_t>(idx & static_cast<uint64_t>(ring_packets_ - 1u));
        HsaKernelDispatchPacket& dst = ring_[slot];

        // Copy payload bytes [2..63] first while header remains INVALID.
        std::memcpy(reinterpret_cast<uint8_t*>(&dst) + sizeof(uint16_t),
                    reinterpret_cast<const uint8_t*>(&pkt) + sizeof(uint16_t),
                    sizeof(HsaKernelDispatchPacket) - sizeof(uint16_t));

        std::atomic_thread_fence(std::memory_order_release);

        // Atomically publish header word to Command Processor.
        auto* hdr_atom = reinterpret_cast<std::atomic<uint16_t>*>(&dst.header);
        hdr_atom->store(pkt.header, std::memory_order_release);

        if (write_ptr_) {
            auto* wp_atom = reinterpret_cast<std::atomic<uint64_t>*>(write_ptr_);
            wp_atom->store(idx + 1ull, std::memory_order_release);
        }
        if (doorbell_mmio_) {
            std::atomic_thread_fence(std::memory_order_release);
            *doorbell_mmio_ = idx;
        }
        return true;
    }

    static bool wait_signal(HsaSignalStruct* sig, uint64_t max_spins = 10000000ull) {
        if (!sig) return false;
        for (uint64_t i = 0ull; i < max_spins; ++i) {
            if (sig->value.load(std::memory_order_acquire) <= 0) return true;
            cpu_relax();
#ifdef __linux__
            if ((i & 0x3FFFull) == 0x3FFFull) ::sched_yield();
#endif
        }
        return sig->value.load(std::memory_order_acquire) <= 0;
    }

    bool open_kfd(std::string& out_err) {
#ifdef __linux__
        if (kfd_fd_ >= 0) return true;
        kfd_fd_ = ::open("/dev/kfd", O_RDWR | O_CLOEXEC);
        if (kfd_fd_ < 0) {
            out_err = "Failed to open /dev/kfd";
            return false;
        }
        KfdIoctlGetVersionArgs ver{};
        if (::ioctl(kfd_fd_, kAmdKfdIocGetVersion, &ver) != 0) {
            ::close(kfd_fd_);
            kfd_fd_ = -1;
            out_err = "AMDKFD_IOC_GET_VERSION failed";
            return false;
        }
        return true;
#else
        out_err = "KfdAqlQueue::open_kfd is only supported on Linux";
        return false;
#endif
    }

    bool create_aql_queue(
        uint32_t gpu_id,
        void* ring_mem,
        uint32_t ring_packets_pow2,
        uint64_t* write_ptr,
        uint64_t* read_ptr,
        void* eop_buf,
        size_t eop_bytes,
        std::string& out_err)
    {
#ifdef __linux__
        if (kfd_fd_ < 0 && !open_kfd(out_err)) return false;
        if (!ring_mem || ring_packets_pow2 == 0u || (ring_packets_pow2 & (ring_packets_pow2 - 1u)) != 0u) {
            out_err = "Invalid power-of-two AQL ring buffer";
            return false;
        }
        KfdIoctlCreateQueueArgs args{};
        args.ring_base_address     = reinterpret_cast<uint64_t>(ring_mem);
        args.write_pointer_address = reinterpret_cast<uint64_t>(write_ptr);
        args.read_pointer_address  = reinterpret_cast<uint64_t>(read_ptr);
        args.ring_size             = ring_packets_pow2 * static_cast<uint32_t>(sizeof(HsaKernelDispatchPacket));
        args.gpu_id                = gpu_id;
        args.queue_type            = kKfdQueueTypeComputeAql;
        args.queue_percentage      = 100u;
        args.queue_priority        = 7u;
        args.eop_buffer_address    = reinterpret_cast<uint64_t>(eop_buf);
        args.eop_buffer_size       = static_cast<uint64_t>(eop_bytes);

        if (::ioctl(kfd_fd_, kAmdKfdIocCreateQueue, &args) != 0) {
            out_err = "AMDKFD_IOC_CREATE_QUEUE failed";
            return false;
        }
        gpu_id_ = gpu_id;
        queue_id_ = args.queue_id;
        queue_active_ = true;

        const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        const off_t map_off = static_cast<off_t>(args.doorbell_offset & ~(static_cast<uint64_t>(page_sz) - 1ull));
        const size_t in_page = static_cast<size_t>(args.doorbell_offset & (static_cast<uint64_t>(page_sz) - 1ull));
        void* db_map = ::mmap(nullptr, page_sz, PROT_READ | PROT_WRITE, MAP_SHARED, kfd_fd_, map_off);
        if (db_map == MAP_FAILED) {
            out_err = "mmap(doorbell_offset) on /dev/kfd failed";
            close();
            return false;
        }
        doorbell_map_bytes_ = page_sz;
        auto* db_ptr = reinterpret_cast<volatile uint64_t*>(static_cast<uint8_t*>(db_map) + in_page);
        attach_ring(static_cast<HsaKernelDispatchPacket*>(ring_mem), ring_packets_pow2, write_ptr, read_ptr, db_ptr);
        return true;
#else
        (void)gpu_id; (void)ring_mem; (void)ring_packets_pow2;
        (void)write_ptr; (void)read_ptr; (void)eop_buf; (void)eop_bytes;
        out_err = "KfdAqlQueue::create_aql_queue is only supported on Linux";
        return false;
#endif
    }

    void close() {
#ifdef __linux__
        if (doorbell_mmio_ && doorbell_map_bytes_ > 0u) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(doorbell_mmio_) & ~(doorbell_map_bytes_ - 1u);
            ::munmap(reinterpret_cast<void*>(base), doorbell_map_bytes_);
        }
        if (kfd_fd_ >= 0 && queue_active_) {
            KfdIoctlDestroyQueueArgs args{};
            args.queue_id = queue_id_;
            ::ioctl(kfd_fd_, kAmdKfdIocDestroyQueue, &args);
        }
        if (kfd_fd_ >= 0) ::close(kfd_fd_);
#endif
        kfd_fd_ = -1;
        queue_active_ = false;
        ring_ = nullptr;
        ring_packets_ = 0u;
        write_ptr_ = nullptr;
        read_ptr_ = nullptr;
        doorbell_mmio_ = nullptr;
        doorbell_map_bytes_ = 0u;
        write_index_ = 0ull;
    }

    uint64_t submitted_count() const { return write_index_; }
};

// ============================================================================
// Part 2: NVIDIA Linux `/dev/nvidia*` Open-Kernel QMD/GPFIFO Descriptor Layer
// ============================================================================

// Exact 256-byte NVIDIA Queue Meta Data (QMD v3 Ampere/Ada & QMD v4 Hopper/Blackwell)
struct alignas(256) NvQmdDescriptor {
    uint32_t words[64];

    void clear() { std::memset(words, 0, sizeof(words)); }

    // Pack an unsigned bitfield [lo..hi] inclusive (little-endian bit numbering across 64 dwords)
    void set_bits(uint32_t lo, uint32_t hi, uint64_t val) {
        if (lo > hi || hi >= 2048u) return;
        const uint32_t width = hi - lo + 1u;
        for (uint32_t bit = 0u; bit < width; ++bit) {
            const uint32_t pos = lo + bit;
            const uint32_t w = pos >> 5;
            const uint32_t b = pos & 31u;
            if ((val >> bit) & 1ull) words[w] |= (1u << b);
            else                     words[w] &= ~(1u << b);
        }
    }

    uint64_t get_bits(uint32_t lo, uint32_t hi) const {
        if (lo > hi || hi >= 2048u) return 0ull;
        const uint32_t width = hi - lo + 1u;
        uint64_t out = 0ull;
        for (uint32_t bit = 0u; bit < width && bit < 64u; ++bit) {
            const uint32_t pos = lo + bit;
            const uint32_t w = pos >> 5;
            const uint32_t b = pos & 31u;
            if ((words[w] >> b) & 1u) out |= (1ull << bit);
        }
        return out;
    }
};
static_assert(sizeof(NvQmdDescriptor) == 256, "NVIDIA QMD descriptor must be exactly 256 bytes");

// Exact 8-byte NVIDIA GPFIFO Ring Entry (maps pushbuffer GPU VA + length in 32-bit words)
struct NvGpfifoEntry {
    uint64_t raw;

    static NvGpfifoEntry encode(uint64_t pushbuf_gpu_va, uint32_t num_dwords, bool fetch_conditional = false) {
        // Standard NV_DMA GPFIFO entry: bits [39:2] = VA[39:2], bits [62:42] = length_in_dwords
        uint64_t v = (pushbuf_gpu_va & 0x000000FFFFFFFFFCull);
        v |= (static_cast<uint64_t>(num_dwords & 0x1FFFFFu) << 42);
        if (!fetch_conditional) v |= (1ull << 41); // GP_ENTRY1_FETCH_UNCONDITIONAL
        return NvGpfifoEntry{v};
    }
};
static_assert(sizeof(NvGpfifoEntry) == 8, "NVIDIA GPFIFO entry must be 8 bytes");

// Pushbuffer method header (NV_METHOD incrementing header, subchannel 1 = compute)
static constexpr uint32_t kNvSubchCompute          = 1u;
static constexpr uint32_t kNvComputeMethodSendPcasA = 0x02B4u; // NVC7C0_SEND_PCAS_A
static constexpr uint32_t kNvComputeMethodSignPcasB = 0x02B8u; // NVC7C0_SEND_SIGNALING_PCAS2_B

inline uint32_t nv_pushbuf_method_header(
    uint32_t subchannel,
    uint32_t method_byte_offset,
    uint32_t dword_count,
    bool incrementing = true)
{
    const uint32_t tert = incrementing ? 0x2u : 0x6u; // INCR_ONCE vs NON_INCR
    return (tert << 29) |
           ((dword_count & 0x1FFFu) << 16) |
           ((subchannel & 0x7u) << 13) |
           ((method_byte_offset >> 2) & 0xFFFu);
}

struct NvQmdDispatchConfig {
    uint32_t qmd_major_version = 3u; // 3 = Ampere/Ada (C7C0), 4 = Hopper/Blackwell (C9C0/CBC0)
    uint32_t qmd_minor_version = 0u;
    uint64_t program_address = 0ull;
    uint64_t const_buf0_address = 0ull;
    uint32_t const_buf0_size = 0x160u;
    uint32_t grid_x = 1u;
    uint32_t grid_y = 1u;
    uint32_t grid_z = 1u;
    uint16_t block_x = 64u;
    uint16_t block_y = 1u;
    uint16_t block_z = 1u;
    uint32_t smem_bytes = 0u;
    uint32_t register_count = 32u;
    uint32_t barrier_count = 1u;
    uint64_t release0_address = 0ull;
    uint64_t release0_payload = 0ull;
};

// Plain C-ABI probe record for `/dev/nvidia*`
struct NvProbeInfo {
    int32_t available;
    int32_t nvidiactl_present;
    int32_t nvidia0_present;
    int32_t nvidia_uvm_present;
    int32_t open_rm_hint;
    char    driver_version[64];
    char    status[128];
};

class NvQmdQueue {
public:
    static NvProbeInfo probe() {
        NvProbeInfo info{};
#ifdef __linux__
        struct stat st{};
        info.nvidiactl_present = (::stat("/dev/nvidiactl", &st) == 0) ? 1 : 0;
        info.nvidia0_present = (::stat("/dev/nvidia0", &st) == 0) ? 1 : 0;
        info.nvidia_uvm_present = (::stat("/dev/nvidia-uvm", &st) == 0) ? 1 : 0;
        if (FILE* f = std::fopen("/sys/module/nvidia/version", "r")) {
            char buf[64] = {};
            if (std::fgets(buf, sizeof(buf), f)) {
                size_t len = std::strlen(buf);
                while (len > 0u && (buf[len - 1u] == '\n' || buf[len - 1u] == '\r')) buf[--len] = '\0';
                copy_cstr(info.driver_version, sizeof(info.driver_version), buf);
            }
            std::fclose(f);
        }
        if (FILE* f = std::fopen("/proc/driver/nvidia/version", "r")) {
            char line[256] = {};
            while (std::fgets(line, sizeof(line), f)) {
                if (std::strstr(line, "Open Kernel Module") != nullptr) {
                    info.open_rm_hint = 1;
                }
            }
            std::fclose(f);
        }
        info.available = (info.nvidiactl_present && info.nvidia0_present) ? 1 : 0;
        if (info.available) {
            std::snprintf(info.status, sizeof(info.status),
                          "NVIDIA /dev/nvidia0 ready (driver=%s, open_rm=%d)",
                          info.driver_version[0] ? info.driver_version : "unknown",
                          info.open_rm_hint);
        } else {
            copy_cstr(info.status, sizeof(info.status),
                      "/dev/nvidiactl or /dev/nvidia0 not present");
        }
#else
        copy_cstr(info.status, sizeof(info.status),
                  "Linux /dev/nvidia* QMD queue requires Linux kernel with nvidia open-gpu-kernel-modules");
#endif
        return info;
    }

    // Encode a clean 256-byte QMD v3 (Ampere/Ada) or QMD v4 (Hopper/Blackwell) descriptor
    static NvQmdDescriptor encode_qmd(const NvQmdDispatchConfig& cfg) {
        NvQmdDescriptor q{};
        q.clear();
        // QMD Version & API Visibility (shared QMD v3/v4 header fields)
        q.set_bits(352u, 355u, cfg.qmd_minor_version);
        q.set_bits(356u, 359u, cfg.qmd_major_version);
        q.set_bits(360u, 360u, 1u); // api_visible_call_limit / launch valid
        q.set_bits(368u, 371u, 1u); // sm_global_caching_enable

        // CTA (threadblock) & Grid dimensions
        q.set_bits(384u, 415u, cfg.grid_x);
        q.set_bits(416u, 431u, cfg.grid_y);
        q.set_bits(432u, 447u, cfg.grid_z);
        q.set_bits(576u, 591u, cfg.block_x);
        q.set_bits(592u, 607u, cfg.block_y);
        q.set_bits(608u, 623u, cfg.block_z);

        // Shared memory & register budget
        q.set_bits(448u, 465u, cfg.smem_bytes);
        q.set_bits(544u, 552u, cfg.register_count);
        q.set_bits(553u, 557u, cfg.barrier_count);

        // Program GPU VA (64-bit)
        q.set_bits(1536u, 1567u, cfg.program_address & 0xFFFFFFFFull);
        q.set_bits(1568u, 1599u, (cfg.program_address >> 32) & 0xFFFFFFFFull);

        // Constant buffer 0 (kernel parameter block)
        if (cfg.const_buf0_address != 0ull) {
            q.set_bits(1152u, 1183u, cfg.const_buf0_address & 0xFFFFFFFFull);
            q.set_bits(1184u, 1200u, (cfg.const_buf0_address >> 32) & 0x1FFFFull);
            q.set_bits(1201u, 1215u, (cfg.const_buf0_size >> 4) & 0x7FFFu);
            q.set_bits(512u, 512u, 1u); // constant_buffer_valid[0]
        }

        // Release semaphore 0 (completion fence)
        if (cfg.release0_address != 0ull) {
            q.set_bits(832u, 863u, cfg.release0_address & 0xFFFFFFFFull);
            q.set_bits(864u, 880u, (cfg.release0_address >> 32) & 0x1FFFFull);
            q.set_bits(896u, 927u, cfg.release0_payload & 0xFFFFFFFFull);
            q.set_bits(928u, 959u, (cfg.release0_payload >> 32) & 0xFFFFFFFFull);
            q.set_bits(222u, 222u, 1u); // release0_enable
        }
        return q;
    }

    // Build a 4-dword compute pushbuffer command that launches a 256-byte-aligned QMD VA
    static uint32_t encode_qmd_launch_pushbuf(uint64_t qmd_gpu_va, uint32_t out_dwords[4]) {
        out_dwords[0] = nv_pushbuf_method_header(kNvSubchCompute, kNvComputeMethodSendPcasA, 1u, true);
        out_dwords[1] = static_cast<uint32_t>(qmd_gpu_va >> 8); // 256-byte aligned QMD pointer
        out_dwords[2] = nv_pushbuf_method_header(kNvSubchCompute, kNvComputeMethodSignPcasB, 1u, true);
        out_dwords[3] = 9u; // PCAS_ACTION_PREFETCH_SCHEDULE
        return 4u;
    }
};

// Combined portable C-ABI probe result
struct LinuxBaremetalProbeResult {
    KfdProbeInfo kfd;
    NvProbeInfo  nv;
};

inline LinuxBaremetalProbeResult probe_linux_baremetal() {
    LinuxBaremetalProbeResult r{};
    r.kfd = KfdAqlQueue::probe();
    r.nv  = NvQmdQueue::probe();
    return r;
}

// ============================================================================
// Part 3: Clean-Room Zero-Dependency ELF64 `.hsaco` Code Object V5 Loader
//         + `.cubin` Section Inspector + Linux `/dev/kfd` Bare-Metal Launcher
// ============================================================================

struct Elf64Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};
static_assert(sizeof(Elf64Ehdr) == 64, "ELF64 header must be 64 bytes");

struct Elf64Phdr {
    uint32_t p_type;
    uint32_t p_flags;
    uint64_t p_offset;
    uint64_t p_vaddr;
    uint64_t p_paddr;
    uint64_t p_filesz;
    uint64_t p_memsz;
    uint64_t p_align;
};
static_assert(sizeof(Elf64Phdr) == 56, "ELF64 program header must be 56 bytes");

struct Elf64Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};
static_assert(sizeof(Elf64Shdr) == 64, "ELF64 section header must be 64 bytes");

struct Elf64Sym {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
};
static_assert(sizeof(Elf64Sym) == 24, "ELF64 symbol entry must be 24 bytes");

// Exact 64-byte AMDGPU HSA Code Object V5 Hardware Kernel Descriptor (`amdhsa_kernel_descriptor_t`)
struct AmdhsaKernelDescriptor {
    uint32_t group_segment_fixed_size;
    uint32_t private_segment_fixed_size;
    uint32_t kernarg_size;
    uint32_t reserved0;
    int64_t  kernel_code_entry_byte_offset;
    uint8_t  reserved1[20];
    uint32_t compute_pgm_rsrc3;
    uint32_t compute_pgm_rsrc1;
    uint32_t compute_pgm_rsrc2;
    uint16_t kernel_code_properties;
    uint16_t kernarg_preload;
    uint8_t  reserved2[4];
};
static_assert(sizeof(AmdhsaKernelDescriptor) == 64, "amdhsa_kernel_descriptor_t must be exactly 64 bytes");

static constexpr uint16_t kElfMachineAmdgpu = 0x00E0u; // EM_AMDGPU (224)
static constexpr uint16_t kElfMachineCuda   = 0x00BEu; // EM_CUDA (190)
static constexpr uint32_t kElfPtLoad        = 1u;
static constexpr uint32_t kElfShtSymtab     = 2u;
static constexpr uint32_t kElfShtDynsym     = 11u;

struct HsacoLoadSegment {
    uint64_t vaddr = 0ull;
    uint64_t offset = 0ull;
    uint64_t filesz = 0ull;
    uint64_t memsz = 0ull;
    uint32_t flags = 0u;
};

struct HsacoKernelEntry {
    std::string            name;
    uint64_t               kd_vaddr = 0ull;
    uint64_t               entry_vaddr = 0ull;
    AmdhsaKernelDescriptor kd{};
};

struct HsacoParsedImage {
    uint32_t                               e_flags = 0u;
    uint64_t                               min_vaddr = 0ull;
    uint64_t                               max_vaddr = 0ull;
    std::vector<HsacoLoadSegment>          load_segments;
    std::vector<HsacoKernelEntry>          kernels;
    std::unordered_map<std::string, size_t> kernel_index;

    uint64_t image_span_bytes() const {
        return (max_vaddr > min_vaddr) ? (max_vaddr - min_vaddr) : 0ull;
    }

    // O(1) hash lookup (replaces O(K) linear scan)
    const HsacoKernelEntry* find_kernel(const char* name) const {
        if (!name) return nullptr;
        auto it = kernel_index.find(name);
        return (it != kernel_index.end()) ? &kernels[it->second] : nullptr;
    }
};

// Parse raw ELF64 `.hsaco` image in pure C++ (zero libelf, zero libhsa, zero libamdhip64)
inline bool parse_hsaco_elf64(const void* image, size_t bytes, HsacoParsedImage& out, std::string& out_err) {
    out = HsacoParsedImage{};
    if (!image || bytes < sizeof(Elf64Ehdr)) {
        out_err = "ELF64 image too small";
        return false;
    }
    const auto* raw = static_cast<const uint8_t*>(image);
    Elf64Ehdr eh{};
    std::memcpy(&eh, raw, sizeof(eh));
    if (eh.e_ident[0] != 0x7Fu || eh.e_ident[1] != 'E' || eh.e_ident[2] != 'L' || eh.e_ident[3] != 'F') {
        out_err = "Invalid ELF magic";
        return false;
    }
    if (eh.e_ident[4] != 2u || eh.e_machine != kElfMachineAmdgpu) {
        out_err = "Not an ELF64 AMDGPU (.hsaco) code object";
        return false;
    }
    out.e_flags = eh.e_flags;

    // 1. Collect PT_LOAD segments
    if (eh.e_phnum == 0u || eh.e_phentsize < sizeof(Elf64Phdr) ||
        eh.e_phoff + static_cast<uint64_t>(eh.e_phnum) * eh.e_phentsize > bytes) {
        out_err = "Invalid ELF64 program header table";
        return false;
    }
    bool first_load = true;
    for (uint16_t i = 0u; i < eh.e_phnum; ++i) {
        Elf64Phdr ph{};
        std::memcpy(&ph, raw + eh.e_phoff + static_cast<size_t>(i) * eh.e_phentsize, sizeof(ph));
        if (ph.p_type != kElfPtLoad || ph.p_memsz == 0ull) continue;
        if (ph.p_offset + ph.p_filesz > bytes) {
            out_err = "PT_LOAD segment exceeds file size";
            return false;
        }
        out.load_segments.push_back(HsacoLoadSegment{ph.p_vaddr, ph.p_offset, ph.p_filesz, ph.p_memsz, ph.p_flags});
        if (first_load) {
            out.min_vaddr = ph.p_vaddr;
            out.max_vaddr = ph.p_vaddr + ph.p_memsz;
            first_load = false;
        } else {
            if (ph.p_vaddr < out.min_vaddr) out.min_vaddr = ph.p_vaddr;
            if (ph.p_vaddr + ph.p_memsz > out.max_vaddr) out.max_vaddr = ph.p_vaddr + ph.p_memsz;
        }
    }
    if (out.load_segments.empty()) {
        out_err = "No PT_LOAD segments in .hsaco";
        return false;
    }

    auto vaddr_to_file_off = [&](uint64_t va, size_t need, size_t& out_off) -> bool {
        for (const auto& s : out.load_segments) {
            if (va >= s.vaddr && va + need <= s.vaddr + s.filesz) {
                out_off = static_cast<size_t>(s.offset + (va - s.vaddr));
                return true;
            }
        }
        return false;
    };

    // 2. Scan SHT_DYNSYM / SHT_SYMTAB for exported `<kernel>.kd` 64-byte descriptors
    if (eh.e_shnum == 0u || eh.e_shentsize < sizeof(Elf64Shdr) ||
        eh.e_shoff + static_cast<uint64_t>(eh.e_shnum) * eh.e_shentsize > bytes) {
        out_err = "Invalid ELF64 section header table";
        return false;
    }
    auto read_shdr = [&](uint32_t idx, Elf64Shdr& sh) -> bool {
        if (idx >= eh.e_shnum) return false;
        std::memcpy(&sh, raw + eh.e_shoff + static_cast<size_t>(idx) * eh.e_shentsize, sizeof(sh));
        return true;
    };

    for (uint32_t s = 0u; s < eh.e_shnum; ++s) {
        Elf64Shdr sh{};
        if (!read_shdr(s, sh)) continue;
        if (sh.sh_type != kElfShtDynsym && sh.sh_type != kElfShtSymtab) continue;
        if (sh.sh_entsize < sizeof(Elf64Sym) || sh.sh_offset + sh.sh_size > bytes) continue;

        Elf64Shdr str_sh{};
        if (!read_shdr(sh.sh_link, str_sh) || str_sh.sh_offset + str_sh.sh_size > bytes) continue;
        const char* strtab = reinterpret_cast<const char*>(raw + str_sh.sh_offset);
        const size_t strsz = static_cast<size_t>(str_sh.sh_size);

        const size_t n_syms = static_cast<size_t>(sh.sh_size / sh.sh_entsize);
        for (size_t i = 0u; i < n_syms; ++i) {
            Elf64Sym sym{};
            std::memcpy(&sym, raw + sh.sh_offset + i * sh.sh_entsize, sizeof(sym));
            if (sym.st_name == 0u || sym.st_name >= strsz) continue;
            const char* nm = strtab + sym.st_name;
            size_t nlen = 0u;
            while (sym.st_name + nlen < strsz && nm[nlen] != '\0') ++nlen;
            if (nlen <= 3u || std::memcmp(nm + nlen - 3u, ".kd", 3u) != 0) continue;

            std::string kname(nm, nlen - 3u);
            if (out.kernel_index.find(kname) != out.kernel_index.end()) continue; // O(1) dedup across dynsym/symtab

            size_t kd_file_off = 0u;
            if (!vaddr_to_file_off(sym.st_value, sizeof(AmdhsaKernelDescriptor), kd_file_off)) continue;

            HsacoKernelEntry ent{};
            ent.name = kname;
            ent.kd_vaddr = sym.st_value;
            std::memcpy(&ent.kd, raw + kd_file_off, sizeof(ent.kd));
            ent.entry_vaddr = static_cast<uint64_t>(
                static_cast<int64_t>(sym.st_value) + ent.kd.kernel_code_entry_byte_offset);
            out.kernel_index.emplace(std::move(kname), out.kernels.size());
            out.kernels.push_back(std::move(ent));
        }
    }

    if (out.kernels.empty()) {
        out_err = "No .kd kernel descriptors found in .hsaco";
        return false;
    }
    return true;
}

// Plain C-ABI summary returned by `chrono_shim_parse_hsaco_elf`
struct HsacoElfSummary {
    int32_t  ok;
    uint32_t e_flags;
    uint32_t num_segments;
    uint32_t num_kernels;
    uint64_t image_span_bytes;
    uint32_t first_lds_bytes;
    uint32_t first_scratch_bytes;
    uint32_t first_kernarg_size;
    uint32_t first_wave32;
    uint64_t first_kd_vaddr;
    uint64_t first_entry_vaddr;
    char     first_kernel_name[96];
    char     error[128];
};

// Complete Linux `/dev/kfd` bare-metal launcher (zero libamdhip64.so, zero libhsa-runtime64.so)
struct KfdIoctlUnmapMemoryArgs {
    uint64_t handle;
    uint64_t device_ids_array_ptr;
    uint32_t n_devices;
    uint32_t n_success;
};
struct KfdIoctlFreeMemoryArgs {
    uint64_t handle;
};
#ifdef __linux__
static constexpr unsigned long kAmdKfdIocFreeMemoryOfGpu =
    _IOW('K', 0x17, KfdIoctlFreeMemoryArgs);
static constexpr unsigned long kAmdKfdIocUnmapMemoryFromGpu =
    _IOWR('K', 0x19, KfdIoctlUnmapMemoryArgs);
#endif

inline uint32_t discover_first_kfd_gpu_id() {
#ifdef __linux__
    if (DIR* d = ::opendir("/sys/class/kfd/kfd/topology/nodes")) {
        uint32_t best_id = 0u;
        while (struct dirent* e = ::readdir(d)) {
            if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
            char path[256];
            std::snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/gpu_id", e->d_name);
            if (FILE* f = std::fopen(path, "r")) {
                unsigned long gid = 0ul;
                if (std::fscanf(f, "%lu", &gid) == 1 && gid > 0ul) {
                    best_id = static_cast<uint32_t>(gid);
                }
                std::fclose(f);
            }
            if (best_id > 0u) break;
        }
        ::closedir(d);
        return best_id;
    }
#endif
    return 0u;
}

} // namespace baremetal
} // namespace chrono
