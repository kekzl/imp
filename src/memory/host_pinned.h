#pragma once

// T5's engine-persistent half: pinned host memory with an owner (MEMORY.md A2).
// `Backend` covers DEVICE memory only, which left every pinned host buffer allocating
// through the driver directly (the largest remaining I1-allowlist class with no tier).
// Not simply "T5" as A2 first described it (that row assumes transient load-only
// staging): a pinned staging buffer for the per-step D2H gather is pinned once and
// reused every decode step, so it must survive into Serving by construction. T5
// therefore has two halves; this is the engine-persistent one, and load-only staging
// keeps its own discipline.
// An interface, like Backend, so the whole thing is testable in the CPU-only CI lane
// (A6); introduced for the slot pool but lives here because it's a tier, not a pool
// detail.

#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace imp {

// Whether the allocation must also be device-visible through a mapped pointer. `Mapped`
// for buffers a kernel or captured graph reads in place; `Plain` for staging that is
// only ever an explicit copy target.
// Not distinguishable on a UVA platform through this interface alone
// (cudaHostGetDevicePointer succeeds under UVA even without the mapped flag, so a build
// that always passed cudaHostAllocMapped would still pass every test); the distinction
// is a statement of intent, kept correct for a platform where it does matter.
enum class HostPinnedKind { Plain, Mapped };

class HostPinnedAllocator {
public:
    virtual ~HostPinnedAllocator() = default;
    // On success writes the host pointer, and for Mapped its device-side view (out_device
    // left null for Plain). Never throws: exhaustion is a false return, which every caller
    // must already handle (I6).
    [[nodiscard]] virtual bool alloc(size_t bytes, HostPinnedKind kind, void** out_host,
                                     void** out_device) = 0;
    virtual void free(void* host) = 0;
};

// cudaHostAlloc(Default|Mapped) + cudaHostGetDevicePointer + cudaFreeHost.
HostPinnedAllocator& cuda_host_pinned_allocator();

// PinnedBuffer: the owner. Move-only RAII over one pinned host allocation, so a call
// site holds a member instead of an alloc/free pair to remember. Same relationship to
// HostPinnedAllocator that Region has to Backend: no per-object free left to forget.
// An empty buffer is the failure value (data() null, bytes() zero, operator bool false),
// the state every consumer already tests for since a failed pinned allocation has always
// degraded to a slower path rather than being fatal.
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    ~PinnedBuffer() { reset(); }

    PinnedBuffer(PinnedBuffer&& other) noexcept { steal_(std::move(other)); }
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            steal_(std::move(other));
        }
        return *this;
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    // Empty on failure — deliberately not an exception and not an abort.
    // file: the acquiring site, recorded for the host audit (host_pinned_sites()).
    static PinnedBuffer acquire(HostPinnedAllocator& alloc, size_t bytes,
                                HostPinnedKind kind = HostPinnedKind::Plain,
                                const char* file = __builtin_FILE());

    // Pageable memory, written by `fill`, then cudaHostRegister'd: the driver pins resident
    // pages at 26-29 GB/s on WSL2 where cudaHostAlloc runs 1.0-1.1 GB/s; DMA and zero-copy
    // reads are equal (57 / 53 GB/s). Empty on failure.
    static PinnedBuffer acquire_filled(size_t bytes, HostPinnedKind kind,
                                       const std::function<void(void*)>& fill,
                                       const char* file = __builtin_FILE());

    // acquire_filled, registered in chunk_bytes pieces with 1 ms between them: one 19.1 GiB
    // cudaHostRegister held the driver 0.46-1.1 s and stalled every decode launch (B-185).
    // Mapped: chunks must form one contiguous device view, else one registration.
    static PinnedBuffer acquire_filled_chunked(size_t bytes, HostPinnedKind kind,
                                               const std::function<void(void*)>& fill, size_t chunk_bytes,
                                               const char* file = __builtin_FILE());

    // Release the memory. Idempotent, and safe on a moved-from buffer.
    void reset();

    void* data() const { return host_; }
    template <class T>
    T* as() const {
        return static_cast<T*>(host_);
    }
    // The device-side view. Null unless acquired as Mapped.
    void* device() const { return device_; }
    template <class T>
    T* device_as() const {
        return static_cast<T*>(device_);
    }
    size_t bytes() const { return bytes_; }
    bool empty() const { return host_ == nullptr; }
    explicit operator bool() const { return host_ != nullptr; }

private:
    void steal_(PinnedBuffer&& o) noexcept;

    HostPinnedAllocator* owner_ = nullptr;
    void* host_ = nullptr;
    void* device_ = nullptr;
    size_t bytes_ = 0;
};

// HostRegistration: pinning memory imp does NOT own. cudaHostRegister page-locks an
// existing mapping (imp's case: the mmap'd GGUF, read-only, so H2D copies can DMA). Not
// an allocation, only something to un-register, so it is a separate type rather than a
// flag on PinnedBuffer. Same discipline: move-only, releases exactly once, a failed
// registration is an empty object.
// Prevents the asymmetric leak: an early return between register and unregister leaves a
// page-locked region behind that nothing owns and does not show up as missing bytes.
// An interface (like Backend/HostPinnedAllocator) so the CPU-only CI lane can pin the
// ownership behaviour even though every registration fails there without a device; the
// driver call itself is the only untested line.
class HostRegistrar {
public:
    virtual ~HostRegistrar() = default;
    [[nodiscard]] virtual bool register_read_only(void* ptr, size_t bytes) = 0;
    virtual void unregister(void* ptr) = 0;
};

// cudaHostRegister(cudaHostRegisterReadOnly) + cudaHostUnregister.
HostRegistrar& cuda_host_registrar();

class HostRegistration {
public:
    HostRegistration() = default;
    ~HostRegistration() { reset(); }

    HostRegistration(HostRegistration&& o) noexcept : reg_(o.reg_), ptr_(o.ptr_), bytes_(o.bytes_) {
        o.reg_ = nullptr;
        o.ptr_ = nullptr;
        o.bytes_ = 0;
    }
    HostRegistration& operator=(HostRegistration&& o) noexcept {
        if (this != &o) {
            reset();
            reg_ = o.reg_;
            ptr_ = o.ptr_;
            bytes_ = o.bytes_;
            o.reg_ = nullptr;
            o.ptr_ = nullptr;
            o.bytes_ = 0;
        }
        return *this;
    }
    HostRegistration(const HostRegistration&) = delete;
    HostRegistration& operator=(const HostRegistration&) = delete;

    // Empty on failure; the caller carries on with an unpinned mapping, which is
    // what every current call site already does.
    static HostRegistration acquire_read_only(void* ptr, size_t bytes,
                                              HostRegistrar& reg = cuda_host_registrar(),
                                              const char* file = __builtin_FILE());

    void reset();

    void* data() const { return ptr_; }
    size_t bytes() const { return bytes_; }
    bool empty() const { return ptr_ == nullptr; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    HostRegistrar* reg_ = nullptr;
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// Pinned host memory held right now, summed per acquiring file ("registered:<file>" for a
// HostRegistration, memory imp page-locked and does not own). Largest first.
struct HostPinnedSite {
    std::string site;
    size_t bytes = 0;
    int count = 0;
};
[[nodiscard]] std::vector<HostPinnedSite> host_pinned_sites();
// For the pinned tiers that page-lock through the driver themselves (KV host spill, recurrent
// snapshots): the same list, by a site name. Forget before the memory is freed.
void host_pinned_note(const void* ptr, size_t bytes, const char* site);
void host_pinned_forget(const void* ptr);

}  // namespace imp
