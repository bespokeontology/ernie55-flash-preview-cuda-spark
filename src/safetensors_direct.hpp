// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Chunked Direct Safetensors & HLUT4 Layer Loader (Zero mmap Payload Duplication)
// Replaces mmap with 64 MiB pread() + pinned staging + POSIX_FADV_DONTNEED.
// Auto-detects cudaDevAttrIntegrated for DGX Spark UMA (--uma-direct auto|on|off) to satisfy INV-CS-05.

#include "ernie55_config.hpp"
#include "platform_simd.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ernie55 {

enum class UmaDirectMode : uint8_t {
    kAuto = 0,
    kOn   = 1,
    kOff  = 2,
};

struct SafetensorDirectEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin_offset = 0;
    uint64_t end_offset = 0;

    uint64_t byte_size() const noexcept { return end_offset - begin_offset; }
    int64_t numel() const noexcept {
        if (shape.empty()) return 1;
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

class DirectStagingSlab {
public:
    static constexpr size_t kDefaultChunkBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB

    explicit DirectStagingSlab(size_t bytes = kDefaultChunkBytes, bool pinned_cuda = false);
    ~DirectStagingSlab();

    DirectStagingSlab(const DirectStagingSlab&) = delete;
    DirectStagingSlab& operator=(const DirectStagingSlab&) = delete;

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }
    bool is_cuda_pinned() const noexcept { return cuda_pinned_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t cap_ = 0;
    bool cuda_pinned_ = false;
};

bool detect_cuda_uma_integrated(int device_id) noexcept;
bool resolve_uma_direct_mode(UmaDirectMode mode, int device_id) noexcept;

class SafetensorsDirectReader {
public:
    SafetensorsDirectReader() = default;
    explicit SafetensorsDirectReader(const std::string& path) { open(path); }
    ~SafetensorsDirectReader() { close(); }

    SafetensorsDirectReader(const SafetensorsDirectReader&) = delete;
    SafetensorsDirectReader& operator=(const SafetensorsDirectReader&) = delete;

    void open(const std::string& path);
    void close() noexcept;

    bool is_open() const noexcept { return fd_ >= 0; }
    const std::string& path() const noexcept { return path_; }
    uint64_t file_size() const noexcept { return file_size_; }
    uint64_t data_base() const noexcept { return data_base_; }
    bool contains(const std::string& name) const { return entries_.find(name) != entries_.end(); }
    const SafetensorDirectEntry& at(const std::string& name) const;
    const std::map<std::string, SafetensorDirectEntry>& entries() const noexcept { return entries_; }

    // Stream exact bytes [sub_off, sub_off + sub_bytes) of tensor `name` through a 64 MiB slab,
    // issuing POSIX_FADV_DONTNEED after each chunk so OS page cache stays bounded.
    void stream_tensor_chunks(
        const std::string& name,
        DirectStagingSlab& slab,
        const std::function<void(const uint8_t* chunk, size_t chunk_bytes, uint64_t tensor_offset)>& sink,
        uint64_t sub_off = 0ULL,
        uint64_t sub_bytes = UINT64_MAX) const;

    // Convenience host buffer read (still issues POSIX_FADV_DONTNEED).
    std::vector<uint8_t> read_tensor_host(const std::string& name, DirectStagingSlab& slab,
                                          uint64_t sub_off = 0ULL, uint64_t sub_bytes = UINT64_MAX) const;

    // Stream directly into CUDA device memory (via cudaMemcpyAsync when ERNIE55_ENABLE_CUDA==1).
    void stream_tensor_to_device(
        const std::string& name,
        DirectStagingSlab& slab,
        void* d_dst,
        void* cuda_stream = nullptr,
        uint64_t sub_off = 0ULL,
        uint64_t sub_bytes = UINT64_MAX) const;

private:
    std::string path_;
    int fd_ = -1;
    uint64_t file_size_ = 0;
    uint64_t data_base_ = 0;
    std::map<std::string, SafetensorDirectEntry> entries_;

    void parse_header(const char* s, size_t n);
};

// Stream a Wave-17 HLUT4 layer shard (`hlut4_layer_XX.bin`, 3,321,892,864 B) header + EP2 expert slice
// via 64 MiB pread() + POSIX_FADV_DONTNEED + hardware CRC32C check.
void stream_hlut4_layer_ep2(
    const std::string& path,
    int ep_rank,
    int ep_world,
    DirectStagingSlab& slab,
    Ernie55Hlut4LayerHeader& out_hdr,
    const std::function<void(const uint8_t* chunk, size_t chunk_bytes, uint64_t dst_offset)>& sink,
    bool verify_full_payload_crc = false);

}  // namespace ernie55
