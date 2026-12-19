// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Chunked Direct Safetensors & HLUT4 Layer Loader (64 MiB pread + POSIX_FADV_DONTNEED)

#include "safetensors_direct.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace ernie55 {

namespace {

void pread_exact(int fd, void* dst, size_t bytes, uint64_t offset, const std::string& path) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, p + done, bytes - done, off_t(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("pread failed on " + path + ": " + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("unexpected EOF during pread on " + path);
        }
        done += size_t(n);
    }
}

void drop_page_cache(int fd, uint64_t offset, size_t len) noexcept {
#if defined(POSIX_FADV_DONTNEED)
    if (fd >= 0 && len > 0u) {
        (void)::posix_fadvise(fd, off_t(offset), off_t(len), POSIX_FADV_DONTNEED);
    }
#else
    (void)fd; (void)offset; (void)len;
#endif
}

void skip_ws(const char* s, size_t n, size_t& p) {
    while (p < n && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
}

std::string parse_json_str(const char* s, size_t n, size_t& p) {
    skip_ws(s, n, p);
    if (p >= n || s[p] != '"') throw std::runtime_error("SafetensorsDirect: expected '\"'");
    ++p;
    std::string out;
    while (p < n && s[p] != '"') {
        if (s[p] == '\\' && p + 1 < n) {
            ++p;
            switch (s[p]) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(s[p]); break;
            }
        } else {
            out.push_back(s[p]);
        }
        ++p;
    }
    if (p >= n || s[p] != '"') throw std::runtime_error("SafetensorsDirect: unterminated string");
    ++p;
    return out;
}

uint64_t parse_u64(const char* s, size_t n, size_t& p) {
    skip_ws(s, n, p);
    uint64_t v = 0;
    bool any = false;
    while (p < n && std::isdigit(static_cast<unsigned char>(s[p]))) {
        v = v * 10ULL + uint64_t(s[p] - '0');
        ++p;
        any = true;
    }
    if (!any) throw std::runtime_error("SafetensorsDirect: expected integer");
    return v;
}

void skip_json_val(const char* s, size_t n, size_t& p) {
    skip_ws(s, n, p);
    if (p >= n) return;
    if (s[p] == '"') {
        (void)parse_json_str(s, n, p);
    } else if (s[p] == '{' || s[p] == '[') {
        const char open = s[p];
        const char close = (open == '{') ? '}' : ']';
        ++p;
        int depth = 1;
        while (p < n && depth > 0) {
            if (s[p] == '"') { (void)parse_json_str(s, n, p); continue; }
            if (s[p] == open) ++depth;
            else if (s[p] == close) --depth;
            ++p;
        }
    } else {
        while (p < n && s[p] != ',' && s[p] != '}' && s[p] != ']') ++p;
    }
}

}  // namespace

DirectStagingSlab::DirectStagingSlab(size_t bytes, bool pinned_cuda) : cap_(bytes) {
    if (cap_ == 0) cap_ = kDefaultChunkBytes;
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    if (pinned_cuda) {
        if (cudaHostAlloc(reinterpret_cast<void**>(&ptr_), cap_, cudaHostAllocDefault) == cudaSuccess) {
            cuda_pinned_ = true;
            return;
        }
        ptr_ = nullptr;
    }
#else
    (void)pinned_cuda;
#endif
    void* raw = nullptr;
    if (::posix_memalign(&raw, 4096u, cap_) != 0 || !raw) {
        throw std::runtime_error("DirectStagingSlab: posix_memalign failed");
    }
    ptr_ = static_cast<uint8_t*>(raw);
    cuda_pinned_ = false;
}

DirectStagingSlab::~DirectStagingSlab() {
    if (!ptr_) return;
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    if (cuda_pinned_) {
        (void)cudaFreeHost(ptr_);
        ptr_ = nullptr;
        return;
    }
#endif
    std::free(ptr_);
    ptr_ = nullptr;
}

bool detect_cuda_uma_integrated(int device_id) noexcept {
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    int val = 0;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrIntegrated, device_id) == cudaSuccess) {
        return val != 0;
    }
#else
    (void)device_id;
#endif
    return false;
}

bool resolve_uma_direct_mode(UmaDirectMode mode, int device_id) noexcept {
    if (mode == UmaDirectMode::kOn) return true;
    if (mode == UmaDirectMode::kOff) return false;
    return detect_cuda_uma_integrated(device_id);
}

void SafetensorsDirectReader::open(const std::string& path) {
    close();
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("SafetensorsDirectReader: cannot open " + path);
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
        close();
        throw std::runtime_error("SafetensorsDirectReader: invalid size for " + path);
    }
    file_size_ = uint64_t(st.st_size);
    uint64_t hdr_len = 0;
    pread_exact(fd_, &hdr_len, 8u, 0ULL, path_);
    if (hdr_len == 0 || hdr_len > 64ULL * 1024ULL * 1024ULL || 8ULL + hdr_len > file_size_) {
        close();
        throw std::runtime_error("SafetensorsDirectReader: invalid header length in " + path);
    }
    data_base_ = 8ULL + hdr_len;
    std::vector<char> hdr(size_t(hdr_len) + 1u, '\0');
    pread_exact(fd_, hdr.data(), size_t(hdr_len), 8ULL, path_);
    drop_page_cache(fd_, 0ULL, size_t(data_base_));
    parse_header(hdr.data(), size_t(hdr_len));
    for (const auto& kv : entries_) {
        const auto& e = kv.second;
        if (e.end_offset < e.begin_offset || data_base_ + e.end_offset > file_size_) {
            close();
            throw std::runtime_error("SafetensorsDirectReader: out-of-bounds tensor " + e.name);
        }
    }
}

void SafetensorsDirectReader::close() noexcept {
    if (fd_ >= 0) {
        drop_page_cache(fd_, 0ULL, size_t(file_size_));
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    data_base_ = 0;
    entries_.clear();
}

const SafetensorDirectEntry& SafetensorsDirectReader::at(const std::string& name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) throw std::runtime_error("SafetensorsDirectReader: missing tensor " + name + " in " + path_);
    return it->second;
}

void SafetensorsDirectReader::parse_header(const char* s, size_t n) {
    size_t p = 0;
    skip_ws(s, n, p);
    if (p >= n || s[p] != '{') throw std::runtime_error("SafetensorsDirectReader: expected '{'");
    ++p;
    while (p < n) {
        skip_ws(s, n, p);
        if (p >= n) break;
        if (s[p] == '}') { ++p; break; }
        std::string key = parse_json_str(s, n, p);
        skip_ws(s, n, p);
        if (p >= n || s[p] != ':') throw std::runtime_error("SafetensorsDirectReader: expected ':'");
        ++p;
        skip_ws(s, n, p);
        if (key == "__metadata__") {
            skip_json_val(s, n, p);
        } else {
            if (p >= n || s[p] != '{') throw std::runtime_error("SafetensorsDirectReader: expected tensor object");
            ++p;
            SafetensorDirectEntry ent;
            ent.name = std::move(key);
            while (p < n) {
                skip_ws(s, n, p);
                if (p < n && s[p] == '}') { ++p; break; }
                std::string f = parse_json_str(s, n, p);
                skip_ws(s, n, p);
                if (p >= n || s[p] != ':') throw std::runtime_error("SafetensorsDirectReader: expected ':'");
                ++p;
                if (f == "dtype") {
                    ent.dtype = parse_json_str(s, n, p);
                } else if (f == "shape") {
                    skip_ws(s, n, p);
                    if (p >= n || s[p] != '[') throw std::runtime_error("SafetensorsDirectReader: expected '['");
                    ++p;
                    while (p < n) {
                        skip_ws(s, n, p);
                        if (p < n && s[p] == ']') { ++p; break; }
                        ent.shape.push_back(int64_t(parse_u64(s, n, p)));
                        skip_ws(s, n, p);
                        if (p < n && s[p] == ',') ++p;
                    }
                } else if (f == "data_offsets") {
                    skip_ws(s, n, p);
                    if (p >= n || s[p] != '[') throw std::runtime_error("SafetensorsDirectReader: expected '['");
                    ++p;
                    ent.begin_offset = parse_u64(s, n, p);
                    skip_ws(s, n, p);
                    if (p < n && s[p] == ',') ++p;
                    ent.end_offset = parse_u64(s, n, p);
                    skip_ws(s, n, p);
                    if (p < n && s[p] == ']') ++p;
                } else {
                    skip_json_val(s, n, p);
                }
                skip_ws(s, n, p);
                if (p < n && s[p] == ',') ++p;
            }
            entries_[ent.name] = std::move(ent);
        }
        skip_ws(s, n, p);
        if (p < n && s[p] == ',') ++p;
    }
}

void SafetensorsDirectReader::stream_tensor_chunks(
    const std::string& name,
    DirectStagingSlab& slab,
    const std::function<void(const uint8_t*, size_t, uint64_t)>& sink,
    uint64_t sub_off,
    uint64_t sub_bytes) const
{
    const auto& e = at(name);
    const uint64_t total = e.byte_size();
    if (sub_off > total) throw std::runtime_error("SafetensorsDirectReader: sub_off out of range for " + name);
    const uint64_t rem_avail = total - sub_off;
    const uint64_t want = (sub_bytes == UINT64_MAX) ? rem_avail : std::min(sub_bytes, rem_avail);
    const uint64_t file_start = data_base_ + e.begin_offset + sub_off;

    uint64_t done = 0;
    while (done < want) {
        const size_t chunk = size_t(std::min<uint64_t>(uint64_t(slab.capacity()), want - done));
        pread_exact(fd_, slab.data(), chunk, file_start + done, path_);
        sink(slab.data(), chunk, done);
        drop_page_cache(fd_, file_start + done, chunk);
        done += uint64_t(chunk);
    }
}

std::vector<uint8_t> SafetensorsDirectReader::read_tensor_host(
    const std::string& name, DirectStagingSlab& slab,
    uint64_t sub_off, uint64_t sub_bytes) const
{
    const auto& e = at(name);
    const uint64_t total = e.byte_size();
    const uint64_t rem_avail = (sub_off <= total) ? (total - sub_off) : 0ULL;
    const uint64_t want = (sub_bytes == UINT64_MAX) ? rem_avail : std::min(sub_bytes, rem_avail);
    std::vector<uint8_t> out(static_cast<size_t>(want));
    stream_tensor_chunks(name, slab, [&](const uint8_t* c, size_t n, uint64_t off) {
        std::memcpy(out.data() + off, c, n);
    }, sub_off, sub_bytes);
    return out;
}

void SafetensorsDirectReader::stream_tensor_to_device(
    const std::string& name,
    DirectStagingSlab& slab,
    void* d_dst,
    void* cuda_stream,
    uint64_t sub_off,
    uint64_t sub_bytes) const
{
#if defined(ERNIE55_ENABLE_CUDA) && ERNIE55_ENABLE_CUDA
    cudaStream_t st = reinterpret_cast<cudaStream_t>(cuda_stream);
    stream_tensor_chunks(name, slab, [&](const uint8_t* c, size_t n, uint64_t off) {
        uint8_t* dst = static_cast<uint8_t*>(d_dst) + off;
        cudaError_t err = st ? cudaMemcpyAsync(dst, c, n, cudaMemcpyHostToDevice, st)
                             : cudaMemcpy(dst, c, n, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMemcpy failed: ") + cudaGetErrorString(err));
        }
        if (st) (void)cudaStreamSynchronize(st);
    }, sub_off, sub_bytes);
#else
    (void)cuda_stream;
    stream_tensor_chunks(name, slab, [&](const uint8_t* c, size_t n, uint64_t off) {
        if (d_dst) std::memcpy(static_cast<uint8_t*>(d_dst) + off, c, n);
    }, sub_off, sub_bytes);
#endif
}

void stream_hlut4_layer_ep2(
    const std::string& path,
    int ep_rank,
    int ep_world,
    DirectStagingSlab& slab,
    Ernie55Hlut4LayerHeader& out_hdr,
    const std::function<void(const uint8_t*, size_t, uint64_t)>& sink,
    bool verify_full_payload_crc)
{
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("Cannot open HLUT4 layer shard: " + path);
    try {
        uint8_t probe8[8]{};
        pread_exact(fd, probe8, 8, 0ULL, path);
        uint32_t pmagic = 0;
        std::memcpy(&pmagic, probe8, 4);
        uint64_t hdr_off = 0ULL;
        if (pmagic != kErnie55Hlut4ShardMagic) {
            uint64_t st_json_len = 0ULL;
            std::memcpy(&st_json_len, probe8, 8);
            if (st_json_len == 0ULL || st_json_len > 64ULL * 1024ULL * 1024ULL) {
                throw std::runtime_error("Invalid safetensors/HLUT4 prefix in " + path);
            }
            hdr_off = 8ULL + st_json_len;
        }
        pread_exact(fd, &out_hdr, sizeof(Ernie55Hlut4LayerHeader), hdr_off, path);
        if (out_hdr.magic != kErnie55Hlut4ShardMagic || out_hdr.version != kErnie55Hlut4ShardVersion) {
            throw std::runtime_error("Invalid Wave-17 HLUT4 shard header magic/version in " + path);
        }
        const uint32_t saved_hcrc = out_hdr.header_crc32c;
        Ernie55Hlut4LayerHeader tmp_hdr = out_hdr;
        tmp_hdr.header_crc32c = 0u;
        tmp_hdr.payload_crc32c = 0u;
        const uint32_t calc_hcrc = crc32c_hw_update(0u, &tmp_hdr, sizeof(tmp_hdr));
        if (saved_hcrc != 0u && calc_hcrc != saved_hcrc) {
            throw std::runtime_error("HLUT4 header CRC32C mismatch in " + path);
        }

        const uint32_t total_exp = out_hdr.num_experts;
        const uint32_t exp_per_rank = total_exp / uint32_t(std::max(1, ep_world));
        const uint32_t exp_beg = uint32_t(ep_rank) * exp_per_rank;
        const uint32_t exp_cnt = (ep_rank + 1 == ep_world) ? (total_exp - exp_beg) : exp_per_rank;

        const uint64_t payload_base = hdr_off + sizeof(Ernie55Hlut4LayerHeader);
        const uint64_t start_off = payload_base + uint64_t(exp_beg) * kHlut4ExpertBytes;
        const uint64_t want_bytes = uint64_t(exp_cnt) * kHlut4ExpertBytes;

        if (verify_full_payload_crc && out_hdr.payload_crc32c != 0u) {
            uint32_t crc = 0u;
            uint64_t foff = payload_base;
            const uint64_t total_payload = uint64_t(total_exp) * kHlut4ExpertBytes;
            uint64_t pdone = 0;
            while (pdone < total_payload) {
                const size_t chunk = size_t(std::min<uint64_t>(uint64_t(slab.capacity()), total_payload - pdone));
                pread_exact(fd, slab.data(), chunk, foff + pdone, path);
                crc = crc32c_hw_update(crc, slab.data(), chunk);
                drop_page_cache(fd, foff + pdone, chunk);
                pdone += uint64_t(chunk);
            }
            if (crc != out_hdr.payload_crc32c) {
                throw std::runtime_error("HLUT4 payload CRC32C mismatch in " + path);
            }
        }

        uint64_t done = 0;
        while (done < want_bytes) {
            const size_t chunk = size_t(std::min<uint64_t>(uint64_t(slab.capacity()), want_bytes - done));
            pread_exact(fd, slab.data(), chunk, start_off + done, path);
            sink(slab.data(), chunk, done);
            drop_page_cache(fd, start_off + done, chunk);
            done += uint64_t(chunk);
        }
        drop_page_cache(fd, 0ULL, kHlut4LayerFileBytes);
        ::close(fd);
    } catch (...) {
        ::close(fd);
        throw;
    }
}

}  // namespace ernie55
