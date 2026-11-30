#include "model/safetensors_raw.h"

#include "model/json_util.h"
#include "model/safetensors_loader.h"
#include "model/safetensors_writer.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <utility>

namespace imp {

namespace {

// One header entry -> `t`, checked against the file: "" or the reason (without the path).
std::string read_entry(const JMember& kv, const uint8_t* bytes, uint64_t data_offset, uint64_t file_size,
                       RawTensor& t) {
    const JValue& meta = kv.value;
    if (meta.type != JType::OBJECT)
        return "entry '" + kv.key + "' is not an object";
    const JValue* dtype = jobj_find(meta, "dtype");
    const JValue* shape = jobj_find(meta, "shape");
    const JValue* offsets = jobj_find(meta, "data_offsets");
    if (!dtype || dtype->type != JType::STRING || !shape || shape->type != JType::ARRAY || !offsets ||
        offsets->type != JType::ARRAY || offsets->arr.size() != 2)
        return "entry '" + kv.key + "' has a malformed descriptor";

    t.name = kv.key;
    t.dtype = dtype->str_val;
    std::string err;
    uint64_t numel = 0;
    if (!safetensors_internal::validate_shape(shape->arr, &numel, &err))  // #1605, Q-4 (#3409)
        return "tensor '" + t.name + "': " + err;
    for (const auto& d : shape->arr)
        t.shape.push_back(d.as_int());

    const size_t width = safetensors_dtype_size(t.dtype);
    if (width == 0)
        return "tensor '" + t.name + "' has unsupported dtype '" + t.dtype + "'";
    if (numel != 0 && width > UINT64_MAX / numel)
        return "tensor '" + t.name + "': shape x dtype width overflows";
    const uint64_t start = static_cast<uint64_t>(offsets->arr[0].num_val);
    const uint64_t end = static_cast<uint64_t>(offsets->arr[1].num_val);
    if (!safetensors_internal::validate_tensor_offsets(start, end, numel * width, data_offset, file_size,
                                                       &err))
        return "tensor '" + t.name + "': " + err;
    t.data = bytes + data_offset + start;
    t.nbytes = static_cast<size_t>(end - start);
    return "";
}

}  // namespace

RawSafeTensors::~RawSafeTensors() { close(); }

RawSafeTensors& RawSafeTensors::operator=(RawSafeTensors&& o) noexcept {
    if (this != &o) {
        close();
        mmap_base_ = o.mmap_base_;
        mmap_size_ = o.mmap_size_;
        tensors_ = std::move(o.tensors_);
        metadata_ = std::move(o.metadata_);
        o.mmap_base_ = nullptr;
        o.mmap_size_ = 0;
    }
    return *this;
}

void RawSafeTensors::close() {
    if (mmap_base_) {
        munmap(mmap_base_, mmap_size_);
        mmap_base_ = nullptr;
        mmap_size_ = 0;
    }
    tensors_.clear();
    metadata_.clear();
}

std::string RawSafeTensors::open(const std::string& path) {
    close();

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return "cannot open " + path;

    struct stat st {};
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        return "cannot stat " + path;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < 8) {
        ::close(fd);
        return path + " is too small to be a SafeTensors file";
    }

    void* base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED)
        return "mmap failed for " + path;
    mmap_base_ = base;
    mmap_size_ = file_size;

    const auto* bytes = static_cast<const uint8_t*>(base);
    uint64_t header_size = 0;
    for (int i = 7; i >= 0; i--)
        header_size = (header_size << 8) | bytes[i];

    std::string err;
    if (!safetensors_internal::validate_header_size(file_size, header_size, &err)) {
        close();
        return path + ": " + err;
    }

    JsonParser parser(
        std::string_view(reinterpret_cast<const char*>(bytes + 8), static_cast<size_t>(header_size)));
    JValue root = parser.parse();
    if (!parser.ok() || root.type != JType::OBJECT) {
        close();
        return path + ": header is not a JSON object";
    }

    const uint64_t data_offset = 8 + header_size;
    for (const auto& kv : root.obj) {
        if (kv.key == "__metadata__") {
            if (kv.value.type == JType::OBJECT)
                for (const auto& m : kv.value.obj)
                    if (m.value.type == JType::STRING)
                        metadata_.emplace_back(m.key, m.value.str_val);
            continue;
        }
        RawTensor t;
        if (err = read_entry(kv, bytes, data_offset, file_size, t); !err.empty()) {
            close();
            return path + ": " + err;
        }
        tensors_.push_back(std::move(t));
    }
    return "";
}

}  // namespace imp
