#pragma once
// gguf_loader.hpp — reads GGUF model files: memory mapping, metadata, tensor list. Host code, C++17, no dependency, Windows and Linux.
//
//   strata::gguf::Model m;
//   if (!m.open({"model-00001-of-00002.gguf"}, strata::gguf::Parts::kMayBeMissing)) { puts(m.error().c_str()); return 1; }
//   const strata::gguf::Tensor* t = m.find("blk.0.ffn_down_exps.weight");
//   t->data, t->bytes, t->info->name                    the file's own bytes, mapped, never copied
//   t->K(), t->N(), t->matrices()                       row length, rows, experts (the file lists the row length first)
//   t->matrix(7)                                        first byte of expert 7; it has t->matrix_bytes() bytes
//   m.number("qwen4exp.expert_count", &n)               metadata
//
// gguf_upload.cuh brings tensors to the GPU.
//
// EVERYTHING IN A FILE IS UNTRUSTED. open() checks each length, count and offset against the size of the file before it uses it, and refuses the file
// with a message otherwise. Afterwards every Tensor lies completely inside its mapped file, starts at a multiple of the file's alignment and
// overlaps no other tensor. A tensor of a type that this file does not know is listed with data = nullptr and info = nullptr.
// The mapping is read-only. If another process shortens the file while it is mapped, reading it ends the process: do not load a file that is still being written.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::gguf {

// ============================================================================
// Tensor types: number in the file, name, weights and bytes per block
// ============================================================================
struct TypeInfo {
    std::uint32_t id;
    const char* name;
    std::uint32_t weights, bytes;
};

inline const TypeInfo* type_info(std::uint32_t id) {
    static constexpr TypeInfo known[] = {
        {0, "F32", 1, 4},          {1, "F16", 1, 2},         {2, "Q4_0", 32, 18},      {8, "Q8_0", 32, 34},       {10, "Q2_K", 256, 84},    {11, "Q3_K", 256, 110},
        {12, "Q4_K", 256, 144},    {13, "Q5_K", 256, 176},   {14, "Q6_K", 256, 210},   {16, "IQ2_XXS", 256, 66},  {17, "IQ2_XS", 256, 74},  {18, "IQ3_XXS", 256, 98},
        {19, "IQ1_S", 256, 50},    {21, "IQ3_S", 256, 110},  {22, "IQ2_S", 256, 82},   {23, "IQ4_XS", 256, 136},  {24, "I8", 1, 1},         {25, "I16", 1, 2},
        {26, "I32", 1, 4},         {27, "I64", 1, 8},        {28, "F64", 1, 8},        {29, "IQ1_M", 256, 56},    {30, "BF16", 1, 2},       {39, "MXFP4", 32, 17},
        {40, "NVFP4", 64, 36},     {41, "Q1_0", 128, 18},     {43, "FP8", 1, 1},        {20, "IQ4_NL", 32, 18}};
    for (const TypeInfo& t : known) {
        if (t.id == id) return &t;
    }
    return nullptr;
}

// ============================================================================
// One mapped file
// ============================================================================
class MappedFile {
  public:
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept { swap(o); }
    MappedFile& operator=(MappedFile&& o) noexcept {
        swap(o);
        return *this;
    }
    ~MappedFile() { close(); }

    const std::uint8_t* data() const { return data_; }
    std::uint64_t size() const { return size_; }

    // path: UTF-8
    bool open(const std::string& path, std::string* error) {
        close();
#if defined(_WIN32)
        const int chars = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
        if (chars <= 0) return fail(error, "the path is not valid UTF-8");
        std::wstring wide(static_cast<std::size_t>(chars), L'\0');
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, wide.data(), chars);
        HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return fail(error, "cannot open the file");
        LARGE_INTEGER bytes;
        HANDLE mapping = nullptr;
        if (GetFileSizeEx(file, &bytes) && bytes.QuadPart > 0) mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(file);
        if (mapping == nullptr) return fail(error, "the file is empty or cannot be mapped");
        const void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);  // the view keeps the mapping alive
        if (view == nullptr) return fail(error, "the file cannot be mapped");
        data_ = static_cast<const std::uint8_t*>(view);
        size_ = static_cast<std::uint64_t>(bytes.QuadPart);
#else
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return fail(error, "cannot open the file");
        struct stat st {};
        const bool usable = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
        void* view = usable ? ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        ::close(fd);
        if (view == MAP_FAILED) return fail(error, "the file is empty, not a regular file, or cannot be mapped");
        data_ = static_cast<const std::uint8_t*>(view);
        size_ = static_cast<std::uint64_t>(st.st_size);
#endif
        return true;
    }

    void close() {
        if (data_ != nullptr) {
#if defined(_WIN32)
            UnmapViewOfFile(data_);
#else
            ::munmap(const_cast<std::uint8_t*>(data_), static_cast<std::size_t>(size_));
#endif
        }
        data_ = nullptr;
        size_ = 0;
    }

  private:
    void swap(MappedFile& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
    }
    static bool fail(std::string* error, const char* text) {
        *error = text;
        return false;
    }
    const std::uint8_t* data_ = nullptr;
    std::uint64_t size_ = 0;
};

// ============================================================================
// Metadata and tensors
// ============================================================================
enum class ValueType : std::uint32_t { kU8, kI8, kU16, kI16, kU32, kI32, kF32, kBool, kString, kArray, kU64, kI64, kF64 };

inline std::uint32_t scalar_bytes(std::uint32_t type) {  // 0 for strings, arrays and unknown types
    constexpr std::uint32_t bytes[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return type < 13 ? bytes[type] : 0;
}

struct Value {
    ValueType type = ValueType::kU8;       // of the elements, if is_array
    bool is_array = false;
    std::uint64_t count = 1;
    const std::uint8_t* data = nullptr;    // the elements as the file has them, not aligned. Strings: 8 bytes of length, then the characters
    std::uint64_t bytes = 0;
};

struct Tensor {
    std::string name;
    std::uint32_t type_id = 0;
    const TypeInfo* info = nullptr;
    std::uint64_t dims[4] = {1, 1, 1, 1};
    int rank = 0;
    const std::uint8_t* data = nullptr;
    std::uint64_t bytes = 0;
    int part = 0;
    std::uint64_t file_offset = 0;

    std::uint64_t K() const { return dims[0]; }
    std::uint64_t N() const { return dims[1]; }
    std::uint64_t matrices() const { return dims[2] * dims[3]; }
    std::uint64_t row_bytes() const { return info != nullptr ? dims[0] / info->weights * info->bytes : 0; }
    std::uint64_t matrix_bytes() const { return row_bytes() * dims[1]; }
    const std::uint8_t* matrix(std::uint64_t i) const { return data != nullptr && i < matrices() ? data + i * matrix_bytes() : nullptr; }
    bool is(const char* type_name) const { return info != nullptr && std::strcmp(info->name, type_name) == 0; }
};

namespace detail {

constexpr std::uint64_t kMaxEntries = 1u << 20;     // metadata entries or tensors in one file; real files have a few thousand
constexpr std::uint64_t kMaxName = 1u << 16;        // bytes of a key or tensor name

// a * b, false if it does not fit
inline bool multiply(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

// Reads little-endian fields and never goes past the end. After the first failure every further read fails too.
class Cursor {
  public:
    Cursor(const std::uint8_t* data, std::uint64_t size) : data_(data), size_(size) {}
    bool ok() const { return ok_; }
    std::uint64_t position() const { return at_; }
    std::uint64_t left() const { return size_ - at_; }

    const std::uint8_t* take(std::uint64_t bytes) {
        if (!ok_ || bytes > left()) {
            ok_ = false;
            return nullptr;
        }
        const std::uint8_t* p = data_ + at_;
        at_ += bytes;
        return p;
    }
    template <typename T>
    T read() {
        T v{};
        if (const std::uint8_t* p = take(sizeof(T))) std::memcpy(&v, p, sizeof(T));
        return v;
    }
    bool text(std::string* out, std::uint64_t most) {
        const std::uint64_t length = read<std::uint64_t>();
        if (length > most) ok_ = false;
        const std::uint8_t* p = take(ok_ ? length : 0);
        if (!ok_) return false;
        out->assign(reinterpret_cast<const char*>(p), static_cast<std::size_t>(length));
        return true;
    }
    bool value(Value* v) {
        std::uint32_t type = read<std::uint32_t>();
        v->is_array = type == static_cast<std::uint32_t>(ValueType::kArray);
        v->count = 1;
        if (v->is_array) {
            type = read<std::uint32_t>();
            v->count = read<std::uint64_t>();
        }
        if (type > static_cast<std::uint32_t>(ValueType::kF64) || type == static_cast<std::uint32_t>(ValueType::kArray)) ok_ = false;  // arrays of arrays are refused
        if (!ok_) return false;
        v->type = static_cast<ValueType>(type);
        const std::uint64_t start = at_;
        v->data = data_ + at_;
        if (v->type == ValueType::kString) {
            if (v->count > left() / 8) ok_ = false;  // every string has at least its 8 bytes of length
            for (std::uint64_t i = 0; ok_ && i < v->count; ++i) take(read<std::uint64_t>());
        } else {
            std::uint64_t bytes = 0;
            if (!multiply(v->count, scalar_bytes(type), &bytes)) ok_ = false;
            take(ok_ ? bytes : 0);
        }
        v->bytes = at_ - start;
        return ok_;
    }

  private:
    const std::uint8_t* data_;
    std::uint64_t size_, at_ = 0;
    bool ok_ = true;
};

}  // namespace detail

// ============================================================================
// A model in one or several files
// ============================================================================
enum class Parts : unsigned char { kAll, kMayBeMissing };  // kMayBeMissing: for example without the separate file of an n-gram table

class Model {
  public:
    bool open(const std::vector<std::string>& paths, Parts parts = Parts::kAll) {
        *this = Model();
        std::vector<bool> seen;
        std::uint64_t split_count = 0;
        for (std::size_t i = 0; i < paths.size(); ++i) {
            MappedFile file;
            std::string why;
            std::uint64_t no = 0, count = 1;
            if (!file.open(paths[i], &why) || !parse(file, static_cast<int>(i), &no, &count, &why)) return refuse(paths[i] + ": " + why);
            files_.push_back(std::move(file));
            if (i == 0) {
                split_count = count;
                seen.assign(static_cast<std::size_t>(count), false);
            }
            if (count != split_count || no >= count || seen[static_cast<std::size_t>(no)]) return refuse(paths[i] + ": this part does not belong to the others, or it was given twice");
            seen[static_cast<std::size_t>(no)] = true;
        }
        if (paths.empty()) return refuse("no file given");
        if (parts == Parts::kAll && std::find(seen.begin(), seen.end(), false) != seen.end()) return refuse("the model has " + std::to_string(split_count) + " parts, but only " + std::to_string(paths.size()) + " were given");
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            if (!by_name_.emplace(tensors_[i].name, i).second) return refuse("tensor " + tensors_[i].name + " exists twice");
        }
        return true;
    }

    const std::string& error() const { return error_; }
    const std::vector<Tensor>& tensors() const { return tensors_; }
    const std::map<std::string, Value>& metadata() const { return metadata_; }

    const Tensor* find(const std::string& name) const {
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &tensors_[it->second];
    }
    const Value* value(const std::string& key) const {
        const auto it = metadata_.find(key);
        return it == metadata_.end() ? nullptr : &it->second;
    }
    // Element i of a number, a list of numbers or a list of bools. False if there is no such key or element, or if T cannot hold the value.
    template <typename T>
    bool number(const std::string& key, T* out, std::uint64_t i = 0) const {
        const Value* v = value(key);
        if (v == nullptr || i >= v->count || v->type == ValueType::kString) return false;
        const std::uint8_t* p = v->data + i * scalar_bytes(static_cast<std::uint32_t>(v->type));
        switch (v->type) {
            case ValueType::kU8: case ValueType::kBool: return convert(get<std::uint8_t>(p), out);
            case ValueType::kI8: return convert(get<std::int8_t>(p), out);
            case ValueType::kU16: return convert(get<std::uint16_t>(p), out);
            case ValueType::kI16: return convert(get<std::int16_t>(p), out);
            case ValueType::kU32: return convert(get<std::uint32_t>(p), out);
            case ValueType::kI32: return convert(get<std::int32_t>(p), out);
            case ValueType::kU64: return convert(get<std::uint64_t>(p), out);
            case ValueType::kI64: return convert(get<std::int64_t>(p), out);
            case ValueType::kF32: return convert(get<float>(p), out);
            case ValueType::kF64: return convert(get<double>(p), out);
            default: return false;
        }
    }
    bool text(const std::string& key, std::string* out) const {
        const Value* v = value(key);
        if (v == nullptr || v->is_array || v->type != ValueType::kString) return false;
        out->assign(reinterpret_cast<const char*>(v->data + 8), static_cast<std::size_t>(v->bytes - 8));
        return true;
    }
    // A list of strings, for example the tokens.
    bool texts(const std::string& key, std::vector<std::string>* out) const {
        const Value* v = value(key);
        if (v == nullptr || !v->is_array || v->type != ValueType::kString) return false;
        out->clear();
        out->reserve(static_cast<std::size_t>(v->count));
        const std::uint8_t* p = v->data;
        for (std::uint64_t i = 0; i < v->count; ++i) {
            const std::uint64_t length = get<std::uint64_t>(p);  // checked in Cursor::value()
            out->emplace_back(reinterpret_cast<const char*>(p + 8), static_cast<std::size_t>(length));
            p += 8 + length;
        }
        return true;
    }

  private:
    template <typename T>
    static T get(const std::uint8_t* p) {
        T v;
        std::memcpy(&v, p, sizeof(T));
        return v;
    }
    template <typename T>
    static bool negative(T v) {
        if constexpr (std::is_signed<T>::value) return v < 0;
        else return static_cast<void>(v), false;
    }
    template <typename From, typename To>
    static bool convert(From v, To* out) {
        if constexpr (std::is_floating_point<From>::value && !std::is_floating_point<To>::value) {
            return false;  // a real number is never cut to an integer silently
        } else if constexpr (std::is_floating_point<To>::value) {
            *out = static_cast<To>(v);
            return true;
        } else {
            *out = static_cast<To>(v);
            return static_cast<From>(*out) == v && negative(v) == negative(*out);
        }
    }
    bool refuse(const std::string& why) {
        const std::string text = why;
        *this = Model();
        error_ = text;
        return false;
    }

    bool parse(const MappedFile& file, int part, std::uint64_t* split_no, std::uint64_t* split_count, std::string* why) {
        const auto bad = [&](const std::string& text) {
            *why = text;
            return false;
        };
        detail::Cursor in(file.data(), file.size());
        const std::uint8_t* magic = in.take(4);
        if (magic == nullptr || std::memcmp(magic, "GGUF", 4) != 0) return bad("not a GGUF file");
        const std::uint32_t version = in.read<std::uint32_t>();
        const std::uint64_t tensor_count = in.read<std::uint64_t>(), entry_count = in.read<std::uint64_t>();
        if (!in.ok()) return bad("the file ends inside its header");
        if (version != 2 && version != 3) return bad("version " + std::to_string(version) + " is not supported");
        if (tensor_count > detail::kMaxEntries || entry_count > detail::kMaxEntries) return bad("the header gives an impossible number of entries");

        std::map<std::string, Value> meta;
        for (std::uint64_t i = 0; i < entry_count; ++i) {
            std::string key;
            Value v;
            if (!in.text(&key, detail::kMaxName) || !in.value(&v)) return bad("metadata entry " + std::to_string(i) + (key.empty() ? "" : " (" + key + ")") + " is damaged");
            if (!meta.emplace(key, v).second) return bad("metadata key " + key + " exists twice");
        }

        const std::size_t first = tensors_.size();
        std::vector<std::uint64_t> offsets;
        for (std::uint64_t i = 0; i < tensor_count; ++i) {
            Tensor t;
            t.part = part;
            if (!in.text(&t.name, detail::kMaxName)) return bad("the name of tensor " + std::to_string(i) + " is damaged");
            const std::uint32_t rank = in.read<std::uint32_t>();
            if (!in.ok() || rank < 1 || rank > 4) return bad(t.name + ": wrong number of dimensions");
            t.rank = static_cast<int>(rank);
            for (std::uint32_t d = 0; d < rank; ++d) t.dims[d] = in.read<std::uint64_t>();
            t.type_id = in.read<std::uint32_t>();
            offsets.push_back(in.read<std::uint64_t>());
            if (!in.ok()) return bad("the file ends inside its tensor list");
            t.info = type_info(t.type_id);
            std::uint64_t weights = 1;
            for (std::uint64_t d : t.dims) {
                if (d == 0 || !detail::multiply(weights, d, &weights)) return bad(t.name + ": impossible dimensions");
            }
            if (t.info != nullptr) {
                if (t.dims[0] % t.info->weights != 0) return bad(t.name + ": the row length is not a whole number of " + t.info->name + " blocks");
                if (!detail::multiply(weights / t.info->weights, t.info->bytes, &t.bytes)) return bad(t.name + ": impossible size");
            }
            tensors_.push_back(std::move(t));
        }

        for (auto& entry : meta) metadata_.emplace(entry.first, entry.second);  // the first part wins
        std::uint64_t alignment = 32;
        if (const auto it = meta.find("general.alignment"); it != meta.end()) {
            if (it->second.is_array || it->second.type != ValueType::kU32) return bad("general.alignment has the wrong type");
            alignment = get<std::uint32_t>(it->second.data);
        }
        if (alignment < 8 || alignment > (1u << 20) || (alignment & (alignment - 1)) != 0) return bad("impossible alignment");
        const auto split = [&](const char* key, std::uint64_t* out) {
            const auto it = meta.find(key);
            if (it == meta.end()) return true;
            if (it->second.is_array || (it->second.type != ValueType::kU16 && it->second.type != ValueType::kI32 && it->second.type != ValueType::kU32)) return false;
            *out = it->second.type == ValueType::kU16 ? get<std::uint16_t>(it->second.data) : get<std::uint32_t>(it->second.data);
            return *out <= 4096;
        };
        if (!split("split.no", split_no) || !split("split.count", split_count) || *split_count == 0) return bad("damaged split.no or split.count");

        const std::uint64_t data_start = (in.position() + alignment - 1) / alignment * alignment;
        if (tensor_count > 0 && data_start > file.size()) return bad("the file ends before its tensor data");
        const std::uint64_t room = file.size() - (tensor_count > 0 ? data_start : file.size());
        std::vector<std::pair<std::uint64_t, std::size_t>> order;
        for (std::size_t i = first; i < tensors_.size(); ++i) {
            Tensor& t = tensors_[i];
            const std::uint64_t offset = offsets[i - first];
            if (offset % alignment != 0) return bad(t.name + ": its data are not aligned");
            if (offset > room || t.bytes > room - offset) {
                return bad(t.name + ": its data reach past the end of the file (" + std::to_string(file.size()) + " bytes); the download may be incomplete");
            }
            t.file_offset = data_start + offset;
            if (t.info != nullptr) t.data = file.data() + t.file_offset;
            order.emplace_back(offset, i);
        }
        std::sort(order.begin(), order.end());
        for (std::size_t i = 1; i < order.size(); ++i) {
            const Tensor &a = tensors_[order[i - 1].second], &b = tensors_[order[i].second];
            if (order[i - 1].first + a.bytes > order[i].first) return bad(a.name + " and " + b.name + " overlap");
        }
        return true;
    }

    std::string error_;
    std::vector<MappedFile> files_;
    std::vector<Tensor> tensors_;
    std::map<std::string, Value> metadata_;
    std::map<std::string, std::size_t> by_name_;
};

}  // namespace strata::gguf
