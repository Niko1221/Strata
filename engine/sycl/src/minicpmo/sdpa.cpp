// Causal grouped-query attention for full prompt panels. The row bound for
// query i is keys - rows + i, including preceding chunks in the cache.
#include "engine.hpp"
#include <limits>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_graph.hpp>
#include <oneapi/dnnl/dnnl_graph_sycl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

namespace strata::minicpmo {
namespace {
namespace dg = dnnl::graph;
using Tensor = dg::tensor;
using LT = dg::logical_tensor;
using Op = dg::op;
using Kind = Op::kind;
using Type = LT::data_type;
using Shape = LT::dims;

struct Panel {
    dg::compiled_partition binary;
    float scale = 1.f / 16.f, neg = -std::numeric_limits<float>::infinity();
    int32_t rows, keys;
    std::vector<LT> src, dst;

    Panel(dnnl::engine& engine, int m, int n, int cap) : rows(m), keys(n) {
        constexpr int group = QHeads / KVHeads;
        const Shape qshape{1, KVHeads, group, m, Dim}, kvshape{1, KVHeads, 1, n, Dim};
        const Shape pitch{KVHeads * cap * Dim, cap * Dim, cap * Dim, Dim, 1};
        const Shape score{1, KVHeads, group, m, n};
        size_t id = 0;
        constexpr auto layout = LT::layout_type::strided;
        auto cell = [&](Type dt) { return LT(++id, dt, score, layout); };
        auto scalar = [&](Type dt) { return LT(++id, dt, 0, layout, LT::property_type::host_scalar); };
        const LT x(++id, Type::f16, qshape, layout);
        const LT k(++id, Type::f16, kvshape, pitch);
        const LT v(++id, Type::f16, kvshape, pitch);
        const LT y(++id, Type::f16, qshape, layout);
        const auto factor = scalar(Type::f32), qlen = scalar(Type::s32), klen = scalar(Type::s32),
                   mask = scalar(Type::f32);
        dg::graph graph(dnnl::engine::kind::gpu);
        auto add = [&](Kind kind, std::vector<LT> inputs, LT output, int64_t axis = 0) {
            Op node(++id, kind, inputs, {output}, "minicpmo");
            if (kind == Kind::MatMul && inputs.front().get_id() == x.get_id())
                node.set_attr<bool>(Op::attr::transpose_b, true);
            if (kind == Kind::GenIndex || kind == Kind::SoftMax) node.set_attr<int64_t>(Op::attr::axis, axis);
            if (kind == Kind::SoftMax) node.set_attr<std::string>(Op::attr::mode, "inf_as_zero");
            graph.add_op(node);
            return output;
        };
        auto dot = add(Kind::MatMul, {x, k}, cell(Type::f32));
        auto scaled = add(Kind::Multiply, {dot, factor}, cell(Type::f32));
        auto i = add(Kind::GenIndex, {scaled}, cell(Type::s32), -2);
        auto end = add(Kind::Add, {i, klen}, cell(Type::s32));
        auto high = add(Kind::Subtract, {end, qlen}, cell(Type::s32));
        auto j = add(Kind::GenIndex, {scaled}, cell(Type::s32), -1);
        auto keep = add(Kind::GreaterEqual, {high, j}, cell(Type::boolean));
        auto causal = add(Kind::Select, {keep, scaled, mask}, cell(Type::f32));
        auto probs = add(Kind::SoftMax, {causal}, cell(Type::f16), -1);
        add(Kind::MatMul, {probs, v}, y);
        src = {x, k, factor, klen, qlen, mask, v};
        dst = {y};
        graph.finalize();
        auto parts = graph.get_partitions();
        if (parts.size() != 1 || !parts.front().is_supported())
            throw std::runtime_error("MiniCPM-o: oneDNN did not fuse SDPA");
        binary = parts.front().compile(src, dst, engine);
    }
};
} // namespace

struct PromptAttention {
    dnnl::engine engine;
    dnnl::stream stream;
    const int capacity;
    std::vector<std::unique_ptr<Panel>> panels;

    PromptAttention(sycl::queue& q, int cap)
        : engine(dnnl::sycl_interop::make_engine(q.get_device(), q.get_context())),
          stream(dnnl::sycl_interop::make_stream(engine, q)), capacity(cap) {}
};

void prompt_attention(sycl::queue& q, Workspace& w, State& s, int rows, int begin, int capacity) {
    if (!w.prompt || w.prompt->capacity != capacity) {
        const auto* v = dnnl_version();
        if (v->major != 3 || v->minor < 15)
            throw std::runtime_error("MiniCPM-o needs oneDNN 3.15 or newer in LD_LIBRARY_PATH");
        w.prompt = std::make_shared<PromptAttention>(q, capacity);
    }
    auto& a = *w.prompt;
    Panel* p = nullptr;
    for (auto& it : a.panels)
        if (it->rows == rows && it->keys == begin + rows) {
            p = it.get();
            break;
        }
    if (!p) {
        a.panels.emplace_back(std::make_unique<Panel>(a.engine, rows, begin + rows, capacity));
        p = a.panels.back().get();
        if (a.panels.size() == 1)
            std::fprintf(stderr, "MiniCPM-o: oneDNN causal prompt attention, %d queries, %d keys\n", rows,
                         rows + begin);
    }
    auto& d = p->src;
    auto& e = a.engine;
    p->binary.execute(a.stream,
                      {Tensor(d[0], e, w.input), Tensor(d[1], e, s.keys), Tensor::make_scalar_tensor(d[2], &p->scale),
                       Tensor::make_scalar_tensor(d[3], &p->keys), Tensor::make_scalar_tensor(d[4], &p->rows),
                       Tensor::make_scalar_tensor(d[5], &p->neg), Tensor(d[6], e, s.values)},
                      {Tensor(p->dst.front(), e, w.z)});
}
} // namespace strata::minicpmo
