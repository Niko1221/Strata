#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::core {

enum class TpTransportKind { HostMailbox, Peer, Collective };
enum class TpCollectiveDtype { F32, BF16, F16 };
enum class TpExchangeError { Ok, InvalidRank, Unsupported, Capacity, StaleStep, Timeout, Backend };
struct TpExchangeCaps {
    TpTransportKind kind;
    int ranks;
    size_t max_bytes;
    bool bf16, f16;
};
struct TpStepTag { int rank; uint64_t step; };
struct TpMailboxDesc {
    TpStepTag source;
    int destination;
    TpCollectiveDtype dtype;
    size_t elements;
};

// Implementations bind buffers and execution queues when creating the transport.
struct TpTransport {
    virtual ~TpTransport() = default;
    virtual TpExchangeCaps capabilities() const = 0;
    virtual TpExchangeError exchange(const TpMailboxDesc&) = 0;
    virtual TpExchangeError all_reduce_sum(TpStepTag, TpCollectiveDtype, size_t elements) = 0;
};

}  // namespace strata::core
