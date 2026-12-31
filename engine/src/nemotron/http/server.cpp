// http: server - sockets, request parsing and the OpenAI-compatible endpoints.
// Greedy decode only; one request at a time on the GPU (the decode path is stateful), but the HTTP loop is
// multi-threaded: /health and /v1/models answer at once, chat requests wait in a FIFO pool queue and run one by
// one under gpu_mu.  No deps beyond winsock2.
#include "http/http.hpp"

#include "http/json.hpp"
#include "http/chat.hpp"
#include "http/seq_batch.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#define SOCKET int
#define INVALID_SOCKET (-1)
#define closesocket close
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "gpu/gpu.hpp"
#include "gpu/env.hpp"
#include "strata/core/feature_ledger.hpp"
#include "geometry/geometry.hpp"
#include "tokenizer/tokenizer.hpp"
#include "weights/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

namespace {

// ---------------------------------------------------------------- sockets
bool send_all(SOCKET s, const char* p, size_t n) {
    while (n) {
        const int k = ::send(s, p, (int)n, 0);
        if (k <= 0) return false;
        p += k;
        n -= (size_t)k;
    }
    return true;
}

bool send_str(SOCKET s, const std::string& x) { return send_all(s, x.data(), x.size()); }

void set_socket_timeout(SOCKET s, int ms) {
#ifdef _WIN32
    const DWORD tv = (DWORD)ms;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
    timeval tv{};
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

void respond(SOCKET s, int code, const char* ctype, const std::string& body) {
    char hdr[256];
    std::snprintf(hdr, sizeof hdr,
                  "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", code,
                  code == 200 ? "OK" : "Bad Request", ctype, body.size());
    send_str(s, hdr);
    send_str(s, body);
    closesocket(s);
}

struct Request {
    std::string method, path, body;
};

bool read_request(SOCKET s, Request& r) {
    std::string buf;
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const int k = ::recv(s, tmp, sizeof tmp, 0);
        if (k <= 0) return false;
        buf.append(tmp, (size_t)k);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20)) return false;
    }
    const std::string hdr = buf.substr(0, hdr_end);
    const size_t sp1 = hdr.find(' ');
    const size_t sp2 = hdr.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    r.method = hdr.substr(0, sp1);
    r.path = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t clen = 0;
    {
        // Content-Length (case-insensitive)
        std::string low;
        low.reserve(hdr.size());
        for (char c : hdr) low += (char)(c >= 'A' && c <= 'Z' ? c + 32 : c);
        const size_t p = low.find("content-length:");
        if (p != std::string::npos) clen = (size_t)std::strtoull(hdr.c_str() + p + 15, nullptr, 10);
    }
    r.body = buf.substr(hdr_end + 4);
    while (r.body.size() < clen) {
        const int k = ::recv(s, tmp, sizeof tmp, 0);
        if (k <= 0) break;
        r.body.append(tmp, (size_t)k);
    }
    return true;
}

// What the server writes into the reasoning when reasoning_budget_tokens is spent (the Python serve's
// REASONING_WRAP_UP): the model reads it as its own tokens, sees </think>, and answers.
const char* const kReasoningWrapUp = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";

// Length of the longest suffix of s that is a prefix of </think> (0..7): those bytes may still grow into the tag.
size_t partial_close_tail(const std::string& s) {
    static const char kClose[] = "</think>";
    const size_t maxl = sizeof kClose - 2;   // 7
    for (size_t l = (maxl < s.size() ? maxl : s.size()); l > 0; --l)
        if (s.compare(s.size() - l, l, kClose, l) == 0) return l;
    return 0;
}

}  // namespace

int run_http(const std::string& model_path, int port, int64_t max_ctx, double vram_frac, int thinking_budget_default) {
    try {
        const GgufFile f(model_path);
        const std::string err = check_architecture(f);
        if (!err.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", err.c_str());
            return 2;
        }
        Geometry g;
        std::string gerr = read_geometry(f, g);
        if (!gerr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", gerr.c_str());
            return 2;
        }
        Weights w;
        std::string werr = bind_weights(f, g, w);
        if (!werr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", werr.c_str());
            return 2;
        }
        Tokenizer tk;
        std::string terr = tk.init(f);
        if (!terr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", terr.c_str());
            return 2;
        }
        GpuForward fw;
        std::string ferr;
        int http_batch = 8192;   // ceiling of the prefill batch; a request resizes to its own prompt size
        if (const char* hb = std::getenv("STRATA_NEMOTRON_HTTP_BATCH")) {
            const int v = std::atoi(hb);
            if (v > 0) http_batch = v;
        }
        fw.set_batch_cap(http_batch);
        if (!fw.init(g, w, max_ctx, vram_frac, ferr)) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", ferr.c_str());
            return 2;
        }
        std::printf("%s\n", fw.vram_report().c_str());
        int eos = 11;
        if (const MetaValue* v = f.get("tokenizer.ggml.eos_token_id")) eos = (int)v->u;
        const int im_end = tk.token_id("<|im_end|>");

#ifdef _WIN32
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            std::fprintf(stderr, "strata nemotron_h_moe http: WSAStartup failed\n");
            return 2;
        }
#endif
        const SOCKET ls = socket(AF_INET, SOCK_STREAM, 0);
        if (ls == INVALID_SOCKET) {
            std::fprintf(stderr, "strata nemotron_h_moe http: socket failed\n");
            return 2;
        }
        int one = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof one);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((unsigned short)port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || listen(ls, 16) != 0) {
            std::fprintf(stderr, "strata nemotron_h_moe http: bind/listen on 127.0.0.1:%d failed\n", port);
            closesocket(ls);
            return 2;
        }
        strata::core::print_feature_banner();   // stderr: the caller parses stdout
        std::printf("READY %lld port %d\n", (long long)max_ctx, port);
        std::fflush(stdout);

        // One GPU forward state: every chat request runs under this mutex, start to finish.
        std::mutex gpu_mu;
        // /metrics counters (atomic: read by the accept loop without gpu_mu while a request is generating)
        std::atomic<bool> m_busy(false);
        std::atomic<int64_t> m_prompt(0), m_max_tokens(0), m_gen(0);
        std::atomic<int64_t> m_req_total(0), m_tok_prompt_total(0), m_tok_out_total(0), m_reused_total(0);
        std::atomic<int64_t> m_last_prompt_n(0), m_last_gen_n(0);
        std::atomic<double> m_t0(0.0), m_last_prefill_ms(0.0), m_last_gen_ms(0.0), m_last_pp(0.0), m_last_tg(0.0);
        std::atomic<int64_t> m_draft_off_total(0), m_draft_acc_total(0), m_last_draft_n(0), m_last_draft_acc_n(0);
        // STRATA_NEMOTRON_SEQS>1: continuous batching over the decode slots — the SeqBatcher thread owns the GPU,
        // each chat thread only submits its prompt and waits for the finished generation
        std::unique_ptr<SeqBatcher> batcher;
        if (fw.n_seqs() > 1) batcher = std::make_unique<SeqBatcher>(&fw, &tk, eos, im_end);
        // One chat request; runs with gpu_mu held (prefill, decode, stats and the reply all belong to one request),
        // unless the sequence batcher owns the GPU.
        auto handle_chat = [&](SOCKET cs, const Request& rq) {
            std::unique_lock<std::mutex> gpu_lk(gpu_mu, std::defer_lock);
            if (!batcher) gpu_lk.lock();
            JP jp(rq.body);
            const JV req = jp.value();
            const JV* msgs = req.get("messages");
            if (!msgs || msgs->type != JV::ARR || msgs->arr.empty()) {
                respond(cs, 400, "application/json", "{\"error\":{\"message\":\"messages is required\"}}");
                return;
            }
            const bool stream = req.flag("stream", false);
            int max_tokens = (int)req.n("max_tokens", 512.0);
            if (max_tokens <= 0) max_tokens = 512;
            std::string opterr;
            const ThinkOpts topts = parse_think_opts(req, &opterr);
            if (!opterr.empty()) {
                respond(cs, 400, "application/json", "{\"error\":{\"message\":\"" + jesc(opterr) + "\"}}");
                return;
            }
            // reasoning_budget_tokens caps the chain of thought even with enable_thinking=false: the ThinkingCap
            // template closed <think></think> itself, yet the model still reasons in content; the wrap-up cuts it.
            const int budget = topts.budget > 0 ? topts.budget : (topts.enable_thinking ? thinking_budget_default : 0);
            const std::string prompt_text = render_chat(*msgs, true, topts.enable_thinking);
            const std::vector<int32_t> prompt = tk.encode(prompt_text);
            const int64_t room = max_ctx - (int64_t)prompt.size();
            if (room < 1) {
                respond(cs, 400, "application/json", "{\"error\":{\"message\":\"prompt exceeds max_ctx\"}}");
                return;
            }
            if ((int64_t)max_tokens > room) max_tokens = (int)room;   // fit like the qwen4 serve does
            if (batcher) {
                // continuous batching (STRATA_NEMOTRON_SEQS>1): the dispatcher thread owns the GPU; this thread
                // submits the rendered prompt and waits for the finished greedy generation (non-stream only)
                if (stream) {
                    respond(cs, 400, "application/json", "{\"error\":{\"message\":\"stream needs STRATA_NEMOTRON_SEQS=1\"}}");
                    return;
                }
                BatchReply rep;
                batcher->submit(prompt, max_tokens, &rep);
                m_req_total.fetch_add(1);
                m_tok_prompt_total.fetch_add((int64_t)prompt.size());
                m_tok_out_total.fetch_add(rep.n_gen);
                const long long created_b = (long long)std::time(nullptr);
                const std::string finish_b = rep.stop_eos ? "stop" : "length";
                char hb[512];
                std::snprintf(hb, sizeof hb,
                              "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\",\"created\":%lld,"
                              "\"model\":\"nemotron-h-moe\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"",
                              created_b);
                std::string body = hb;
                body += jesc(utf8_clean(rep.content));
                body += "\",\"reasoning_content\":\"\"";
                char tb2[512];
                std::snprintf(tb2, sizeof tb2,
                              "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                              "\"total_tokens\":%d}}",
                              finish_b.c_str(), (int)prompt.size(), rep.n_gen, (int)prompt.size() + rep.n_gen);
                body += tb2;
                respond(cs, 200, "application/json", body);
                std::printf("chat: prompt %d gen %d finish %s (reused 0, seqs)\n", (int)prompt.size(), rep.n_gen,
                            finish_b.c_str());
                std::fflush(stdout);
                return;
            }
            {
                m_busy.store(true);
                m_prompt.store((int64_t)prompt.size());
                m_max_tokens.store((int64_t)max_tokens);
                m_gen.store(0);
                m_t0.store(std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count());
            }
            const long long created = (long long)std::time(nullptr);
            const auto t_pre0 = std::chrono::steady_clock::now();
            // the host-snapshot reuse is opt-in (STRATA_NEMOTRON_REUSE=1): its boundary split prefills the prompt
            // in two pieces ([0,bound) then the assistant tail) and the different batch shape flips the
            // TC-vs-mmvq expert group path — the answer then differs from a one-piece prefill (CLI, fresh)
            const bool reuse_on = std::getenv("STRATA_NEMOTRON_REUSE") != nullptr &&
                                  std::getenv("STRATA_NEMOTRON_NO_REUSE") == nullptr;
            const bool reuse_v2 = reuse_on && reuse_v2_on();
            // the batch buffers keep the size chosen at init (<= STRATA_NEMOTRON_HTTP_BATCH): a resize_batch on
            // every request re-allocates the whole batch and moves expert slots (seconds per request) — a
            // prompt larger than the batch simply prefill in chunks (step_many -> prefill)
            int64_t bound = 0, reused = 0;
            if (reuse_v2) {
                // NEMO-REUSE: a slot holds the device conv/ssm state at the render's user-turn boundary plus
                // that boundary's id row; resume at the longest row that is an exact prefix of this prompt and
                // save this request's boundary before the generation suffix is read. -1 = no slot matched:
                // reset and reload the whole prompt. A full-request row cannot be the junction: the chat
                // template rewrites history assistant content (truncate_history_thinking), so the next prompt
                // never extends the previous request's tokens past its last user turn
                const std::vector<int32_t> prompt_pre = tk.encode(render_chat(*msgs, false));
                while (bound < (int64_t)prompt_pre.size() && bound < (int64_t)prompt.size() &&
                       prompt_pre[(size_t)bound] == prompt[(size_t)bound])
                    ++bound;
                reused = fw.try_resume_chat(prompt);
                if (reused < 0) {
                    fw.reset();
                    reused = 0;
                }
                if (reused < bound) fw.prefill(prompt.data() + reused, (int64_t)(bound - reused), false);
                fw.save_chat_slot(prompt.data(), bound);
                if (bound < (int64_t)prompt.size()) fw.prefill(prompt.data() + bound, (int64_t)prompt.size() - bound, false);
            } else if (reuse_on) {
                // the reuse boundary is the prompt without the generation suffix (the last user turn): the mamba
                // state there is snapshotted and the next turn, whose prompt extends that prefix, resumes from it
                const std::vector<int32_t> prompt_pre = tk.encode(render_chat(*msgs, false));
                while (bound < (int64_t)prompt_pre.size() && bound < (int64_t)prompt.size() &&
                       prompt_pre[(size_t)bound] == prompt[(size_t)bound])
                    ++bound;
                reused = fw.try_resume_prefix(prompt.data(), bound);
                if (reused == 0) {
                    fw.reset();
                    if (bound == 0) {
                        if (prompt.size() == 1) fw.step(prompt[0]);
                        else fw.prefill(prompt.data(), (int64_t)prompt.size(), false);
                    }
                }
                if (bound > 0) {
                    if (reused < bound) fw.prefill(prompt.data() + reused, (int64_t)(bound - reused), false);
                    fw.save_prefix_snapshot(prompt.data(), bound);
                    if (bound < (int64_t)prompt.size()) fw.prefill(prompt.data() + bound, (int64_t)prompt.size() - bound, false);
                }
            } else {
                fw.reset();
                if (prompt.size() == 1) fw.step(prompt[0]);
                else fw.prefill(prompt.data(), (int64_t)prompt.size(), false);
            }

            std::string out;
            const int n_prompt = (int)prompt.size();
            int n_gen = 0;
            int64_t draft_off = 0, draft_acc = 0;
            const bool mtp_on = std::getenv("STRATA_NEMO_MTP") != nullptr && fw.has_nextn();
            const bool look_on = std::getenv("STRATA_NEMO_LOOKUP") != nullptr;
            std::vector<int32_t> hist(prompt.begin(), prompt.end());
            // suffix lookup drafter (qwen4's --lookup analogue): the token that followed the last occurrence of
            // the last L tokens of this request, -1 when the suffix is new
            auto lookup_draft = [&]() -> int32_t {
                const size_t L = 5;
                const size_t n = hist.size();
                if (n <= L) return -1;
                for (size_t i = n - L; i-- > 0;) {
                    bool m = true;
                    for (size_t k = 0; k < L; ++k)
                        if (hist[i + k] != hist[n - L + k]) { m = false; break; }
                    if (m) return hist[i + L];
                }
                return -1;
            };
            std::string finish = "length";
            const auto t_gen0 = std::chrono::steady_clock::now();
            // the engine line the ctx_bench parser reads: prompt N tokens = X reused + Y read in T ms (pp), G generated
            auto emit_stats = [&](const char* kind) {
                const double pre_s = std::chrono::duration<double>(t_gen0 - t_pre0).count();
                const double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
                const long long rd = (long long)n_prompt - reused;
                std::printf("prompt %d tokens = %lld reused + %lld read in %lld ms (%.1f tok/s), %d generated in %lld ms (%.1f tok/s) [%s]\n",
                            n_prompt, (long long)reused, rd, (long long)(pre_s * 1000.0),
                            (double)rd / (pre_s > 1e-9 ? pre_s : 1e-9), n_gen, (long long)(gen_s * 1000.0),
                            (double)n_gen / (gen_s > 1e-9 ? gen_s : 1e-9), kind);
                std::fflush(stdout);
            };
            auto finish_metrics = [&]() {
                const double pre_s = std::chrono::duration<double>(t_gen0 - t_pre0).count();
                const double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
                const long long rd = (long long)n_prompt - reused;
                m_req_total.fetch_add(1);
                m_tok_prompt_total.fetch_add(n_prompt);
                m_tok_out_total.fetch_add(n_gen);
                m_reused_total.fetch_add(reused);
                m_last_prefill_ms.store(pre_s * 1000.0);
                m_last_gen_ms.store(gen_s * 1000.0);
                m_last_prompt_n.store(n_prompt);
                m_last_gen_n.store(n_gen);
                m_last_pp.store(pre_s > 1e-9 ? (double)rd / pre_s : 0.0);
                m_last_tg.store(gen_s > 1e-9 ? (double)n_gen / gen_s : 0.0);
                m_draft_off_total.fetch_add(draft_off);
                m_draft_acc_total.fetch_add(draft_acc);
                m_last_draft_n.store(draft_off);
                m_last_draft_acc_n.store(draft_acc);
                m_busy.store(false);
            };
            if (stream) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                send_str(cs, hdr);
                // delta.reasoning_content up to </think>, delta.content after it (the split the non-stream reply
                // makes); a tail that may still grow into </think> is held back until the next pieces settle it
                bool in_think = topts.enable_thinking || budget > 0;
                std::string outbuf;
                bool wrap_done = budget <= 0;
                const std::vector<int32_t> wrap_ids = tk.encode(kReasoningWrapUp);
                auto send_delta = [&](const char* field, const std::string& piece) -> bool {
                    if (piece.empty()) return true;
                    char head[256];
                    std::snprintf(head, sizeof head,
                                  "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                                  "\"model\":\"nemotron-h-moe\",\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"",
                                  created, field);
                    std::string ev = head;
                    ev += jesc(piece);
                    ev += "\"},\"finish_reason\":null}]}\n\n";
                    return send_str(cs, ev);
                };
                auto flush_delta = [&]() -> bool {
                    while (!outbuf.empty()) {
                        if (in_think) {
                            const size_t te = outbuf.find("</think>");
                            if (te != std::string::npos) {
                                const std::string piece = outbuf.substr(0, te);
                                outbuf.erase(0, te + 8);
                                in_think = false;
                                const std::string whole = piece.substr(0, utf8_complete(piece));
                                if (!send_delta("reasoning_content", whole)) return false;
                                continue;
                            }
                            const size_t hold = partial_close_tail(outbuf);
                            const size_t avail = outbuf.size() - hold;
                            const size_t take = avail ? utf8_complete(outbuf.substr(0, avail)) : 0;
                            if (take == 0) return true;
                            const std::string piece = outbuf.substr(0, take);
                            outbuf.erase(0, take);
                            if (!send_delta("reasoning_content", piece)) return false;
                            continue;
                        }
                        const size_t take = utf8_complete(outbuf);
                        if (take == 0) return true;
                        const std::string piece = outbuf.substr(0, take);
                        outbuf.erase(0, take);
                        if (!send_delta("content", piece)) return false;
                    }
                    return true;
                };
                bool alive = true;
                for (int i = 0; i < max_tokens && alive; ++i) {
                    const std::vector<float>& lg = fw.logits();
                    const int32_t best = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
                    if (best == eos || best == im_end) {
                        finish = "stop";
                        break;
                    }
                    ++n_gen;
                    m_gen.store(n_gen);
                    hist.push_back(best);
                    outbuf += tk.piece_bytes(best);
                    if (i + 1 < max_tokens) {
                        bool advanced = false;
                        if (mtp_on || look_on) {
                            int32_t d = look_on ? lookup_draft() : -1;
                            if (d < 0 && mtp_on) d = fw.nextn_draft(best);
                            if (d >= 0) {
                                const int32_t pair[2] = {best, d};
                                fw.save_verify_state();
                                fw.step_many_verify(pair, 2);
                                const std::vector<float>& vl = fw.verify_logits();
                                const size_t V = vl.size() / 2;
                                const int32_t l0 = V ? (int32_t)(std::max_element(vl.begin(), vl.begin() + (long)V) - vl.begin()) : 0;
                                ++draft_off;
                                if (std::getenv("STRATA_NEMO_MT_DEBUG")) std::fprintf(stderr, "[mtp] stream best=%d d=%d l0=%d take=%d\n", best, d, l0, (int)(l0 == d));
                                if (l0 == d) {
                                    ++draft_acc;
                                    if (d == eos || d == im_end) { finish = "stop"; alive = flush_delta(); break; }
                                    ++n_gen;
                                    m_gen.store(n_gen);
                                    hist.push_back(d);
                                    outbuf += tk.piece_bytes(d);
                                    ++i;
                                    advanced = true;
                                } else {
                                    fw.restore_verify_state();
                                }
                            }
                        }
                        if (!advanced) fw.step(best);
                    }
                    alive = flush_delta();
                    if (!alive) break;
                    if (!wrap_done && n_gen >= budget && i + 1 < max_tokens) {
                        wrap_done = true;
                        const size_t cut = partial_close_tail(outbuf);
                        if (cut) outbuf.resize(outbuf.size() - cut);
                        const int room = max_tokens - (i + 1);
                        const int feed = ((int)wrap_ids.size() < room) ? (int)wrap_ids.size() : room;
                        for (int k = 0; k < feed; ++k) {
                            fw.step(wrap_ids[k]);
                            outbuf += tk.piece_bytes(wrap_ids[k]);
                        }
                        n_gen += feed;
                        i += feed;
                        alive = flush_delta();
                    }
                }
                if (!outbuf.empty()) {
                    const std::string rest = utf8_clean(outbuf);
                    send_delta(in_think ? "reasoning_content" : "content", rest);
                }
                char tail[512];
                std::snprintf(tail, sizeof tail,
                              "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                              "\"model\":\"nemotron-h-moe\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n"
                              "data: [DONE]\n\n",
                              created, finish.c_str());
                send_str(cs, tail);
                closesocket(cs);
                finish_metrics();
                emit_stats("stream");
                std::printf("chat stream: prompt %d gen %d finish %s (reused %lld)\n", n_prompt, n_gen, finish.c_str(), (long long)reused);
                std::fflush(stdout);
                if (reuse_v2) {
                    // the generation wrote KV rows [reused, fw.pos()): guard the other slots' boundary rows
                    fw.invalidate_reuse(prompt, reused);
                }
                return;
            }
            const std::vector<int32_t> wrap_ids = tk.encode(kReasoningWrapUp);
            bool wrap_done = budget <= 0;
            bool saw_close = false;
            size_t scan_from = 0;
            std::string acc;
            for (int i = 0; i < max_tokens; ++i) {
                const std::vector<float>& lg = fw.logits();
                const int32_t best = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
                if (best == eos || best == im_end) {
                    finish = "stop";
                    break;
                }
                acc += tk.piece_bytes(best);
                ++n_gen;
                m_gen.store(n_gen);
                hist.push_back(best);
                if (!saw_close) {
                    if (acc.find("</think>", scan_from > 7 ? scan_from - 7 : 0) != std::string::npos) saw_close = true;
                    scan_from = acc.size();
                }
                if (i + 1 < max_tokens) {
                    bool advanced = false;
                    if (mtp_on || look_on) {
                        int32_t d = look_on ? lookup_draft() : -1;
                        if (d < 0 && mtp_on) d = fw.nextn_draft(best);
                        if (d >= 0) {
                            const int32_t pair[2] = {best, d};
                            fw.save_verify_state();
                            fw.step_many_verify(pair, 2);
                            const std::vector<float>& vl = fw.verify_logits();
                            const size_t V = vl.size() / 2;
                            const int32_t l0 = V ? (int32_t)(std::max_element(vl.begin(), vl.begin() + (long)V) - vl.begin()) : 0;
                            ++draft_off;
                            if (std::getenv("STRATA_NEMO_MT_DEBUG")) std::fprintf(stderr, "[mtp] best=%d d=%d l0=%d take=%d\n", best, d, l0, (int)(l0 == d));
                            if (l0 == d) {
                                ++draft_acc;
                                if (d == eos || d == im_end) { finish = "stop"; break; }
                                acc += tk.piece_bytes(d);
                                ++n_gen;
                                m_gen.store(n_gen);
                                hist.push_back(d);
                                ++i;
                                advanced = true;
                            } else {
                                fw.restore_verify_state();
                            }
                        }
                    }
                    if (!advanced) fw.step(best);
                }
                if (!wrap_done && n_gen >= budget && !saw_close && i + 1 < max_tokens) {
                    // the budget is spent while the model is still inside <think>: close the block the way the
                    // server does (the model reads the wrap-up as its own tokens and answers after </think>)
                    wrap_done = true;
                    const size_t cut = partial_close_tail(acc);
                    if (cut) acc.resize(acc.size() - cut);
                    const int room = max_tokens - (i + 1);
                    const int feed = ((int)wrap_ids.size() < room) ? (int)wrap_ids.size() : room;
                    for (int k = 0; k < feed; ++k) {
                        fw.step(wrap_ids[k]);
                        acc += tk.piece_bytes(wrap_ids[k]);
                    }
                    n_gen += feed;
                    i += feed;
                }
            }
            out = acc;
            // the token budget may stop inside a multi-byte UTF-8 sequence: keep the complete prefix
            // (the JSON body must be valid UTF-8)
            out.resize(utf8_complete(out));
            // the model reasons inside <think>...</think>: content is the answer after the last </think>,
            // reasoning_content is the thought before it (when the budget ran out inside the think block the
            // content stays empty and the reasoning is all there is)
            std::string thinking, answer;
            if (!topts.enable_thinking && budget <= 0) {
                // the generation prompt closed <think></think> itself: the whole reply is the answer
                answer = out;
            } else {
                const size_t te = out.rfind("</think>");
                if (te != std::string::npos) {
                    thinking = out.substr(0, te);
                    answer = out.substr(te + 8);
                    size_t s = 0;
                    while (s < answer.size() && (answer[s] == '\n' || answer[s] == '\r' || answer[s] == ' ' || answer[s] == '\t')) ++s;
                    answer = answer.substr(s);
                } else {
                    thinking = out;
                }
                const size_t tb = thinking.find("<think>");
                if (tb != std::string::npos) thinking = thinking.substr(tb + 7);
            }
            char head[512];
            std::snprintf(head, sizeof head,
                          "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\",\"created\":%lld,"
                          "\"model\":\"nemotron-h-moe\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"",
                          created);
            std::string body = head;
            body += jesc(utf8_clean(answer));
            body += "\",\"reasoning_content\":\"";
            body += jesc(utf8_clean(thinking));
            char tail[512];
            std::snprintf(tail, sizeof tail,
                          "\"},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                          "\"total_tokens\":%d}}",
                          finish.c_str(), n_prompt, n_gen, n_prompt + n_gen);
            body += tail;
            respond(cs, 200, "application/json", body);
            finish_metrics();
            emit_stats("chat");
            std::printf("chat: prompt %d gen %d finish %s (reused %lld)\n", n_prompt, n_gen, finish.c_str(), (long long)reused);
            std::fflush(stdout);
            if (reuse_v2) {
                // the generation wrote KV rows [reused, fw.pos()): guard the other slots' boundary rows
                fw.invalidate_reuse(prompt, reused);
            }
        };

        // Workers: chat requests wait in a FIFO queue and run sequentially on the GPU (handle_chat takes gpu_mu).
        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<std::pair<SOCKET, Request>> q_work;
        int n_workers = 4;
        if (const char* nw = std::getenv("STRATA_NEMOTRON_HTTP_WORKERS")) {
            const int v = std::atoi(nw);
            if (v > 0) n_workers = v;
        }
        std::vector<std::thread> workers;
        for (int i = 0; i < n_workers; ++i) {
            workers.emplace_back([&]() {
                for (;;) {
                    std::pair<SOCKET, Request> job;
                    {
                        std::unique_lock<std::mutex> lk(q_mu);
                        q_cv.wait(lk, [&]() { return !q_work.empty(); });
                        job = std::move(q_work.front());
                        q_work.pop_front();
                    }
                    try {
                        handle_chat(job.first, job.second);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "strata nemotron_h_moe http: request failed: %s\n", e.what());
                        respond(job.first, 400, "application/json",
                                std::string("{\"error\":{\"message\":\"") + jesc(e.what()) + "\"}}");
                    }
                }
            });
        }

        for (;;) {
            const SOCKET cs = accept(ls, nullptr, nullptr);
            if (cs == INVALID_SOCKET) continue;
            set_socket_timeout(cs, 30000);
            Request rq;
            if (!read_request(cs, rq)) {
                closesocket(cs);
                continue;
            }
            if (rq.method == "GET" && (rq.path == "/health" || rq.path == "/v1/health")) {
                respond(cs, 200, "application/json", "{\"status\":\"ok\"}");
                continue;
            }
            if (rq.method == "GET" && rq.path == "/v1/models") {
                respond(cs, 200, "application/json",
                        "{\"object\":\"list\",\"data\":[{\"id\":\"nemotron-h-moe\",\"object\":\"model\","
                        "\"owned_by\":\"strata\"}]}");
                continue;
            }
            if (rq.method == "POST" && rq.path == "/v1/chat/completions") {
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    q_work.emplace_back(cs, std::move(rq));
                }
                q_cv.notify_one();
                continue;
            }
            if (rq.method == "GET" && rq.path == "/v1/status") {
                char sb[320];
                std::snprintf(sb, sizeof sb,
                              "{\"last_timings\":{\"prompt_n\":%lld,\"prompt_per_second\":%.1f,\"predicted_n\":%lld,"
                              "\"predicted_per_second\":%.1f,\"draft_n\":%lld,\"draft_n_accepted\":%lld}}",
                              (long long)m_last_prompt_n.load(), m_last_pp.load(), (long long)m_last_gen_n.load(), m_last_tg.load(),
                              (long long)m_last_draft_n.load(), (long long)m_last_draft_acc_n.load());
                respond(cs, 200, "application/json", sb);
                continue;
            }
            if (rq.method == "GET" && rq.path == "/metrics") {
                const double noww = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
                const bool busy = m_busy.load();
                const double elapsed = busy ? (noww - m_t0.load()) : 0.0;
                const int64_t gen = m_gen.load();
                char mb[1024];
                std::snprintf(mb, sizeof mb,
                              "{\"engine\":{\"model\":\"nemotron-h-moe\",\"max_context\":%lld,\"kv\":\"fp8\",\"kv_resident\":0,"
                              "\"spec\":0,\"prefill_cap\":%d,\"slots\":%llu,\"batch_cap\":%d,"
                              "\"hits\":%llu,\"misses\":%llu},"
                              "\"live\":{\"state\":\"%s\",\"phase\":\"%s\",\"prompt_tokens\":%lld,\"generated\":%lld,"
                              "\"max_tokens\":%lld,\"elapsed_s\":%.1f,\"tok_s\":%.1f,\"reused\":0},"
                              "\"totals\":{\"requests\":%lld,\"prompt_tokens\":%lld,\"output_tokens\":%lld,\"reused_tokens\":%lld,"
                              "\"drafts_offered\":%lld,\"drafts_accepted\":%lld},"
                              "\"last_timings\":{\"prompt_n\":%lld,\"prompt_per_second\":%.1f,\"predicted_n\":%lld,\"predicted_per_second\":%.1f,"
                              "\"draft_n\":%lld,\"draft_n_accepted\":%lld,\"prefill_ms\":%.0f,\"gen_ms\":%.0f}}",
                              (long long)max_ctx, http_batch, (unsigned long long)fw.slot_count(), fw.batch_cap(),
                              (unsigned long long)fw.hits(), (unsigned long long)fw.misses(),
                              busy ? "generating" : "idle", busy ? "answering" : "idle",
                              (long long)m_prompt.load(), (long long)gen, (long long)m_max_tokens.load(),
                              elapsed, elapsed > 1e-9 ? (double)gen / elapsed : 0.0,
                              (long long)m_req_total.load(), (long long)m_tok_prompt_total.load(),
                              (long long)m_tok_out_total.load(), (long long)m_reused_total.load(),
                              (long long)m_draft_off_total.load(), (long long)m_draft_acc_total.load(),
                              (long long)m_last_prompt_n.load(), m_last_pp.load(),
                              (long long)m_last_gen_n.load(), m_last_tg.load(),
                              (long long)m_last_draft_n.load(), (long long)m_last_draft_acc_n.load(),
                              m_last_prefill_ms.load(), m_last_gen_ms.load());
                respond(cs, 200, "application/json", mb);
                continue;
            }
            respond(cs, 400, "application/json", "{\"error\":{\"message\":\"unknown endpoint\"}}");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::nemotron
