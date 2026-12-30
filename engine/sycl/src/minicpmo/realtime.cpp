// Private pipe for the realtime worker. Only this thread owns target and Whisper
// state. The WebSocket process can keep receiving while a token is in flight.
#include "engine.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "encoder.hpp"
#include "strata/xe2/xe2_gdn_api.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <iostream>
#include <limits>
#include <sstream>

namespace strata::minicpmo {
namespace {
using Ids = std::vector<int32_t>;
constexpr int Listen = 248102, Speak = 248103, SlotEnd = 248114, Pad = 248117, TurnEnd = 248143;
constexpr int Special = 248044, Rows = 10, MaxSpoken = 24, Reserve = 48;
constexpr size_t Mixer = xe2::gdn_state_bytes(xe2::gdn_fused(KeyHeads, ValueHeads, Head));
constexpr int ToolBegin = 248058, ToolEnd = 248059, NoAction = 248163, ActionEnd = 248164, Abort = 248167;
constexpr int MaxVideo = 128, MaxEvents = 1024, MaxAction = 128, MaxReference = 300;
const Ids Microphone = {248146, 248096, 248096, 248096, 248096, 248096,
                        248096, 248096, 248096, 248096, 248096, 248147};

void require(bool ok, const char* error) {
    if (!ok) throw std::invalid_argument(error);
}

template <class T> void read(T* ptr, size_t n) {
    require(bool(std::cin.read(reinterpret_cast<char*>(ptr), n * sizeof(T))), "Incomplete realtime input");
}

struct Unit {
    int number, begin, next, rope;
    bool continuing;
    // Retain post-encoder features, not speech recordings. Replaying an input
    // must not advance the microphone cache a second time.
    std::array<float, Rows * Width> audio;
    std::vector<float> picture;
    int height = 0, width = 0, budget = 0;
    Ids events, spoken, action;
    // One call per source unit. The client ID is part of its encoded result.
    // The event wrapper is shared, so keep the end of each result separately.
    struct Result { int source, end; };
    std::vector<Result> results;
    bool interrupted = false;

    bool speaking() const { return !spoken.empty() && spoken.front() == Speak; }
    bool more() const { return !interrupted && speaking() && spoken.back() != TurnEnd; }
    int pixels() const { return height * width; }
    int inputs() const { return 14 + (pixels() ? 4 + pixels() : 0) + int(events.size()); }

    void discard_from(int first) {
        continuing = interrupted = false;
        spoken = {Listen};
        action.clear();
        // Results are in call order, not arrival order. Other calls can
        // complete in the very same input as a call we are undoing.
        if (results.empty() || results.back().source < first) return;
        while (!results.empty() && results.back().source >= first) results.pop_back();
        if (results.empty()) events.clear();
        else {
            events.resize(results.back().end + 1);
            events.back() = 248149;
        }
    }

    Ids prefix() const {
        Ids ids;
        if (!interrupted && speaking()) ids.push_back(SlotEnd);
        ids.insert(ids.end(), {248160, 248161});
        return ids;
    }
    Ids tail() const {
        auto ids = prefix();
        if (action.empty()) ids.push_back(NoAction);
        else ids.insert(ids.end(), action.begin(), action.end());
        ids.insert(ids.end(), {248162, 248095});
        return ids;
    }
    int size() const { return inputs() + int(spoken.size() + tail().size()); }
};

struct Snapshot {
    int number = 0;
    State cursor[Layers];
    uint8_t* data = nullptr;
};
} // namespace

class RealtimeSession {
    Engine& e;
    AudioStream encoder;
    Memory storage;
    std::unique_ptr<Tower> camera;
    float *embedding, *picture = nullptr, *reference = nullptr;
    Media preamble;
    std::unique_ptr<spec::SuffixDrafter> speech, tools;
    std::array<Snapshot, 3> saved{};
    Ids system;
    std::deque<Unit> units;
    int serial = 0;
    bool active = false;
    bool continuing = false;

    // The key transpose is only safe between units. Short panels use the
    // same quantizer and reduction order as single-row decode.
    void append(const Ids& ids, const Media* media = nullptr, const Unit* image = nullptr) {
        std::vector<Position> pos(ids.size());
        const int canvas = e.next_rope + 2;
        for (int i = 0; i < int(ids.size()); ++i) {
            if (image && i >= 2 && i < 4 + image->pixels()) {
                const int k = i - 3;
                // Image delimiters and patch cells share a time coordinate.
                if (k < 0) pos[i] = {canvas, canvas - 1, canvas - 1};
                else if (k == image->pixels()) {
                    pos[i] = {canvas, canvas + image->height, canvas + image->width};
                    e.next_rope = canvas + std::max(image->height, image->width) + 1;
                } else pos[i] = {canvas, canvas + k / image->width, canvas + k % image->width};
            } else {
                const int n = e.next_rope++;
                pos[i] = {n, n, n};
            }
        }
        for (int i = 0; i < int(ids.size()); i += 8) {
            int rows = std::min(8, int(ids.size()) - i);
            e.forward(ids.data() + i, pos.data() + i, rows, 0, media);
        }
        // Host ids and positions must outlive the queue copies.
        e.q.wait_and_throw();
    }

    void input(Unit& u, bool live) {
        static_assert(Speak == Listen + 1);
        if (e.position >= LongKeys)
            for (auto& s : e.state)
                if (s.keys && !s.packed) prepare_keys(e.q, s, e.position, cache_pitch(e.ctx));
        u.begin = e.position;
        Ids ids{248094};
        Media m;
        if (u.pixels()) {
            if (!live) e.q.memcpy(picture, u.picture.data(), u.picture.size() * sizeof(float));
            ids.insert(ids.end(), {248144, 248078});
            m.embeddings.push_back({u.begin + int(ids.size()), u.pixels(), picture});
            ids.insert(ids.end(), u.pixels(), 248077);
            ids.insert(ids.end(), {248079, 248145});
        }
        if (!live) e.q.memcpy(embedding, u.audio.data(), sizeof(u.audio));
        m.embeddings.push_back({u.begin + int(ids.size()) + 1, Rows, embedding});
        ids.insert(ids.end(), Microphone.begin(), Microphone.end());
        ids.insert(ids.end(), u.events.begin(), u.events.end());
        ids.push_back(248159);
        u.next = u.begin + int(ids.size());
        if (!live) {
            auto tail = u.tail();
            ids.insert(ids.end(), u.spoken.begin(), u.spoken.end());
            ids.insert(ids.end(), tail.begin(), tail.end());
        }
        append(ids, &m, u.pixels() ? &u : nullptr);
        u.rope = e.next_rope - (e.position - u.next);
        if (!live) return;
        decision(ids.size(), Listen, Speak);
    }

    // A binary decision only needs the Q6_K groups containing its two
    // legal tokens. Preserve the single-row projection and reduction.
    void decision(size_t rows, int first, int second) {
        e.rms(e.w.x + ((rows - 1) % 8) * Width, nullptr, e.model.norm, 1, e.w.h);
        e.prepare(e.w.h, 1, Width);
        auto group = [&](int begin) {
            auto head = e.model.head;
            head.raw += begin * kernels::iq_row_bytes(head.type, Width);
            head.out = 8;
            e.project(head, 1, e.w.logits + begin);
        };
        group(first / 8 * 8);
        if (second / 8 != first / 8) group(second / 8 * 8);
    }

    void checkpoint(Unit& u, bool save) {
        auto& snap = saved[u.number % saved.size()];
        int k = 0;
        for (int i = 0; i < Layers; ++i) {
            State& s = e.state[i];
            if (save) snap.cursor[i] = s;
            else s = snap.cursor[i];
            if (!s.mixer) continue;
            auto* backup = snap.data + Mixer * k++;
            e.q.memcpy(save ? backup : s.mixer, save ? s.mixer : backup, Mixer);
        }
        if (save) snap.number = u.number;
        else {
            e.position = u.next;
            e.next_rope = u.rope;
        }
    }

    // A spoken phrase may span several microphone units. Repeated protocol
    // markers are not a text match. Keep XML and speech in separate histories
    // and rebuild both from the same retained units as the target.
    void reset_lookup() {
        if (!speech) return;
        speech->reset();
        if (tools) tools->reset();
        for (const auto& u : units) {
            for (int id : u.spoken)
                if (id < Special) speech->append(id);
            if (u.interrupted || (u.speaking() && !u.more())) speech->append(TurnEnd);
            if (tools && u.action.size() > 1) {
                for (int id : u.action)
                    if (id < Special) tools->append(id);
                tools->append(ToolEnd);
            }
        }
    }

    void rebuild() {
        for (auto& s : saved) s.number = 0;
        if (preamble.embeddings.empty()) e.prefill(system, nullptr, "");
        else {
            e.reset();
            e.next_rope = e.pending = 0;
            append(system, &preamble);
        }
        for (auto& u : units) input(u, false);
        reset_lookup();
    }

    void make_room(int reserve) {
        const int free = e.ctx - int(system.size());
        require(reserve <= free, "Input unit exceeds remaining context");
        if (e.position + reserve <= e.ctx) return;
        int remaining = e.position - int(system.size());
        const int budget = std::min({768, free / 2, free - reserve});
        while (!units.empty() && remaining > budget) {
            remaining -= units.front().size();
            units.pop_front();
        }
        rebuild();
    }

    void start(int n, int clips, bool suffix) {
        require(n > 0 && n <= e.ctx - 2 * Reserve && clips >= 0 && clips <= 8, "Invalid realtime system prefix");
        system.resize(n);
        read(system.data(), system.size());
        for (int id : system) require(id >= 0 && id < Vocab, "Invalid system token");
        preamble.embeddings.clear();
        int rows = 0, previous = 0;
        for (int i = 0; i < clips; ++i) {
            int32_t span[2];
            read(span, 2);
            const int first = span[0], frames = span[1];
            require(frames >= 9 && frames <= 3000, "Invalid system audio length");
            const int count = (frames + 1) / 10;
            require(first > previous && first < n - count && system[first - 1] == 248070 &&
                    system[first + count] == 248071 && rows + count <= MaxReference, "Invalid system audio span");
            std::vector<float> mel(frames * 80);
            read(mel.data(), mel.size());
            if (!reference) reference = storage.alloc<float>(MaxReference * Width);
            auto* data = reference + rows * Width;
            encoder.reference(mel.data(), frames, data);
            preamble.embeddings.push_back({first, count, data});
            rows += count;
            previous = first + count;
        }
        active = continuing = false;
        serial = 0;
        units.clear();
        speech.reset();
        tools.reset();
        if (suffix) speech = std::make_unique<spec::SuffixDrafter>(3, 64, e.ctx);
        encoder.reset();
        rebuild();
        std::cout << "STARTED " << e.position << '\n';
    }

    void audio(int n, int h, int w, int events, int budget, int results) {
        require(!active && !system.empty() && (n == 102 || n == 104), "Unexpected audio unit");
        require((h == 0 && w == 0) || (camera && h > 0 && w > 0 && h % 4 == 0 && w % 4 == 0 &&
                int64_t(h) * w <= MaxVideo * 16), "Invalid realtime patch grid");
        require(events >= 0 && events <= MaxEvents && budget >= 0 && budget <= MaxAction &&
                results >= 0 && results <= 8 && (!results || events >= 2),
                "Invalid realtime event or action length");
        std::array<float, 104 * 80> mel;
        read(mel.data(), n * 80);
        for (int i = 0; i < n * 80; ++i) require(std::isfinite(mel[i]), "Non-finite mel feature");
        const int extra = h ? h * w / 16 + 4 : 0;
        make_room(Reserve + extra + events + budget);
        if (budget && speech && !tools) tools = std::make_unique<spec::SuffixDrafter>(3, 64, e.ctx);
        Unit& u = units.emplace_back();
        u.number = ++serial;
        u.continuing = continuing;
        u.budget = budget;
        if (h) {
            std::vector<float> patches(size_t(h) * w * 588);
            read(patches.data(), patches.size());
            for (float v : patches) require(std::isfinite(v), "Non-finite pixels");
            u.height = h / 4;
            u.width = w / 4;
            u.picture.resize(size_t(u.pixels()) * Width);
            camera->encode(e.q, patches.data(), h, w, picture);
            e.q.memcpy(u.picture.data(), picture, u.picture.size() * sizeof(float));
        }
        if (events) {
            u.events.resize(events);
            read(u.events.data(), u.events.size());
            for (int id : u.events) require(id >= 0 && id < Vocab, "Invalid event token");
            require(events >= 4 && u.events.front() == 248148 && u.events.back() == 248149,
                    "Invalid event wrapper");
            int previous = 0, begin = 1;
            for (int i = 0; i < results; ++i) {
                int32_t span[2];
                read(span, 2);
                const int source = span[0], end = span[1];
                require(previous < source && source < u.number && begin + 2 <= end && end < events &&
                        u.events[begin] == 248150 && u.events[end - 1] == 248151,
                        "Invalid tool result span");
                u.results.push_back({source, end});
                previous = source;
                begin = end;
            }
            require(results ? begin == events - 1 : u.events[1] == 248157 && u.events[events - 2] == 248158,
                    "Incomplete tool result list");
        }
        const int cache = encoder.append(mel.data(), n, embedding);
        e.q.memcpy(u.audio.data(), embedding, sizeof(u.audio));
        input(u, true);
        float pair[2];
        e.q.memcpy(pair, e.w.logits + Listen, sizeof(pair)).wait_and_throw();
        require(std::isfinite(pair[0]) && std::isfinite(pair[1]), "Non-finite listen/speak score");
        active = true;
        std::cout << "UNIT " << serial << ' ' << u.begin << ' ' << cache << ' ' << units.front().number
                  << ' ' << (continuing || pair[1] > pair[0] ? Speak : Listen) << '\n';
    }

    struct Window {
        int32_t ids[Draft::MaxStep]{};
        int accepted = 0, proposed = 0, next = SlotEnd;
        long long us = 0;

        void write() const {
            std::cout << "WINDOW " << proposed << ' ' << accepted << ' ' << us << ' ' << next;
            for (int i = 0; i <= accepted; ++i) std::cout << ' ' << ids[i];
            std::cout << '\n';
        }
    };

    // The last row predicts the first mismatch or a bonus token. Proposals
    // never cross a speech or tool delimiter, even if the suffix contains one.
    Window verify(int id, int room, bool tool, bool predict) {
        Window out;
        out.ids[0] = id;
        auto* lookup = (tool ? tools : speech).get();
        if (lookup && id < Special) {
            lookup->append(id);
            if (predict && room > 1) {
                const int n = lookup->propose(std::min(room, Draft::MaxStep) - 1, out.ids + 1);
                while (out.proposed < n && out.ids[1 + out.proposed] < Special) ++out.proposed;
            }
        }
        const auto start = std::chrono::steady_clock::now();
        const int rows = 1 + out.proposed;
        Position pos[Draft::MaxStep];
        for (int i = 0; i < rows; ++i) {
            const int k = e.next_rope++;
            pos[i] = {k, k, k};
        }
        e.forward(out.ids, pos, rows, predict ? rows : 0);
        if (predict) {
            const bool pad = !tool && units.back().continuing && id == Speak;
            auto* logits = e.w.logits;
            e.q.parallel_for(sycl::range<2>(rows, Vocab - Special), [=](sycl::id<2> i) {
                const int t = Special + int(i[1]);
                const bool first = i[0] == 0;
                const bool legal = tool ? (t == ToolEnd && (!first || id != ToolBegin))
                    : (t == TurnEnd || (first && pad && t == Pad) || (t == SlotEnd && (!first || id != Speak)));
                if (!legal) logits[i[0] * Vocab + t] = -std::numeric_limits<float>::infinity();
            });
            int32_t predictions[Draft::MaxStep];
            e.select(predictions, rows, nullptr);
            while (out.accepted < out.proposed && predictions[out.accepted] == out.ids[out.accepted + 1])
                ++out.accepted;
            out.next = predictions[out.accepted];
            if (out.proposed) {
                e.pending = rows;
                e.rewind(out.proposed - out.accepted);
                lookup->append(out.ids + 1, out.accepted);
                lookup->observe(out.proposed, out.accepted);
            }
        } else e.q.wait_and_throw();
        out.us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
        return out;
    }

    void step(int id, bool condition, int room) {
        require(active && id >= 0 && id < Vocab, "Unexpected token");
        auto& u = units.back();
        const int left = MaxSpoken - int(u.spoken.size());
        require(room > 0 && room <= left && u.action.empty(), "Invalid spoken budget");
        if (u.spoken.empty()) {
            require(id == Speak, "Expected a speak decision");
            checkpoint(u, true);
        } else {
            require(u.more() && u.spoken.back() != Pad && (id < Special || id == TurnEnd ||
                    (id == Pad && u.continuing && u.spoken.size() == 1)), "Invalid spoken token");
        }
        const bool predict = id != Pad && id != TurnEnd && room > 1;
        auto out = verify(id, room, false, predict);
        const int count = out.accepted + 1;
        u.spoken.insert(u.spoken.end(), out.ids, out.ids + count);
        out.write();
        if (condition) {
            if (!predict) e.rms(e.w.x, nullptr, e.model.norm, 1, e.w.h);
            // The speak marker carries no acoustic features.
            const int offset = id == Speak ? 1 : 0;
            if (count == offset) return;
            std::vector<float> hidden(size_t(count - offset) * Width);
            e.q.memcpy(hidden.data(), e.w.h + offset * Width, hidden.size() * sizeof(float)).wait_and_throw();
            std::cout.write(reinterpret_cast<char*>(hidden.data()), hidden.size() * sizeof(float));
        }
    }

    // Leave the most recently predicted action token pending until the
    // following request. This permits cancellation during an argument.
    void action() {
        require(active && units.back().budget > 0, "No tool slot");
        auto& u = units.back();
        if (u.action.empty()) {
            Ids ids;
            if (u.spoken.empty()) {
                require(!u.continuing, "Missing continuation");
                // A silent tool request is cancellable too. Save the cursor
                // before the non-spoken slot, just as for a spoken reply.
                checkpoint(u, true);
                u.spoken.push_back(Listen);
                ids.push_back(Listen);
            }
            const auto prefix = u.prefix();
            ids.insert(ids.end(), prefix.begin(), prefix.end());
            const auto start = std::chrono::steady_clock::now();
            append(ids);
            decision(ids.size(), NoAction, ToolBegin);
            float scores[2];
            e.q.memcpy(scores, e.w.logits + NoAction, sizeof(float));
            e.q.memcpy(scores + 1, e.w.logits + ToolBegin, sizeof(float)).wait_and_throw();
            const int id = scores[1] > scores[0] ? ToolBegin : NoAction;
            u.action.push_back(id);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            std::cout << "ACTION 0 0 " << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()
                      << ' ' << id << '\n';
            return;
        }
        const int left = u.budget - int(u.action.size());
        require(left > 0 && (u.action.back() == ToolBegin || u.action.back() < Special), "Closed action");
        auto out = verify(u.action.back(), left, true, true);
        if (left == 1 + out.accepted && out.next != ToolEnd) out.next = Abort;
        u.action.insert(u.action.end(), out.ids + 1, out.ids + 1 + out.accepted);
        u.action.push_back(out.next);
        std::cout << "ACTION " << out.proposed << ' ' << out.accepted << ' ' << out.us;
        for (int i = 1; i <= out.accepted; ++i) std::cout << ' ' << out.ids[i];
        std::cout << ' ' << out.next << '\n';
    }

    void close() {
        require(active, "No active unit");
        auto& u = units.back();
        if (!u.action.empty()) {
            require(u.action.back() == NoAction || u.action.back() == ToolEnd || u.action.back() == Abort,
                    "Incomplete tool span");
            Ids end{u.action.back()};
            if (u.action.back() == ToolEnd) {
                end.push_back(ActionEnd);
                u.action.push_back(ActionEnd);
            }
            end.insert(end.end(), {248162, 248095});
            append(end);
        } else if (u.spoken.empty()) {
            require(!u.continuing, "Cannot listen during an open turn");
            u.spoken.push_back(Listen);
            Ids end{Listen};
            auto tail = u.tail();
            end.insert(end.end(), tail.begin(), tail.end());
            append(end);
        } else append(u.tail());
        if (speech && u.speaking() && !u.more()) speech->append(TurnEnd);
        if (tools && u.action.size() > 1) tools->append(ToolEnd);
        active = false;
        continuing = u.more();
        std::cout << "CLOSED " << u.number << ' ' << e.position << ' ' << continuing << '\n';
    }

    void cut(int number, int keep) {
        // The client can cancel while the next AUDIO command is rolling
        // the context. Its acknowledged unit may have just expired. In
        // that case all replies still in context are newer than the cut.
        if (number > 0 && !units.empty() && number < units.front().number) {
            for (auto& u : units) u.discard_from(number);
            rebuild();
            continuing = active = false;
            std::cout << "CUT " << serial << ' ' << e.position << " expired\n";
            return;
        }
        auto it = std::find_if(units.begin(), units.end(), [=](const Unit& u) { return u.number == number; });
        if (it == units.end() || keep < 0 || keep > int(std::count_if(it->spoken.begin(), it->spoken.end(),
                                                                     [](int id) { return id < Special; }))) {
            std::cout << "REJECT stale_prefix\n";
            return;
        }
        Unit& u = *it;
        // Close an interrupted slot at the played prefix. Inserting the
        // model's natural turn-end token here teaches it to stop mid-answer.
        u.interrupted = keep || u.continuing;
        Ids final;
        if (keep) {
            final.push_back(Speak);
            final.insert(final.end(), u.spoken.begin() + 1, u.spoken.begin() + 1 + keep);
        } else if (!u.continuing) final.push_back(Listen);
        const int common = int(std::mismatch(final.begin(), final.end(), u.spoken.begin(), u.spoken.end()).first
                                - final.begin());
        const int undo = e.position - (u.next + common);
        int horizon = e.position;
        for (const auto& s : e.state)
            if (s.mixer) horizon = std::min(horizon, s.pos - s.base);
        const auto& snap = saved[number % saved.size()];
        bool valid = snap.number == number;
        if (valid)
            for (int i = 0; i < Layers; ++i) valid &= snap.cursor[i].packed == e.state[i].packed;
        u.spoken = final;
        u.action.clear();
        for (auto k = std::next(it); k != units.end(); ++k) k->discard_from(number);
        const char* path = "rebuild";
        require(undo >= 0, "Invalid rewind position");
        if (undo <= horizon) {
            path = "rewind";
            e.pending = undo;
            e.rewind(undo);
            e.next_rope = u.rope + common;
            append(Ids(final.begin() + common, final.end()));
        } else if (valid) {
            path = "restore";
            checkpoint(u, false);
            append(final);
        } else rebuild();
        if (undo <= horizon || valid) {
            append(u.tail());
            for (auto k = std::next(it); k != units.end(); ++k) input(*k, false);
        }
        for (auto& s : saved)
            if (s.number >= number) s.number = 0;
        if (undo <= horizon || valid) reset_lookup();
        continuing = active = false;
        std::cout << "CUT " << serial << ' ' << e.position << ' ' << path << '\n';
    }

public:
    RealtimeSession(Engine& model, const std::string& path, const std::string& vision)
        : e(model), encoder(e.q, path), storage(e.q), embedding(storage.alloc<float>(Rows * Width)) {
        if (!vision.empty()) {
            camera = std::make_unique<Tower>(&e.q, vision, true);
            picture = storage.alloc<float>(MaxVideo * Width);
        }
        const size_t mixers = std::count_if(e.state, e.state + Layers, [](const State& s) { return s.mixer; });
        for (auto& s : saved) s.data = storage.alloc<uint8_t>(mixers * Mixer);
    }

    void serve() {
        std::cout << "REALTIME " << e.ctx << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream in(line);
            std::string op;
            int a = 0, b = 0, c = 0, d = 0, f = 0, results = 0;
            in >> op;
            if (op == "QUIT") return;
            if (op == "START" && (in >> a >> b >> c)) start(a, b, c != 0);
            else if (op == "AUDIO" && (in >> a >> b >> c >> d >> f >> results)) audio(a, b, c, d, f, results);
            else if (op == "WINDOW" && (in >> a >> b >> c)) step(a, b != 0, c);
            else if (op == "ACTION") action();
            else if (op == "CLOSE") close();
            else if (op == "CUT" && (in >> a >> b)) cut(a, b);
            else throw std::invalid_argument("Unexpected realtime command");
            std::cout.flush();
        }
    }
};

void realtime(Engine& model, const std::string& audio, const std::string& vision) {
    RealtimeSession(model, audio, vision).serve();
}
} // namespace strata::minicpmo
