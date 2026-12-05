"""Real native-protocol scheduler regressions; mock backend checks KV integrity on restore."""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib

ENGINE = sys.argv.pop(1)
PREFIX = list(range(1, 21))
A = PREFIX + [21, 22, 23, 24]
B = PREFIX + [31, 32, 33, 34]


class Engine:
    def __init__(self, no_checkpoint=False, tail_role=None, extra_env=None, dspark=False):
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        if no_checkpoint:
            env["INK_TEST_NO_CHECKPOINT"] = "1"
        if tail_role is not None:
            env["INK_TEST_TAIL_ROLE"] = str(tail_role)
        env.update(extra_env or {})
        if dspark:
            env["INK_TEST_DSPARK"] = "1"
        self.p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=env)
        self.info = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited before READY")
            if line.startswith("INFO "):
                self.info = dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)
            if line.startswith("READY "):
                break

    def request(self, ids, pin=20, slot=None, ckpt=None, images=()):
        self.prefill_progress = []
        cmd = "GEN 3" if slot is None else f"BGEN {slot} 0"
        if pin is not None:
            cmd += f" pin={pin}"
        if ckpt is not None:
            cmd += f" ckpt={ckpt}"
        for im in images:
            cmd += " image=" + im.replace("%", "%25").replace(" ", "%20")
        self.p.stdin.write(cmd + " " + ",".join(map(str, ids)) + "\n")
        self.p.stdin.flush()
        tokens, reuse = [], 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during request")
            if line.startswith("PP "):
                self.prefill_progress.append(int(line.split()[1]))
            if line.startswith("ERR "):
                return line.strip()
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            if line.startswith("DONE "):
                reuse = int(line.split()[-1])
                if slot is None:
                    return tokens, reuse
            if line.startswith("BADM ") and slot is not None:
                return tokens, reuse

    def close(self):
        self.p.stdin.write("QUIT\n")
        self.p.stdin.flush()
        self.p.stdin.close()
        self.p.wait(timeout=10)
        self.p.stdout.close()
        if self.p.returncode:
            raise AssertionError(f"engine exit {self.p.returncode}")


class SharedPrefix(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.addCleanup(self.engine.close)

    def cold(self, ids):
        engine = Engine()
        try:
            return engine.request(ids, pin=None)[0]
        finally:
            engine.close()

    def test_new_conversations_and_repeated_branches_match_cold(self):
        self.assertEqual(self.engine.request(A)[1], 0)
        for prompt in (B, A, B):
            tokens, reuse = self.engine.request(prompt)
            self.assertEqual(reuse, 20)
            self.assertEqual(tokens, self.cold(prompt))

    def test_continuation_prefers_longer_resident_prefix(self):
        tokens, _ = self.engine.request(A)
        followup = A + tokens + [41, 42]
        result, reuse = self.engine.request(followup)
        self.assertGreater(reuse, 20)
        self.assertEqual(result, self.cold(followup))

    def test_prompt_end_checkpoint_survives_shared_checkpoint(self):
        tokens, _ = self.engine.request(A)
        again, reuse = self.engine.request(A)
        self.assertEqual(reuse, len(A) - 1)
        self.assertEqual(tokens, again)

    def test_a_continuation_pass_with_ckpt_0_keeps_the_first_passs_checkpoint(self):
        # the serve layer's thinking-budget wrap-up: pass 2 is the prompt, what pass 1 wrote and a wrap-up; the client's next
        # turn carries the prompt and the reply only (no thinking), so it can only resume from pass 1's prompt-end checkpoint
        self.assertEqual(self.engine.info.get("ckpt_key"), "1")
        first, _ = self.engine.request(A, pin=None)
        cont = A + first + [41, 42, 43, 44, 45, 46, 47, 48]
        _, reuse = self.engine.request(cont, pin=None, ckpt=0)
        self.assertEqual(reuse, len(A) + len(first) - 1)     # (the stream held: the prompt and what it fed, not the last token)
        nxt = A + [51, 52, 53, 54, 55]
        tokens, reuse = self.engine.request(nxt, pin=None)
        self.assertEqual(reuse, len(A) - 1)
        self.assertEqual(tokens, self.cold(nxt))

    def test_without_ckpt_0_the_continuation_pass_replaces_the_checkpoint(self):
        first, _ = self.engine.request(A, pin=None)
        cont = A + first + [41, 42, 43, 44, 45, 46, 47, 48]
        self.engine.request(cont, pin=None)
        nxt = A + [51, 52, 53, 54, 55]
        tokens, reuse = self.engine.request(nxt, pin=None)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(nxt))

    def test_ckpt_0_in_a_batch_slot_keeps_that_slots_checkpoint(self):
        self.engine.request(A, pin=None, slot=1)
        cont = A + [41, 42, 43]
        self.assertEqual(self.engine.request(cont, pin=None, slot=1, ckpt=0)[1], len(A))
        nxt = A + [51, 52, 53, 54, 55]
        self.assertEqual(self.engine.request(nxt, pin=None, slot=1)[1], len(A) - 1)

    def test_changed_instructions_cold_then_reusable(self):
        self.engine.request(A)
        changed = [40] + B[1:]
        tokens, reuse = self.engine.request(changed)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(changed))
        next_prompt = changed[:20] + [39, 38, 37, 36]
        tokens, reuse = self.engine.request(next_prompt)
        self.assertEqual(reuse, 20)
        self.assertEqual(tokens, self.cold(next_prompt))

    def test_shorter_rewind_invalidates_later_checkpoints(self):
        self.engine.request(A)
        shorter = PREFIX[:10] + [45, 46]
        self.assertEqual(self.engine.request(shorter, pin=10)[1], 0)
        self.assertEqual(self.engine.request(B)[1], 0)

    def test_slots_never_restore_each_others_state(self):
        self.assertEqual(self.engine.request(A, slot=0)[1], 0)
        self.assertEqual(self.engine.request(B, slot=1)[1], 0)
        self.assertEqual(self.engine.request(B, slot=0)[1], 20)
        self.assertEqual(self.engine.request(A, slot=1)[1], 20)

    def test_unsupported_checkpoint_falls_back_to_prefill(self):
        engine = Engine(no_checkpoint=True)
        self.addCleanup(engine.close)
        engine.request(A)
        tokens, reuse = engine.request(B)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(B))

    def test_unpinned_branch_does_not_reuse_stale_global_kv(self):
        self.engine.request(A)
        unpinned = PREFIX[:10] + [44] * 15
        self.assertEqual(self.engine.request(unpinned, pin=None)[1], 0)
        tokens, reuse = self.engine.request(B)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(B))

    def test_aligned_checkpoint_preserves_cold_prefill_batches(self):
        ids = list(range(1, 131)) + [31, 32, 33, 34]
        self.engine.request(ids, pin=128)  # two complete 64-token chunks
        pinned_progress = self.engine.prefill_progress
        cold = Engine()
        self.addCleanup(cold.close)
        cold.request(ids, pin=None)
        self.assertEqual(pinned_progress, cold.prefill_progress)

    def test_pin_validation(self):
        for pin in (0, -1, "garbage", "20x", 2147483648, len(A)):
            self.assertTrue(self.engine.request(A, pin=pin).startswith("ERR "), pin)
        self.assertEqual(self.engine.request(A)[1], 0)

    def test_info_reports_shared_prefix_capability(self):
        self.assertEqual(self.engine.info.get("shared_prefix"), "1")
        no_ckpt = Engine(no_checkpoint=True)
        self.addCleanup(no_ckpt.close)
        self.assertEqual(no_ckpt.info.get("shared_prefix"), "0")

    def test_bco_reset_invalidates_shared_checkpoint(self):
        self.assertEqual(self.engine.request(A, slot=0)[1], 0)
        self.engine.p.stdin.write("BCO 0 1,2,3\n")
        self.engine.p.stdin.flush()
        self.assertTrue(self.engine.p.stdout.readline().startswith("BCOK 0 "))
        tokens, reuse = self.engine.request(B)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(B))

    def test_concurrent_slots_warm_and_reuse_independently(self):
        # Admit slot 1 with slot_read=1 so it stays active while slot 0 prefills and saves its checkpoint.
        self.engine.p.stdin.write("BGEN 1 8 slot_read=1 " + ",".join(map(str, B)) + "\n")
        self.engine.p.stdin.flush()
        while not self.engine.p.stdout.readline().startswith("BADM 1 "):
            pass
        self.engine.p.stdin.write("BGEN 0 0 pin=20 " + ",".join(map(str, A)) + "\n")
        self.engine.p.stdin.flush()
        slot0_done, slot1_done = False, False
        while not (slot0_done and slot1_done):
            line = self.engine.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during concurrent batch")
            if line.startswith("BADM 0 "):
                slot0_done = True
            if line.startswith("BDONE 1 "):
                slot1_done = True
        tokens, reuse = self.engine.request(B)
        self.assertEqual(reuse, 20)
        self.assertEqual(tokens, self.cold(B))


class TailLevel(unittest.TestCase):
    """#7241 (--tail-role-token ROLE): the thinking level at the END of the prompt.  A prompt is the conversation HISTORY, then (for a level other
    than the default) a short system turn that starts with the ROLE token, then the model's turn.  With the switch on, the prompt checkpoint is one
    token in front of that turn, so a request that changes only the level reads one token plus the tail; with it off (the default) the checkpoint
    is at the end of the prompt and a changed tail reads everything again.  The tokens never change."""
    ROLE = 5
    HIST = list(range(10, 40))                        # 30 tokens of conversation
    HIST2 = HIST + list(range(40, 46)) + [47, 48]     # the next turn of the same chat
    TAIL_MED = [5, 6, 7, 8]
    TAIL_LOW = [5, 6, 9, 8]

    def chain(self):
        return (("med", self.HIST + self.TAIL_MED), ("low", self.HIST + self.TAIL_LOW), ("default", self.HIST),
                ("med_again", self.HIST + self.TAIL_MED), ("next_med", self.HIST2 + self.TAIL_MED), ("next_default", self.HIST2))

    def run_chain(self, role):
        e = Engine(tail_role=role)
        try:
            return {name: e.request(ids, pin=None) for name, ids in self.chain()}
        finally:
            e.close()

    def test_a_level_switch_reads_only_the_tail_when_the_switch_is_on(self):
        on = self.run_chain(self.ROLE)
        n, n2 = len(self.HIST), len(self.HIST2)
        self.assertEqual(on["med"][1], 0)
        self.assertEqual(on["low"][1], n - 1)             # another level, same conversation: the checkpoint in front of the tail
        self.assertEqual(on["default"][1], n - 1)         # no tail at all
        self.assertEqual(on["med_again"][1], n - 1)
        self.assertEqual(on["next_med"][1], n - 1)        # the chat moved on: its history still starts with the checkpoint's tokens
        self.assertEqual(on["next_default"][1], n2 - 1)   # and the new checkpoint (one token in front of the new tail) serves the next level switch

    def test_without_the_switch_a_changed_tail_reads_everything_again(self):
        off = self.run_chain(None)
        self.assertEqual(off["low"][1], 0)                # 0.2.22 / default: the checkpoint sat at the end of the first prompt

    def test_the_tokens_are_the_same_on_and_off_and_cold(self):
        on, off = self.run_chain(self.ROLE), self.run_chain(None)
        for name, ids in self.chain():
            self.assertEqual(on[name][0], off[name][0], name)
            cold = Engine()                                # a fresh engine reads the whole prompt: the reference
            try:
                self.assertEqual(on[name][0], cold.request(ids, pin=None)[0], name)
            finally:
                cold.close()

    def test_a_system_turn_at_the_start_is_not_a_tail(self):
        head = [5, 6, 7, 8] + list(range(10, 40))         # the head's own level turn, 34 tokens, no tail
        e = Engine(tail_role=self.ROLE)
        try:
            e.request(head, pin=None)
            self.assertEqual(e.request(head + [41], pin=None)[1], len(head) - 1)    # the ordinary end-of-prompt checkpoint
        finally:
            e.close()


class QuitShutdown(unittest.TestCase):
    """QUIT, then stdin closed while the backend is still being torn down: the exit code must be 0 every time.

    The stdin reader is a detached thread sitting in getline().  It used to keep its mutex and queue in the serve loop's frame, so the
    EOF that follows QUIT (the client closes stdin a moment later) reached a destroyed mutex (std::terminate, "Invalid argument") or a
    freed frame (segmentation fault).  And with stdin still open the process did not exit at all (exit() waited for the reader).
    """

    def run_once(self, teardown_ms, close_after_s):
        """close_after_s: None leaves stdin open, 0 closes it at once, else after that many seconds (the backend is torn down meanwhile)."""
        env = dict(os.environ)
        env["INK_TEST_SLOW_TEARDOWN_MS"] = str(teardown_ms)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        while not p.stdout.readline().startswith("READY "):
            pass
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        if close_after_s is not None:
            time.sleep(close_after_s)
            p.stdin.close()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            self.fail("the engine did not exit after QUIT (stdin %s)" % ("open" if close_after_s is None else "closed"))
        err = p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.returncode, 0, f"engine exit {p.returncode}: {err[-300:]}")

    def test_stdin_closed_at_once(self):
        for _ in range(10):
            self.run_once(100, 0)

    def test_stdin_closed_while_the_backend_is_torn_down(self):
        for _ in range(20):
            self.run_once(400, 0.05)

    def test_stdin_left_open(self):
        for _ in range(5):
            self.run_once(50, None)


def write_png(path, w, h, seed):
    raw = b""
    for y in range(h):
        raw += b"\x00" + bytes(((x * 7 + y * 13 + seed * 29) % 256) for x in range(w) for _ in range(3))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def write_vision_folder(d):
    """A Vision folder the serve loop accepts (config.json + one safetensors with the required tensor names); the mock backend reads the pictures."""
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"vision_config": {"hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "native_patch_size": 20,
                                    "spatial_merge_size": 2, "posemb_grid_size": 4, "projection_hidden_dim": 16, "text_hidden_size": 8}}, f)
    names = ["model.visual.backbone.embeddings.patch_embedding.weight", "model.visual.backbone.embeddings.position_embedding",
             "model.visual.backbone.embeddings.class_embedding", "model.visual.backbone.embeddings.cls_position_embedding",
             "model.visual.backbone.ln_pre.weight", "model.visual.proj_in.weight", "model.visual.proj_out.weight"]
    hdr = {n: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]} for i, n in enumerate(names)}
    raw = json.dumps(hdr).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"\x00" * (4 * len(names)))


TEXT = list(range(1, 21))
Q1 = [31, 32, 33, 34, 35]
P1 = TEXT + [60] + Q1                 # one picture (placeholder 60): 6 pad rows after expansion (80 x 120 picture), 31 positions
PIC_ROWS = 6


class PictureReuse(unittest.TestCase):
    """0.2.25 item 2: a chat with pictures reuses its prefix; a different picture behind the same ids never does (SHA-256 of the pixels)."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="inkpic")
        cls.vision = os.path.join(cls.dir, "vision")
        os.mkdir(cls.vision)
        write_vision_folder(cls.vision)
        cls.pic = {}
        for name, seed in (("a", 1), ("b", 2), ("a_again", 1)):
            cls.pic[name] = os.path.join(cls.dir, name + ".png")
            write_png(cls.pic[name], 80, 120, seed)
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def engine(self, **env):
        type(self).n += 1
        e = Engine(extra_env=dict(INK_TEST_VISION=self.vision, INK_TEST_ENCODE_LOG=os.path.join(self.dir, "enc%d.log" % self.n), **env))
        e.log = os.path.join(self.dir, "enc%d.log" % self.n)
        self.addCleanup(e.close)
        return e

    def encodes(self, e):
        return len(open(e.log).read().split("\n")) - 1 if os.path.exists(e.log) else 0

    def cold(self, ids, images):
        e = self.engine()
        return e.request(ids, pin=None, images=images)[0]

    def test_the_same_picture_next_turn_is_reused_and_matches_cold(self):
        e = self.engine()
        t1, r1 = e.request(P1, pin=None, images=[self.pic["a"]])
        self.assertEqual(r1, 0)
        followup = P1 + t1 + [41, 42]
        tokens, reuse = e.request(followup, pin=None, images=[self.pic["a_again"]])    # another file with the same pixels
        self.assertGreaterEqual(reuse, len(TEXT) + PIC_ROWS + len(Q1))
        self.assertEqual(tokens, self.cold(followup, [self.pic["a"]]))
        self.assertEqual(self.encodes(e), 1)                 # the second turn's picture came from the cache

    def test_another_picture_behind_the_same_ids_is_never_reused(self):
        e = self.engine()
        ta, _ = e.request(P1, pin=None, images=[self.pic["a"]])
        tb, reuse = e.request(P1, pin=None, images=[self.pic["b"]])
        self.assertEqual(reuse, 0)
        self.assertEqual(tb, self.cold(P1, [self.pic["b"]]))
        self.assertNotEqual(ta, tb)
        # and back to the first picture: the slot now holds picture b
        ta2, reuse = e.request(P1, pin=None, images=[self.pic["a"]])
        self.assertEqual(reuse, 0)
        self.assertEqual(ta2, ta)

    def test_the_prompt_end_checkpoint_serves_a_picture_prompt(self):
        e = self.engine()
        e.request(P1, pin=None, images=[self.pic["a"]])
        changed = P1 + [51, 52, 53]                          # the client's next turn does not carry what the model wrote
        tokens, reuse = e.request(changed, pin=None, images=[self.pic["a"]])
        self.assertEqual(reuse, len(TEXT) + PIC_ROWS + len(Q1) - 1)
        self.assertEqual(tokens, self.cold(changed, [self.pic["a"]]))
        # the same ids with the other picture: the checkpoint must not be restored
        tokens, reuse = e.request(changed, pin=None, images=[self.pic["b"]])
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(changed, [self.pic["b"]]))

    def test_two_pictures_the_second_one_changed(self):
        ids = TEXT + [60, 36, 37, 60] + Q1
        e = self.engine()
        e.request(ids, pin=None, images=[self.pic["a"], self.pic["b"]])
        tokens, reuse = e.request(ids, pin=None, images=[self.pic["a"], self.pic["a"]])
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(ids, [self.pic["a"], self.pic["a"]]))

    def test_a_text_turn_after_a_picture_turn_reads_cold(self):
        e = self.engine()
        t1, _ = e.request(P1, pin=None, images=[self.pic["a"]])
        text_only = TEXT + [31, 32, 33]
        tokens, reuse = e.request(text_only, pin=None)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(text_only, []))

    def test_off_switch_reads_the_whole_prompt_every_turn(self):
        on = self.engine()
        t1, _ = on.request(P1, pin=None, images=[self.pic["a"]])
        followup = P1 + t1 + [41, 42]
        tokens_on, _ = on.request(followup, pin=None, images=[self.pic["a"]])
        off = self.engine(STRATA_INK_PIC_REUSE="0")
        t1_off, r1 = off.request(P1, pin=None, images=[self.pic["a"]])
        tokens_off, reuse = off.request(followup, pin=None, images=[self.pic["a"]])
        self.assertEqual((t1_off, r1, reuse), (t1, 0, 0))
        self.assertEqual(tokens_off, tokens_on)               # greedy tokens identical, reuse on or off
        self.assertEqual(self.encodes(off), 2)                # no picture cache either

    def test_the_picture_cache_cap_keeps_nothing_at_zero_but_the_prefix_is_still_reused(self):
        e = self.engine(STRATA_INK_PIC_CACHE_MB="0")
        t1, _ = e.request(P1, pin=None, images=[self.pic["a"]])
        _, reuse = e.request(P1 + t1 + [41, 42], pin=None, images=[self.pic["a"]])
        self.assertGreaterEqual(reuse, len(TEXT) + PIC_ROWS + len(Q1))
        self.assertEqual(self.encodes(e), 2)

    def test_a_parked_picture_conversation_comes_back_for_the_same_picture_only(self):   # #7620 + item 2
        e = self.engine(INK_TEST_SLOT_CACHE_MIB="64")
        e.request(P1, pin=None, images=[self.pic["a"]])
        e.request(TEXT + [90, 91, 92, 93, 94, 95, 96, 97, 98], pin=None)          # a helper request takes the slot: the picture conversation is parked
        follow = P1 + [51, 52, 53]
        tokens, reuse = e.request(follow, pin=None, images=[self.pic["a_again"]])
        self.assertEqual(reuse, len(TEXT) + PIC_ROWS + len(Q1) - 1)               # the prompt-end checkpoint came back from the park
        self.assertEqual(tokens, self.cold(follow, [self.pic["a"]]))

    def test_the_same_ids_with_another_picture_do_not_get_the_parked_conversation(self):
        e = self.engine(INK_TEST_SLOT_CACHE_MIB="64")
        e.request(P1, pin=None, images=[self.pic["a"]])
        e.request(TEXT + [90, 91, 92, 93, 94, 95, 96, 97, 98], pin=None)
        follow = P1 + [51, 52, 53]
        tokens, reuse = e.request(follow, pin=None, images=[self.pic["b"]])
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(follow, [self.pic["b"]]))


CHAT = list(range(100, 140))                 # a conversation (40 tokens; its prompt-end checkpoint covers the first 39)
HELPER = list(range(500, 520))               # a title request: another prompt, 20 tokens
OTHER = list(range(700, 730))


class ParkedConversations(unittest.TestCase):
    """#7620 (--slot-cache-mib): a request that continues nothing of the slot's conversation used to wipe it; with a budget the conversation is parked in
    host RAM first and comes back when a later prompt starts with it. The mock backend keeps its global K/V as tokens and refuses a restore over K/V that
    is not the checkpoint's, so a wrong put-back cannot pass: every reused answer is compared with a cold run."""

    def engine(self, **env):
        e = Engine(extra_env={"INK_TEST_SLOT_CACHE_MIB": "64", **env})
        self.addCleanup(e.close)
        return e

    def cold(self, ids):
        e = Engine()
        try:
            return e.request(ids, pin=None)[0]
        finally:
            e.close()

    def test_without_a_budget_the_helper_request_wipes_the_conversation(self):
        e = Engine()
        self.addCleanup(e.close)
        self.assertEqual(e.info.get("slot_cache_mib"), "0")
        e.request(CHAT, pin=None)
        e.request(HELPER, pin=None)
        _, reuse = e.request(CHAT + [201, 202, 203], pin=None)
        self.assertEqual(reuse, 0)

    def test_a_parked_conversation_comes_back_after_a_helper_request_and_answers_as_cold(self):
        e = self.engine()
        self.assertEqual(e.info.get("slot_cache_mib"), "64")
        self.assertEqual(e.request(CHAT, pin=None)[1], 0)
        self.assertEqual(e.request(HELPER, pin=None)[1], 0)
        follow = CHAT + [201, 202, 203]
        tokens, reuse = e.request(follow, pin=None)
        self.assertEqual(reuse, len(CHAT) - 1, "the chat's prompt-end checkpoint came back")
        self.assertEqual(tokens, self.cold(follow))

    def test_two_conversations_change_places_each_time_and_both_answer_as_cold(self):
        e = self.engine()
        e.request(CHAT, pin=None)
        e.request(HELPER, pin=None)
        a = CHAT + [201, 202]
        self.assertEqual(e.request(a, pin=None)[1], len(CHAT) - 1)
        b = HELPER + [301, 302]
        tokens, reuse = e.request(b, pin=None)
        self.assertEqual(reuse, len(HELPER) - 1, "the helper's conversation was parked when the chat came back")
        self.assertEqual(tokens, self.cold(b))
        a2 = a + [211, 212]
        tokens, reuse = e.request(a2, pin=None)
        self.assertGreaterEqual(reuse, len(CHAT) - 1)
        self.assertEqual(tokens, self.cold(a2))

    def test_a_normal_follow_up_parks_nothing(self):
        e = self.engine()
        first, _ = e.request(CHAT, pin=None)
        follow = CHAT + first + [201, 202]
        tokens, reuse = e.request(follow, pin=None)
        self.assertGreater(reuse, len(CHAT) - 1, "the held stream continued: no checkpoint or parked state was needed")
        self.assertEqual(tokens, self.cold(follow))

    def test_the_least_recently_used_conversation_goes_when_the_budget_is_full(self):
        # room for one toy state beside a small one: the 40-token chat is 376 bytes, the 20-token helper 216, the budget 500
        for newest_first in (False, True):
            e = Engine(extra_env={"INK_TEST_SLOT_CACHE_BYTES": "500"})
            self.addCleanup(e.close)
            e.request(CHAT, pin=None)
            e.request(HELPER, pin=None)                                       # the chat is parked (376 of 500 bytes)
            e.request(OTHER, pin=None)                                        # the helper is parked: 376 + 216 does not fit, the chat (the oldest) goes
            if newest_first:
                self.assertEqual(e.request(HELPER + [301], pin=None)[1], len(HELPER) - 1, "the newer parked state is still there")
            else:
                self.assertEqual(e.request(CHAT + [201], pin=None)[1], 0, "the oldest was dropped for the budget: read again")

    def test_a_state_that_cannot_be_put_back_is_read_again_and_answers_as_cold(self):
        e = self.engine(INK_TEST_UNPARK_FAILS="1")
        e.request(CHAT, pin=None)
        e.request(HELPER, pin=None)
        follow = CHAT + [201, 202, 203]
        tokens, reuse = e.request(follow, pin=None)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(follow))

    def test_a_load_that_cannot_park_does_not_announce_a_budget(self):
        # a layer split over two cards (or a backend without the hooks) cannot park: INFO must say 0, so the host does not ask for a title that would wipe the chat
        e = self.engine(INK_TEST_NO_PARK="1")
        self.assertEqual(e.info.get("slot_cache_mib"), "0")

    def test_a_backend_that_cannot_park_behaves_as_before(self):
        e = self.engine(INK_TEST_NO_PARK="1")
        e.request(CHAT, pin=None)
        e.request(HELPER, pin=None)
        self.assertEqual(e.request(CHAT + [201, 202, 203], pin=None)[1], 0)


class ConversationCacheOnDisk(unittest.TestCase):
    """0.2.25 item 1 (--conversation-cache-dir): a conversation written to a file when it is parked or when the engine stops, read back by the first request that continues it, also after
    a restart. Every reused answer is compared with a cold run; the mock refuses a restore over K/V that is not the checkpoint's."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="inkdisk")
        cls.vision = os.path.join(cls.root, "vision")
        os.mkdir(cls.vision)
        write_vision_folder(cls.vision)
        cls.pic = {}
        for name, seed in (("a", 1), ("b", 2), ("a_again", 1)):
            cls.pic[name] = os.path.join(cls.root, name + ".png")
            write_png(cls.pic[name], 80, 120, seed)
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def newdir(self):
        type(self).n += 1
        d = os.path.join(self.root, "cache%d" % self.n)
        return d

    def eng(self, d, vision=False, **env):
        e = dict(INK_TEST_CONV_DIR=d, **env)
        if vision:
            e["INK_TEST_VISION"] = self.vision
        return Engine(extra_env=e)

    def files(self, d):
        return sorted(f for f in os.listdir(d) if f.startswith("conv-") and f.endswith(".inc")) if os.path.isdir(d) else []

    def cold(self, ids, images=(), vision=False):
        e = Engine(extra_env=dict(INK_TEST_VISION=self.vision) if vision else None)
        try:
            return e.request(ids, pin=None, images=images)[0]
        finally:
            e.close()

    def run_first(self, d, ids, vision=False, images=(), **env):
        e = self.eng(d, vision, **env)
        try:
            return e.request(ids, pin=None, images=images)
        finally:
            e.close()

    def test_after_a_restart_the_first_turn_reads_the_conversation_back_and_answers_as_cold(self):
        d = self.newdir()
        self.run_first(d, CHAT)
        self.assertEqual(len(self.files(d)), 1, "the engine wrote the conversation when it stopped")
        e = self.eng(d)
        self.addCleanup(e.close)
        follow = CHAT + [201, 202, 203]
        tokens, reuse = e.request(follow, pin=None)
        self.assertEqual(reuse, len(CHAT) - 1)
        self.assertEqual(tokens, self.cold(follow))

    def test_without_the_folder_a_restart_reads_everything_again(self):
        e = Engine()
        e.request(CHAT, pin=None)
        e.close()
        e = Engine()
        self.addCleanup(e.close)
        self.assertEqual(e.request(CHAT + [201, 202, 203], pin=None)[1], 0)

    def test_a_request_that_overwrites_the_slot_writes_the_conversation_and_it_comes_back_without_a_restart(self):
        d = self.newdir()
        e = self.eng(d)
        self.addCleanup(e.close)
        e.request(CHAT, pin=None)
        e.request(HELPER, pin=None)                                   # takes the slot: no slot cache, so the conversation goes to a file only
        self.assertEqual(len(self.files(d)), 1)
        follow = CHAT + [201, 202, 203]
        tokens, reuse = e.request(follow, pin=None)
        self.assertEqual(reuse, len(CHAT) - 1)
        self.assertEqual(tokens, self.cold(follow))

    def test_with_a_ram_park_cache_a_park_writes_no_file_while_the_engine_runs(self):
        # REPROC's e2e: a file per title or summary request cost 0.5 s and 770 MiB. The RAM park is enough while the engine runs; files are written when the engine stops.
        d = self.newdir()
        e = self.eng(d, INK_TEST_SLOT_CACHE_MIB="64")
        e.request(CHAT, pin=None)
        e.request(HELPER, pin=None)                                   # the chat is parked in RAM
        self.assertEqual(self.files(d), [], "no file at a park")
        follow = CHAT + [201, 202, 203]
        tokens, reuse = e.request(follow, pin=None)                   # and comes back from RAM
        self.assertEqual(reuse, len(CHAT) - 1)
        self.assertEqual(tokens, self.cold(follow))
        self.assertEqual(self.files(d), [], "still none: the helper's conversation was parked in RAM too")
        e.close()
        self.assertEqual(len(self.files(d)), 2, "when the engine stops the chat (in its slot) and the helper (in RAM) are written")
        e2 = self.eng(d, INK_TEST_SLOT_CACHE_MIB="64")
        self.addCleanup(e2.close)
        self.assertEqual(e2.request(HELPER + [301, 302], pin=None)[1], len(HELPER) - 1, "after a restart the helper's file is read back")

    def test_a_conversation_dropped_from_the_ram_park_cache_is_written(self):
        d = self.newdir()
        e = self.eng(d, INK_TEST_SLOT_CACHE_BYTES="800")              # the chat's toy state is 688 bytes, the helper's 368: room for one of them, not for both
        self.addCleanup(e.close)
        e.request(CHAT, pin=None)
        e.request(HELPER, pin=None)                                   # the chat is parked (688 of 800 bytes): no file
        self.assertEqual(self.files(d), [])
        e.request(OTHER, pin=None)                                    # the helper is parked, the chat (oldest) does not fit beside it and goes: it is written now
        self.assertEqual(len(self.files(d)), 1)
        follow = CHAT + [201]
        tokens, reuse = e.request(follow, pin=None)
        self.assertEqual(reuse, len(CHAT) - 1, "read back from the file, not read again")
        self.assertEqual(tokens, self.cold(follow))

    def test_only_the_newest_file_of_a_chat_stays(self):
        # REPROC's e2e left 3 files (2.3 GB) for one chat: a longer turn of the same chat removes the shorter files at once
        d = self.newdir()
        e = self.eng(d)
        self.addCleanup(e.close)
        e.request(CHAT, pin=None)
        e.request(HELPER, pin=None)                                   # no RAM park cache: the chat's first turn is written when its slot is overwritten
        self.assertEqual(len(self.files(d)), 1)
        first = self.files(d)
        turn2 = CHAT + [201, 202, 203]
        self.assertEqual(e.request(turn2, pin=None)[1], len(CHAT) - 1)   # read back from that file (the helper's conversation, which it overwrote, is written: 2 files)
        self.assertEqual(len(self.files(d)), 2)
        e.request(HELPER + [9], pin=None)                             # the slot is overwritten again: turn 2 is written, turn 1's file goes at once
        files = self.files(d)
        self.assertEqual(len(files), 2, "the helper's file and ONE file for the chat (three without the rule)")
        self.assertNotIn(first[0], files, "the chat's first turn is gone, the newer turn took its place")
        turn3 = turn2 + [211, 212]
        tokens, reuse = e.request(turn3, pin=None)
        self.assertEqual(reuse, len(turn2) - 1, "the newest file serves the next turn")
        self.assertEqual(tokens, self.cold(turn3))

    def test_a_different_chat_does_not_remove_another_chats_file(self):
        d = self.newdir()
        e = self.eng(d)
        self.addCleanup(e.close)
        e.request(CHAT, pin=None)
        e.request(OTHER, pin=None)                                    # CHAT written
        e.request(HELPER, pin=None)                                   # OTHER written
        self.assertEqual(len(self.files(d)), 2)

    def test_a_file_of_another_identity_is_ignored_and_removed(self):
        d = self.newdir()
        self.run_first(d, CHAT)
        self.assertEqual(len(self.files(d)), 1)
        e = self.eng(d, INK_TEST_IDENTITY="v2")
        self.addCleanup(e.close)
        follow = CHAT + [201, 202, 203]
        tokens, reuse = e.request(follow, pin=None)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(follow))
        self.assertEqual(self.files(d), [], "the old file was removed at start-up")

    def test_a_damaged_file_is_ignored_and_the_turn_reads_cold(self):
        d = self.newdir()
        self.run_first(d, CHAT)
        p = os.path.join(d, self.files(d)[0])
        with open(p, "r+b") as f:
            f.seek(os.path.getsize(p) - 5)
            b = f.read(1)
            f.seek(os.path.getsize(p) - 5)
            f.write(bytes([b[0] ^ 0x5A]))
        e = self.eng(d)
        self.addCleanup(e.close)
        follow = CHAT + [201, 202, 203]
        tokens, reuse = e.request(follow, pin=None)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(follow))
        self.assertEqual(self.files(d), [], "the damaged file was removed")

    def test_a_conversation_larger_than_the_cap_is_not_written_and_nothing_breaks(self):
        d = self.newdir()
        self.run_first(d, CHAT, INK_TEST_CONV_BYTES="300")
        self.assertEqual(self.files(d), [])
        e = self.eng(d)
        self.addCleanup(e.close)
        self.assertEqual(e.request(CHAT + [201, 202, 203], pin=None)[1], 0)

    def test_a_backend_that_cannot_export_writes_and_reads_nothing(self):
        for env in ({"INK_TEST_NO_IDENTITY": "1"}, {"INK_TEST_NO_SERIALIZE": "1"}):
            d = self.newdir()
            tokens, _ = self.run_first(d, CHAT, **env)
            self.assertEqual(self.files(d), [], env)
            e = self.eng(d, **env)
            self.addCleanup(e.close)
            follow = CHAT + [201, 202, 203]
            t2, reuse = e.request(follow, pin=None)
            self.assertEqual(reuse, 0, env)
            self.assertEqual(t2, self.cold(follow), env)

    def test_a_picture_conversation_comes_back_after_a_restart_for_the_same_picture_only(self):
        d = self.newdir()
        self.run_first(d, P1, vision=True, images=[self.pic["a"]])
        self.assertEqual(len(self.files(d)), 1)
        follow = P1 + [51, 52, 53]
        e = self.eng(d, vision=True)
        self.addCleanup(e.close)
        tokens, reuse = e.request(follow, pin=None, images=[self.pic["a_again"]])     # another file, the same pixels
        self.assertEqual(reuse, len(TEXT) + PIC_ROWS + len(Q1) - 1)
        self.assertEqual(tokens, self.cold(follow, [self.pic["a"]], vision=True))
        e2 = self.eng(d, vision=True)
        self.addCleanup(e2.close)
        tokens, reuse = e2.request(follow, pin=None, images=[self.pic["b"]])          # the same ids behind another picture
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(follow, [self.pic["b"]], vision=True))
class Logprobs(unittest.TestCase):
    """Rollout logprobs on GENERATE (logprobs=1) for RL training (GRPO/GSPO).

    MockBackend logits are deterministic: after feeding token x the recurrent state is
    r = r*131 + x (mod 2^64), the logit row is -10 everywhere except +10 at index
    1 + r % 62 (vocab 64, eos 63). The test recomputes the exact truncated softmax the
    sampler uses (normalize over K, then z over the top-p/min-p keep prefix) per step and
    compares the emitted T-line logprob within 1e-5 — the gate asserts the 4th field EXISTS
    and matches, not merely that the engine does not crash."""

    IDS = list(range(10, 30))

    @staticmethod
    def ref_logprobs(ids, toks, temp, top_k, top_p=1.0, min_p=0.0):
        """Reference recompute of the serve sampler's per-step logprob for the emitted tokens."""
        import math
        MASK = (1 << 64) - 1
        # replay the whole feed sequence: prompt first, then each emitted token in turn
        r = 0
        for x in ids:
            r = (r * 131 + x) & MASK
        out = []
        for step, emitted in enumerate(toks):
            hot = 1 + r % 62
            tv = sorted((-10.0 if i != hot else 10.0 for i in range(64)), reverse=True)
            K = min(max(1, top_k), min(64, 128))
            tv = tv[:K]
            t = temp if temp > 0 else 1.0   # greedy lp uses temperature 1 (see ink_serve.h)
            mx = tv[0]
            p = [math.exp((v - mx) / t) for v in tv]
            ssum = sum(p)
            p = [x / ssum for x in p]
            keep = K
            if min_p > 0.0:
                thr = min_p * p[0]
                keep = 1
                while keep < K and p[keep] >= thr:
                    keep += 1
            if top_p < 1.0:
                c, k2 = 0.0, 0
                while k2 < keep:
                    c += p[k2]
                    k2 += 1
                    if c >= top_p:
                        break
                keep = max(1, k2)
            z = sum(p[:keep])
            lp_emitted = math.exp(((-10.0 if emitted != hot else 10.0) - mx) / t) / ssum
            out.append(math.log(lp_emitted / z))
            if step + 1 < len(toks):
                r = (r * 131 + emitted) & MASK
        return out

    def _generate(self, e, rid, n, kv, ids):
        """One GENERATE request; returns (trows, done_line) where trows are raw 'T rid tok[ lp]' lines."""
        e.p.stdin.write(f"GENERATE {rid} {n} {kv} " + ",".join(map(str, ids)) + "\n")
        e.p.stdin.flush()
        trows, done = [], None
        end = time.monotonic() + 15
        while time.monotonic() < end:
            line = e.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during GENERATE")
            if line.startswith(f"T {rid} "):
                trows.append(line.strip())
            if line.startswith(f"DONE {rid} "):
                done = line.strip()
                break
            if line.startswith("ERR "):
                raise AssertionError(line)
        self.assertIsNotNone(done, f"GENERATE {rid} never finished")
        return trows, done

    def test_logprobs_zero_keeps_t_lines_at_three_fields(self):
        """Default (and explicit logprobs=0): T rows stay byte-shaped 'T rid tok' — the backward-compat contract."""
        e = Engine()
        try:
            for kv in ("", "logprobs=0"):
                trows, _ = self._generate(e, "r0", 6, kv, self.IDS)
                self.assertEqual(len(trows), 6)
                for row in trows:
                    self.assertEqual(len(row.split()), 3, row)
        finally:
            e.close()

    def test_greedy_logprobs_match_reference(self):
        e = Engine()
        try:
            trows, _ = self._generate(e, "rg", 8, "logprobs=1", self.IDS)
            self.assertEqual(len(trows), 8)
            for row in trows:
                self.assertEqual(len(row.split()), 4, row)
            toks = [int(row.split()[2]) for row in trows]
            lps = [float(row.split()[3]) for row in trows]
            ref = self.ref_logprobs(self.IDS, toks, temp=0.0, top_k=64)
            for lp, want in zip(lps, ref):
                self.assertAlmostEqual(lp, want, delta=1e-5)
            # greedy picks the hot token: its truncated mass is 1 in this mock, so lp is ~0 and never positive
            for lp in lps:
                self.assertLessEqual(lp, 0.0)
                self.assertGreater(lp, -1e-3)
        finally:
            e.close()

    def test_sampled_logprobs_match_reference(self):
        e = Engine()
        try:
            # temp 20.0 on the ±10 mock logits: cold mass per step is 63*e^-1/(1+63*e^-1) ≈ 0.3,
            # so the seeded stream genuinely visits both the hot and the cold probability tier.
            # seed 1 is pinned because this deterministic stream produces the full 20 tokens
            # (no eos draw) AND visits both probability tiers.
            trows, _ = self._generate(e, "rs", 20, "logprobs=1 temperature=20.0 seed=1", self.IDS)
            self.assertEqual(len(trows), 20)
            for row in trows:
                self.assertEqual(len(row.split()), 4, row)
            toks = [int(row.split()[2]) for row in trows]
            lps = [float(row.split()[3]) for row in trows]
            ref = self.ref_logprobs(self.IDS, toks, temp=20.0, top_k=64)
            for lp, want in zip(lps, ref):
                self.assertAlmostEqual(lp, want, delta=1e-5)
            # the two tiers differ by exactly 1.0: the stream must show both, not dead data
            spread = max(lps) - min(lps)
            self.assertGreaterEqual(spread, 0.9, "logprobs never moved — dead data?")
        finally:
            e.close()

    def test_sampled_logprobs_top_p_truncation_matches_reference(self):
        """Truncation is part of the distribution: top_p=0.9 on this mock keeps only the hot token."""
        e = Engine()
        try:
            trows, _ = self._generate(e, "rt", 8, "logprobs=1 temperature=2.0 seed=7 top_p=0.9", self.IDS)
            self.assertEqual(len(trows), 8)
            toks = [int(row.split()[2]) for row in trows]
            lps = [float(row.split()[3]) for row in trows]
            ref = self.ref_logprobs(self.IDS, toks, temp=2.0, top_k=64, top_p=0.9)
            for lp, want in zip(lps, ref):
                self.assertAlmostEqual(lp, want, delta=1e-5)
        finally:
            e.close()

    def test_draft_and_logprobs_are_mutually_exclusive(self):
        """draft-on engine + logprobs=1: the request still runs but logprobs degrade to off,
        announced once on an INFO line — no crash, T rows stay 3 fields."""
        e = Engine(dspark=True)
        try:
            self.assertEqual(e.info.get("drafting"), "dspark", "draft engine expected for the mutex test")
            trows, _ = self._generate(e, "rd", 6, "logprobs=1", self.IDS)
            self.assertEqual(len(trows), 6)
            for row in trows:
                self.assertEqual(len(row.split()), 3, row)
        finally:
            e.close()


if __name__ == "__main__":
    unittest.main()
