"""A long prompt read gives way by what a waiting request still has to read, not by how long its prompt is: the next turn
of a long conversation reads a few tokens and must not wait for another client's first read.

    python -m unittest serve.test_give_way_unread -v
"""
import threading
import time
import unittest
from unittest import mock

from serve import test_parallel as tp
from serve.test_admit_order import engine_without_process

CHAT = list(range(1000, 3000))          # a conversation of 2,000 tokens; its next turn adds 20
TURN = CHAT + list(range(20))
OTHER = list(range(5000, 7020))         # another prompt of the same length that no slot holds


class UnreadTokens(unittest.TestCase):
    def setUp(self):
        e = self.e = engine_without_process(3)
        e.slot_held, e.slot_prompt, e.slot_used = [[], list(CHAT), []], [[], [], []], [0.0] * 3
        e.slot_order, e.slot_group, e.slot_groups = [0, 1, 2], [0, 0, 0], 1

    def waits(self, ids, text=True, **attrs):
        """`ids` waits for the control lines (what _take_control puts into wait_lens)."""
        cancel = threading.Event()
        for k, v in attrs.items():
            setattr(cancel, k, v)
        self.e.wait_lens[:] = [[len(ids), 0.0, True, None, cancel, False, list(ids) if text else None]]

    def test_the_next_turn_counts_with_its_new_tokens(self):
        self.waits(TURN)
        self.assertTrue(self.e._shorter_waiting(3000))
        self.assertTrue(self.e._shorter_waiting(40))
        self.assertFalse(self.e._shorter_waiting(39))
        self.assertFalse(any(self.e.slot_busy))

    def test_a_prompt_no_slot_holds_counts_whole(self):
        self.waits(OTHER)
        self.assertFalse(self.e._shorter_waiting(3000))
        self.assertTrue(self.e._shorter_waiting(4040))

    def test_the_slot_is_looked_at_when_the_decision_is_made(self):
        self.waits(TURN)
        self.assertTrue(self.e._shorter_waiting(3000))
        self.e.slot_busy[1] = True                          # another request took it
        self.assertFalse(self.e._shorter_waiting(3000))
        self.e.slot_busy[1] = False
        self.e.slot_held[1] = list(OTHER)                   # ... and overwrote the conversation
        self.assertFalse(self.e._shorter_waiting(3000))
        self.e.slot_held[1] = CHAT[:500] + OTHER            # ... or most of it
        self.assertFalse(self.e._shorter_waiting(3000))

    def test_a_solo_read_that_would_take_the_conversations_slot(self):
        """A solo read that gives way needs a slot for its own part. When that is the slot of the conversation, the
        next turn would be read whole."""
        reader = list(range(9000, 12000))
        self.waits(TURN)
        self.e.slot_busy[2] = True
        self.e.slot_held[0] = list(OTHER)                   # both free slots hold a conversation; the older one is taken
        self.e.slot_used[0], self.e.slot_used[1] = 1.0, 2.0
        self.assertTrue(self.e._shorter_waiting(3000, reader=reader))
        self.e.slot_used[0], self.e.slot_used[1] = 2.0, 1.0
        self.assertFalse(self.e._shorter_waiting(3000, reader=reader))
        self.assertEqual(self.e.slot_busy, [False, False, True])

    def test_requests_that_are_read_whole(self):
        self.waits(TURN, text=False)                        # pictures: equal ids do not mean equal pictures
        self.assertFalse(self.e._shorter_waiting(3000))
        self.waits(TURN)
        self.e.muse_engine = True                           # strata-glimmer does not go on from its own slot
        self.assertFalse(self.e._shorter_waiting(3000))


class GiveWay(tp.FakeEngineCase):
    def ids(self, text):
        """The prompt of a chat request with this text, as the engine gets it."""
        seen = []
        real = self.engine.generate_batched
        with mock.patch.object(self.engine, "generate_batched", lambda ids, *a, **k: seen.append(list(ids)) or real(ids, *a, **k)):
            self.chat(text, max_tokens=2)
        return seen[0]

    def test_the_next_turn_does_not_wait_for_a_first_read(self):
        self.start(3)
        chat, first = "talk " * 500, "long " * 600
        n = [len(self.ids(first)), len(self.ids(chat))]
        self.engine.slot_held[2] = self.ids(chat)[:-40]     # its last turn is in slot 2
        before = len(self.log.read_text().splitlines())
        res = self.race(first, chat)
        self.assertEqual([res[t][0] for t in (first, chat)], ["ok, done."] * 2)
        log = [x.split() for x in self.log.read_text().splitlines()[before:]]
        self.assertEqual(sum(x[0] == "YIELD" for x in log), 1, log)
        starts = [(x[0], int(x[2])) for x in log if x[0] in ("GEN", "BGEN")]
        self.assertEqual([k for k in starts if k[1] in n][:3], [("GEN", n[0]), ("BGEN", n[1]), ("BGEN", n[0])], log)
        self.assertEqual(next(x[1] for x in log if x[0] == "BGEN" and int(x[2]) == n[1]), "2")

    def test_returning_requests_cannot_hold_back_a_first_read_for_good(self):
        """Two clients whose conversations sit in slots come back without a pause while a first read runs: it gives way
        YIELDS_MAX times and is then read to its end."""
        self.start(3)
        first, chats, end = "long " * 600, ["talk " * 500, "chat " * 500], threading.Event()
        served = []
        real = self.engine._slot_prefix
        held = {tuple(self.ids(c)): 2000 for c in chats}
        n, before = len(self.ids(first)), len(self.log.read_text().splitlines())

        def client(text):
            while not end.is_set():
                self.chat(text, max_tokens=4)
                served.append(time.monotonic())
        # (the fake engine forgets a slot at the end of a request: here every slot still holds these two conversations)
        with mock.patch.object(self.engine, "_slot_prefix", lambda b, p, a: held.get(tuple(p), 0) or real(b, p, a)):
            box = {}
            reader = threading.Thread(target=lambda: box.update(r=self.chat(first), at=time.monotonic()))
            reader.start()
            time.sleep(0.1)
            clients = [threading.Thread(target=client, args=(c,)) for c in chats]
            [c.start() for c in clients]
            reader.join(40)
            end.set()
            [c.join(40) for c in clients]
        self.assertEqual(box["r"]["choices"][0]["message"]["content"], "ok, done.")
        log = [x.split() for x in self.log.read_text().splitlines()[before:]]
        self.assertEqual(sum(x[0] == "YIELD" for x in log), self.engine.YIELDS_MAX, log)
        self.assertEqual(sum(x[0] in ("GEN", "BGEN") and int(x[2]) == n for x in log), 1 + self.engine.YIELDS_MAX, log)
        at = [i for i, x in enumerate(log) if x[0] in ("GEN", "BGEN") and int(x[2]) == n]
        print("admissions between the parts of the first read:", [sum(y[0] in ("GEN", "BGEN") for y in log[a + 1:b]) for a, b in zip(at, at[1:])])
        self.assertFalse(any(self.engine.slot_busy))


if __name__ == "__main__":
    unittest.main()
