"""0.2.25: the Monitor's Conversation cache card reads strata-inkling's own park / put-back / disk lines (ink_serve.h), and says it is on when the engine keeps conversations
(--slot-cache-mib: INFO slot_cache_mib; the disk layer: its "conversation cache on" line)."""
import tempfile
import unittest
from pathlib import Path

from serve.server import ConvCacheLog
from serve.server_parts.engines import conversation_cache_view

PARK = "[ink-serve] slot 0: conversation of 42000 tokens parked in host RAM (710 MiB; 1 parked, 710 of 4096 MiB)\n"
BACK = "[ink-serve] slot 0: parked conversation of 42000 tokens put back (0 parked, 0 MiB)\n"
DROP = "[ink-serve] parked conversation of 9000 tokens dropped (the budget is full)\n"
NOFIT = "[ink-serve] a conversation of 90000 tokens (1500 MiB) does not fit the 1024 MiB slot cache: not parked\n"
DISK_ON = "[ink-serve] conversation cache on: /x/conv, 0 conversation file(s), 0 of 8192 MiB (0 of another build / damaged removed)\n"
WRITE = "[ink-serve] slot 0: conversation of 42000 tokens written to the conversation cache (710 MiB, 0.50 s; 1 file(s), 710 of 8192 MiB)\n"
READ = "[ink-serve] slot 0: conversation of 42000 tokens read from the conversation cache (710 MiB, 0.40 s)\n"


def poll(*lines):
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "engine.log"
        log.write_text("".join(lines), encoding="utf-8")
        return ConvCacheLog().poll(str(log), 0)


class InklingCard(unittest.TestCase):
    def test_a_park_and_a_put_back_count_and_move_the_bytes(self):
        st = poll(PARK)
        self.assertEqual((st["parked"], st["parks"], st["restores"], st["last_event"], st["last_tokens"]), (1, 1, 0, "parked", 42000))
        self.assertEqual(st["bytes"], 710 * 1048576)
        st = poll(PARK, BACK)
        self.assertEqual((st["parked"], st["parks"], st["restores"], st["last_event"], st["bytes"]), (0, 1, 1, "restored", 0))

    def test_a_dropped_conversation_is_an_eviction_and_one_that_does_not_fit_is_refused(self):
        st = poll(PARK, DROP, NOFIT)
        self.assertEqual(st["evictions"], 1)
        self.assertEqual(st["refused"], {"budget": 1})

    def test_the_disk_layer_counts_writes_and_reads_and_a_park_is_not_counted_twice(self):
        st = poll(DISK_ON, WRITE, PARK)
        self.assertTrue(st["disk_on"])
        self.assertEqual((st["parks"], st["disk_writes"], st["disk_files"]), (1, 1, 1))
        st = poll(DISK_ON, WRITE, PARK, WRITE, PARK, READ)
        self.assertEqual((st["parks"], st["disk_writes"], st["disk_reads"], st["restores"], st["last_event"]), (2, 2, 1, 1, "restored from disk"))

    def test_disk_only_a_write_is_the_park(self):
        st = poll(DISK_ON, WRITE, WRITE, READ)
        self.assertEqual((st["parks"], st["restores"], st["parked"]), (2, 1, 0))

    def test_the_card_is_on_with_a_slot_cache_or_the_disk_layer_and_off_without(self):
        none = conversation_cache_view({}, [], {}, poll())
        self.assertFalse(none["enabled"])
        ram = conversation_cache_view({"slot_cache_mib": "4096"}, [], {}, poll(PARK))
        self.assertTrue(ram["enabled"])
        self.assertEqual((ram["budget_mib"], ram["parks"]), (4096, 1))
        self.assertFalse(conversation_cache_view({"slot_cache_mib": 0}, [], {}, poll())["enabled"])      # a load that cannot park announces 0
        disk = conversation_cache_view({"slot_cache_mib": 0}, [], {}, poll(DISK_ON))
        self.assertTrue(disk["enabled"])
        self.assertTrue(disk["disk_on"])

    def test_the_strata_engines_own_budget_still_wins(self):
        view = conversation_cache_view({"conversation_cache_mib": 8192, "slot_cache_mib": 64}, [], {}, poll())
        self.assertEqual(view["budget_mib"], 8192)


class DS4Card(unittest.TestCase):
    READY = ("ds4 slots: metrics ready 0 ram=0/2 bytes=0 disk=1 disk_bytes=1048576/4294967296 "
             "parks=0 restores=0 evictions=0 writes=0 reads=0\n")
    PARK = ("ds4 slots: metrics parked 4096 ram=2/2 bytes=1234567 disk=1 disk_bytes=2097152/4294967296 "
            "parks=3 restores=0 evictions=1 writes=1 reads=0\n")
    BACK = ("ds4 slots: metrics restored 2048 ram=2/2 bytes=1234567 disk=1 disk_bytes=2097152/4294967296 "
            "parks=3 restores=1 evictions=1 writes=1 reads=1\n")

    def test_folder_budget_is_not_a_ram_budget(self):
        view = conversation_cache_view({}, [], {}, poll(self.READY))
        self.assertTrue(view["enabled"] and view["disk_on"])
        self.assertIsNone(view["budget_mib"])
        self.assertEqual((view["slots"], view["disk_files"], view["disk_mib"], view["disk_cap_mib"]), (2, 1, 1, 4096))

    def test_restore_keeps_slot_and_snapshots_are_absolute(self):
        st = poll(self.PARK, self.BACK, self.BACK, "ds4 slots: metrics parked 99 invalid\n")
        self.assertEqual((st["parked"], st["bytes"], st["disk_mib"]), (2, 1234567, 2))
        self.assertEqual((st["parks"], st["restores"], st["evictions"]), (3, 1, 1))
        self.assertEqual((st["disk_writes"], st["disk_reads"]), (1, 1))
        self.assertEqual((st["last_event"], st["last_tokens"]), ("restored", 2048))

    def test_new_engine_resets_slots(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text(self.PARK, encoding="utf-8")
            cache = ConvCacheLog()
            self.assertEqual(cache.poll(str(log), 0)["parks"], 3)
            st = cache.poll(str(log), log.stat().st_size)
            self.assertEqual(st["parks"], 0)
            self.assertFalse(conversation_cache_view({}, [], {}, st)["enabled"])

    def test_latest_snapshot_survives_a_read_that_skips_older_log_data(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            unrelated = ("[strata] unrelated log line\n" * ((ConvCacheLog.READ_MAX // 28) + 100))
            log.write_text(self.READY + self.PARK + unrelated, encoding="utf-8")
            cache = ConvCacheLog()
            for _ in range(2):
                st = cache.poll(str(log), 0)
                self.assertEqual((st["parked"], st["bytes"], st["disk_files"], st["parks"]), (2, 1234567, 1, 3))
                view = conversation_cache_view({}, [], {}, st)
                self.assertTrue(view["enabled"])
                self.assertEqual((view["slots"], view["disk_mib"], view["disk_cap_mib"]), (2, 2, 4096))


class NemochonkCard(unittest.TestCase):
    """#10571: ConvCacheLog parses [ncx] serve/conv-cache lines and conversation_cache_view reports them."""
    ON = "[ncx] serve: host-RAM conversation cache ON (16384 MiB, 20 slots, min 1024 tokens)\n"
    PARK = "[ncx] conv-cache: parked 90615 tokens (12 ckpts, 1214.5 MiB) in 723.9 ms; slots=5/20 used=9878.7/16384 MiB evictions=2\n"
    RESTORE = "[ncx] conv-cache: restored 112801 tokens (1128.7 MiB H2D) in 165.8 ms\n"

    def test_ncx_on_park_and_restore_populate_metrics_view(self):
        st = poll(self.ON, self.PARK, self.RESTORE)
        self.assertEqual((st["parked"], st["parks"], st["restores"], st["evictions"]), (5, 1, 1, 2))
        self.assertEqual(st["bytes"], int(round(9878.7 * 1048576)))
        self.assertEqual((st["last_event"], st["last_tokens"]), ("restored", 112801))
        view = conversation_cache_view({}, [], {}, st)
        self.assertTrue(view["enabled"])
        self.assertEqual((view["budget_mib"], view["slots"]), (16384, 20))
        self.assertEqual((view["parked"], view["parks"], view["restores"], view["evictions"]), (5, 1, 1, 2))
        self.assertNotIn("_log_budget_mib", view)
        self.assertNotIn("_log_slots", view)
        # Engine INFO fields still take precedence when present.
        view_info = conversation_cache_view({"conversation_cache_mib": 32768, "conversation_cache_slots": 40}, [], {}, st)
        self.assertEqual((view_info["budget_mib"], view_info["slots"]), (32768, 40))

    def test_metal_cache_events_count_once_across_polls(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("[metal] serve: host-RAM conversation cache ON (8192 MiB, 12 slots, min 1024 tokens)\n")
            reader = ConvCacheLog()
            view = conversation_cache_view({}, [], {}, reader.poll(str(log), 0))
            self.assertEqual((view["budget_mib"], view["slots"]), (8192, 12))
            with log.open("a") as f:
                f.write("[metal] conv-cache: parked 8192 tokens (2 ckpts, 186.9 MiB) in 6.5 ms; "
                        "slots=5/12 used=3223.3/8192 MiB evictions=2\n")
                f.write("[metal] conv-cache: restored 30772 tokens (330.7 MiB) in 35.4 ms\n")
                f.write(self.RESTORE.replace("[ncx]", "[other]"))
            for _ in range(2):
                st = reader.poll(str(log), 0)
                self.assertEqual((st["parked"], st["parks"], st["restores"], st["evictions"]), (5, 1, 1, 2))
                self.assertEqual(st["bytes"], round(3223.3 * 1048576))
                self.assertEqual((st["last_event"], st["last_tokens"]), ("restored", 30772))


if __name__ == "__main__":
    unittest.main()
