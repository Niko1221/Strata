"""#7491: two requests that overlap on parallel slots, each ending at its token limit on a stop token the server does not
list in EOS_IDS, must keep their decode time: the slot's BDONE is the only line that says how long they decoded, and the
Prometheus throughput gauges divide tokens by it.  The fake engine ends a reply with 257 (the ByteTokenizer stop token)."""

import re
import urllib.request

from serve import test_parallel as tp


class SlotDecodeTime(tp.FakeEngineCase):

    def gauges(self) -> dict:
        text = urllib.request.urlopen(self.base + "/metrics/prometheus", timeout=10).read().decode()
        found = {}
        for line in text.splitlines():
            match = re.match(r"llamacpp:(predicted_tokens_seconds|prompt_tokens_seconds) (\S+)$", line)
            if match:
                found[match.group(1)] = float(match.group(2))
        return found

    def test_overlapping_requests_at_the_token_limit_keep_their_decode_time(self):
        self.start(2)
        replies = tp.BatchLegAccounting.queued_chats(self, max_tokens=10)
        for reply in replies.values():
            self.assertEqual((reply["timings"]["predicted_n"], reply["timings"]["predicted_ms"]), (10, 21.0))
        metrics = self.get("/metrics")
        self.assertEqual([(row["engine_generated"], row["decode_ms"]) for row in metrics["requests"]],
                         [(10, 21.0), (10, 21.0)])
        self.assertEqual(metrics["totals"]["decode_ms"], 42.0)

    def test_the_predicted_tokens_gauge_is_not_zero_on_a_busy_parallel_card(self):
        self.start(2)
        tp.BatchLegAccounting.queued_chats(self, max_tokens=10)
        gauge = self.gauges()["predicted_tokens_seconds"]
        self.assertGreater(gauge, 0, gauge)
        self.assertAlmostEqual(gauge, 20 / 0.042, delta=1.0)
