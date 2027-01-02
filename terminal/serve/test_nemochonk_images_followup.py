"""PR #10138 fork #85: the community engine skipped the picture of a follow-up turn (encoding gated on cache_n == 0) and every picture with reasoning_effort "none".  OUR path is the Terminal: serve writes one
file and one `image=<path>` key per picture of the WHOLE conversation (frontend.images_of: history included, in prompt order) and the template writes one [IMG] per picture; neither looks at the cache or at the
effort.  This pins that: a picture of an earlier turn is still a picture of the request, in every effort, and the [IMG] count equals the picture count."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.frontend import ChatTemplate, images_of  # noqa: E402

TEMPLATE = TERMINAL / "tests" / "data" / "nemochonk" / "chat_template.jinja"


def conversation():
    return [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image", "source": "A"}]},
            {"role": "assistant", "content": "a cat"},
            {"role": "user", "content": [{"type": "text", "text": "and this?"}, {"type": "image", "source": "B"}]},
            {"role": "assistant", "content": "a dog"},
            {"role": "user", "content": "which one is bigger?"}]


class PicturesOfFollowUps(unittest.TestCase):
    def test_every_picture_of_the_conversation_is_a_picture_of_the_request(self):
        self.assertEqual(images_of(conversation()), ["A", "B"])
        self.assertEqual(images_of(conversation()[:3] + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "text only"}]), ["A", "B"])

    def test_the_template_writes_one_img_per_picture_in_every_effort(self):
        t = ChatTemplate(TEMPLATE)
        for effort in ("low", "high", "max", None):
            text = t.render(conversation(), reasoning_effort=effort)
            self.assertEqual(text.count("[IMG]"), 2, effort)


if __name__ == "__main__":
    unittest.main()
