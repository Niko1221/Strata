"""A tool that hands its picture back as base64 inside its TEXT: the picture goes to the encoder, not to the context.

Chatbox and the other clients built on the AI SDK run MCP servers themselves, and for a chat-completions upstream the
SDK JSON-stringifies a `content` tool output - so a picture an MCP tool returned comes back as one long base64 run
inside the tool message.  Strata's tokenizer is byte-level: that run costs about one prompt token per character, so one
2.2 MB photo is 3,117,060 characters and the same number of tokens, re-paid on every turn because clients resend the
whole history, and a request that size dies before it reaches the model (a live conversation carrying one resized
picture's base64 measured 144,795 prompt tokens).

serve/server.py's `_lift_pictures_from_tool_text` takes such a picture out of the text and gives it to the picture
encoder.  serve/mcp.py's `cache_images` already does that for a picture arriving as a proper MCP image block (#2130);
this file covers the other shape, where the client has already flattened the picture into the tool's text (#2343).

    python -m unittest serve.test_tool_text_images          # CPU only: no engine, no GPU
"""
import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.frontend import CONTINUE_KEY, ChatTemplate, continuation_of, images_of
from serve.mcp import MAX_IMAGE_CHARS, MAX_RESULT_IMAGES, cache_images, hub_from_config, resolve_image_results
from serve.server import ByteTokenizer, MockEngine, Service

ROOT = Path(__file__).resolve().parents[1]

# The lift reads a magic number rather than decoding a whole picture, so a picture here is a real header plus enough
# body to pass the 1024-character floor a picture must clear (a real PNG of that size is a 32x32 one).
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 1500).decode()                  # 1,508 bytes
PNG_BYTES = base64.b64decode(PNG)
PNG_URL_SRC = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 6                              # "-" and "_" in its base64
PNG_URL = base64.urlsafe_b64encode(PNG_URL_SRC).decode().rstrip("=")          # the other alphabet, padding stripped
PNG_URL_BYTES = PNG_URL_SRC                       # b64decode without altchars silently drops "-" and "_", so this is
                                                  # the decoded picture, not b64decode(PNG_URL)
WEBP = base64.b64encode(b"RIFF\x10\x00\x00\x00WEBP" + b"\x00" * 1400).decode()          # 1,412 bytes
NOT_A_PICTURE = base64.b64encode(b"a zip, not a picture" * 90).decode()                 # long base64, no image magic
BMW = base64.b64encode(b"BMW service log " + b"x" * 3000).decode()                      # "BM" is a 2-byte BMP magic


class FakeVision:
    """A stand-in picture encoder: every picture "encodes" to three rows in one file, and it remembers what it was
    handed - bytes rather than a `data:` URL means it was not asked to decode the base64 itself."""

    def __init__(self, d):
        self.dir = Path(d)
        self.rows = self.dir / "img.sve"
        self.rows.write_bytes(b"rows")
        self.seen: list = []

    def encode(self, source):
        self.seen.append(source)
        return self.rows, 3


def conversation(result):
    """One tool call and its result, as a client that ran the tool itself sends them back."""
    return [
        {"role": "user", "content": "what is in my photo?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "function": {"name": "img__read_image", "arguments": {"path": "/home/ds/x.jpg"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": result},
    ]


class ToolTextPictures(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "ok", max_context=131072)
        self.tmp = tempfile.TemporaryDirectory()
        self.vision = FakeVision(self.tmp.name)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                           vision=self.vision)

    def tearDown(self):
        self.tmp.cleanup()

    def prepare(self, messages):
        ids, _, _ = self.svc.prepare(messages, None, {}, 64)
        return ids, self.tok.decode(ids)

    @staticmethod
    def sdk_text(*blobs, mime="image/png"):
        """The AI SDK's `content` tool output, JSON-stringified for a chat-completions upstream: the shape that puts
        the picture's base64 in the tool message's text."""
        blocks = [{"type": "text", "text": "JPEG 4320x2432, resized to 1200x676, converted to png"}]
        blocks += [{"type": "image-data", "data": b, "mediaType": mime} for b in blobs]
        return json.dumps({"content": blocks}, ensure_ascii=False)

    # --- the picture reaches the model, and its base64 does not ---------------------------------------------

    def test_a_picture_in_a_tools_text_becomes_a_picture(self):
        messages = conversation(self.sdk_text(PNG))
        ids, prompt = self.prepare(messages)
        self.assertIn("JPEG 4320x2432, resized to 1200x676", prompt)                    # the tool's own words stay
        self.assertIn("[image (image/png, 1,508 bytes)]", prompt)                       # the line naming the picture
        self.assertIn("<|vision_start|><|image_pad|>", prompt)                          # it is the prompt's image
        self.assertNotIn(PNG, prompt)                                                  # the base64 left the text
        self.assertLess(len(ids), 1200)                       # not the ~2,100 tokens the base64 would have cost

    def test_a_picture_is_decoded_once_per_request(self):
        """The picture encoder is asked twice per request (is it cached? then encode it), and the prompt's image pass
        reuses those bytes: the multi-megabyte base64 must not be decoded again for either of them."""
        self.prepare(conversation(self.sdk_text(PNG)))
        self.assertEqual(self.vision.seen, [PNG_BYTES] * 2)     # both passes were handed the lift's decoded bytes

    def test_a_data_url_in_a_tools_text_becomes_a_picture(self):
        _, prompt = self.prepare(conversation(f"read /home/ds/x.jpg\nhere: data:image/png;base64,{PNG} done"))
        self.assertIn("[image (image/png, 1,508 bytes)]", prompt)
        self.assertIn("<|vision_start|><|image_pad|>", prompt)
        self.assertNotIn(PNG, prompt)

    def test_a_base64url_payload_is_lifted_too(self):
        """The other base64 alphabet: one "-" or "_" in the payload split the run into sub-1024-character fragments,
        and the picture stayed in the text at its full cost with nothing logged to say why."""
        self.assertTrue(set("-_") & set(PNG_URL))                       # the fixture really is that alphabet
        _, prompt = self.prepare(conversation(self.sdk_text(PNG_URL)))
        self.assertIn("[image (image/png, 1,544 bytes)]", prompt)
        self.assertIn("<|vision_start|><|image_pad|>", prompt)
        self.assertNotIn(PNG_URL, prompt)
        self.assertEqual(self.vision.seen, [PNG_URL_BYTES] * 2)

    def test_a_webp_is_known_by_its_magic(self):
        """A WebP's magic is at two places at once: RIFF at byte 0 and WEBP at byte 8, both inside the 24 base64
        characters the lift decodes to check a run."""
        _, prompt = self.prepare(conversation(self.sdk_text(WEBP, mime="image/webp")))
        self.assertIn("[image (image/webp, 1,412 bytes)]", prompt)
        self.assertIn("<|vision_start|><|image_pad|>", prompt)

    def test_a_second_request_of_the_same_conversation_lifts_again(self):
        """Clients resend the whole history every turn, so the lift runs on every one of those requests: the picture
        costs its tokens on none of them."""
        for _ in range(2):
            _, prompt = self.prepare(conversation(self.sdk_text(PNG)))
            self.assertIn("<|vision_start|><|image_pad|>", prompt)
            self.assertNotIn(PNG, prompt)
        self.assertEqual(self.vision.seen, [PNG_BYTES] * 4)             # checked and encoded, twice over

    # --- what stays text ------------------------------------------------------------------------------------

    def test_text_that_is_not_a_picture_stays_text(self):
        for text in (self.sdk_text(NOT_A_PICTURE),                     # long base64, but no image magic
                     "sha256 " + "a" * 4000,                           # a long run of letters, not a picture
                     self.sdk_text(BMW),                               # its first two bytes spell "BM", a BMP magic
                     self.sdk_text(base64.b64encode(b"GIF89a" + b"y" * 3000).decode())):
            messages = conversation(text)
            with self.subTest(text=text[:44]):
                _, prompt = self.prepare(messages)
                self.assertEqual(messages[2]["content"], text)         # left exactly as the client sent it
                self.assertNotIn("<|vision_start|>", prompt)
                self.assertEqual(self.vision.seen, [])

    def test_a_picture_a_user_sent_as_text_stays_text(self):
        """Only a tool's text is read this way: a user who pastes base64 into a message means the characters, and a
        client that can send a picture as an image part has done so already."""
        messages = [{"role": "user", "content": f"data:image/png;base64,{PNG}"}]
        _, prompt = self.prepare(messages)
        self.assertIn(PNG, prompt)
        self.assertNotIn("<|vision_start|>", prompt)

    def test_a_tool_message_that_already_has_parts_is_left_alone(self):
        """A message the client sent as parts (text plus a real image) is not re-read as text, so its own image and
        its own base64 keep the meaning the client gave them."""
        parts = [{"type": "text", "text": "log: " + PNG}, {"type": "image", "source": "/home/ds/x.png"}]
        messages = [{"role": "tool", "content": parts}]
        self.assertEqual(self.svc._lift_pictures_from_tool_text(messages, {}), 0)
        self.assertEqual(messages[0]["content"], parts)

    # --- the caps, shared with the other MCP picture path ---------------------------------------------------

    def test_one_result_carries_the_same_number_of_pictures_as_the_mcp_path(self):
        """serve/mcp.py's MAX_RESULT_IMAGES, the same number both picture paths use: a result with more pictures than
        that sends the cap's worth and names the rest, so a tool cannot fill the context with ten pictures."""
        _, prompt = self.prepare(conversation(self.sdk_text(*[PNG] * (MAX_RESULT_IMAGES + 1))))
        self.assertEqual(self.vision.seen, [PNG_BYTES] * (2 * MAX_RESULT_IMAGES))
        self.assertIn(f"[image (image/png, 1,509 bytes): is past the {MAX_RESULT_IMAGES} pictures one result may "
                      "carry]", prompt)
        self.assertNotIn(PNG, prompt)

    def test_an_over_big_picture_is_named_without_being_decoded(self):
        """The size cap is checked on the base64 characters before the run is decoded.  main read a body of up to
        CHUNKED_BODY_MAX (256 MiB), so a run can be hundreds of megabytes of base64: decoding one to discover it is
        over the cap costs the memory the cap exists to keep away."""
        with patch("serve.server.MAX_IMAGE_CHARS", 2000):              # a real PNG at 2,012 characters is over it
            messages = conversation(self.sdk_text(PNG))
            bytes_decoded: dict = {}
            taken = self.svc._lift_pictures_from_tool_text(messages, bytes_decoded)
        self.assertEqual((taken, bytes_decoded), (0, {}))              # refused before anything was decoded
        self.assertIn("[image (image/png, 1,509 bytes): is over the 2,000 base64 characters one picture may carry]",
                      messages[2]["content"][0]["text"])
        self.assertNotIn(PNG, messages[2]["content"][0]["text"])       # the base64 left the text all the same

    def test_both_caps_are_the_numbers_both_picture_paths_read(self):
        """The two MCP picture paths must not drift apart: cache_images and the lift read the same two constants, and
        refuse at the same count and the same size (shown here at a patched size, so the test stays small)."""
        from serve import mcp as mcp_mod
        from serve import server as server_mod
        self.assertEqual((mcp_mod.MAX_RESULT_IMAGES, mcp_mod.MAX_IMAGE_CHARS), (MAX_RESULT_IMAGES, MAX_IMAGE_CHARS))
        self.assertEqual((server_mod.MAX_RESULT_IMAGES, server_mod.MAX_IMAGE_CHARS), (MAX_RESULT_IMAGES, MAX_IMAGE_CHARS))
        nine = {"content": [{"type": "image", "mimeType": "image/png", "data": PNG} for _ in range(9)]}
        with patch.object(mcp_mod, "MAX_RESULT_IMAGES", 2), patch.object(mcp_mod, "MAX_IMAGE_CHARS", 4000):
            self.assertEqual(len(cache_images(nine, Path(self.tmp.name) / "media")), 2)      # the count cap
        with patch.object(mcp_mod, "MAX_IMAGE_CHARS", 2000):                                 # PNG is 2,012 characters
            self.assertEqual(cache_images(nine, Path(self.tmp.name) / "media"), [])          # the size cap

    # --- a picture that cannot be shown still costs nothing -------------------------------------------------

    def test_without_an_encoder_the_base64_is_dropped_rather_than_kept(self):
        """No picture reader: the base64 still leaves the text, and the line left behind says why."""
        self.svc.vision = None
        messages = conversation(self.sdk_text(PNG))
        _, prompt = self.prepare(messages)
        self.assertIn("[image (image/png, 1,509 bytes): this server has no image encoder]",
                      messages[2]["content"][0]["text"])
        self.assertNotIn(PNG, prompt)
        self.assertNotIn("<|vision_start|>", prompt)
        self.assertEqual(self.vision.seen, [])

    def test_the_documented_switch_off_keeps_the_base64_out_of_the_context(self):
        """`mcp.image_results: false` (docs/MCP_IMAGES.md) keeps the picture from the model - it does not put its
        base64 back into the context, which is what the switch must never become."""
        hub = hub_from_config({"mcp_servers": {"fake": {"command": "unused"}}, "mcp": {"image_results": False}})
        hub.settings["image_results"] = resolve_image_results(hub.settings, self.svc.has_vision())   # as serve does
        self.svc.mcp = hub
        messages = conversation(self.sdk_text(PNG))
        _, prompt = self.prepare(messages)
        self.assertIn("[image (image/png, 1,509 bytes): not shown to the model]", messages[2]["content"][0]["text"])
        self.assertNotIn(PNG, prompt)
        self.assertNotIn("<|vision_start|>", prompt)
        self.assertEqual(self.vision.seen, [])

    # --- the neighbouring shapes do not break ---------------------------------------------------------------

    def test_a_tool_message_asked_to_continue_from_keeps_its_text(self):
        """`continue_final_message` renders the last message's text as the start of the reply, so a picture item added
        to it has no place in the prompt: the prompt's picture markers and its images then disagree, which _prepare
        answers with a 400.  Such a message is left as the client sent it, exactly as main handled it."""
        messages = conversation(self.sdk_text(PNG))
        messages[-1][CONTINUE_KEY] = True
        self.assertEqual(continuation_of(messages), "answer")          # the request asks to continue from it
        _, prompt = self.prepare(messages)                             # main's answer, not "prompt/images mismatch"
        self.assertIn(PNG, prompt)                                     # its base64 stays text for that one request
        self.assertNotIn("<|vision_start|>", prompt)

    def test_a_lifted_picture_is_an_image_item_of_the_rendered_conversation(self):
        """images_of() is what the vision passes walk: the picture has to be one of its sources, or the encoder would
        never be asked and the prompt's image markers would name a picture that is not there."""
        messages = conversation(self.sdk_text(PNG))
        self.prepare(messages)
        self.assertEqual(images_of(messages), [f"data:image/png;base64,{PNG}"])


if __name__ == "__main__":
    unittest.main()
