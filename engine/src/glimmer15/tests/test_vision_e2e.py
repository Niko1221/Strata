"""Live image checks with the scikit-image chelsea and coffee photographs."""
import argparse
import base64
import io
import json
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from test_serve_e2e import request, user


def photo(path, fmt, size=(224, 168)):
    from PIL import Image
    buf = io.BytesIO()
    with Image.open(path) as im:
        im.convert("RGB").resize(size).save(buf, format=fmt)
    data = base64.b64encode(buf.getvalue()).decode()
    return dict(type="image_url", image_url=dict(url=f"data:image/{fmt.lower()};base64,{data}"))


def check(args):
    cat = photo(args.cat, "PNG")
    cup = photo(args.coffee, "JPEG")
    question = dict(type="text", text="What is the main subject of the photo? Reply in a short phrase.")
    prompt = [user([cat, question])]
    other = [user([cup, question])]
    opts = dict(enable_thinking=False, max_tokens=160)

    def ask(messages, **kwargs):
        result, reason, stats = request(args.url, messages, **{**opts, **kwargs})
        print("visible:", result.get("content"), "vision:",
              {k: stats[k] for k in ("vision_device", "vision_ms", "image_tokens", "cached_images")
               if k in stats}, flush=True)
        if "image_tokens" in stats:
            assert stats["vision_device"] == args.device
        assert bool(result.get("reasoning_content")) == kwargs.get("enable_thinking", False)
        assert reason == ("tool_calls" if "tools" in kwargs else "stop")
        return result, stats

    for url in ("file:///photo.png", "http://localhost/photo", "https://example.com/test.png",
                "data:image/png;base64,!", "data:image/jpeg;base64,SGVsbG8="):
        bad = user([dict(type="image_url", image_url=dict(url=url))])
        req = Request(args.url + "/v1/chat/completions", json.dumps(dict(messages=[bad])).encode(),
                      {"Content-Type": "application/json"})
        try:
            urlopen(req, timeout=10)
        except HTTPError as exc:
            assert exc.code == 400, exc
            exc.close()
        else:
            raise AssertionError("unsafe or malformed image accepted")

    first, cold = ask(prompt, prefix_cache=False)
    assert cold["image_tokens"] == 48 and re.search("cat|kitten|feline", first["content"], re.I)
    follow = prompt + [first, user("Is that animal a cat or a dog? One word only.")]
    answer, warm = ask(follow, stream=True)
    assert "cat" in answer["content"].lower() and warm["cached_tokens"] >= cold["n"] - 5
    assert warm["cached_images"] == 1
    assert ask(follow, prefix_cache=False)[0] == answer

    # Same prompt IDs and image grid. Only the image bytes change.
    coffee, changed = ask(other, stream=True)
    assert re.search("coffee|cup|espresso|mug", coffee["content"], re.I)
    assert changed["cached_tokens"] < cold["n"] - 48 and changed["cached_images"] == 0
    assert ask(other, prefix_cache=False)[0] == coffee
    plain = [user("What is 5 plus 7? Answer in digits only.")]
    result, _ = ask(plain)
    assert "12" in result["content"] and ask(plain, prefix_cache=False)[0] == result
    if args.short:
        return

    result, _ = ask(prompt, enable_thinking=True, stream=True, max_tokens=512)
    assert re.search("cat|kitten|feline", result["content"], re.I)
    tool = dict(type="function", function=dict(name="record_animal",
                parameters=dict(type="object", properties={"animal": {"type": "string"}}, required=["animal"])))
    call = [user([cat, dict(type="text", text="Call record_animal with the common one-word animal name.")])]
    for stream in (False, True):
        result, _ = ask(call, stream=stream, tools=[tool], enable_thinking=stream,
                        tool_choice=dict(type="function", function=dict(name="record_animal")), max_tokens=512)
        fn = result["tool_calls"][0]["function"]
        print("image tool:", fn, flush=True)
        assert fn["name"] == "record_animal" and "cat" in json.loads(fn["arguments"])["animal"].lower()
    pair = [user([photo(args.cat, "WEBP"), cup,
                  dict(type="text", text="Name both subjects in order in one short sentence.")])]
    result, stats = ask(pair)
    assert stats["image_tokens"] == 96
    assert re.search(r"(?is)(cat|kitten|feline).*(coffee|cup|espresso|mug)", result["content"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18000")
    parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--cat", required=True)
    parser.add_argument("--coffee", required=True)
    parser.add_argument("--short", action="store_true")
    check(parser.parse_args())
    print("vision PASS")
