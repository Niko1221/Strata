"""Fixed evaluation material with known answers: arithmetic / logic items, tool-calling cases, JSON tasks and
generated test images. Small on purpose: the goal is to catch broken behaviour under each setting, not to
replace a public benchmark.
"""
from __future__ import annotations

import base64
import io

MATH = [
    ("What is 17 * 23? Answer with the number only.", ["391"]),
    ("What is 1024 / 16 + 7? Answer with the number only.", ["71"]),
    ("A box holds 12 eggs. How many boxes are needed for 100 eggs? Answer with the number only.", ["9"]),
    ("What is the next number: 2, 6, 12, 20, 30, ? Answer with the number only.", ["42"]),
    ("If today is Friday, what day is it 100 days from today? Answer with the day only.", ["sunday"]),
    ("How many seconds are in 2.5 hours? Answer with the number only.", ["9000"]),
    ("A shirt costs 800 rupees after a 20% discount. What was the original price in rupees? Number only.", ["1000"]),
    ("What is 2 to the power 13? Number only.", ["8192"]),
    ("How many prime numbers are there below 30? Number only.", ["10"]),
    ("Sort these words alphabetically and give the third one: pear, apple, mango, banana, cherry.", ["cherry"]),
    ("What is the binary representation of 45? Digits only.", ["101101"]),
    ("A rectangle is 7 cm by 12 cm. What is its diagonal to one decimal place in cm? Number only.", ["13.9"]),
    ("Convert 0x3F to decimal. Number only.", ["63"]),
    ("What is the sum of the digits of 98765? Number only.", ["35"]),
    ("If 3 workers finish a job in 8 days, how many days do 6 workers need at the same rate? Number only.", ["4"]),
    ("How many edges does a cube have? Number only.", ["12"]),
    ("What is 15% of 260? Number only.", ["39"]),
    ("Reverse the string 'lantern'. Answer with the reversed string only.", ["nretnal"]),
    ("What is the least common multiple of 8 and 12? Number only.", ["24"]),
    ("How many minutes are there between 22:45 and 01:10 the next day? Number only.", ["145"]),
]

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                    "required": ["city"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command on the lab server and return stdout",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "create_ticket", "description": "Open a ticket in the tracker",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                                                     "labels": {"type": "array", "items": {"type": "string"}}},
                    "required": ["title", "priority"]}}},
]

# (id, user message, expected tool name or None for "no tool", required argument substrings {arg: substring})
TOOL_CASES = [
    ("weather", "What's the weather in Bengaluru right now, in Celsius?", "get_weather", {"city": "bengaluru"}),
    ("shell_disk", "Check how much disk space is free on the root filesystem of the lab server.", "run_shell", {"command": "df"}),
    ("read", "Show me the contents of /etc/hostname.", "read_file", {"path": "/etc/hostname"}),
    ("calc", "Use the calculator to compute 1234 * 5678.", "calculator", {"expression": "1234"}),
    ("ticket", "Open a high priority ticket titled 'UPS battery test failed' with labels power and ups.", "create_ticket",
     {"title": "ups battery", "priority": "high"}),
    ("no_tool", "What is the capital of France? Answer directly.", None, {}),
    ("shell_gpu", "Find out which processes are using the GPU on the lab server.", "run_shell", {}),
    ("weather_f", "Is it hot in Phoenix? Give it to me in Fahrenheit.", "get_weather", {"city": "phoenix"}),
]

JSON_TASKS = [
    ("Return a JSON object with keys 'host' (string '<host>'), 'gpus' (integer 1) and 'roles' (array with 'ai' and 'chat'). JSON only.",
     {"host": "<host>", "gpus": 1}),
    ("Extract as JSON with keys name, age, city: 'Asha is 31 and lives in Pune.' JSON only.", {"name": "Asha", "age": 31}),
]


def _png(draw_fn, size=(512, 512)) -> str | None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    draw_fn(d, img, ImageFont)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _font(ImageFont, px):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default()


def images() -> list:
    """[(id, data_url, question, [accepted answer substrings])]"""
    out = []

    def quad(d, img, ImageFont):
        w, h = img.size
        d.rectangle([0, 0, w // 2, h // 2], fill="red")
        d.rectangle([w // 2, 0, w, h // 2], fill="green")
        d.rectangle([0, h // 2, w // 2, h], fill="blue")
        d.rectangle([w // 2, h // 2, w, h], fill="yellow")
    u = _png(quad)
    if u:
        out.append(("quadrants", u, "What colour is the bottom-right quadrant of this image? One word.", ["yellow"]))

    def text(d, img, ImageFont):
        d.text((40, 200), "LANTERN 4271", fill="black", font=_font(ImageFont, 64))
    u = _png(text, (640, 480))
    if u:
        out.append(("ocr", u, "What text is written in this image? Reply with the exact text.", ["4271"]))

    def bars(d, img, ImageFont):
        vals = {"Mon": 3, "Tue": 7, "Wed": 4, "Thu": 9, "Fri": 2}
        f = _font(ImageFont, 22)
        for i, (k, v) in enumerate(vals.items()):
            x = 40 + i * 90
            d.rectangle([x, 450 - v * 40, x + 60, 450], fill="steelblue")
            d.text((x + 5, 460), k, fill="black", font=f)
    u = _png(bars, (520, 500))
    if u:
        out.append(("chart", u, "This is a bar chart. Which day has the tallest bar? Answer with the day label only.", ["thu"]))

    def count(d, img, ImageFont):
        for i in range(5):
            d.ellipse([40 + i * 90, 200, 110 + i * 90, 270], fill="black")
    u = _png(count, (520, 480))
    if u:
        out.append(("count", u, "How many black circles are in this image? Number only.", ["5"]))
    return out


def image_edge_cases() -> list:
    """[(id, data_url or url, note)] for the failure tests."""
    out = []
    u = _png(lambda d, i, f: None, (1, 1))
    if u:
        out.append(("img_1x1", u, "1x1 pixel PNG"))
    u = _png(lambda d, i, f: d.rectangle([0, 0, 100, 100], fill="red"), (6000, 6000))
    if u:
        out.append(("img_6000px", u, "6000x6000 PNG"))
    out.append(("img_corrupt", "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nnot really a png" * 10).decode(),
                "corrupt PNG bytes"))
    out.append(("img_not_base64", "data:image/png;base64,@@@@not-base64@@@@", "invalid base64"))
    out.append(("img_svg", "data:image/svg+xml;base64," + base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'/>").decode(),
                "SVG (unsupported type?)"))
    out.append(("img_lan_url", "http://192.0.2.1/unreachable.png", "unreachable http URL (TEST-NET, must not hang forever)"))
    return out
