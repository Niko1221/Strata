from muse_practical import assess


def test_tariff():
    good = """def parking_fee(minutes):
    if minutes < 0:
        return -1
    days = minutes // 1440
    tail = minutes % 1440
    due = (tail + 14) // 30 * 200
    if due > 1500:
        due = 1500
    return days * 1500 + due"""
    assert assess("python", good) == {"tests_passed": 22, "tests": 22}
    assert assess("python", good.replace("+ 14", "+ 15"))["tests_passed"] < 22
    assert "check_error" in assess("python", "def parking_fee(x): return open(x)")
    assert "check_error" in assess("python", "def parking_fee(x): return x ** x")


def test_artifacts():
    assert assess("pelican", "<svg><circle/></svg>")["svg_root"]
    assert "check_error" in assess("pelican", "<svg>")
    assert not assess("pagoda", "<html>")["closed_html"]
    assert assess("pagoda", "<html><script></script></html>")["visual_review"] == "pending"
