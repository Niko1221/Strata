"""Audit a PHOTON RecGen residual trace under explicit state-gain assumptions.

Each argument is a raw bottleneck distance at the approximate state. Use
--file for one distance per line. All bounds include the state immediately
before refresh. This tool never loads a model or establishes its gains.
"""
import argparse
from decimal import Context, Decimal, DecimalException, ROUND_CEILING, localcontext
from fractions import Fraction
import json
from pathlib import Path


def _value(name, raw):
    try:
        value = Decimal(raw)
    except (DecimalException, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {name}") from exc
    if isinstance(raw, bool) or not value.is_finite() or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _peak(k, gain, eta, delta):
    """Peak of the constant-residual recurrence on [0, k].

    The affine map is increasing, so the sequence is monotone in one
    direction. Compose powers of the map using only nonnegative operations.
    """
    if gain * eta + delta <= eta:
        return eta
    value = eta
    while k:
        if k & 1:
            value = gain * value + delta
        k >>= 1
        if k:
            gain, delta = gain * gain, gain * delta + delta
    return value


def _period(gain, eta, delta, epsilon):
    """Return a conservative positive period, zero if none, or 'unbounded'."""
    if eta > epsilon:
        return 0
    if gain * epsilon + delta <= epsilon or gain * eta + delta <= eta:
        return "unbounded"
    if gain == 1:
        # Never round the tolerance upward at a nearly integral quotient.
        return (Fraction(epsilon) - Fraction(eta)) // Fraction(delta)
    low, high = 0, 1
    while _peak(high, gain, eta, delta) <= epsilon:
        low, high = high, 2 * high
    while low + 1 < high:
        mid = (low + high) // 2
        if _peak(mid, gain, eta, delta) <= epsilon:
            low = mid
        else:
            high = mid
    return low


def audit(residuals, *, period, epsilon, eta=0, gain=1, sensitivity=1, residual_cap=None):
    """Bound the supplied trace and assess a uniform cap for future windows.

    Pass decimal strings for exact decimal inputs. Serialize bounds as
    strings so that a JSON reader cannot silently round them downward.
    """
    if type(period) is not int or period <= 0:
        raise ValueError("period must be a positive integer")
    epsilon = _value("epsilon", epsilon)
    eta = _value("eta", eta)
    gain = _value("gain", gain)
    sensitivity = _value("sensitivity", sensitivity)
    count = 0
    measured_max = Decimal(0)
    trace_peak = eta
    # Nonnegative sums/products rounded upwards preserve upper bounds.
    with localcontext(Context(prec=80, rounding=ROUND_CEILING)):
        for raw in residuals:
            distance = _value("residual", raw)
            measured_max = max(measured_max, distance)
            if count % period == 0:
                state = eta
            state = gain * state + sensitivity * distance
            trace_peak = max(trace_peak, state)
            count += 1
        if not count:
            raise ValueError("At least one residual is required")
        cap = measured_max if residual_cap is None else _value("residual cap", residual_cap)
        if cap < measured_max:
            raise ValueError("Residual cap is below the measured maximum")
        delta = sensitivity * cap
        uniform_peak = _peak(period, gain, eta, delta)
        allowed = _period(gain, eta, delta, epsilon)
        return {
            "chunks": count, "period": period,
            "gain": str(gain), "sensitivity": str(sensitivity),
            "eta": str(eta), "epsilon": str(epsilon),
            "cap_source": "sample_maximum" if residual_cap is None else "supplied",
            "raw_cap": str(cap), "delta": str(delta),
            "trace_peak_bound": str(trace_peak),
            "uniform_peak_bound": str(uniform_peak),
            "period_within_budget": uniform_peak <= epsilon,
            "allowed_period_under_cap": allowed,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("residuals", nargs="*", help="raw distances d_g in temporal order")
    parser.add_argument("--file", type=Path, help="UTF-8 text file of raw distances, one per line")
    parser.add_argument("--period", "-K", required=True, type=int, help="recursive updates per full refresh")
    parser.add_argument("--epsilon", required=True, help="tolerable joint state error")
    parser.add_argument("--eta", default="0", help="joint state error after each refresh (default 0)")
    parser.add_argument("--gain", default="1", help="coupled HierGen step gain L (default 1)")
    parser.add_argument("--sensitivity", default="1", help="bottleneck to joint state gain B (default 1)")
    parser.add_argument("--residual-cap", help="assumed raw cap for all steps (default sample maximum)")
    options = vars(parser.parse_args())
    path = options.pop("file")
    try:
        if path is not None:
            if options["residuals"]:
                parser.error("Supply distances on the command line or in --file")
            with path.open(encoding="utf-8-sig") as samples:
                report = audit(**{**options, "residuals": samples})
        else:
            report = audit(**options)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, DecimalException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
