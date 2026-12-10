"""Regression tests for backtest_rung2.py IV skew & Delta Exchange spread calibration."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import backtest_rung2 as br2


def test_surface_iv_call_is_cheaper_than_put_and_passes_iv_rv_gate():
    """Regression test for the 1.12 * base * 1.12 (1.2544 > 1.25) Call-rejection bug."""
    rv1, rv7, rv30, floor = 0.55, 0.60, 0.60, 0.36
    call_iv = br2.surface_iv(rv1, rv7, rv30, floor, is_call=True)
    put_iv = br2.surface_iv(rv1, rv7, rv30, floor, is_call=False)
    assert call_iv < put_iv, f"Call IV ({call_iv:.4f}) must be lower than Put IV ({put_iv:.4f}) per live Delta skew"
    # Under normal compressed vol (rv7 == rv30), Call IV/RV must pass the 1.25 gate (was 1.2544 before fix!)
    assert call_iv / rv7 <= 1.25, f"Call IV/RV={call_iv/rv7:.4f} silently blocked by 1.25 gate"


def test_half_spread_defaults_to_live_delta_calibration_and_supports_pessimistic():
    assert br2.half_spread("BTCUSD", 0.70) < 0.01
    assert br2.half_spread("ETHUSD", 0.70) < 0.01
    assert br2.half_spread("BTCUSD", 0.70, pessimistic=True) > 0.02
    assert br2.half_spread("ETHUSD", 0.70, pessimistic=True) > 0.03
