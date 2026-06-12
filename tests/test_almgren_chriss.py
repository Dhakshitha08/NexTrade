# tests/test_almgren_chriss.py
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from engine.almgren_chriss import AlmgrenChriss
def test_trajectory_starts_at_X():
    model = AlmgrenChriss(X=1e6, T=5, N=10, sigma=0.012, eta=2e-9, gamma=1e-9, lam=0.1)
    traj = model.optimal_trajectory()
    assert np.isclose(traj[0], 1e6, rtol=1e-3)
def test_trajectory_ends_at_zero():
    model = AlmgrenChriss(X=1e6, T=5, N=10, sigma=0.012, eta=2e-9, gamma=1e-9, lam=0.1)
    traj = model.optimal_trajectory()
    assert np.isclose(traj[-1], 0, atol=1e-3)
def test_trade_list_sums_to_X():
    """Total shares sold across all intervals must equal X"""
    model = AlmgrenChriss(X=1e6, T=5, N=10, sigma=0.012, eta=2e-9, gamma=1e-9, lam=0.1)
    assert np.isclose(np.sum(model.trade_list()), 1e6, rtol=1e-3)
def test_risk_neutral_limit_is_twap():
    """As lambda -> 0, trajectory should be linear (TWAP)"""
    model = AlmgrenChriss(X=1e6, T=5, N=10, sigma=0.012, eta=2e-9, gamma=1e-9, lam=1e-9)
    traj = model.optimal_trajectory()
    expected_twap = 1e6 * (1 - np.linspace(0, 5, 11) / 5)
    assert np.allclose(traj, expected_twap, rtol=1e-2)
def test_higher_lambda_means_faster_liquidation():
    """Higher risk aversion -> sell more in early periods"""
    low_risk  = AlmgrenChriss(X=1e6, T=5, N=10, sigma=0.012, eta=2e-9, gamma=1e-9, lam=0.01)
    high_risk = AlmgrenChriss(X=1e6, T=5, N=10, sigma=0.012, eta=2e-9, gamma=1e-9, lam=1.0)
    # after first interval, high-risk model should hold FEWER shares
    assert high_risk.optimal_trajectory()[1] < low_risk.optimal_trajectory()[1]