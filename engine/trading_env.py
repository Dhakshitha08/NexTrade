# engine/trading_env.py
# Custom Gymnasium environment for optimal execution via RL
import numpy as np
import gymnasium as gym
from gymnasium import spaces
class ExecutionEnv(gym.Env):
    """
    A Gymnasium environment simulating optimal trade execution.
    The agent decides what fraction of remaining shares to sell
    at each time step, under market impact and price volatility
    calibrated from real NSE data.
    Parameters
    ----------
    X, T, N, sigma, eta, gamma : same as AlmgrenChriss
    seed : random seed for reproducibility
    """
    def __init__(self, X, T, N, sigma, eta, gamma, seed=None):
        super().__init__()
        self.X_init, self.T, self.N = X, T, N
        self.sigma, self.eta, self.gamma = sigma, eta, gamma
        self.tau = T / N
        # Observation: [time_remaining, shares_remaining, last_return, recent_vol]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        # Action: fraction of remaining shares to sell this step, in [0, 1]
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32
        )
        self._rng = np.random.default_rng(seed)
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.shares_remaining = self.X_init
        self.current_step = 0
        self.last_return = 0.0
        self.recent_vol = self.sigma
        self.total_cost = 0.0
        obs = self._get_obs()
        info = {}
        return obs, info
    def _get_obs(self):
        time_remaining   = 1.0 - (self.current_step / self.N)
        shares_remaining = self.shares_remaining / self.X_init
        return np.array([
            time_remaining,
            shares_remaining,
            np.clip(self.last_return, -1, 1),
            np.clip(self.recent_vol / (self.sigma * 3), 0, 1)
        ], dtype=np.float32)
    def step(self, action):
        # action is an array like [0.37] -- clip to valid range
        sell_fraction = np.clip(action[0], 0.0, 1.0)
        shares_to_sell = sell_fraction * self.shares_remaining
        # --- simulate price shock for this interval ---
        price_shock = self._rng.normal(0, self.sigma)
        self.last_return = price_shock
        # --- cost components (mirrors Almgren-Chriss cost structure) ---
        # temporary impact: cost of selling 'shares_to_sell' THIS step
        temp_impact_cost = self.eta * (shares_to_sell ** 2) / self.tau
        # permanent impact: lasting price change from this trade,
        # affects cost of REMAINING holdings
        remaining_after = self.shares_remaining - shares_to_sell
        perm_impact_cost = self.gamma * shares_to_sell * remaining_after
        # risk cost: adverse price drift acting on shares held this step
        risk_cost = -price_shock * remaining_after
        # (negative price_shock = price falling = bad for a seller
        #  holding inventory -> positive cost; sign convention matters)
        step_cost = temp_impact_cost + perm_impact_cost + risk_cost
        self.total_cost += step_cost
        # --- update state ---
        self.shares_remaining = remaining_after
        self.current_step += 1
        self.recent_vol = abs(price_shock)
        # --- termination ---
        terminated = self.current_step >= self.N
        if terminated and self.shares_remaining > 1e-6:
            # force-liquidate remaining shares with a penalty
            # (encourages the agent to finish the order on time)
            penalty = self.eta * (self.shares_remaining ** 2) / self.tau * 5
            step_cost += penalty
            self.total_cost += penalty
            self.shares_remaining = 0.0
        # reward = negative cost (agent maximizes reward = minimizes cost)
        # scaled down so rewards are in a reasonable range for PPO
        reward = float(-step_cost / (self.X_init ** 2 * self.eta + 1e-12))
        obs = self._get_obs()
        truncated = False
        info = {"step_cost": step_cost, "total_cost": self.total_cost}
        return obs, reward, terminated, truncated, info