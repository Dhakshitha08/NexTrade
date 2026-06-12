# engine/almgren_chriss.py
# Closed-form Almgren-Chriss (2000) optimal execution engine
import numpy as np
class AlmgrenChriss:
    """
    Implements the closed-form optimal execution model from
    Almgren & Chriss (2000), "Optimal Execution of Portfolio Transactions".
    Parameters
    ----------
    X     : total shares to liquidate
    T     : total time horizon (days)
    N     : number of discrete trading intervals
    sigma : daily volatility of the asset
    eta   : temporary impact coefficient
    gamma : permanent impact coefficient
    lam   : risk-aversion parameter (lambda)
    """
    def __init__(self, X, T, N, sigma, eta, gamma, lam):
        self.X, self.T, self.N = X, T, N
        self.sigma, self.eta, self.gamma, self.lam = sigma, eta, gamma, lam
        self.tau = T / N  # length of one trading interval
        self.kappa = self._compute_kappa()

    def _compute_kappa(self):
        """kappa = sqrt(lambda * sigma^2 / eta) -- the urgency parameter"""
        return np.sqrt(self.lam * self.sigma**2 / self.eta)
    def optimal_trajectory(self):
        """
        Returns the optimal holdings x_j at each time step j = 0..N
        x_j = X * sinh(kappa*(T - t_j)) / sinh(kappa*T)

        Computed via the exponential form for numerical stability when
        kappa*T is large (sinh otherwise overflows to inf for high
        risk-aversion / low-impact parameter combinations).
        """
        t = np.linspace(0, self.T, self.N + 1)
        kT = self.kappa * self.T

        if kT < 1e-6:
            # risk-neutral limit (kappa -> 0): trajectory becomes linear = TWAP
            return self.X * (1 - t / self.T)

        if kT > 20:
            # sinh(kT) would overflow; sinh(kappa*(T-t))/sinh(kappa*T)
            # -> exp(-kappa*t) for large kT, since both terms are
            # dominated by their growing exponential component
            return self.X * np.exp(-self.kappa * t)

        x = self.X * np.sinh(self.kappa * (self.T - t)) / np.sinh(self.kappa * self.T)
        return x
    def trade_list(self):
        """Returns n_j = shares SOLD during interval j, for j = 1..N"""
        x = self.optimal_trajectory()
        return -np.diff(x)  # difference between consecutive holdings
    def expected_cost(self):
        """E[cost] = 0.5*gamma*X^2 + eta*X^2*kappa*tanh(kappa*T/2)"""
        term1 = 0.5 * self.gamma * self.X**2
        term2 = self.eta * self.X**2 * self.kappa * np.tanh(self.kappa * self.T / 2)
        return term1 + term2
    def cost_variance(self):
        """
        Var[cost] for the optimal strategy.
        Simplified closed-form using sinh/cosh of kappa*T.
        """
        kT = self.kappa * self.T
        if kT < 1e-6:
            # risk-neutral limit
            return (self.sigma**2 * self.X**2 * self.T) / 3
        numerator = self.tau * np.sinh(kT) * np.cosh(kT - self.kappa*self.tau) - self.T * np.sinh(self.kappa*self.tau)
        denominator = (np.sinh(kT)**2) * np.sinh(self.kappa*self.tau)
        return 0.5 * self.sigma**2 * self.X**2 * (numerator / denominator)
    @staticmethod
    def efficient_frontier(X, T, N, sigma, eta, gamma, lambdas=None):
        """
        Sweeps risk-aversion (lambda) and returns a list of
        (cost, variance, lambda) tuples -- the efficient frontier.
        """
        if lambdas is None:
            lambdas = np.logspace(-4, 0, 15)  # 0.0001 to 1, log-spaced
        points = []
        for lam in lambdas:
            model = AlmgrenChriss(X, T, N, sigma, eta, gamma, lam)
            points.append({
                "lambda"  : lam,
                "cost"    : model.expected_cost(),
                "variance": model.cost_variance(),
                "std"     : np.sqrt(model.cost_variance())
            })
        return points
    def simulate_paths(self, n_paths=1000, seed=42):
        """
        Simulates n_paths realizations of the execution cost
        by adding Brownian noise to the optimal trajectory's
        implied trade list, then computing realized cost per path.
        Returns an array of shape (n_paths,) of realized costs.
        """
        rng = np.random.default_rng(seed)
        n_j = self.trade_list()  # shares sold per interval (deterministic)
        costs = np.zeros(n_paths)
        for p in range(n_paths):
            # simulate price path: Brownian increments scaled by sigma
            price_shocks = rng.normal(0, self.sigma, size=self.N)
            cumulative_drift = np.cumsum(price_shocks)
            # permanent impact cost (deterministic) + temporary impact cost
            permanent_cost = 0.5 * self.gamma * np.sum(n_j)**2
            temporary_cost = self.eta * np.sum(n_j**2) / self.tau
            # risk cost from price drift acting on remaining holdings
            holdings = self.optimal_trajectory()[1:]
            risk_cost = np.sum(cumulative_drift * holdings[:self.N])
            costs[p] = permanent_cost + temporary_cost + risk_cost
        return costs