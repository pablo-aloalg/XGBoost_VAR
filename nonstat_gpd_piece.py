"""
NonStatGPD: GPD no estacionaria (covariables, armónicos, tendencia) para escala y forma
    sigma_i = exp(b0 + X_scale[i] @ b)
    xi_i    = g0 + X_shape[i] @ g

Usage:

    nsg = NonStatGPD(X_scale=Z_scale, X_shape=Z_shape).fit(data, threshold=u)
    nsg.summary()
    nsg.pit_in_sample()  # PIT de los datos de la muestra, cada uno con sus parámetros
    nsg.cdf(x, X_scale=Z_scale, X_shape=Z_shape)
    nsg.ppf(p, X_scale=Z_scale, X_shape=Z_shape)
"""

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import genpareto


def _as_matrix(X):
    """None, vector, matriz, DataFrame o fechas -> (matriz float (n, k), nombres).
    Generar matriz con nombres a partir de un vector, matriz, DataFrame o fechas.

    - Si X es None, devuelve (None, []). 
    - Si X es un vector o matriz, devuelve (matriz float, nombres de columnas x0, x1, ...). 
    - Si X es un DataFrame, devuelve (matriz float, nombres de columnas). 
    - Si X es un vector de fechas (datetime64), devuelve (matriz float con años decimales, ["t"]).
    """
    if X is None:
        return None, []
    names = list(X.columns) if hasattr(X, "columns") else None
    X = np.asarray(X)
    if np.issubdtype(X.dtype, np.datetime64):  # tiempo a años decimales
        X = X.astype("datetime64[s]").astype(float) / (365.25 * 86400) + 1970
        names = names or ["t"]
    X = X.astype(float)
    if X.ndim == 1:
        X = X[:, None]
    return X, names or [f"x{j}" for j in range(X.shape[1])]


def _nllh(p, y, Xs, Xx, eps=1e-6):
    """
    Negative Log-likelihood of nonstat-GPD.
    
    Parameters
    ----------
    p : array_like
        Parameter vector, concatenating scale and shape parameters.
    y : array_like
        Data vector (exceedances over threshold).
    Xs : array_like
        Design matrix for scale parameters.
    Xx : array_like
        Design matrix for shape parameters.
    eps : float, optional
        Small threshold to avoid numerical issues with shape parameters.
    """
    ps = Xs.shape[1]
    sigma = np.exp(Xs @ p[:ps])
    xi = Xx @ p[ps:]
    z = y / sigma
    small = np.abs(xi) < eps
    arg = 1 + xi * z
    if np.any(arg[~small] <= 0):
        return np.inf  # fuera del soporte
    ll = np.where(small, z, (1 / np.where(small, 1, xi) + 1) * np.log(np.where(small, 1, arg)))
    return np.sum(np.log(sigma)) + np.sum(ll)


def _grad(p, y, Xs, Xx, eps=1e-6):
    """
    Gradient of negative log-likelihood for nonstationary GPD.

    Parameters
    ----------
    p : array_like
        Parameter vector, concatenating scale and shape parameters.
    y : array_like
        Data vector (exceedances over threshold).
    Xs : array_like
        Design matrix for scale parameters.
    Xx : array_like
        Design matrix for shape parameters.
    eps : float, optional
        Small threshold to avoid numerical issues with shape parameters.
    """
    ps = Xs.shape[1]
    sigma = np.exp(Xs @ p[:ps])
    xi = Xx @ p[ps:]
    z = y / sigma
    small = np.abs(xi) < eps
    arg = 1 + xi * z
    if np.any(arg[~small] <= 0):
        return np.full(len(p), np.nan)
    xs = np.where(small, 1.0, xi)
    a = np.where(small, 1.0, arg)
    d_ls = np.where(small, 1 - z, 1 - (1 + xi) * z / a)
    d_xi = np.where(small, z - z**2 / 2, -np.log(a) / xs**2 + (1 / xs + 1) * z / a)
    return np.r_[Xs.T @ d_ls, Xx.T @ d_xi]


class NonStatGPD:
    def __init__(self, X_scale=None, X_shape=None, standardize=True, xi_min=-0.5):
        """
        NonStationary GPD with covariates for scale and shape parameters.

        Parameters
        ----------
        X_scale : array_like, optional
            Covariates for log(sigma), shape (n,) or (n, k),
            aligned with data.
        X_shape : array_like, optional
            Covariates for xi, shape (n,) or (n, k),
            aligned with data.
        standardize : bool, optional
            Whether to standardize covariates (mean 0, std 1); the same
            transformation is applied to new covariates.
        xi_min : float, optional
            Lower bound for xi_i across all data (None = no bound).
            With many covariates in xi, without a bound the fit may lead to
            some xi_i < -1, where the likelihood is unbounded and the MLE does not exist.
        """

        self.X_scale, self.names_scale = _as_matrix(X_scale)
        self.X_shape, self.names_shape = _as_matrix(X_shape)
        self.standardize = standardize
        self.xi_min = xi_min

    def fit(self, data, threshold=None):
        data = np.asarray(data, dtype=float)
        ok = ~np.isnan(data)  # Remove NaN values in covariates or data
        for X in (self.X_scale, self.X_shape):
            if X is not None:
                if len(X) != len(data):
                    raise ValueError(
                        f"NonStatGPD.fit: covariates has {len(X)} rows and data {len(data)}."
                    )
                ok &= ~np.isnan(X).any(axis=1)
        self.x = data[ok]
        self.n = len(self.x)

        if threshold is None:
            raise ValueError("NonStatGPD.fit: threshold must be provided.")
        if self.n == 0:
            raise ValueError("NonStatGPD.fit: no valid data (all NaN or empty).")
        if np.any(self.x <= threshold):
            raise ValueError("NonStatGPD.fit: all data must be above the threshold.")

        # Standarize
        self._stats = {}
        for key, X in (("scale", self.X_scale), ("shape", self.X_shape)):
            if X is not None:
                mu, sd = (X[ok].mean(0), X[ok].std(0)) if self.standardize else (0.0, 1.0)
                self._stats[key] = (mu, np.where(sd == 0, 1.0, sd))
        Xs = self._design("scale", None if self.X_scale is None else self.X_scale[ok])
        Xx = self._design("shape", None if self.X_shape is None else self.X_shape[ok])
        ps = Xs.shape[1]

        y = self.x - threshold
        f = lambda p: _nllh(p, y, Xs, Xx)
        g = lambda p: _grad(p, y, Xs, Xx)

        # Starting point: stationary GPD
        c0, _, s0 = genpareto.fit(self.x, floc=threshold)
        if self.xi_min is not None:
            c0 = max(c0, self.xi_min + 0.05)
        p = np.r_[np.log(s0), np.zeros(ps - 1), c0, np.zeros(Xx.shape[1] - 1)]

        if self.xi_min is None:
            p = minimize(f, p, jac=g, method="BFGS").x
        else:
            # min nllh - mu * sum(log(xi_i - xi_min)), mu -> 0
            lo = self.xi_min
            for mu in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):

                def fb(q, mu=mu):
                    xi = Xx @ q[ps:]
                    return np.inf if np.any(xi <= lo) else f(q) - mu * np.sum(np.log(xi - lo))

                def gb(q, mu=mu):
                    gr = g(q)
                    gr[ps:] -= mu * Xx.T @ (1 / (Xx @ q[ps:] - lo))
                    return gr

                p = minimize(fb, p, jac=gb, method="BFGS", options={"gtol": 1e-6, "maxiter": 5000}).x

        self.beta, self.gamma = p[:ps], p[ps:]
        self.nllh = f(p)
        self.aic = 2 * self.nllh + 2 * len(p)
        if not np.isfinite(self.nllh):
            warnings.warn("NonStatGPD.fit: fit does not converge (infite nllh).")

        # Parameters
        # Without covariates this values are scalars
        self.loc = threshold
        self.scale = np.exp(Xs @ self.beta) if self.X_scale is not None else float(np.exp(self.beta[0]))
        self.c = Xx @ self.gamma if self.X_shape is not None else float(self.gamma[0])

        xi = Xx @ self.gamma
        self.n_active = 0 if self.xi_min is None else int(np.sum(xi < self.xi_min + 1e-2))
        if self.n_active:
            warnings.warn(
                f"NonStatGPD.fit: {self.n_active} data has shape values in the bound xi_min={self.xi_min}; "
                "remove that variables in shape parameter."
            )
        return self

    # Functions used in GPDPiece
    def pit_in_sample(self):
        # PIT de los datos de la muestra, cada uno con sus parámetros
        p = self.cdf(self.x)
        return p

    def cdf(self, x, X_scale=None, X_shape=None):
        x = np.asarray(x, dtype=float)
        c, scale = self._params(X_scale, X_shape)
        p = genpareto.cdf(x, c, loc=self.loc, scale=scale)
        return p

    def ppf(self, p, X_scale=None, X_shape=None):
        p = np.asarray(p, dtype=float)
        c, scale = self._params(X_scale, X_shape)
        x = genpareto.ppf(p, c, loc=self.loc, scale=scale)
        return x

    # Some useful methods
    def summary(self):
        print(
            f"n = {self.n}  nllh = {self.nllh:.3f}  AIC = {self.aic:.2f}  "
            f"xi en [{np.min(self.c):.3f}, {np.max(self.c):.3f}]"
        )
        for lab, names, coef in (("log_sigma", self.names_scale, self.beta), ("xi", self.names_shape, self.gamma)):
            for nm, v in zip(["0"] + list(names), coef):
                print(f"  {lab + ':' + str(nm):>22s} {v:10.4f}")

    def _design(self, key, X):
        """[1, X standarized]; only intercept if there are not covariates."""
        if X is None:
            return np.ones((self.n, 1))
        mu, sd = self._stats[key]
        return np.column_stack([np.ones(len(X)), (X - mu) / sd])

    def _params(self, X_scale, X_shape):
        """(c, scale): parameters in the fit or new ones"""
        if X_scale is None and X_shape is None:
            return self.c, self.scale

        def one(key, X, coef, used):
            if not used:  # parámetro constante
                return coef[0]
            if X is None:
                raise ValueError(f"Model uses covariates in '{key}': need X_{key}.")
            mu, sd = self._stats[key]
            X = _as_matrix(X)[0]
            return np.column_stack([np.ones(len(X)), (X - mu) / sd]) @ coef

        scale = np.exp(one("scale", X_scale, self.beta, self.X_scale is not None))
        c = one("shape", X_shape, self.gamma, self.X_shape is not None)
        return c, scale
