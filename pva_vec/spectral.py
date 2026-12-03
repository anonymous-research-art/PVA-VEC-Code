"""
Bases of the ergodic metric on the planar search domain, for densities on a regular G x G grid of the
unit square.

CosineBasis    cosine modes of the square, which ignore obstacles.
FreeSpaceBasis eigenfunctions of the Neumann Laplacian of the region the robot can traverse: the
               low-frequency error is smoothed around obstacles and its gradient follows free-space
               geodesics. Without obstacles it reduces to the cosine basis.
"""
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh


def splat(pts, w, G):
    """Bilinear deposit of weighted points (N, 2) on the grid, returned flat (G * G,)."""
    g = jnp.clip(pts, 0.0, 1.0) * (G - 1)
    i0 = jnp.clip(jnp.floor(g[:, 0]), 0, G - 2).astype(jnp.int32)
    j0 = jnp.clip(jnp.floor(g[:, 1]), 0, G - 2).astype(jnp.int32)
    tx, ty = g[:, 0] - i0, g[:, 1] - j0
    i0g = i0 * G + j0
    out = jnp.zeros(G * G, dtype=w.dtype)
    out = out.at[i0g].add((1.0 - tx) * (1.0 - ty) * w, mode="promise_in_bounds")
    out = out.at[i0g + G].add(tx * (1.0 - ty) * w, mode="promise_in_bounds")
    out = out.at[i0g + 1].add((1.0 - tx) * ty * w, mode="promise_in_bounds")
    out = out.at[i0g + G + 1].add(tx * ty * w, mode="promise_in_bounds")
    return out


def splat_pair(px, py, w1, w2, G):
    """Fused 2-channel bilinear deposit of (px, py) with weights (w1, w2) onto a G x G grid."""
    gx = jnp.clip(px, 0.0, 1.0) * (G - 1)
    gy = jnp.clip(py, 0.0, 1.0) * (G - 1)
    i0 = jnp.clip(jnp.floor(gx), 0, G - 2).astype(jnp.int32)
    j0 = jnp.clip(jnp.floor(gy), 0, G - 2).astype(jnp.int32)
    tx, ty = gx - i0, gy - j0
    a00, a10, a01, a11 = (1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty
    i0g = i0 * G + j0
    w12 = jnp.stack([w1, w2], axis=-1)
    out = jnp.zeros((G * G, 2), dtype=w1.dtype)
    out = out.at[i0g].add(a00[:, None] * w12, mode="promise_in_bounds")
    out = out.at[i0g + G].add(a10[:, None] * w12, mode="promise_in_bounds")
    out = out.at[i0g + 1].add(a01[:, None] * w12, mode="promise_in_bounds")
    out = out.at[i0g + G + 1].add(a11[:, None] * w12, mode="promise_in_bounds")
    return out[:, 0].reshape(G, G), out[:, 1]


class CosineBasis:
    def __init__(self, grid_n, n=16):
        lin = jnp.linspace(0.0, 1.0, grid_n)
        d = lin[1] - lin[0]
        self.n, self.grid_n, self.cell = n, grid_n, d * d
        self.k = jnp.arange(n, dtype=jnp.float32)
        h = jnp.sqrt(jnp.where(self.k == 0, 1.0, 0.5))
        self.norm = h[:, None] * h[None, :]
        self.on_grid = jnp.cos(jnp.pi * lin[:, None] * self.k[None, :])

    def project(self, q_flat):
        """Coefficients of a density (per unit area) on the grid."""
        q = q_flat.reshape(self.grid_n, self.grid_n)
        return (self.on_grid.T @ q @ self.on_grid) * self.cell / self.norm

    def coeffs(self, mass_flat):
        """Coefficients of a mass distribution (per cell) on the grid."""
        m = mass_flat.reshape(self.grid_n, self.grid_n)
        return (self.on_grid.T @ m @ self.on_grid) / self.norm

    def at(self, xy):
        p = jnp.clip(xy, 0.0, 1.0)
        cx = jnp.cos(jnp.pi * p[0] * self.k)
        cy = jnp.cos(jnp.pi * p[1] * self.k)
        return (cx[:, None] * cy[None, :]) / self.norm

    def of_points(self, pts, w):
        """sum_i w_i f_k(p_i) for points inside the square."""
        cx = jnp.cos(jnp.pi * pts[:, 0:1] * self.k[None, :])
        cy = jnp.cos(jnp.pi * pts[:, 1:2] * self.k[None, :])
        return ((cx * w[:, None]).T @ cy) / self.norm

    def weights(self, sobolev):
        """(1 + |k|^2)^-3/2 (Sobolev) or (1 + |k|)^-3/2, as in the released VEC code."""
        k = np.arange(self.n, dtype=np.float64)
        k2 = k[:, None] ** 2 + k[None, :] ** 2
        return jnp.array(((1.0 + (k2 if sobolev else np.sqrt(k2))) ** -1.5).astype(np.float32))


class FreeSpaceBasis:
    def __init__(self, domain, n):
        """domain: (G, G) bool mask of the traversable cells."""
        G = domain.shape[0]
        lin = np.linspace(0.0, 1.0, G)
        self.dx = float(lin[1] - lin[0])
        self.mu, self.modes = _neumann_modes(domain, self.dx, n)
        flat = self.modes.reshape(n, -1)
        self._modes = jnp.array(flat)
        self._modes_T = jnp.array(np.ascontiguousarray(flat.T))
        self._inside = jnp.array(flat * domain.reshape(1, -1).astype(np.float32))
        self._domain = jnp.array(domain.reshape(-1).astype(np.float32))

    def project(self, q_flat):
        """Coefficients of a grid density restricted and renormalized to the domain."""
        mass = jnp.sum(q_flat * self._domain) * self.dx * self.dx
        return (self._inside @ q_flat) * self.dx * self.dx / (mass + 1e-12)

    def coeffs(self, mass_flat):
        return self._modes @ mass_flat

    def weights(self):
        """Sobolev weights with wavenumbers measured against the fundamental mode of the domain."""
        k2 = np.asarray(self.mu, dtype=np.float64) / float(self.mu[1])
        return jnp.array(((1.0 + k2) ** -1.5).astype(np.float32))


def _neumann_modes(domain, dx, n):
    """Eigenvalues (n,) and L2-orthonormal eigenfunctions (n, G, G) of the four-neighbour Neumann
    Laplacian on the domain, extended to the other cells by nearest neighbour."""
    G = domain.shape[0]
    cells = int(domain.sum())
    idx = -np.ones(domain.shape, dtype=np.int64)
    idx[domain] = np.arange(cells)
    it = np.argwhere(domain)
    rows, cols = [], []
    for off in ((1, 0), (0, 1)):
        nb = it + np.array(off)
        ok = np.all(nb < G, axis=1)
        a, b = it[ok], nb[ok]
        okf = domain[tuple(b.T)]
        rows.append(idx[tuple(a[okf].T)])
        cols.append(idx[tuple(b[okf].T)])
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = csr_matrix((np.ones(len(r)), (r, c)), shape=(cells, cells))
    A = A + A.T
    L = (diags(np.asarray(A.sum(axis=1)).ravel()) - A) / (dx * dx)
    v0 = np.random.default_rng(0).standard_normal(cells)
    mu, V = eigsh(L.tocsc(), k=n, sigma=-1e-2, which="LM", v0=v0)
    order = np.argsort(mu)
    mu, V = np.maximum(mu[order], 0.0), V[:, order]
    V = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])[None, :]    # solver-independent sign
    E = np.zeros((n, G, G), dtype=np.float32)
    E[:, domain] = (V.T / dx).astype(np.float32)
    near = distance_transform_edt(~domain, return_distances=False, return_indices=True)
    return mu, E[:, near[0], near[1]]
