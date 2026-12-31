"""Density amplitudes on the reciprocal lattice of a periodic cell, in O(N log N)."""
import numpy as np
from scipy.fft import fft, next_fast_len, rfft
from scipy.sparse import csr_matrix


def _spline(x, p):
    """Weights of the cardinal B-spline of order p on the p grid points around x."""
    i0 = np.floor(x - p / 2).astype(int) + 1
    t = x - p / 2 + 1 - i0                      # in [0, 1)
    w = np.zeros((p, len(x)), x.dtype)
    w[0] = 1 - t
    w[1] = t
    for k in range(3, p + 1):
        w[k - 1] = t * w[k - 2] / (k - 1)
        for j in range(k - 2, 0, -1):
            w[j] = ((t + k - 1 - j) * w[j - 1] + (1 - t + j) * w[j]) / (k - 1)
        w[0] = (1 - t) * w[0] / (k - 1)
    return i0, w


def amplitudes(s, hmax, p=6):
    """rho(hkl) = sum_j exp(-2 pi i hkl.s_j) on |h|<=H, |k|<=K, 0<=l<=L in O(N log N)."""
    n = [next_fast_len(int(np.ceil(3.2 * h)) + p, real=True) for h in hmax]
    s = (np.asarray(s, float) % 1.0).astype(np.float32)
    (ix, wx), (iy, wy), (iz, wz) = [_spline(s[:, d] * n[d], p) for d in range(3)]
    st = np.arange(p)
    ix, iy, iz = [((i[:, None] + st) % m) for i, m in zip((ix, iy, iz), n)]
    row = np.arange(len(s) + 1)
    # spread onto the mesh: (xy stencil)^T . (z stencil), a sparse product over atoms
    xy = csr_matrix(((wx.T[:, :, None] * wy.T[:, None]).ravel(), (ix[:, :, None] * n[1] + iy[:, None]).ravel(),
                     row * p * p), (len(s), n[0] * n[1]))
    z = csr_matrix((wz.T.ravel(), iz.ravel(), row * p), (len(s), n[2]))
    grid = (xy.T @ z).toarray().reshape(n)
    h, k, l = np.arange(-hmax[0], hmax[0] + 1), np.arange(-hmax[1], hmax[1] + 1), np.arange(hmax[2] + 1)
    F = rfft(grid)[:, :, :len(l)]               # axis by axis, dropping at once what lies beyond hmax
    F = fft(F, axis=0)[h % n[0]]
    F = fft(F, axis=1)[:, k % n[1]]
    for d, q in enumerate((h, k, l)):
        F = F / (np.sinc(q / n[d]) ** p).reshape([-1 if e == d else 1 for e in range(3)]).astype(np.float32)
    return F
