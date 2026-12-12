"""Linear algebra on Polygrad tensors. Each function delegates to the Tensor method
with the same defaults and returns tensors in the input's Runtime.
"""
from functools import wraps as _wraps
from types import SimpleNamespace as _SimpleNamespace

from .tensor import Tensor as _Tensor, _ptr_value


__all__ = [
    'svd', 'svdvals', 'qr', 'eigh', 'eigvalsh', 'lu', 'cholesky', 'cholesky_solve',
    'solve', 'solve_triangular', 'triangular_solve', 'lstsq', 'inv', 'pinv', 'det',
    'slogdet', 'matrix_rank', 'cond', 'norm', 'vector_norm', 'matrix_norm', 'newton_schulz',
]


def _tensor(x):
    if not isinstance(x, _Tensor):
        raise TypeError('expected a Polygrad Tensor')
    if x._ctx is None:
        raise RuntimeError('polygrad runtime has been disposed')
    return x


def svd(x, full_matrices=True):
    """Return U, singular values and Vh. Pass False for reduced factors."""
    return _tensor(x).svd(full_matrices)


def svdvals(x):
    """Return descending singular values."""
    return _tensor(x).svdvals()


def qr(x, mode='complete', *, stable=False):
    """Return Q, R or just R for mode='r'. Stable mode scales columns first."""
    return _tensor(x).qr(mode, stable=stable)


def eigh(x, UPLO='L'):
    """Return eigenvalues and eigenvectors of real symmetric matrices."""
    return _tensor(x).eigh(UPLO)


def eigvalsh(x, UPLO='L'):
    """Return ascending eigenvalues of real symmetric matrices."""
    return _tensor(x).eigvalsh(UPLO)


def lu(x):
    """Return P, L, U with x = P @ L @ U."""
    return _tensor(x).lu()


def cholesky(x, upper=False):
    """Factor positive definite matrices."""
    return _tensor(x).cholesky(upper)


def cholesky_solve(x, b, upper=False):
    """Solve using a Cholesky factor x."""
    return _tensor(x).cholesky_solve(b, upper)


def solve(x, b):
    """Solve x @ solution = b."""
    return _tensor(x).solve(b)


def solve_triangular(x, b, upper=False, transpose_a=False, unit_diagonal=False):
    """Solve a triangular system with vector or matrix right-hand sides."""
    return _tensor(x).solve_triangular(b, upper, transpose_a, unit_diagonal)


triangular_solve = solve_triangular


def lstsq(x, b, rcond=None):
    """Return the minimum-norm least-squares solution tensor."""
    return _tensor(x).lstsq(b, rcond)


def inv(x):
    """Invert nonsingular square matrices."""
    return _tensor(x).inv()


def pinv(x, rcond=None):
    """Moore-Penrose inverse with a relative singular value cutoff."""
    return _tensor(x).pinv(rcond)


def det(x):
    """Return the determinant of each square matrix."""
    return _tensor(x).det()


def slogdet(x):
    """Return the determinant sign and log absolute determinant."""
    return _tensor(x).slogdet()


def matrix_rank(x, *, atol=None, rtol=None, hermitian=False):
    """Count singular values exceeding max(atol, rtol * largest)."""
    return _tensor(x).matrix_rank(atol=atol, rtol=rtol, hermitian=hermitian)


def cond(x, p=None):
    """Return condition numbers in the matrix norm p, defaulting to 2."""
    return _tensor(x).cond(p)


def norm(x, ord=None, dim=None, keepdim=False):
    """Compute a vector or matrix norm. Default to the flattened 2-norm."""
    return _tensor(x).norm(ord, dim, keepdim)


def vector_norm(x, ord=2, dim=None, keepdim=False):
    """Compute a vector p-norm over the selected axes."""
    return _tensor(x).vector_norm(ord, dim, keepdim)


def matrix_norm(x, ord='fro', dim=(-2, -1), keepdim=False):
    """Compute a Frobenius, nuclear or induced matrix norm."""
    return _tensor(x).matrix_norm(ord, dim, keepdim)


def newton_schulz(x, steps, params, eps=1e-7):
    """Apply the odd Newton-Schulz polynomial to the normalized matrices."""
    return _tensor(x).newton_schulz(steps, params, eps)


def _bind_runtime(runtime):
    def bind(fn):
        @_wraps(fn)
        def call(x, *args, **kwargs):
            runtime._check_live()
            if _ptr_value(_tensor(x)._ctx) != _ptr_value(runtime._ctx):
                raise ValueError('linalg input belongs to another Runtime')
            return fn(x, *args, **kwargs)
        return call

    return _SimpleNamespace(**{name: bind(globals()[name]) for name in __all__})
