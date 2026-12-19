import numpy as np
import torch
import pytest
from scipy.sparse import csc_matrix
from src.corner_variable_projection import CornerSystem
from src.dc_schur import solve_coupled


@pytest.mark.parametrize("ids", [np.arange(3).repeat(8), np.arange(23) % 3])
def test_schur_equals_explicit_color_elimination(ids):
    r = np.random.default_rng(70)
    n = len(ids)
    a = r.random((n + 3, 9))
    jac = r.normal(size=(n, 3, 6))
    scale = 2.31
    j = np.zeros((len(a), 3, 24))
    for i, cam in enumerate(ids):
        j[i, :, cam * 6 : cam * 6 + 6] = jac[i] * scale
    j = j.reshape(-1, 24)
    h = j.T @ j + np.eye(24) * 2 + np.ones((24, 24))
    g = r.normal(size=24)
    cg = r.normal(size=(9, 3)) * 1.0e-5
    A = torch.tensor(a)
    system = CornerSystem(*torch.where(A > 0), A.flatten(), len(A), 0.03)
    dx, stats = solve_coupled(
        csc_matrix(h),
        g,
        system,
        torch.tensor(jac),
        ids,
        scale,
        torch.tensor(cg),
        tol=1e-10,
        maxiter=128,
    )
    aa = np.kron(a, np.eye(3))
    cc = aa.T @ aa + 0.03 * np.eye(27)
    cross = j.T @ aa
    schur = h - cross @ np.linalg.solve(cc, cross.T)
    expected = np.linalg.solve(
        schur, -g + cross @ np.linalg.solve(cc, cg.ravel() * scale)
    )
    np.testing.assert_allclose(dx, expected, atol=1e-8)
    assert stats["relative"] < 1.0e-8


def test_schur_restarts_only_when_needed_and_keeps_residual_gate():
    from scipy.sparse import eye
    from src.dc_schur import SchurConvergenceError

    a = torch.eye(8, dtype=torch.double) + torch.diag(torch.full((7,), .45, dtype=torch.double), 1)
    rows, cols = torch.where(a != 0)
    system = CornerSystem(rows, cols, a[rows, cols], 8, .01)
    args = (eye(6), np.zeros(6), system, torch.zeros(8, 3, 6, dtype=torch.double),
            np.zeros(8, dtype=int), 1., torch.eye(8, 3, dtype=torch.double))
    with pytest.raises(SchurConvergenceError):
        solve_coupled(*args, maxiter=1)
    _, log = solve_coupled(*args, maxiter=4)
    assert 4 < log["iterations"] <= 8
    assert log["relative"] < .01
