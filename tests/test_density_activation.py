import torch

from src.density_activation import exp_linear_11


def test_large_positive_density_has_finite_unit_gradient():
    x = torch.tensor([-100.,-2.,0.,1.,1.1,2.,95.,100.,1000.],requires_grad=True)
    y = exp_linear_11(x)
    y.sum().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    torch.testing.assert_close(y[x>1.1],x.detach()[x>1.1])
    torch.testing.assert_close(x.grad[x>1.1],torch.ones_like(x.grad[x>1.1]))
    expected = torch.exp(.909090909091*x.detach()[x<=1.1]-.904689820196)
    torch.testing.assert_close(y[x<=1.1],expected)
    torch.testing.assert_close(x.grad[x<=1.1],.909090909091*expected)
