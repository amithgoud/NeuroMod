import torch

from neuromod.models import Baseline, Modulated, optimizer


def test_classifier_and_neutral_equivalence():
    baseline = Baseline()
    neutral = Modulated(1, 0)
    neutral.load_state_dict(baseline.state_dict())
    x = torch.randn(8, 20)
    logits = neutral(x)
    assert logits.shape == (8, 2)
    torch.testing.assert_close(logits, baseline(x), rtol=0, atol=0)
    logits.sum().backward()
    assert all(p.grad.isfinite().all() for p in neutral.parameters())
    altered = Modulated(2, 1)
    altered.load_state_dict(baseline.state_dict())
    assert not torch.allclose(altered(x), logits)
    torch.testing.assert_close(altered.mask, torch.cat([torch.ones(5), torch.zeros(15)]))
    x[:, 5:] += 10
    torch.testing.assert_close(altered(x), altered(x * altered.mask))


def test_sgd_multiplier():
    model = torch.nn.Linear(1, 1, bias=False)
    original = model.weight.detach().clone()
    model.weight.grad = torch.full_like(model.weight, 3)
    optimizer(model, 0.05, 1.5).step()
    torch.testing.assert_close(model.weight, original - 0.225)
