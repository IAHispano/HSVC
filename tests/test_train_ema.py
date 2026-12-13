"""Regression tests for the moving average exported by HSVC training."""

import copy

import torch

from hsvc.vc.train import update_ema


def test_ema_does_not_move_unchanged_parameters():
    model = torch.nn.Linear(32, 8)
    with torch.no_grad():
        model.weight.copy_(torch.linspace(-1, 1, model.weight.numel()).view_as(model.weight))
    model.weight.requires_grad_(False)
    ema = copy.deepcopy(model).requires_grad_(False)
    initial = model.weight.clone()

    for step in range(32):
        update_ema(ema, model, decay=min(0.995, (1 + step) / (10 + step)))

    assert torch.equal(ema.weight, initial)
    assert torch.equal(model.weight, initial)
    assert torch.equal(ema.bias, model.bias)


def test_ema_tracks_new_weights_without_modifying_training_parameters():
    model = torch.nn.Linear(2, 1, bias=False)
    ema = copy.deepcopy(model).requires_grad_(False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, -1.0]]))
        ema.weight.copy_(torch.tensor([[0.0, 3.0]]))

    update_ema(ema, model, decay=0.75)

    torch.testing.assert_close(ema.weight, torch.tensor([[0.5, 2.0]]))
    torch.testing.assert_close(model.weight, torch.tensor([[2.0, -1.0]]))
    assert ema.weight.grad_fn is None
