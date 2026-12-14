import unittest

import torch


class RateHeadTests(unittest.TestCase):
    def test_rate_head_starts_at_zero_and_receives_gradient(self) -> None:
        from gdn_model import build_gdn_model
        from train_calce_rate_head import RateHeadModel

        torch.manual_seed(1)
        base = build_gdn_model(multiscale=True, stage_query=True,
                               window_size=64, output_len=1, readout="last")
        model = RateHeadModel(base)
        x = torch.rand(2, 64, 1)
        loss = torch.rand(2)
        _, delta = model(x, loss, return_delta=True)
        torch.testing.assert_close(delta, torch.zeros(2))
        delta.sum().backward()
        self.assertGreater(model.dk.weight.grad.abs().sum().item(), 0)

    def test_softplus_shift_starts_zero_and_stays_nonnegative(self) -> None:
        from gdn_model import build_gdn_model
        from train_calce_rate_head import RateHeadModel

        torch.manual_seed(3)
        base = build_gdn_model(multiscale=True, stage_query=True,
                               window_size=64, output_len=1, readout="last")
        model = RateHeadModel(base, 1.0, "softplus_shift")
        x = torch.rand(2, 64, 1)
        loss = torch.rand(2)
        _, delta = model(x, loss, return_delta=True)
        torch.testing.assert_close(delta, torch.zeros(2), atol=1e-6, rtol=0)
        with torch.no_grad():
            model.dk.weight.normal_(std=1.)
        _, delta = model(x, loss, return_delta=True)
        self.assertTrue(torch.all(delta >= -1e-6))

    def test_nonzero_rate_head_changes_the_carried_rate(self) -> None:
        from gdn_model import build_gdn_model
        from train_calce_rate_head import RateHeadModel

        torch.manual_seed(2)
        base = build_gdn_model(multiscale=True, stage_query=True,
                               window_size=64, output_len=1, readout="last")
        model = RateHeadModel(base)
        with torch.no_grad():
            model.dk.weight.normal_(std=1.)
        x = torch.rand(2, 64, 1)
        loss = torch.rand(2)
        _, delta = model(x, loss, return_delta=True)
        self.assertFalse(torch.all(delta == 0))