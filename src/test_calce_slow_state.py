import unittest

import torch


class SlowStateTests(unittest.TestCase):
    def test_law_state_grows_and_trend_falls(self) -> None:
        from train_calce_slow_state import law_step

        loss = torch.tensor([0.1, 0.2])
        k = torch.tensor(0.002)
        nxt = law_step(loss, k)
        self.assertTrue(torch.all(nxt > loss))
        self.assertTrue(torch.allclose(nxt, loss * 1.002))

    def test_zero_query_link_matches_base_model(self) -> None:
        from gdn_model import build_gdn_model
        from train_calce_slow_state import SlowStateModel

        torch.manual_seed(1)
        base = build_gdn_model(multiscale=True, stage_query=True,
                               window_size=64, output_len=1, readout="last").eval()
        model = SlowStateModel(base).eval()
        x = torch.rand(2, 64, 1)
        loss = torch.rand(2)
        torch.testing.assert_close(model(x, loss), base(x).squeeze(-1))
        with torch.no_grad():
            model.link.weight.normal_(std=1.)
        self.assertFalse(torch.allclose(model(x, loss), base(x).squeeze(-1)))

    def test_residual_uses_window_std_without_window_mean(self) -> None:
        from train_calce_slow_state import decode, law_step

        z = torch.tensor([1.0])
        std = torch.tensor([0.02])
        q0 = torch.tensor([1.0])
        loss = torch.tensor([0.1])
        k = torch.tensor(0.002)
        expected = q0 - law_step(loss, k) + std * z
        torch.testing.assert_close(decode(z, std, q0, loss, k), expected)

    def test_k_and_link_receive_gradients(self) -> None:
        from gdn_model import build_gdn_model
        from train_calce_slow_state import SlowStateModel

        torch.manual_seed(2)
        base = build_gdn_model(multiscale=True, stage_query=True,
                               window_size=64, output_len=1, readout="last")
        model = SlowStateModel(base)
        x = torch.rand(2, 64, 1)
        loss = torch.rand(2)
        out = model(x, loss)
        (out.square().sum() + model.k_raw.square()).backward()
        self.assertIsNotNone(model.k_raw.grad)
        self.assertGreater(model.link.weight.grad.abs().sum().item(), 0)
