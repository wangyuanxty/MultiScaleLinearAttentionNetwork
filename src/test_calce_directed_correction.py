import unittest

import torch


class DirectedCorrectionTests(unittest.TestCase):
    def test_zero_lambda_is_identity(self) -> None:
        from train_calce_directed_correction import corrected_z

        z = torch.tensor([0.5, -1.0])
        drop = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = corrected_z(z, drop, torch.tensor(-20.0), 1.0, 1e-3).squeeze(-1)
        torch.testing.assert_close(out, z)

    def test_positive_drop_only_lowers_and_gradients_reach_lambda(self) -> None:
        from train_calce_directed_correction import corrected_z

        z = torch.tensor([0.5, -1.0])
        drop = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        lam = torch.tensor(0.0, requires_grad=True)
        out = corrected_z(z, drop, lam, 1.1, 1e-3).squeeze(-1)
        self.assertTrue(torch.all(out <= z))
        out.sum().backward()
        self.assertGreater(lam.grad.abs().item(), 0)

    def test_disabled_link_matches_base_even_with_large_gate(self) -> None:
        from gdn_model import build_gdn_model
        from train_calce_directed_correction import DirectedCorrection

        torch.manual_seed(1)
        model = build_gdn_model(multiscale=True, stage_query=True,
                                window_size=32, output_len=1, readout="last").eval()
        head = torch.nn.Linear(model.cross_stage[0].W_q.out_features, 2)
        torch.nn.init.constant_(head.bias, 2.0)
        linked = DirectedCorrection(model, head, unit=1.1).eval()
        with torch.no_grad():
            linked.lambda_raw.fill_(2.0)
            x = torch.rand(2, 32, 1)
            base = model(x).squeeze(-1)
            self.assertTrue(torch.all(linked(x)[0] < base))
            torch.testing.assert_close(linked(x, enabled=False)[0], base)
