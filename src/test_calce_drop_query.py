import unittest

import torch


class DropQueryTests(unittest.TestCase):
    def test_zero_projection_matches_original_and_link_is_trainable(self) -> None:
        from gdn_model import build_gdn_model
        from train_calce_drop_query import DropQuery

        torch.manual_seed(1)
        model = build_gdn_model(multiscale=True, stage_query=True, window_size=64,
                                output_len=1, readout='last').eval()
        head = torch.nn.Linear(model.cross_stage[0].W_q.out_features, 2)
        linked = DropQuery(model, head).eval()
        x = torch.rand(2, 64, 1)
        raw, drop = linked(x)
        torch.testing.assert_close(raw, model(x).squeeze(-1))
        self.assertEqual(drop.shape, (2, 2))
        raw.square().sum().backward()
        self.assertGreater(linked.projection.weight.grad.abs().sum().item(), 0)

    def test_nonzero_link_changes_prediction_and_can_be_disabled(self) -> None:
        from gdn_model import build_gdn_model
        from train_calce_drop_query import DropQuery

        torch.manual_seed(2)
        model = build_gdn_model(multiscale=True, stage_query=True, window_size=64,
                                output_len=1, readout='last').eval()
        head = torch.nn.Linear(model.cross_stage[0].W_q.out_features, 2)
        linked = DropQuery(model, head).eval()
        with torch.no_grad():
            linked.projection.weight.normal_(std=2.)
            head.bias.fill_(2.)
            x = torch.rand(2, 64, 1)
            on, drop_on = linked(x)
            off, drop_off = linked(x, enabled=False)
            torch.testing.assert_close(off, model(x).squeeze(-1))
            torch.testing.assert_close(drop_on, drop_off)
            self.assertGreater((on - off).abs().max().item(), 1e-7)
