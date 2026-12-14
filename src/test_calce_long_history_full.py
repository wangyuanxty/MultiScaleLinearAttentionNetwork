import unittest

import torch


class LongHistoryTrainingTests(unittest.TestCase):
    def test_prefix_cut_matches_full_scan_and_keeps_recent_gradient(self):
        from diag_calce_long_query_wq import coarse_state
        from gdn_model import build_gdn_model
        from train_calce_long_history_full import training_state

        model = build_gdn_model(multiscale=True, stage_query=True,
                                window_size=64, output_len=1, readout='last').eval()
        history = torch.rand(2, 96, 1, requires_grad=True)
        state = training_state(model, history, 64)
        torch.testing.assert_close(state, coarse_state(model, history), atol=1e-6, rtol=1e-5)
        state.square().sum().backward()
        self.assertEqual(history.grad[:, :-64].abs().sum().item(), 0)
        self.assertGreater(history.grad[:, -64:].abs().sum().item(), 0)
