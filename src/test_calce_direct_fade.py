"""Focused tests for the CALCE direct-rate diagnostic."""
import unittest

import numpy as np
import torch


class DirectFadeTests(unittest.TestCase):
    def test_labels_stay_inside_prefix_and_use_full_horizon(self) -> None:
        from train_calce_direct_fade import rate_windows

        seq = np.array([1.0, 0.875, 0.75, 0.625, 99.0])
        windows, rates = rate_windows(seq, 2, 4, 2)
        np.testing.assert_array_equal(windows[:, :, 0], [[1, 0.875]])
        np.testing.assert_array_equal(rates, [0.125])

    def test_rising_capacity_has_zero_fade_target(self) -> None:
        from train_calce_direct_fade import rate_windows

        _, rates = rate_windows(np.ones(4), 2, 4, 2)
        np.testing.assert_array_equal(rates, [0])
        _, rates = rate_windows(np.arange(4), 2, 4, 2)
        np.testing.assert_array_equal(rates, [0])

    def test_rate_is_positive_with_gradient(self) -> None:
        from train_calce_direct_fade import positive_rate

        raw = torch.tensor([-2., 0., 2.], requires_grad=True)
        rate = positive_rate(raw)
        self.assertTrue(torch.all(rate > 0))
        rate.sum().backward()
        self.assertTrue(torch.all(raw.grad > 0))

    def test_rate_uses_learnable_scale(self) -> None:
        from train_calce_direct_fade import positive_rate

        raw = torch.tensor([0.0])
        scale = torch.tensor([0.0])
        self.assertAlmostEqual(float(positive_rate(raw, scale)), 0.4805,
                               places=3)

    def test_head_state_uses_the_physical_state(self) -> None:
        from gdn_model import build_gdn_model

        m = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                            window_size=16, output_len=1, readout="last",
                            phys_head_state=True).eval()
        x = torch.ones(2, 16, 1) * 0.8
        with torch.no_grad():
            a = m(x, phys_q=torch.zeros(2, 1))
            b = m(x, phys_q=torch.ones(2, 1))
        self.assertFalse(torch.allclose(a, b))

    def test_metrics_use_ah_and_do_not_impute_missing_eol(self) -> None:
        from train_calce_direct_fade import score

        result = score(np.array([0.9, 0.8]), np.array([0.8, 0.6]), 0.77)
        self.assertAlmostEqual(result['mse_ah2'], 0.025)
        self.assertIsNone(result['ae'])

    def test_ae_is_absolute(self) -> None:
        from train_calce_direct_fade import score

        result = score(np.array([0.8, 0.7, 0.6]), np.array([0.9, 0.8, 0.7]), 0.77)
        self.assertEqual(result['ae'], 1)
        self.assertAlmostEqual(result['ae_per_step'], 1 / 3)
