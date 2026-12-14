import unittest

import torch


class LongQueryProbeTests(unittest.TestCase):
    def test_alignment_preserves_recent_patches(self) -> None:
        from diag_calce_long_query_probe import aligned_history

        history = torch.arange(501)
        aligned = aligned_history(history, 64, 8)
        self.assertEqual(len(aligned), 496)
        torch.testing.assert_close(aligned[-64:], history[-64:])

    def test_query_starts_at_original_and_only_learns_gate(self) -> None:
        from diag_calce_long_query_probe import mix_state

        local = torch.tensor([2.])
        older = torch.tensor([5.])
        gate = torch.tensor(0., requires_grad=True)
        mixed = mix_state(local, older, gate)
        torch.testing.assert_close(mixed, local)
        mixed.sum().backward()
        torch.testing.assert_close(gate.grad, torch.tensor(3.))
