import unittest

import torch


class CarryTests(unittest.TestCase):
    def test_chunked_coarse_state_matches_original_scan(self) -> None:
        from diag_calce_long_query_wq import continue_state
        from gdn_v2 import GDN2Block

        torch.manual_seed(1)
        block = GDN2Block(d_model=16, head_dim=4, num_heads=2).eval()
        x = torch.randn(2, 15, 16)
        with torch.no_grad():
            _, expected = block(x, return_state=True)
            carry = None
            for chunk in x.split([1, 2, 5, 7], dim=1):
                carry = continue_state(block, chunk, carry)
            torch.testing.assert_close(carry[0], expected, rtol=1e-5, atol=1e-6)
