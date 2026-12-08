"""Compare local blocked attention against the pinned Transformers forward."""
import importlib.util
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "MPS required")
class BlockedEncoderAttentionTests(unittest.TestCase):
    def test_matches_eager_with_mask_and_remainder_block(self):
        from transformers import T5Config, T5ForConditionalGeneration

        path = Path(__file__).resolve().parents[1] / "scripts/_phase2_attention.py"
        spec = importlib.util.spec_from_file_location("local_phase2_attention", path)
        local = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(local)

        torch.manual_seed(27)
        config = T5Config(
            vocab_size=128, d_model=64, d_ff=96, d_kv=16, num_heads=4,
            num_layers=2, num_decoder_layers=2, pad_token_id=0, decoder_start_token_id=0,
        )
        model = T5ForConditionalGeneration(config).eval().to("mps", dtype=torch.float16)
        ids = torch.arange(97, device="mps").reshape(1, -1)
        attention_mask = (ids < 92).long()
        decoder_ids = torch.tensor([[0, 42, 13]], device="mps")
        with torch.inference_mode():
            eager = model(input_ids=ids, attention_mask=attention_mask, decoder_input_ids=decoder_ids).logits
            local.block_encoder_attention(model, threshold=64, block_size=16)
            blocked = model(input_ids=ids, attention_mask=attention_mask, decoder_input_ids=decoder_ids).logits
        torch.mps.synchronize()
        torch.testing.assert_close(eager.cpu(), blocked.cpu(), atol=2e-3, rtol=2e-3)
        self.assertTrue(torch.equal(eager.argmax(dim=-1).cpu(), blocked.argmax(dim=-1).cpu()))


if __name__ == "__main__":
    unittest.main()
