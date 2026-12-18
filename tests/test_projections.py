"""Run with python -m unittest discover -s tests. No video codecs or weights needed."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
import weakref

import torch
from safetensors.torch import load, save

# Load the model directly so this CPU test doesn't import the video pipeline.
path = Path(__file__).resolve().parents[1] / "swiftvr/models/transformer.py"
spec = importlib.util.spec_from_file_location("swiftvr_transformer", path)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


def storage_bytes(module):
    storages = {p.untyped_storage().data_ptr(): p.untyped_storage().nbytes()
                for p in module.parameters()}
    return sum(storages.values())


class ProjectionTest(unittest.TestCase):
    def test_round_trip(self):
        for kind in ("self", "cross", "image"):
            with self.subTest(kind=kind):
                self.check_attention(kind)

    def check_attention(self, kind):
        torch.manual_seed(123)
        attn = model.WanAttention(
            dim=16, heads=2, dim_head=8, processor=model.WanAttnProcessor(),
            cross_attention_dim_head=None if kind == "self" else 8,
            added_kv_proj_dim=16 if kind == "image" else None,
        ).eval().requires_grad_(False)
        x = torch.randn(1, 12, 16)
        context = None if kind == "self" else torch.randn(1, 516, 16)
        expected = attn(x, context)
        checkpoint = save(attn.state_dict())
        size = storage_bytes(attn)
        old = weakref.ref(attn.to_k.weight)
        attn.fuse_projections()
        attn.fuse_projections()
        self.assertIsNone(old())
        self.assertTrue(attn.fused_projections)
        self.assertEqual(storage_bytes(attn), size)
        self.assertFalse(any(p.requires_grad for p in attn.parameters()))
        torch.testing.assert_close(attn(x, context), expected)
        torch.testing.assert_close(load(save(attn.state_dict())), load(checkpoint))
        for param in attn.parameters():
            param.zero_()
        attn.load_state_dict(load(checkpoint), strict=True)
        torch.testing.assert_close(attn(x, context), expected)
        attn.double()
        self.assertEqual(storage_bytes(attn), size * 2)
        attn.unfuse_projections()
        attn.unfuse_projections()
        self.assertEqual(attn.to_k.weight.dtype, torch.float64)
        torch.testing.assert_close(attn.float()(x, context), expected)

    def test_prepared_transformer_checkpoint(self):
        transformer = model.WanTransformer3DModel(
            num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
            text_dim=32, freq_dim=16, ffn_dim=48, num_layers=2, self_attn_window_hw=(3, 3),
        )
        size = storage_bytes(transformer)
        transformer.prepare_for_inference("sdpa")
        self.assertEqual(storage_bytes(transformer), size)
        args = torch.randn(1, 4, 2, 10, 14), torch.ones(1), torch.randn(1, 6, 32)
        expected = transformer(*args).sample
        with tempfile.TemporaryDirectory() as directory:
            transformer.save_pretrained(directory)
            restored = model.WanTransformer3DModel.from_pretrained(directory)
        restored.prepare_for_inference("sdpa")
        torch.testing.assert_close(restored(*args).sample, expected)
        restored.unfuse_qkv_projections()
        torch.testing.assert_close(restored(*args).sample, expected, rtol=1e-4, atol=1e-5)

    def test_shifted_windows(self):
        model.set_attention_backend("sdpa")
        attn = model.WanAttention(
            dim=16, heads=2, dim_head=8,
            processor=model.WanShiftWindow2DInferProcessor(window_hw=(3, 3)),
        ).eval()
        attn._thw = (2, 5, 7)
        attn._do_shift = True
        x = torch.randn(1, 70, 16)
        with torch.inference_mode():
            expected = attn(x.clone())
        attn.fuse_projections()
        with torch.inference_mode():
            torch.testing.assert_close(attn(x.clone()), expected)


if __name__ == "__main__":
    unittest.main()
