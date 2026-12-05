import unittest
import numpy as np
import torch
from bundle import AttentionFocalBundle, bundle_features, focal_loss

torch.set_num_threads(6)


class BundleTests(unittest.TestCase):
    def test_features_preserve_union_and_position_cues(self):
        x = bundle_features(["A" * 23], ["T" + "A" * 22])
        self.assertEqual(x.shape, (1, 23, 7))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_array_equal(x[0, :, 4], [1] + [0] * 22)
        np.testing.assert_array_equal(x[0, :, 5], [0] * 20 + [1] * 3)
        np.testing.assert_allclose(x[0, :, 6], np.linspace(0, 1, 23))

    def test_focal_loss_at_known_probability(self):
        logits = torch.zeros(2, requires_grad=True)
        loss = focal_loss(logits, torch.tensor([0., 1.]))
        self.assertAlmostEqual(loss.item(), .5 * .25 * np.log(2), places=6)
        loss.backward()
        self.assertGreater(logits.grad[0].item(), 0)
        self.assertLess(logits.grad[1].item(), 0)

    def test_extreme_logits_are_finite(self):
        logits = torch.tensor([-1000., 1000.], requires_grad=True)
        loss = focal_loss(logits, torch.tensor([1., 0.]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_model_shape_and_attention_gradients(self):
        torch.manual_seed(42)
        model = AttentionFocalBundle()
        logits = model(torch.rand(8, 23, 7))
        self.assertEqual(logits.shape, (8,))
        focal_loss(logits, torch.arange(8).remainder(2).float()).backward()
        grad = model.attention[-1].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
