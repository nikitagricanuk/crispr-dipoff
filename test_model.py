"""Regression checks for checkpoint compatibility, information loss and GA fixes."""
import ast
import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from model import RNN_Model_Generic, encode


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(6)


def notebook_definition(path, name):
    notebook = json.loads(path.read_text())
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and ("def " + name in source or "class " + name in source):
            tree = ast.parse(source)
            node = next(n for n in tree.body if getattr(n, "name", None) == name)
            return ast.Module(body=[node], type_ignores=[])
    raise KeyError(name)


class ModelTests(unittest.TestCase):
    def test_released_checkpoint_prediction_parity(self):
        scope = dict(torch=torch, nn=nn, device=torch.device("cpu"))
        tree = notebook_definition(ROOT / "Predict with LSTM Model.ipynb", "RNN_Model_Generic")
        exec(compile(tree, "notebook", "exec"), scope)
        config = dict(vocab_size=0, emb_size=4, hidden_size=512, lstm_layers=1,
                      bi_lstm=True, reshape=False, number_hidder_layers=2, dropout_prob=.4)
        original = scope["RNN_Model_Generic"](config, "LSTM").eval()
        current = RNN_Model_Generic().eval()
        weights = torch.load(ROOT / "Trained Models/best_lstm_model.pth",
                             map_location="cpu", weights_only=True)
        original.load_state_dict(weights)
        current.load_state_dict(weights)
        x = torch.rand(3, 23, 4)
        with torch.no_grad():
            torch.testing.assert_close(original(x), current(x).softmax(1))

    def test_ordered_encoding_retains_direction(self):
        a, b = "A" * 23, "T" + "A" * 22
        np.testing.assert_array_equal(encode([a], [b]), encode([b], [a]))
        self.assertFalse(np.array_equal(encode([a], [b], True), encode([b], [a], True)))
        with self.assertRaises(ValueError):
            encode(["N" * 23], [b])

    def test_bidirectional_summary_uses_both_ends(self):
        model = RNN_Model_Generic(hidden_size=8, summary="final").eval()
        x = torch.rand(2, 23, 4)
        with torch.no_grad():
            out, (h, _) = model.lstm(x)
            torch.testing.assert_close(h[-2], out[:, -1, :8])
            torch.testing.assert_close(h[-1], out[:, 0, 8:])
            self.assertFalse(torch.allclose(h[-1], out[:, -1, 8:]))
            expected = torch.cat((out[:, -1, :8], out[:, 0, 8:]), 1)
            for layer in model.hidden_layers:
                expected = layer(expected)
            torch.testing.assert_close(model(x), model.output(expected))

    def test_tournament_returns_best(self):
        tree = notebook_definition(ROOT / "RNN Experiments/Genetic_Algorithm_RNNs V3.ipynb",
                                   "tournament_selection")
        scope = dict(random=random)
        exec(compile(tree, "notebook", "exec"), scope)
        class Individual:
            def __init__(self, score):
                self.score = score
            def fitness(self):
                return self.score
        best, middle, last = Individual(10), Individual(5), Individual(1)
        with patch.object(random, "choice", side_effect=[middle, best, last]):
            self.assertIs(scope["tournament_selection"]([best, middle, last]), best)

    def test_mismatch_feature(self):
        a, b = "A" * 23, "T" + "A" * 22
        features = encode([a], [b], mismatch=True)
        np.testing.assert_array_equal(features[0, :, 4], [1] + [0] * 22)
        np.testing.assert_array_equal(features[:, :, :4], encode([a], [b]))

    def test_uniform_attention_equals_mean_pooling(self):
        model = RNN_Model_Generic(hidden_size=8, summary="attention").eval()
        model.attention.weight.data.zero_()
        x = torch.rand(2, 23, 4)
        with torch.no_grad():
            sequence, _ = model.lstm(x)
            expected = sequence.mean(1)
            for layer in model.hidden_layers:
                expected = layer(expected)
            torch.testing.assert_close(model(x), model.output(expected))


if __name__ == "__main__":
    unittest.main()
