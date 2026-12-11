"""PSE stream initialization with legacy and current gpCAM constructors."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scattertools.infotheory.entropy import Entropy


class OptimizerInitializationTests(unittest.TestCase):
    def make_entropy(self):
        obj = Entropy.__new__(Entropy)
        obj.signal_estimate = 10
        obj.exp_par = pd.DataFrame({'lower_opt': [-1.0], 'upper_opt': [10.0]})
        obj.gpCAMstream = pd.DataFrame({
            'position': [np.array([2.0])], 'value': [4.0], 'variance': [0.1],
        })
        return obj

    def test_current_constructor_and_stream_refresh(self):
        class CurrentOptimizer:
            def __init__(self, init_hyperparameters, gp2Scale, args):
                self.hyperparameters = init_hyperparameters
                self.tell = Mock()

        obj = self.make_entropy()
        with patch('scattertools.infotheory.entropy.GPOptimizer', CurrentOptimizer):
            obj.gpcam_init_ae()
            optimizer = obj.my_ae
            np.testing.assert_allclose(optimizer.hyperparameters, [10.0, 2.2])
            np.testing.assert_allclose(obj.hyper_bounds, [[0.01, 100], [0.11, 1100]])
            self.assertEqual(obj.gpiteration, 1)
            x, y, v = optimizer.tell.call_args.args
            np.testing.assert_allclose(x, [[2.0]])
            np.testing.assert_allclose(y, [4.0])
            np.testing.assert_allclose(v, [0.1])
            self.assertFalse(optimizer.tell.call_args.kwargs['append'])
            obj.gpcam_init_ae(just_gpcamstream=True)
            self.assertIs(obj.my_ae, optimizer)
            self.assertEqual(optimizer.tell.call_count, 2)

    def test_legacy_flags_and_empty_stream(self):
        class LegacyOptimizer:
            def __init__(self, init_hyperparameters, gp2Scale, args,
                         calc_inv=True, ram_economy=True):
                self.flags = calc_inv, ram_economy
                self.tell = Mock()

        obj = self.make_entropy()
        obj.gpCAMstream = obj.gpCAMstream.iloc[:0]
        with patch('scattertools.infotheory.entropy.GPOptimizer', LegacyOptimizer):
            obj.gpcam_init_ae()
        self.assertEqual(obj.my_ae.flags, (False, False))
        obj.my_ae.tell.assert_not_called()
        self.assertEqual(obj.gpiteration, 0)


if __name__ == '__main__':
    unittest.main()
