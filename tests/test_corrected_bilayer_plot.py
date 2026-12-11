"""Regression coverage for legacy and nested bilayer profile names."""

import contextlib
import io
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from scattertools.support.molstat import CMolStat


class CorrectedBilayerPlotTests(unittest.TestCase):
    def make_fit(self, prefix='bilayer.', protein='protein', oxide=True):
        fit = CMolStat.__new__(CMolStat)
        z = np.linspace(0, 10, 101)
        areas = {
            'substrate': 0.5 * (1 - np.tanh((z - 1) * 3)),
            'bME': 0.1 * np.exp(-(z - 2)**2),
            'headgroup1_1': 0.1 * np.exp(-(z - 3)**2),
            'headgroup2_1': 0.1 * np.exp(-(z - 7)**2),
            'methylene1_1': 0.6 * np.exp(-(z - 4)**2),
            'methylene2_1': 0.6 * np.exp(-(z - 6)**2),
        }
        for name in ('tether_bme', 'tether_free', 'tether_hg', 'tether_methylene',
                     'tether_methyl', 'methyl1_1', 'methyl2_1'):
            areas[name] = np.zeros_like(z)
        if oxide:
            areas['siox'] = np.zeros_like(z)

        def profile(area):
            return dict(zaxis=z, area=np.array([area, area]),
                        sl=np.zeros((2, len(z))), sld=np.zeros((2, len(z))))

        groups = {prefix + name: profile(area) for name, area in areas.items()}
        groups[protein] = profile(0.05 * np.exp(-(z - 5)**2))
        fit.diStatResults = {'Molgroups': groups}
        fit.Interactor = SimpleNamespace(fnSaveSingleColumns=Mock())
        return fit

    def calculate(self, fit, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            fit.corrected_bilayer_plot(plot=False, **kwargs)
        return fit.Interactor.fnSaveSingleColumns.call_args.args[1]

    def test_nested_names_without_molecular_oxide_match_legacy(self):
        legacy = self.calculate(self.make_fit())
        modern = self.calculate(self.make_fit('blmprot.blms.bilayer.',
                                              'blmprot.proteins.protein', oxide=False))
        for key in legacy:
            self.assertTrue(np.all(np.isfinite(modern[key])), key)
            np.testing.assert_allclose(modern[key], legacy[key], err_msg=key)
        np.testing.assert_allclose(modern['siox_corr_cvo'], 0)
        self.assertGreater(modern['protein_corr_cvo'].max(), 0)

    def test_missing_required_group_fails_before_saving(self):
        fit = self.make_fit()
        del fit.diStatResults['Molgroups']['bilayer.tether_methyl']
        with self.assertRaisesRegex(ValueError, 'tether_methyl'):
            self.calculate(fit)
        fit.Interactor.fnSaveSingleColumns.assert_not_called()

    def test_ambiguous_protein_requires_explicit_name(self):
        fit = self.make_fit()
        fit.diStatResults['Molgroups']['other.protein'] = fit.diStatResults['Molgroups']['protein']
        with self.assertRaisesRegex(ValueError, 'protein_group'):
            self.calculate(fit)
        self.calculate(fit, protein_group='protein')
