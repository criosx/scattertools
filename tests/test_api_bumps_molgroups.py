"""Regression checks for legacy and modern molgroups extraction."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from scattertools.support.api_bumps import CBumpsAPI


def profile(name, value=1.0):
    return {
        'header': f'Box2Err {name} nf {value}',
        'zaxis': np.arange(3.0),
        'area': np.full(3, value),
        'sl': np.full(3, 2 * value),
        'sld': np.full(3, 3 * value),
    }


class LoadMolgroupsTests(unittest.TestCase):
    def setUp(self):
        self.api = CBumpsAPI.__new__(CBumpsAPI)

    def test_legacy_exports_take_precedence(self):
        problem = SimpleNamespace(
            moldat={'bilayer': profile('bilayer')}, results={'bilayer': {'volume': 5.0}}
        )
        groups, results = self.api.fnLoadMolgroups(problem)
        self.assertEqual(groups['bilayer']['headerdata'],
                         {'Type': 'Box2Err', 'ID': 'bilayer', 'nf': '1.0'})
        np.testing.assert_array_equal(groups['bilayer']['area'], [1, 1, 1])
        self.assertIs(results, problem.results)

    def test_missing_molgroups(self):
        self.assertEqual(self.api.fnLoadMolgroups(), (None, None))
        self.assertEqual(self.api.fnLoadMolgroups(SimpleNamespace(models=[])), (None, None))
        model = SimpleNamespace(sample=SimpleNamespace())
        self.assertEqual(self.api.fnLoadMolgroups(SimpleNamespace(models=[model])), (None, None))

    def test_modern_groups_refresh_and_use_first_contrast(self):
        current = [1.0]

        def make_group(name, write_results=True):
            def write_profiles(data, group_name, z):
                data[group_name] = profile(group_name, current[0])
                return data

            def write_derived(data, group_name):
                if write_results:
                    data[group_name] = {'volume': current[0]}
                return data

            return SimpleNamespace(
                name=name,
                _stored_profile={'zaxis': np.arange(3.0), 'referencepoints': {'center': 2.0}},
                _molgroup=SimpleNamespace(fnWriteGroup2Dict=Mock(side_effect=write_profiles),
                                         fnWriteResults2Dict=Mock(side_effect=write_derived)),
            )

        base, added, overlay = [make_group(n, n != 'overlay')
                                for n in ('base', 'added', 'overlay')]
        layer = SimpleNamespace(base_group=base, add_groups=[added], overlay_groups=[overlay])
        model = SimpleNamespace(sample=SimpleNamespace(molgroups_layer=layer),
                                update=Mock(), nllf=Mock())
        second_model = SimpleNamespace(sample=SimpleNamespace(molgroups_layer=layer),
                                       update=Mock(), nllf=Mock())
        problem = SimpleNamespace(models=[model, second_model])
        groups, results = self.api.fnLoadMolgroups(problem)
        self.assertEqual(set(groups), {'base', 'added', 'overlay'})
        self.assertEqual(results['base'], {'volume': 1.0, 'center': 2.0})
        self.assertEqual(results['overlay'], {'center': 2.0})
        model.update.assert_called_once()
        model.nllf.assert_called_once()
        second_model.nllf.assert_not_called()
        self.assertFalse(hasattr(problem, 'moldat'))

        current[0] = 4.0
        new_groups, new_results = self.api.fnLoadMolgroups(problem)
        np.testing.assert_array_equal(new_groups['base']['area'], [4, 4, 4])
        np.testing.assert_array_equal(groups['base']['area'], [1, 1, 1])
        self.assertEqual(new_results['base']['volume'], 4.0)
        self.assertEqual(results['base']['volume'], 1.0)

        # Mixed experiments may have non-molgroups samples before the desired part.
        mixed = SimpleNamespace(parts=[SimpleNamespace(sample=None), model],
                                update=Mock(), nllf=Mock())
        problem.models = [mixed]
        problem.moldat = None
        problem.results = None
        mixed_groups, _ = self.api.fnLoadMolgroups(problem)
        self.assertEqual(set(mixed_groups), set(groups))
        mixed.nllf.assert_called_once()


if __name__ == '__main__':
    unittest.main()
