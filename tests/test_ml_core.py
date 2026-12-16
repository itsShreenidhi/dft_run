import unittest
import numpy as np
import pandas as pd
from ml_core import composition_features, composition_signature, dft_batch_priority, evaluate_target, parse_formula, property_target_columns

class FormulaTests(unittest.TestCase):
    def test_stoichiometry_and_groups(self):
        self.assertEqual(parse_formula('Ti3Al'), {'Ti': 3.0, 'Al': 1.0})
        p = parse_formula('Ti3CrNi2(PO4)6')
        self.assertEqual(p['P'], 6.0)
        self.assertEqual(p['O'], 24.0)
        self.assertAlmostEqual(composition_features('Al2O3')['frac_Al'], 0.4)
        self.assertEqual(composition_signature('TiAl'), composition_signature('Al2Ti2'))

    def test_rejects_invalid_formula(self):
        for formula in ('', 'Ti(Al', 'Ti0', 'Xx2'):
            with self.assertRaises(ValueError): parse_formula(formula)

class EvaluationTests(unittest.TestCase):
    def test_target_discovery_excludes_numeric_identifiers(self):
        frame=pd.DataFrame({'material_id':[101,102], 'entry_id':[3,4], 'spacegroup':[1,2], 'density':[4.1,4.2], 'Youngs modulus (GPa)':[110,120]})
        self.assertEqual(property_target_columns(frame), ['density','Youngs modulus (GPa)'])

    def test_grouped_evaluation_and_baselines(self):
        formulas = [f'Ti{i}Al20' for i in range(1, 21)] + ['Al40Ti2']
        frame = pd.DataFrame({'formula': formulas, 'target': np.arange(len(formulas), dtype=float)})
        result = evaluate_target(frame, 'formula', 'target', .2, 13)
        m = result['metrics']
        self.assertGreater(m['train_unique_formulas'], 0)
        self.assertGreater(m['test_unique_formulas'], 0)
        self.assertEqual({composition_signature(f) for f in result['train_formulas']}.intersection({composition_signature(f) for f in result['formulas']}), set())
        for key in ('r2', 'mae', 'median_absolute_error', 'rmse', 'baseline_mae', 'baseline_rmse', 'explained_variance', 'smape_percent'):
            self.assertTrue(np.isfinite(m[key]), key)
        self.assertIn(m['selected_model'], m['model_comparison'])
        batch=dft_batch_priority(['TiAl','Ti2Al','Ti3Al'], result['train_formulas'], result['model'])
        self.assertEqual(len(batch), 3)
        self.assertTrue(batch['priority'].between(0,1).all())

if __name__ == '__main__': unittest.main()

