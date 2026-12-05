"""학습을 실행하지 않는 입력·호출 연결 검사. 모든 임시 데이터와 결과는 임시 폴더에 둡니다."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

import run
from src.data import load_experiment_inputs
from src.features import FEATURE_NAMES


class EntryPointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='thor-integration-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.data_dir = self.root / 'shared'
        self.data_dir.mkdir()
        rows = []
        for split in ('train', 'validation', 'test'):
            for label in range(-1, 95):
                rows.append({
                    'sample_id': f'{split}_{label}', 'url_id': label * 10,
                    'site_label': label, 'is_monitored': int(label >= 0), 'split': split,
                    **{name: float(i + label + 2) for i, name in enumerate(FEATURE_NAMES)},
                })
        self.table = pd.DataFrame(rows)
        # 원본과 다른 후보 순서를 사용해 로더가 순서를 바꾸지 않는지 확인합니다.
        self.settings = {
            'closed_features': list(reversed(FEATURE_NAMES[:15])),
            'open_features': FEATURE_NAMES[10:25],
        }
        self.write_input()
        for cls in (RandomForestClassifier, LogisticRegression, SVC):
            guard = patch.object(cls, 'fit', side_effect=AssertionError('이 검사는 학습을 실행하면 안 됩니다.'))
            guard.start()
            self.addCleanup(guard.stop)

    def write_input(self):
        self.table.to_csv(self.data_dir / 'features_40_with_labels_and_splits.csv', index=False)
        (self.data_dir / 'selection_settings.json').write_text(json.dumps(self.settings))

    def invoke(self, experiment, strategy, *extra):
        argv = ['run.py', '--experiment', experiment, '--strategy', strategy,
                '--data-dir', str(self.data_dir), *map(str, extra)]
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
            return run.main()

    def test_loader_preserves_rows_features_and_targets(self):
        for experiment in ('closed_world', 'open_binary', 'open_multiclass'):
            inputs = load_experiment_inputs(data_dir=self.data_dir, experiment=experiment)
            key = 'closed_features' if experiment == 'closed_world' else 'open_features'
            self.assertEqual(inputs['features'], self.settings[key])
            for split, part in inputs['parts'].items():
                expected = self.table.loc[self.table['split'].eq(split)]
                if experiment == 'closed_world':
                    expected = expected.loc[expected.is_monitored.eq(1)]
                pd.testing.assert_frame_equal(part, expected)
            ids = [set(part.sample_id) for part in inputs['parts'].values()]
            self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])

    def test_rejects_duplicate_ids_and_mismatched_hash(self):
        self.table.loc[1, 'sample_id'] = self.table.loc[0, 'sample_id']
        self.write_input()
        with self.assertRaisesRegex(ValueError, 'sample_id'):
            load_experiment_inputs(data_dir=self.data_dir, experiment='closed_world')
        self.table.loc[1, 'sample_id'] = 'train_0'
        self.settings['source_id'] = 'wrong-file-hash'
        self.write_input()
        with self.assertRaisesRegex(ValueError, 'source_id'):
            load_experiment_inputs(data_dir=self.data_dir, experiment='open_binary')

    def test_rejects_label_as_feature_and_missing_input(self):
        self.settings['closed_features'][0] = 'site_label'
        self.write_input()
        with self.assertRaisesRegex(ValueError, 'closed_features'):
            load_experiment_inputs(data_dir=self.data_dir, experiment='closed_world')
        (self.data_dir / 'selection_settings.json').unlink()
        with self.assertRaises(FileNotFoundError):
            load_experiment_inputs(data_dir=self.data_dir, experiment='closed_world')

    def test_all_routes_import_and_check_without_writing(self):
        before = sorted(p.relative_to(self.root) for p in self.root.rglob('*'))
        for experiment, strategy in run.EXPERIMENT_FILES:
            module = run.load_experiment_module(experiment, strategy)
            with patch.object(run, 'load_experiment_module', return_value=module), \
                    patch.object(module, 'run_experiment', side_effect=AssertionError('check-only must not run')):
                self.invoke(experiment, strategy, '--check-only', '--output-dir', self.root / 'unused')
        self.assertEqual(before, sorted(p.relative_to(self.root) for p in self.root.rglob('*')))

    def test_all_routes_dispatch_and_record_inputs(self):
        for experiment, strategy in run.EXPERIMENT_FILES:
            module = run.load_experiment_module(experiment, strategy)
            output = self.root / f'{experiment}_{strategy}'
            with patch.object(run, 'load_experiment_module', return_value=module), \
                    patch.object(module, 'run_experiment', return_value=output) as experiment_call, \
                    patch.dict('os.environ'):
                self.assertEqual(self.invoke(experiment, strategy, '--output-dir', output), output)
            experiment_call.assert_called_once()
            supplied = experiment_call.call_args.kwargs
            self.assertEqual(supplied['inputs']['experiment'], experiment)
            self.assertEqual(supplied['output_dir'], output)
            record = json.loads((output / 'run_manifest.json').read_text())
            self.assertEqual(record['source_id'], supplied['inputs']['source_id'])
            self.assertEqual(record['features'], supplied['inputs']['features'])
            self.assertEqual(record['code_file'], run.EXPERIMENT_FILES[experiment, strategy])

    def test_existing_output_is_not_overwritten(self):
        output = self.root / 'existing'
        output.mkdir()
        marker = output / 'keep.txt'
        marker.write_text('original')
        with self.assertRaises(FileExistsError):
            self.invoke('closed_world', 'top_down', '--output-dir', output)
        self.assertEqual(marker.read_text(), 'original')
        self.assertEqual([p.name for p in output.iterdir()], ['keep.txt'])

    def test_open_bottomup_runs_only_requested_scenario(self):
        for experiment, scenario in [('open_binary', 'binary'), ('open_multiclass', 'multiclass96')]:
            module = run.load_experiment_module(experiment, 'bottom_up')
            self.assertEqual(module.experiment_paths(experiment),
                             [(scenario, family) for family in ('RF', 'LR', 'SVM_RBF')])


if __name__ == '__main__':
    unittest.main()
