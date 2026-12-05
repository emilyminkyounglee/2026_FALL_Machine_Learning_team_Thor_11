"""공통 전처리 결과로 피처 선택 → 튜닝 → test 평가 → 그래프 저장을 실행합니다."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPERIMENT_FILES = {
    ('closed_world', 'bottom_up'): 'LSW_ClosedWorld_Bottomup/thor_closedworld_bottomup_ipynb.py',
    ('closed_world', 'top_down'): 'KNE_ClosedWorld-Topdown/thor_closedworld_topdown_ipynb.py',
    ('open_binary', 'top_down'): 'Openworld_Topdown/thor_openworld_topdown.py',
    ('open_multiclass', 'top_down'): 'Openworld_Topdown/thor_openworld_topdown.py',
    ('open_binary', 'bottom_up'): 'YR_OpenWorld_Bottomup/thor_openworld_bottomup_v2.py',
    ('open_multiclass', 'bottom_up'): 'YR_OpenWorld_Bottomup/thor_openworld_bottomup_v2.py',
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--experiment', required=True,
        choices=['closed_world', 'open_binary', 'open_multiclass'],
    )
    parser.add_argument('--strategy', required=True, choices=['bottom_up', 'top_down'])
    parser.add_argument(
        '--data-dir', type=Path,
        help='공통 CSV·JSON 폴더. 생략하면 configs/실험.yaml의 data.directory 사용.',
    )
    parser.add_argument(
        '--output-dir', type=Path,
        help='새 결과 폴더. 생략하면 results/실험/전략/실행시각에 저장.',
    )
    parser.add_argument(
        '--check-only', action='store_true',
        help='코드 import와 공통 입력만 확인. 학습·결과 저장은 실행하지 않습니다.',
    )
    args = parser.parse_args()
    if (args.experiment, args.strategy) not in EXPERIMENT_FILES:
        parser.error('지원하지 않는 실험과 전략 조합입니다.')
    return args


def load_experiment_module(experiment, strategy):
    # 팀원 폴더 이름(하이픈 포함)을 변경하지 않고 파일 경로로 불러옵니다.
    path = ROOT / EXPERIMENT_FILES[experiment, strategy]
    spec = importlib.util.spec_from_file_location(f'{experiment}_{strategy}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    args = parse_args()
    from src.data import load_experiment_inputs

    data_dir = args.data_dir
    if data_dir is None:
        import yaml

        config_path = ROOT / 'configs' / f'{args.experiment}.yaml'
        with config_path.open(encoding='utf-8') as file:
            config = yaml.safe_load(file)
        data_dir = Path(config['data']['directory']).expanduser()
        if not data_dir.is_absolute():
            data_dir = ROOT / data_dir
    inputs = load_experiment_inputs(data_dir=data_dir, experiment=args.experiment)
    module = load_experiment_module(args.experiment, args.strategy)

    print('공통 데이터:', inputs['data_dir'])
    print('실험:', args.experiment, '/', args.strategy)
    print('후보 피처:', len(inputs['features']), inputs['features'])
    for name, part in inputs['parts'].items():
        target = part.is_monitored if args.experiment == 'open_binary' else part.site_label
        print(f'{name}: samples={len(part)}, features={len(inputs["features"])}, classes={target.nunique()}')
    if args.check_only:
        print('코드 import와 데이터 확인 완료. 학습과 결과 저장은 실행하지 않았습니다.')
        return

    output_dir = args.output_dir
    if output_dir is None:
        run_name = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        output_dir = ROOT / 'results' / args.experiment / args.strategy / run_name
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f'기존 결과를 보호합니다. 새 --output-dir를 지정하세요: {output_dir}')

    # 외부 matplotlib 설정 폴더가 없어도 실행 결과 폴더 안에 캐시를 만들 수 있습니다.
    output_dir.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', str(output_dir / '.matplotlib'))
    code_path = ROOT / EXPERIMENT_FILES[args.experiment, args.strategy]
    manifest = {
        'experiment': args.experiment, 'strategy': args.strategy,
        'created_at': datetime.now().astimezone().isoformat(),
        'data_dir': str(inputs['data_dir']), 'output_dir': str(output_dir),
        'source_id': inputs['source_id'], 'settings_id': inputs['settings_id'],
        'split_id': inputs['split_id'], 'features': inputs['features'],
        'code_file': str(code_path.relative_to(ROOT)),
        'code_sha256': hashlib.sha256(code_path.read_bytes()).hexdigest(),
        'python': platform.python_version(), 'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'packages': {name: version(name) for name in (
            'numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'PyYAML', 'joblib')},
    }
    (output_dir / 'run_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8',
    )
    print('결과 폴더:', output_dir, flush=True)
    result = module.run_experiment(inputs=inputs, output_dir=output_dir)
    print('실험 완료:', result)
    return result


if __name__ == '__main__':
    main()
