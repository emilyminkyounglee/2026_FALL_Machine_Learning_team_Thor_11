"""Open-world Top-down: 공통 데이터로 binary 또는 multiclass 실험을 실행합니다.

원본: https://colab.research.google.com/drive/14-D8MgYmLOW-AHreBjjey-STg2KWJzxX
모델·탐색·평가 계산은 유지하고 Colab 입력/출력을 run.py로 연결합니다.
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_curve, roc_auc_score, average_precision_score, accuracy_score,
                             f1_score, precision_score, recall_score)
from sklearn.exceptions import ConvergenceWarning

FAMILIES = ['RF', 'SVM_RBF', 'LR']
TARGET_FPR = 0.01        # 임계값은 validation에서 FPR이 이 값 이하가 되도록 정합니다
TOLERANCE = 0.01         # 피처 수 선택: validation 최고점 대비 1%p 이내인 것 중 가장 작은 k
RANDOM_STATE = 42

# 팀 공통 초기 하이퍼파라미터. kernel, max_iter, StandardScaler는 build_model에 있습니다.
INIT_PARAMS = {
    'RF': dict(n_estimators=300, max_depth=None, min_samples_leaf=1, max_features='sqrt', class_weight=None),
    'SVM_RBF': dict(C=1.0, gamma='scale', class_weight=None, probability=False),
    'LR': dict(C=1.0, solver='lbfgs', class_weight=None),
}
# 튜닝 후보. 각 목록의 첫 번째 값은 초기 설정입니다.
TUNE_GRID = {
    'RF': [dict(INIT_PARAMS['RF'], n_estimators=n, max_depth=d, min_samples_leaf=l)
           for n in (300, 500) for d in (None, 20) for l in (1, 2)],
    'SVM_RBF': [dict(INIT_PARAMS['SVM_RBF'], C=c, gamma=g)
                for c in (1.0, 10.0, 100.0) for g in ('scale', 0.01, 0.1)],
    'LR': [dict(INIT_PARAMS['LR'], C=c) for c in (1.0, 0.01, 0.1, 10.0, 100.0)],
}
for family in FAMILIES:
    assert TUNE_GRID[family][0] == INIT_PARAMS[family]

# 그래프 공통 형식
COLORS = {'RF': 'tab:blue', 'SVM_RBF': 'tab:orange', 'LR': 'tab:green'}
NAMES = {'RF': 'Random Forest', 'SVM_RBF': 'RBF-SVM', 'LR': 'Logistic Regression'}
TITLES = {'binary': 'Open-world binary', 'multiclass96': 'Open-world multiclass96'}


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def run_experiment(*, inputs, output_dir):
    """inputs: 공통 로더 반환값. output_dir: run.py가 만든 새 결과 폴더."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    OUTPUT_DIR = Path(output_dir)
    scenario_names = {'open_binary': 'binary', 'open_multiclass': 'multiclass96'}
    SCENARIOS = [scenario_names[inputs['experiment']]]
    settings = inputs['settings']
    features = list(inputs['features'])
    parts = inputs['parts']
    save_json(OUTPUT_DIR / 'manifest.json', dict(
        source_id=inputs['source_id'], settings_id=inputs['settings_id'],
        split_id=inputs['split_id'], features=features, scenarios=SCENARIOS,
        target_fpr=TARGET_FPR, tolerance=TOLERANCE, seed=RANDOM_STATE,
        init_params=INIT_PARAMS, tune_grid=TUNE_GRID))
    print('결과 폴더:', OUTPUT_DIR)

    # 3. 모델 / 라벨. SVM과 LR은 StandardScaler를 파이프라인에 넣어 train에만 fit합니다.
    def build_model(family, params):
        if family == 'LR':
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=RANDOM_STATE, **params))
        if family == 'SVM_RBF':
            return make_pipeline(StandardScaler(), SVC(kernel='rbf', decision_function_shape='ovr',
                                                       cache_size=512, random_state=RANDOM_STATE, **params))
        return RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE, **params)


    def labels(part, scenario):
        return np.where(part.is_monitored.eq(1), 1, -1) if scenario == 'binary' else part.site_label.to_numpy()

    """## 4. 점수 계산과 임계값"""

    # 4. 예측 점수 / 동일 점수 묶음을 보존하는 임계값 선택 / 평가
    def predict_table(model, part, scenario):
        X = part[features]
        classes = np.asarray(model.classes_)
        start = time.perf_counter()
        if hasattr(model, 'predict_proba'):
            raw = model.predict_proba(X)
            kind = 'probability'
        else:
            raw = model.decision_function(X)
            kind = 'decision_score_not_probability'
        default_pred = model.predict(X)
        elapsed = time.perf_counter() - start   # 점수 계산과 predict 둘 다 포함
        out = part[['sample_id', 'site_label', 'is_monitored']].reset_index(drop=True).copy()
        out['y_true'] = labels(part, scenario)
        out['default_prediction'] = default_pred
        if scenario == 'binary':
            score = raw[:, np.flatnonzero(classes == 1)[0]] if raw.ndim == 2 else raw
            site = np.ones(len(out), dtype=int)
        else:
            assert raw.shape == (len(out), len(classes))
            monitored = classes != -1
            local = raw[:, monitored]
            site = classes[monitored][np.argmax(local, axis=1)]
            score = local.max(axis=1) - raw[:, np.flatnonzero(classes == -1)[0]]
        out['monitor_score'] = score
        out['candidate_site'] = site
        if raw.ndim == 2:
            score_df = pd.DataFrame(raw, columns=[f'class_score_{int(c)}' for c in classes])
            out = pd.concat([out, score_df], axis=1)
        return out, elapsed, kind, classes.tolist()


    def threshold_table(out, scenario):
        a = out.sort_values('monitor_score', ascending=False, kind='stable').reset_index(drop=True)
        pos = a.is_monitored.to_numpy() == 1
        correct = pos if scenario == 'binary' else pos & (a.candidate_site.to_numpy() == a.y_true.to_numpy())
        ends = np.r_[np.flatnonzero(np.diff(a.monitor_score.to_numpy()) != 0), len(a) - 1]
        tp = np.r_[0, np.cumsum(pos)[ends]]
        fp = np.r_[0, np.cumsum(~pos)[ends]]
        cs = np.r_[0, np.cumsum(correct)[ends]]
        thresholds = np.r_[np.nextafter(a.monitor_score.iloc[0], np.inf), a.monitor_score.to_numpy()[ends]]
        t = pd.DataFrame(dict(threshold=thresholds, TP=tp, FP=fp, correct_site=cs))
        t['TPR_detection'] = tp / pos.sum()
        t['FPR'] = fp / (~pos).sum()
        t['TPR_correct_site'] = cs / pos.sum()
        t['precision_detection'] = np.divide(tp, tp + fp, out=np.zeros(len(tp), dtype=float), where=(tp + fp) > 0)
        t['precision_correct_site'] = np.divide(cs, tp + fp, out=np.zeros(len(tp), dtype=float), where=(tp + fp) > 0)
        return t


    def choose_threshold(out, scenario):
        t = threshold_table(out, scenario)
        key = 'TPR_detection' if scenario == 'binary' else 'TPR_correct_site'
        best = t[t.FPR <= TARGET_FPR + 1e-12].sort_values([key, 'FPR', 'threshold'], ascending=[False, True, False]).iloc[0]
        return float(best.threshold), t


    def evaluate(out, scenario, threshold):
        pos = out.is_monitored.to_numpy() == 1
        accepted = out.monitor_score.to_numpy() >= threshold
        pred = np.where(accepted, out.candidate_site, -1)
        tp, fp = int((accepted & pos).sum()), int((accepted & ~pos).sum())
        correct = int(((pred == out.y_true.to_numpy()) & pos).sum())
        return dict(threshold=float(threshold), TP=tp, FP=fp, FN=int((~accepted & pos).sum()),
                    TN=int((~accepted & ~pos).sum()), TPR_detection=tp / int(pos.sum()), FPR=fp / int((~pos).sum()),
                    precision_detection=tp / max(tp + fp, 1), TPR_correct_site=correct / int(pos.sum()),
                    precision_correct_site=correct / max(tp + fp, 1),
                    accuracy_thresholded=float(accuracy_score(out.y_true, pred)),
                    macro_f1_thresholded=float(f1_score(out.y_true, pred, average='macro', zero_division=0)),
                    accuracy_default=float(accuracy_score(out.y_true, out.default_prediction)),
                    AP_detection=float(average_precision_score(pos, out.monitor_score)),
                    ROC_AUC_detection=float(roc_auc_score(pos, out.monitor_score)))

    """## 5. Top-down 피처 탐색 (튜닝 전)"""

    # 5. Top-down (backward elimination), 튜닝 전: 공통 초기 하이퍼파라미터로 RF / RBF-SVM / LR 피처 탐색
    # 매 단계: 남은 피처를 하나씩 빼 보고, 뺐을 때 validation 점수가 가장 높은 피처를 제거합니다.
    # 점수: binary=TPR_detection, 96클래스=TPR_correct_site (validation, FPR <= TARGET_FPR).
    # train으로만 학습합니다. 임계값은 validation에서 정합니다. test는 사용하지 않습니다.
    # 피처 수 선택: validation 최고점 대비 TOLERANCE(1%p) 이내인 것 중 가장 작은 k.
    # 단계마다 저장합니다. 통합 CLI는 새 실행 폴더를 사용하며 이어하기는 지원하지 않습니다.
    def score_key(scenario):
        return 'TPR_detection' if scenario == 'binary' else 'TPR_correct_site'


    def fit_model(family, params, scenario, subset):
        nonlocal features                              # predict_table이 전역 features를 읽습니다
        features = list(subset)
        model = build_model(family, params)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            model.fit(parts['train'][features], labels(parts['train'], scenario))
        return model


    def validation_result(family, params, scenario, subset):
        model = fit_model(family, params, scenario, subset)
        val = predict_table(model, parts['validation'], scenario)[0]
        return evaluate(val, scenario, choose_threshold(val, scenario)[0])


    steps_path = OUTPUT_DIR / 'topdown_steps.csv'
    td_rows = pd.read_csv(steps_path).to_dict('records') if steps_path.exists() else []


    def td_record(scenario, family, current, removed, result):
        td_rows.append(dict(scenario=scenario, family=family, n_features=len(current), removed=removed,
                            features=json.dumps(current), **result))
        pd.DataFrame(td_rows).to_csv(steps_path, index=False)
        key = score_key(scenario)
        print(scenario, family, 'k=', len(current), 'removed=', removed,
              key, '=', round(result[key], 4), 'FPR=', round(result['FPR'], 4), flush=True)


    features_before = list(features)
    try:
        for scenario in SCENARIOS:
            key = score_key(scenario)
            for family in FAMILIES:
                done = [r for r in td_rows if r['scenario'] == scenario and r['family'] == family]
                if done:                             # 이어서 실행
                    current = json.loads(done[-1]['features'])
                else:
                    current = list(settings['open_features'])
                    td_record(scenario, family, current, None,
                              validation_result(family, INIT_PARAMS[family], scenario, current))
                while len(current) > 1:
                    trials = {f: validation_result(family, INIT_PARAMS[family], scenario,
                                                   [c for c in current if c != f]) for f in current}
                    removed = max(trials, key=lambda f: (trials[f][key], trials[f]['AP_detection']))
                    current = [c for c in current if c != removed]
                    td_record(scenario, family, current, removed, trials[removed])
    finally:
        features = features_before                   # 다른 셀이 쓰는 전역 피처 목록 복원

    td = pd.DataFrame(td_rows)
    TD_SELECTED = {}
    for scenario in SCENARIOS:
        key = score_key(scenario)
        for family in FAMILIES:
            group = td[td.scenario.eq(scenario) & td.family.eq(family)]
            best = group[key].max()
            pick = group[group[key] >= best - TOLERANCE - 1e-12].sort_values('n_features').iloc[0]
            TD_SELECTED[f'{scenario}/{family}'] = dict(
                k=int(pick.n_features), features=json.loads(pick.features),
                validation_score=float(pick[key]), best_validation_score=float(best))
    save_json(OUTPUT_DIR / 'topdown_selected.json', TD_SELECTED)
    print(pd.DataFrame(TD_SELECTED).T[['k', 'validation_score', 'best_validation_score']])

    for scenario in SCENARIOS:
        key = score_key(scenario)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for family in FAMILIES:
            group = td[td.scenario.eq(scenario) & td.family.eq(family)].sort_values('n_features')
            k = TD_SELECTED[f'{scenario}/{family}']['k']
            ax.plot(group.n_features, group[key] * 100, marker='o', color=COLORS[family],
                    label=f'{NAMES[family]} (selected k={k})')
            ax.axvline(k, color=COLORS[family], linestyle=':', linewidth=1.2)
        ax.set_xticks(range(1, len(settings['open_features']) + 1))
        ax.set_xlabel('Number of features (k)')
        ax.set_ylabel(f'Validation {key} at FPR <= {TARGET_FPR:.0%} (%)')
        ax.set_title(f'{TITLES[scenario]} | Top-down | Before tuning')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f'{scenario}_topdown_before_tuning_curve.jpg', dpi=200)
        plt.close(fig)
    print('저장:', OUTPUT_DIR)

    """## 6. 하이퍼파라미터 튜닝 (튜닝 후)"""

    # 6. 하이퍼파라미터 튜닝 (5번에서 고른 피처로). 튜닝 전/후를 비교합니다.
    # train으로만 학습하고 validation 점수(FPR <= TARGET_FPR)로 고릅니다. test는 사용하지 않습니다.
    # 후보는 파일 상단의 TUNE_GRID입니다. 점수가 같으면 초기 설정을 유지합니다.
    # TUNE_GRID를 바꾸면 새 결과 폴더에서 실행합니다.
    tune_path = OUTPUT_DIR / 'tuning_summary.csv'
    tune_rows = pd.read_csv(tune_path).to_dict('records') if tune_path.exists() else []
    tune_done = {(r['scenario'], r['family'], r['params']) for r in tune_rows}

    features_before = list(features)
    try:
        for scenario in SCENARIOS:
            key = score_key(scenario)
            for family in FAMILIES:
                subset = TD_SELECTED[f'{scenario}/{family}']['features']
                for number, params in enumerate(TUNE_GRID[family]):
                    text = json.dumps(params, sort_keys=True)
                    if (scenario, family, text) in tune_done:
                        continue                     # 이어서 실행
                    result = validation_result(family, params, scenario, subset)
                    tune_rows.append(dict(scenario=scenario, family=family, number=number, params=text,
                                          n_features=len(subset), **result))
                    pd.DataFrame(tune_rows).to_csv(tune_path, index=False)
                    print(scenario, family, text, key, '=', round(result[key], 4), flush=True)
    finally:
        features = features_before

    tune = pd.DataFrame(tune_rows)
    TUNED = {}
    for scenario in SCENARIOS:
        key = score_key(scenario)
        for family in FAMILIES:
            group = tune[tune.scenario.eq(scenario) & tune.family.eq(family)].sort_values('number')
            best = group.loc[group[key].idxmax()]    # 동점이면 번호가 앞선 것 (초기 설정 우선)
            params = TUNE_GRID[family][int(best.number)]
            assert json.dumps(params, sort_keys=True) == best.params, 'TUNE_GRID가 저장된 결과와 다릅니다. tuning_summary.csv를 지우고 다시 실행하세요.'
            TUNED[f'{scenario}/{family}'] = dict(
                params=params, validation_before=float(group.iloc[0][key]), validation_after=float(best[key]))
    save_json(OUTPUT_DIR / 'tuned_selected.json', TUNED)
    print(pd.DataFrame(TUNED).T)

    for scenario in SCENARIOS:
        key = score_key(scenario)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for i, family in enumerate(FAMILIES):
            choice = TUNED[f'{scenario}/{family}']
            for offset, stage, alpha in ((-0.2, 'before', 0.45), (0.2, 'after', 1.0)):   # 같은 색, 명도만 다르게
                value = choice[f'validation_{stage}'] * 100
                ax.bar(i + offset, value, width=0.38, color=COLORS[family], alpha=alpha,
                       label=f'{stage.capitalize()} tuning' if i == 0 else None)
                ax.text(i + offset, value + 0.5, f'{value:.1f}', ha='center', fontsize=9)
        ax.set_xticks(range(len(FAMILIES)))
        ax.set_xticklabels([f"{NAMES[f]}\n(k={TD_SELECTED[f'{scenario}/{f}']['k']})" for f in FAMILIES])
        ax.set_ylabel(f'Validation {key} at FPR <= {TARGET_FPR:.0%} (%)')
        ax.set_title(f'{TITLES[scenario]} | Top-down | Before vs After tuning')
        ax.grid(axis='y', alpha=0.3)
        ax.legend(title='Lighter = before, darker = after')
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f'{scenario}_topdown_before_after_tuning_validation.jpg', dpi=200)
        plt.close(fig)
    print('저장:', OUTPUT_DIR)

    """## 7. 최종 test 평가"""

    # 7. 최종 test 평가 (튜닝 전 / 튜닝 후). 5, 6번 결과를 확정한 뒤 한 번만 실행합니다.
    # run.py 실행은 피처 선택과 튜닝이 끝난 뒤 최종 평가까지 진행합니다.
    # 절차: train으로만 학습 -> validation에서 FPR <= TARGET_FPR 임계값 확정 -> 그 임계값을 test에 그대로 적용.
    # Accuracy / Precision / Recall은 그 임계값을 적용한 예측으로 계산합니다.
    #   binary: 양성 클래스 = monitored.
    #   multiclass96: unmonitored를 포함한 96개 클래스의 macro 평균.
    # ROC / AUC는 두 과제 모두 monitored 대 unmonitored 탐지 점수로 계산합니다.
    # test 결과를 보고 피처, 설정, 임계값을 바꾸지 않습니다.
    STAGES = {'before': 'Before tuning', 'after': 'After tuning'}
    METRICS = ['accuracy', 'precision', 'recall']
    PR_NOTE = {'binary': 'Precision / Recall: positive class = monitored',
               'multiclass96': 'Precision / Recall: macro average over 96 classes (95 sites + unmonitored)'}


    def run_final_test():
        nonlocal features
        rows, curves = [], {}
        features_before = list(features)
        try:
            for scenario in SCENARIOS:
                for family in FAMILIES:
                    subset = TD_SELECTED[f'{scenario}/{family}']['features']
                    stage_params = dict(before=INIT_PARAMS[family], after=TUNED[f'{scenario}/{family}']['params'])
                    for stage, params in stage_params.items():
                        model = fit_model(family, params, scenario, subset)
                        val = predict_table(model, parts['validation'], scenario)[0]
                        threshold = choose_threshold(val, scenario)[0]        # validation에서만 확정
                        test = predict_table(model, parts['test'], scenario)[0]
                        result = evaluate(test, scenario, threshold)          # 같은 임계값을 그대로 적용
                        y_true = test.y_true.to_numpy()
                        y_pred = np.where(test.monitor_score >= threshold, test.candidate_site, -1)
                        if scenario == 'binary':
                            average = dict(average='binary', pos_label=1)
                        else:
                            average = dict(average='macro', labels=sorted(set(y_true)))
                        fpr, tpr, _ = roc_curve(test.is_monitored.to_numpy() == 1, test.monitor_score)
                        curves[scenario, stage, family] = (fpr, tpr, result['ROC_AUC_detection'])
                        rows.append(dict(
                            scenario=scenario, family=family, stage=stage, n_features=len(subset),
                            params=json.dumps(params, sort_keys=True), threshold=threshold,
                            accuracy=float(accuracy_score(y_true, y_pred)),
                            precision=float(precision_score(y_true, y_pred, zero_division=0, **average)),
                            recall=float(recall_score(y_true, y_pred, zero_division=0, **average)),
                            ROC_AUC=result['ROC_AUC_detection'], test_FPR=result['FPR'],
                            test_TPR_detection=result['TPR_detection'],
                            test_TPR_correct_site=result['TPR_correct_site'],
                            features=json.dumps(subset)))
                        print(scenario, family, stage, '완료', flush=True)
        finally:
            features = features_before
        return pd.DataFrame(rows), curves


    def plot_final_test(summary, curves):
        for scenario in SCENARIOS:
            for stage, stage_title in STAGES.items():
                title = f'{TITLES[scenario]} | Top-down | {stage_title}'
                rows = summary[summary.scenario.eq(scenario) & summary.stage.eq(stage)].set_index('family')

                fig, ax = plt.subplots(figsize=(7.5, 4.8))
                for i, family in enumerate(FAMILIES):
                    values = rows.loc[family, METRICS].to_numpy(dtype=float) * 100
                    x = np.arange(len(METRICS)) + (i - 1) * 0.27
                    ax.bar(x, values, width=0.25, color=COLORS[family],
                           label=f'{NAMES[family]} (k={int(rows.loc[family, "n_features"])})')
                    for xi, value in zip(x, values):
                        ax.text(xi, value + 1, f'{value:.1f}', ha='center', fontsize=8)
                ax.set_xticks(range(len(METRICS)))
                ax.set_xticklabels(['Accuracy', 'Precision', 'Recall'])
                ax.set_ylim(0, 105)
                ax.set_ylabel('Test score (%)')
                ax.set_xlabel(f'{PR_NOTE[scenario]}\nThreshold fixed on validation at FPR <= {TARGET_FPR:.0%}')
                ax.set_title(title)
                ax.grid(axis='y', alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig(OUTPUT_DIR / f'{scenario}_topdown_{stage}_tuning_test_bars.jpg', dpi=200)
                plt.close(fig)

                fig, ax = plt.subplots(figsize=(6, 5.2))
                for family in FAMILIES:
                    fpr, tpr, auc = curves[scenario, stage, family]
                    ax.plot(fpr, tpr, color=COLORS[family], label=f'{NAMES[family]} (AUC = {auc:.3f})')
                ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1)
                ax.set_xlabel('False positive rate\nROC target: monitored vs. unmonitored detection (test)')
                ax.set_ylabel('True positive rate')
                ax.set_title(title)
                ax.grid(alpha=0.3)
                ax.legend(loc='lower right')
                fig.tight_layout()
                fig.savefig(OUTPUT_DIR / f'{scenario}_topdown_{stage}_tuning_test_roc.jpg', dpi=200)
                plt.close(fig)


    marker = OUTPUT_DIR / 'final_test_summary.csv'
    if marker.exists():
        raise RuntimeError('이미 test 평가를 마쳤습니다. 결과를 보고 다시 고르지 마세요.')
    else:
        test_summary, roc_curves = run_final_test()
        test_summary.to_csv(marker, index=False)
        print(test_summary.drop(columns=['params', 'features']))
        plot_final_test(test_summary, roc_curves)
        print('저장:', OUTPUT_DIR)

    return OUTPUT_DIR
