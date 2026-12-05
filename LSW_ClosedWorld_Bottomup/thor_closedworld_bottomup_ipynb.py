"""Closed-world Bottom-up: 공통 데이터로 피처 선택, 튜닝, test 평가.

원본: https://colab.research.google.com/drive/1rz1BquSoAPGcum84bArBK0uoTp1DQq5w
실행: run.py --experiment closed_world --strategy bottom_up
원본 전처리는 src.data로 통일하고 모델·탐색·평가 계산은 유지합니다.
"""

import gc
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc

RANDOM_STATE = 42


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def atomic_model(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    joblib.dump(obj, tmp, compress=0)
    os.replace(tmp, path)


def ram_status():
    # 메모리 상태 출력은 선택 사항이며 학습 결과에 영향을 주지 않습니다.
    try:
        import psutil
    except ImportError:
        return 'RAM status unavailable (optional package: psutil)'
    m = psutil.virtual_memory()
    return f'RAM used {m.used/1024**3:.2f} / {m.total/1024**3:.2f} GiB; available {m.available/1024**3:.2f} GiB'


def run_experiment(*, inputs, output_dir):
    """inputs: 공통 로더 반환값. output_dir: run.py가 만든 새 결과 폴더."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    OUTPUT_DIR = Path(output_dir)
    features_df = inputs['table'].set_index('sample_id')
    candidate_features = list(inputs['features'])
    assert len(candidate_features) == 15
    assert candidate_features and len(candidate_features) == len(set(candidate_features))

    # 원본 split과 sample_id 순서를 유지; closed는 monitored만 사용
    def get_closed_split(split):
        part = features_df[(features_df['split'] == split) &
                           (features_df['is_monitored'] == 1)]
        return part[candidate_features].copy(), part['site_label'].copy()

    X_train, y_train = get_closed_split('train')
    X_val, y_val = get_closed_split('validation')
    assert len(X_train) == 13300 and len(X_val) == 2850
    assert set(X_train.index).isdisjoint(X_val.index)
    assert y_train.nunique() == y_val.nunique() == 95

    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=1,
            max_features='sqrt', class_weight=None,
            random_state=RANDOM_STATE, n_jobs=1),
        'RBF-SVM': make_pipeline(
            StandardScaler(),
            SVC(kernel='rbf', C=1.0, gamma='scale', class_weight=None,
                probability=False, decision_function_shape='ovr')),
        'Logistic Regression': make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, solver='lbfgs', max_iter=3000,
                               class_weight=None))
    }
    model_colors = {'Random Forest':'#447FC0', 'RBF-SVM':'#F28E2B',
                    'Logistic Regression':'#59A65C'}
    metric_colors = {'Random Forest':['#93BCE5','#447FC0','#19528E'],
                     'RBF-SVM':['#FFD0A0','#F28E2B','#BC570C'],
                     'Logistic Regression':['#AED9AF','#59A65C','#266B32']}
    def slug(name):
        return name.lower().replace(' ', '_').replace('-', '_')

    def save_plot(filename):
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / (filename + '.jpeg'), format='jpeg',
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

    features_df[['split','site_label','is_monitored']].to_csv(OUTPUT_DIR / 'sample_splits.csv')
    with open(OUTPUT_DIR / 'candidate_features.json', 'w') as f:
        json.dump(candidate_features, f, indent=2)
    print('후보 피처:', len(candidate_features), candidate_features)
    print('Train:', X_train.shape, '| Validation:', X_val.shape)
    print('공통 입력의 피처 목록과 sample_id 분할을 사용합니다.')
    # 동일한 데이터와 모델 설정에서만 체크포인트를 재사용합니다.
    # 설정을 바꾸려면 새 OUTPUT_DIR를 사용하세요.
    experiment_signature = joblib.hash((
        sklearn.__version__, np.__version__, pd.__version__, RANDOM_STATE,
        candidate_features, features_df[['split', 'site_label', 'is_monitored'] + candidate_features],
        [(name, model.get_params(deep=True)) for name, model in models.items()]))
    manifest = OUTPUT_DIR / 'experiment_manifest.json'
    if manifest.is_file():
        assert json.loads(manifest.read_text(encoding='utf-8'))['signature'] == experiment_signature, (
            '기존 체크포인트와 현재 설정이 다릅니다. 새 결과 폴더를 사용하세요.')
    else:
        atomic_json(manifest, {'signature': experiment_signature})
    print(ram_status())

    """## 5. Bottom-up 함수 (기존 코드 유지) 및 결과 저장
    각 모델이 완료될 때마다 결과 CSV와 튜닝 전 모델을 실행 결과 폴더에 저장합니다.
    모델별 완료 단계는 JSON에 저장합니다. 통합 CLI는 새 실행만 지원합니다.
    RAM에는 학습 모델 객체 대신 경로만 남깁니다.
    """

    from sklearn.base import clone

    def bottom_up_selection(model, X_train, y_train,
                            X_val, y_val, features,
                            max_features=None, checkpoint=None):

        selected = []
        remaining = features.copy()
        history = []
        candidate_history = []

        limit = len(features) if max_features is None else min(max_features, len(features))
        if checkpoint is not None and checkpoint.is_file():
            state = json.loads(checkpoint.read_text(encoding='utf-8'))
            assert state['signature'] == experiment_signature
            history = state['history']
            candidate_history = state['candidate_history']
            selected = list(history[-1]['features']) if history else []
            remaining = [feature for feature in features if feature not in selected]
            print('체크포인트 복원:', len(selected), '단계 완료', flush=True)
        for step in range(len(selected), limit):
            best_feature = None
            best_score = -1

            for feature in remaining:
                current_features = selected + [feature]

                # 매번 동일한 초기 설정의 모델로 학습
                clf = clone(model)
                clf.fit(X_train[current_features], y_train)

                # Validation Accuracy 측정
                pred = clf.predict(X_val[current_features])
                score = accuracy_score(y_val, pred)

                candidate_history.append({
                    'step': step + 1,
                    'candidate': feature,
                    'features': current_features.copy(),
                    'accuracy': score
                })

                if score > best_score:
                    best_score = score
                    best_feature = feature

                del clf, pred
                gc.collect()

            # 가장 성능이 높은 Feature 추가
            selected.append(best_feature)
            remaining.remove(best_feature)

            history.append({
                'n_features': len(selected),
                'added_feature': best_feature,
                'accuracy': best_score,
                'features': selected.copy()
            })

            if checkpoint is not None:
                atomic_json(checkpoint, {'signature': experiment_signature,
                            'history': history, 'candidate_history': candidate_history})
            print(
                f'{len(selected)}개 | '
                f'추가: {best_feature} | '
                f'Accuracy: {best_score:.4f} | {ram_status()}', flush=True
            )

        return pd.DataFrame(history), pd.DataFrame(candidate_history)


    results = {}
    candidate_results = {}
    best_features = {}
    before_models = {}
    before_val_scores = {}

    def run_selection(name):
        history, candidates = bottom_up_selection(
            models[name], X_train, y_train, X_val, y_val,
            candidate_features, max_features=len(candidate_features),
            checkpoint=OUTPUT_DIR / f'selection_checkpoint_{slug(name)}.json')
        results[name], candidate_results[name] = history, candidates
        best = history.loc[history['accuracy'].idxmax()]
        best_features[name] = list(best['features'])
        model_path = OUTPUT_DIR / f'before_{slug(name)}.joblib'
        done_path = OUTPUT_DIR / f'before_{slug(name)}_done.json'
        if done_path.is_file() and model_path.is_file():
            done = json.loads(done_path.read_text(encoding='utf-8'))
            assert done['signature'] == experiment_signature and done['features'] == best_features[name]
            before_val_scores[name] = done['val_accuracy']
            print('저장된 튜닝 전 모델 재사용')
        else:
            clf = clone(models[name])
            clf.fit(X_train[best_features[name]], y_train)
            before_val_scores[name] = accuracy_score(y_val, clf.predict(X_val[best_features[name]]))
            atomic_model(model_path, {'model': clf, 'features': best_features[name],
                                     'val_accuracy': before_val_scores[name]})
            del clf
            gc.collect()
            atomic_json(done_path, {'signature': experiment_signature,
                        'features': best_features[name], 'val_accuracy': before_val_scores[name]})
        before_models[name] = model_path  # 모델 객체 대신 파일 경로만 저장
        history.to_csv(OUTPUT_DIR / f'bottomup_{slug(name)}.csv', index=False)
        candidates.to_csv(OUTPUT_DIR / f'bottomup_candidates_{slug(name)}.csv', index=False)
        print('Best features:', best_features[name])
        print('Validation accuracy:', before_val_scores[name])
        print(ram_status())

    run_selection('Random Forest')

    run_selection('RBF-SVM')

    run_selection('Logistic Regression')

    plt.figure(figsize=(10, 6))
    for name, history in results.items():
        plt.plot(history['n_features'], history['accuracy'], marker='o',
                 color=model_colors[name], label=name)
        best = history.loc[history['accuracy'].idxmax()]
        plt.scatter(best['n_features'], best['accuracy'], s=100,
                    color=model_colors[name], edgecolor='black', zorder=5)
    plt.xlabel('Number of Selected Features')
    plt.ylabel('Validation Accuracy')
    plt.xticks(range(1, len(candidate_features)+1))
    plt.ylim(0, 1.05)
    plt.title('Closed-world | Bottom-up | Before Hyperparameter Tuning')
    plt.legend()
    plt.grid(alpha=.2)
    save_plot('Closed_Bottomup_Before_Feature_Selection')

    """## 6. Hyperparameter Tuning
    기존 실험에서 사용한 탐색 후보들을 합쳐 RF, SVM, LR에 적용했습니다. RF에는 팀 공통 초기값 300이 포함되어 있고, SVM/LR도 초기 설정을 포함합니다. 기존 `make_pipeline` 변수명(`svc__`, `logisticregression__`)을 그대로 유지했습니다.
    후보별 학습 모델은 평가 직후 해제하고, 가장 좋은 설정이 확정된 후 한 번만 다시 학습해 저장합니다. 초기 설정이 최적이면 기존 모델을 사용합니다.
    """

    param_grids = {
        'Random Forest': {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20, 30]
        },
        'RBF-SVM': {
            'svc__C': [0.1, 1, 10, 30, 100],
            'svc__gamma': ['scale', 0.01, 0.1, 0.3]
        },
        'Logistic Regression': {
            'logisticregression__C': [0.1, 1, 10, 30, 100, 300]
        }
    }
    after_models = {}
    after_val_scores = {}
    best_params = {}
    tuning_results = {}

    def run_tuning(name):
        features = best_features[name]
        best_score = before_val_scores[name]
        best_param = {}
        grid = list(ParameterGrid(param_grids[name]))
        signature = joblib.hash((experiment_signature, name, features, grid))
        checkpoint = OUTPUT_DIR / f'tuning_checkpoint_{slug(name)}.json'
        records = []
        if checkpoint.is_file():
            state = json.loads(checkpoint.read_text(encoding='utf-8'))
            assert state['signature'] == signature, '튜닝 설정이 바뀌었습니다. 새 결과 폴더를 사용하세요.'
            records = state['records']
            assert [r['params'] for r in records] == grid[:len(records)]
            print('튜닝 체크포인트 복원:', len(records), '후보 완료')
        for params in grid[len(records):]:
            clf = clone(models[name]).set_params(**params)
            clf.fit(X_train[features], y_train)
            score = accuracy_score(y_val, clf.predict(X_val[features]))
            records.append({'params': params.copy(), 'accuracy': score})
            del clf
            gc.collect()
            atomic_json(checkpoint, {'signature': signature, 'records': records})
            print(f'{params} | Accuracy: {score:.4f} | {ram_status()}', flush=True)
        for record in records:
            if record['accuracy'] > best_score:
                best_score, best_param = record['accuracy'], record['params'].copy()
        model_path = OUTPUT_DIR / f'after_{slug(name)}.joblib'
        done_path = OUTPUT_DIR / f'after_{slug(name)}_done.json'
        if done_path.is_file() and model_path.is_file():
            done = json.loads(done_path.read_text(encoding='utf-8'))
            assert done['signature'] == signature and done['params_changed'] == best_param
            print('저장된 튜닝 후 모델 재사용')
        else:
            # RF를 포함해 항상 모델 하나만 메모리에 올립니다.
            if best_param:
                clf = clone(models[name]).set_params(**best_param)
                clf.fit(X_train[features], y_train)
                assert accuracy_score(y_val, clf.predict(X_val[features])) == best_score
            else:
                clf = joblib.load(before_models[name])['model']
            atomic_model(model_path, {'model': clf, 'features': features,
                                     'params_changed': best_param, 'val_accuracy': best_score})
            del clf
            gc.collect()
            atomic_json(done_path, {'signature': signature, 'params_changed': best_param})
        after_models[name] = model_path
        after_val_scores[name] = best_score
        best_params[name] = best_param
        tuning_results[name] = pd.DataFrame(records).sort_values('accuracy', ascending=False, kind='stable')
        tuning_results[name].to_csv(OUTPUT_DIR / f'tuning_{slug(name)}.csv', index=False)
        print('Before:', before_val_scores[name], 'After:', best_score)
        print('Best changes:', best_param or 'Initial settings retained')

    run_tuning('Random Forest')

    run_tuning('RBF-SVM')

    run_tuning('Logistic Regression')

    assert set(before_models) == set(after_models) == set(models)
    summary_df = pd.DataFrame([
        {'Model': name, 'Feature Count': len(best_features[name]),
         'Selected Features': ', '.join(best_features[name]),
         'Before Validation Accuracy': before_val_scores[name],
         'After Validation Accuracy': after_val_scores[name],
         'Best Parameter Changes': str(best_params[name])}
        for name in models])
    print(summary_df)
    summary_df.to_csv(OUTPUT_DIR / 'validation_summary.csv', index=False)

    names = list(models)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (stage, vals) in enumerate([('Before',before_val_scores),('After',after_val_scores)]):
        bars = ax.bar(x+(i-.5)*.32, [vals[n] for n in names], .32,
                      color=[metric_colors[n][0 if i==0 else 2] for n in names])
        ax.bar_label(bars, labels=[f'{v:.2%}' for v in [vals[n] for n in names]], padding=3)
    ax.set_xticks(x, names)
    ax.set_ylim(0,1.1)
    ax.set_ylabel('Validation Accuracy')
    ax.set_title('Closed-world | Bottom-up | Before & After Hyperparameter Tuning')
    ax.legend(handles=[Patch(facecolor='#CCCCCC',label='Before'),
                       Patch(facecolor='#444444',label='After')])
    ax.grid(axis='y',alpha=.2)
    save_plot('Closed_Bottomup_Before_After_Validation')

    """## 7. 최종 Test 평가 (튜닝 완료 후에만 실행)
    Train+Validation 재학습을 하지 않습니다. 아래 Test 결과를 보고 다시 feature/parameter를 변경하지 않습니다. SVM은 `probability=False`를 유지하고 OvR decision score로 ROC를 계산합니다.
    """

    assert set(before_models) == set(after_models) == set(models)
    X_test, y_test = get_closed_split('test')
    assert len(X_test) == 2850
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)
    assert y_test.nunique() == 95

    test_results = {}
    roc_results = {}
    for stage, fitted in [('Before',before_models), ('After',after_models)]:
        records = []
        roc_results[stage] = {}
        for name, model_path in fitted.items():
            clf = joblib.load(model_path)['model']
            X_eval = X_test[best_features[name]]
            pred = clf.predict(X_eval)
            classes = clf.classes_
            assert set(classes) == set(y_test.unique())
            scores = (clf.decision_function(X_eval) if name == 'RBF-SVM'
                      else clf.predict_proba(X_eval))
            y_binary = label_binarize(y_test, classes=classes)
            assert scores.shape == y_binary.shape
            curves = [roc_curve(y_binary[:,i], scores[:,i])[:2]
                      for i in range(len(classes))]
            macro_auc = float(np.mean([auc(fpr,tpr) for fpr,tpr in curves]))
            roc_results[stage][name] = (curves, macro_auc)
            records.append({
                'Model': name, 'Feature Count': len(best_features[name]),
                'Accuracy': accuracy_score(y_test,pred),
                'Precision': precision_score(y_test,pred,labels=classes,average='macro',zero_division=0),
                'Recall': recall_score(y_test,pred,labels=classes,average='macro',zero_division=0),
                'Macro F1': f1_score(y_test,pred,labels=classes,average='macro',zero_division=0),
                'Macro OvR AUC': macro_auc})
            del clf, scores, pred, y_binary
            gc.collect()
        test_results[stage] = pd.DataFrame(records)
        print(test_results[stage])
        test_results[stage].to_csv(OUTPUT_DIR / f'{stage.lower()}_test_metrics.csv',index=False)

    """## 8. Test 막대그래프 및 ROC — JPEG 저장"""

    def plot_test_metrics(stage):
        df = test_results[stage]
        x = np.arange(len(df))
        fig, ax = plt.subplots(figsize=(10,6))
        for i, metric in enumerate(['Accuracy','Precision','Recall']):
            bars = ax.bar(x+(i-1)*.23, df[metric], .23,
                          color=[metric_colors[n][i] for n in df['Model']])
            ax.bar_label(bars,labels=[f'{v:.2%}' for v in df[metric]],padding=3,fontsize=9)
        ax.set_xticks(x,df['Model'])
        ax.set_ylabel('Test Score')
        ax.set_ylim(0,1.1)
        ax.set_title(f'Closed-world | Bottom-up | {stage} Hyperparameter Tuning')
        ax.legend(handles=[Patch(facecolor=c,label=m) for c,m in zip(
            ['#CCCCCC','#888888','#444444'],['Accuracy','Precision','Recall'])])
        ax.text(.5,-.12,'Precision / Recall: Macro Average (95 Classes)',
                transform=ax.transAxes,ha='center')
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
        save_plot(f'Closed_Bottomup_{stage}_Test_Metrics')

    def plot_roc(stage):
        plt.figure(figsize=(8,7))
        for name,(curves,macro_auc) in roc_results[stage].items():
            mean_fpr = np.unique(np.concatenate([fpr for fpr,tpr in curves]))
            mean_tpr = np.mean([np.interp(mean_fpr,fpr,tpr) for fpr,tpr in curves],axis=0)
            plt.plot(mean_fpr,mean_tpr,color=model_colors[name],linewidth=2,
                     label=f'{name} (AUC = {macro_auc:.4f})')
        plt.plot([0,1],[0,1],'--',color='gray')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.xlim(0,1)
        plt.ylim(0,1.05)
        plt.title(f'Closed-world | Bottom-up | {stage} Hyperparameter Tuning')
        plt.legend(loc='lower right')
        plt.text(.5,-.12,'Macro-average One-vs-Rest ROC (95 Monitored Classes)',
                 transform=plt.gca().transAxes,ha='center')
        plt.grid(alpha=.2)
        save_plot(f'Closed_Bottomup_{stage}_ROC')

    for stage in ['Before','After']:
        plot_test_metrics(stage)
        plot_roc(stage)

    print('JPEG 저장 경로:', OUTPUT_DIR)
    for path in sorted(OUTPUT_DIR.glob('*.jpeg')):
        print(path.name)


    return OUTPUT_DIR
