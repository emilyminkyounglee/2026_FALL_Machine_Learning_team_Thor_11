"""Open-world Bottom-up: 공통 입력으로 binary 또는 multiclass 실험을 실행합니다.

원본: https://colab.research.google.com/drive/1ZqnP8WvUFEQwB_ZaCbj-mY2QZQkvpKbp
피처 탐색·튜닝·임계값·시드 반복·평가 계산을 유지하고 입력과 호출 방식만 통합합니다.
run.py --experiment open_binary --strategy bottom_up
run.py --experiment open_multiclass --strategy bottom_up
"""

from pathlib import Path
import json, zipfile, time, warnings
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, precision_score, recall_score
from sklearn.exceptions import ConvergenceWarning

FEATURE_POOL = 'open15'
MAX_K = 15

TARGET_FPR = 0.01                        # 선택과 임계값 기준 (FPR 1% 이하)
REPORT_FPRS = [0.005, 0.01, 0.02]
K_TOL = 0.01                             # validation 최고점 대비 1%p 이내인 k 중 가장 작은 k를 선택
RANDOM_STATE = 42
FINAL_SEEDS = [42, 0, 1, 2, 3]           # RF는 튜닝 전·후 결과를 시드 5개로 확인
N_JOBS = -1                              # LR/SVM 후보 병렬 수 (RF는 내부 병렬)
RUN_TEST = True                          # CLI는 선택·튜닝 후 test 평가까지 실행

# 팀 공통 초기 하이퍼파라미터 (피처 탐색에 사용)
BASE_PARAMS = {
    'RF': dict(n_estimators=300, max_depth=None, min_samples_leaf=1, max_features='sqrt', class_weight=None),
    'SVM_RBF': dict(C=1.0, gamma='scale', class_weight=None, probability=False),
    'LR': dict(C=1.0, solver='lbfgs', max_iter=3000, class_weight=None),
}
# 튜닝 후보 (피처 개수를 정한 뒤 validation 기준으로 선택)
TUNE_GRIDS = {
    'RF': [dict(BASE_PARAMS['RF'], min_samples_leaf=l, max_features=f) for l in [1, 2, 4] for f in ['sqrt', 0.5]],
    'SVM_RBF': [dict(BASE_PARAMS['SVM_RBF'], C=c, gamma=g) for c in [1.0, 3.0, 10.0, 30.0, 100.0] for g in ['scale', 0.03, 0.3]],
    'LR': [dict(BASE_PARAMS['LR'], C=c, class_weight=w) for c in [0.01, 0.1, 1.0, 10.0, 100.0] for w in [None, 'balanced']],
}


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def experiment_paths(experiment):
    """선택한 시나리오만 실행하며 원본의 모델 실행 순서를 유지합니다."""
    scenario = {'open_binary': 'binary', 'open_multiclass': 'multiclass96'}[experiment]
    return [(scenario, family) for family in ('RF', 'LR', 'SVM_RBF')]


def run_experiment(*, inputs, output_dir):
    """inputs: 공통 로더 반환값. output_dir: run.py가 생성한 새 결과 폴더."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    RUN_DIR = Path(output_dir)
    FIG_DIR = RUN_DIR / 'figures'
    FIG_DIR.mkdir(parents=True, exist_ok=False)
    PATHS = experiment_paths(inputs['experiment'])
    pool = list(inputs['features'])
    # 원본처럼 분할 내부 인덱스만 초기화하고 샘플 순서와 라벨은 그대로 유지합니다.
    parts = {name: part.reset_index(drop=True) for name, part in inputs['parts'].items()}
    train, val = parts['train'], parts['validation']
    config = dict(
        source_id=inputs['source_id'], settings_id=inputs['settings_id'], split_id=inputs['split_id'],
        paths=PATHS, pool=pool, seed=RANDOM_STATE, target_fpr=TARGET_FPR, report_fprs=REPORT_FPRS,
        final_seeds=FINAL_SEEDS, max_k=MAX_K, k_tol=K_TOL, base_params=BASE_PARAMS,
        tune_grids=TUNE_GRIDS, selection='validation', sklearn=sklearn.__version__)
    save_json(RUN_DIR / 'config.json', config)
    print('결과 폴더:', RUN_DIR)

    # 3. 모델 / 점수 / 임계값
    KEY = {'binary': 'TPR_detection', 'multiclass96': 'TPR_correct_site'}

    def build_model(family, params, seed=RANDOM_STATE):
        if family == 'LR':
            return make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **params))
        if family == 'SVM_RBF':
            return make_pipeline(StandardScaler(), SVC(kernel='rbf', decision_function_shape='ovr', random_state=seed, **params))
        return RandomForestClassifier(n_jobs=-1, random_state=seed, **params)

    def labels(part, scenario):
        return np.where(part.is_monitored.eq(1), 1, -1) if scenario == 'binary' else part.site_label.to_numpy()

    def score_table(model, part, feats, scenario):
        # monitor_score: 클수록 monitored. multiclass96은 (monitored 최고 점수 - unmonitored 점수)
        classes = np.asarray(model.classes_)
        X = part[feats]
        raw = model.predict_proba(X) if hasattr(model, 'predict_proba') else model.decision_function(X)
        out = part[['sample_id', 'site_label', 'is_monitored']].copy()
        out['y_true'] = labels(part, scenario)
        if scenario == 'binary':
            out['monitor_score'] = raw[:, np.flatnonzero(classes == 1)[0]] if raw.ndim == 2 else raw
            out['candidate_site'] = 1
        else:
            mon = classes != -1
            out['monitor_score'] = raw[:, mon].max(axis=1) - raw[:, np.flatnonzero(classes == -1)[0]]
            out['candidate_site'] = classes[mon][raw[:, mon].argmax(axis=1)]
        return out

    def threshold_table(out, scenario):
        a = out.sort_values('monitor_score', ascending=False, kind='stable').reset_index(drop=True)
        pos = a.is_monitored.to_numpy() == 1
        correct = pos if scenario == 'binary' else pos & (a.candidate_site.to_numpy() == a.y_true.to_numpy())
        ends = np.r_[np.flatnonzero(np.diff(a.monitor_score.to_numpy()) != 0), len(a) - 1]
        t = pd.DataFrame(dict(
            threshold=np.r_[np.nextafter(a.monitor_score.iloc[0], np.inf), a.monitor_score.to_numpy()[ends]],
            TP=np.r_[0, np.cumsum(pos)[ends]], FP=np.r_[0, np.cumsum(~pos)[ends]], correct=np.r_[0, np.cumsum(correct)[ends]]))
        t['FPR'] = t.FP / (~pos).sum()
        t['TPR_detection'] = t.TP / pos.sum()
        t['TPR_correct_site'] = t.correct / pos.sum()
        return t

    def key_at(t, scenario, fpr):
        return float(t.loc[t.FPR <= fpr + 1e-12, KEY[scenario]].max())

    def choose_threshold(t, scenario):
        ok = t[t.FPR <= TARGET_FPR + 1e-12]
        return float(ok.sort_values([KEY[scenario], 'FPR', 'threshold'], ascending=[False, True, False]).iloc[0].threshold)

    def val_result(feats, scenario, family, params, seed=RANDOM_STATE, return_model=False):
        # train으로 학습하고 validation에서 평가
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            m = build_model(family, params, seed).fit(train[feats], labels(train, scenario))
        out = score_table(m, val, feats, scenario)
        t = threshold_table(out, scenario)
        r = dict(val_key=key_at(t, scenario, TARGET_FPR), val_auc=roc_auc_score(out.is_monitored, out.monitor_score),
                 threshold=choose_threshold(t, scenario), seconds=time.perf_counter() - t0,
                 **{f'key@FPR{f:g}': key_at(t, scenario, f) for f in REPORT_FPRS})
        return (r, m) if return_model else r

    def run_many(jobs, scenario, family):
        # jobs: [(feats, params), ...]
        if family == 'RF':
            return [val_result(f, scenario, family, p) for f, p in jobs]
        return Parallel(n_jobs=N_JOBS)(delayed(val_result)(f, scenario, family, p) for f, p in jobs)

    def best_index(rows):   # validation 성능 → AUC 순
        return max(range(len(rows)), key=lambda i: (round(rows[i]['val_key'], 6), rows[i]['val_auc']))

    # 4. Forward selection: 공통 설정으로 1개부터 하나씩 추가 (중간 결과 저장)
    def forward(scenario, family):
        params = BASE_PARAMS[family]
        path_csv, trial_csv = RUN_DIR/f'forward_{scenario}_{family}.csv', RUN_DIR/f'trials_{scenario}_{family}.csv'
        steps = pd.read_csv(path_csv).to_dict('records') if path_csv.exists() else []
        chosen = steps[-1]['features'].split('|') if steps else []
        trials = [r for r in pd.read_csv(trial_csv).to_dict('records') if r['k'] <= len(steps)] if trial_csv.exists() else []
        while len(chosen) < min(MAX_K, len(pool)):
            t0 = time.perf_counter()
            rest = [f for f in pool if f not in chosen]
            rows = run_many([(chosen + [f], params) for f in rest], scenario, family)
            k = len(chosen) + 1
            trials += [dict(k=k, added=f, val_key=r['val_key'], val_auc=r['val_auc']) for f, r in zip(rest, rows)]
            i = best_index(rows)
            chosen = chosen + [rest[i]]
            steps.append(dict(scenario=scenario, family=family, k=k, added=rest[i], val_key=rows[i]['val_key'],
                              val_auc=rows[i]['val_auc'], seconds=time.perf_counter() - t0, features='|'.join(chosen)))
            pd.DataFrame(trials).to_csv(trial_csv, index=False)
            pd.DataFrame(steps).to_csv(path_csv, index=False)
            print(f"{scenario} {family} k={k:2d} +{rest[i]:<28s} val={rows[i]['val_key']:.4f} ({steps[-1]['seconds']:.0f}s)", flush=True)
        return pd.DataFrame(steps)

    forward_results = {p: forward(*p) for p in PATHS}

    # 5. 피처 개수 선택: validation 최고점에서 K_TOL 이내인 가장 작은 k
    def pick_k(df):
        best = df.val_key.max()
        return int(df.loc[df.val_key >= best - K_TOL - 1e-12, 'k'].min()), int(df.loc[df.val_key.idxmax(), 'k'])

    rows = []
    for (sc, fam), df in forward_results.items():
        k, k_best = pick_k(df)
        rows.append(dict(scenario=sc, family=fam, k_selected=k, k_max=k_best,
                         val_selected=float(df.loc[df.k == k, 'val_key'].iloc[0]), val_max=df.val_key.max(),
                         features=df.loc[df.k == k, 'features'].iloc[0]))
    selected_k = pd.DataFrame(rows)
    selected_k.to_csv(RUN_DIR/'selected_k.csv', index=False)
    print(selected_k)

    # 6. 하이퍼파라미터 튜닝: 선택한 피처로 validation 기준
    tuned = {}
    for r in selected_k.itertuples():
        sc, fam, feats = r.scenario, r.family, r.features.split('|')
        f = RUN_DIR/f'tuning_{sc}_{fam}_k{len(feats)}.csv'
        if f.exists():
            g = pd.read_csv(f)
        else:
            grid = TUNE_GRIDS[fam]
            res = run_many([(feats, p) for p in grid], sc, fam)
            g = pd.DataFrame([dict(scenario=sc, family=fam, k=len(feats), params=json.dumps(p), **x) for p, x in zip(grid, res)])
            g['selected'] = [i == best_index(res) for i in range(len(res))]
            g.to_csv(f, index=False)
        tuned[sc, fam] = json.loads(g.loc[g.selected, 'params'].iloc[0])
        print(sc, fam, '→', tuned[sc, fam])

    # 7. 튜닝 전·후 validation 결과 (RF는 시드 5개, LR·SVM은 1개)
    res_csv = RUN_DIR/'before_after.csv'
    records = pd.read_csv(res_csv).to_dict('records') if res_csv.exists() else []
    done = {(r['scenario'], r['family'], r['stage'], r['seed'], r['k']) for r in records}
    models = {}   # 튜닝 후 시드 42 모델 (test용)
    for r in selected_k.itertuples():
        sc, fam, feats = r.scenario, r.family, r.features.split('|')
        for stage, params in [('before', BASE_PARAMS[fam]), ('after', tuned[sc, fam])]:
            for seed in (FINAL_SEEDS if fam == 'RF' else FINAL_SEEDS[:1]):
                if (sc, fam, stage, seed, len(feats)) in done:
                    continue
                x = val_result(feats, sc, fam, params, seed)
                records.append(dict(scenario=sc, family=fam, stage=stage, seed=seed, k=len(feats), params=json.dumps(params), **x))
                pd.DataFrame(records).to_csv(res_csv, index=False)
    results = pd.DataFrame(records)
    results = results.merge(selected_k[['scenario', 'family', 'k_selected']], left_on=['scenario', 'family', 'k'],
                            right_on=['scenario', 'family', 'k_selected']).drop(columns='k_selected')   # 현재 선택한 k만
    summary = (results.groupby(['scenario', 'family', 'stage', 'k'])
               .agg(n_seeds=('val_key', 'size'), val_mean=('val_key', 'mean'), val_std=('val_key', 'std'),
                    auc_mean=('val_auc', 'mean')).reset_index())
    summary.to_csv(RUN_DIR/'before_after_summary.csv', index=False)
    print(summary.round(4))

    # 8. 그래프 (JPEG). 색: RF 파랑, SVM 주황, LR 초록. 같은 모델의 막대는 명도로 구분
    CMAP = {'RF': plt.cm.Blues, 'SVM_RBF': plt.cm.Oranges, 'LR': plt.cm.Greens}
    LABEL = {'RF': 'RF', 'SVM_RBF': 'SVM', 'LR': 'LR'}
    PROBLEM = {'binary': 'Open-world binary', 'multiclass96': 'Open-world multiclass96'}
    METRIC = {'binary': 'Detection rate (TPR)', 'multiclass96': 'Correct-site rate'}
    FAMS = [f for f in ['RF', 'SVM_RBF', 'LR'] if any(f == p[1] for p in PATHS)]
    shade = lambda fam, level: CMAP[fam](level)
    label_bar = lambda ax, x, y, top=None: ax.annotate(f'{y:.1%}', (x, y if top is None else top), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7)

    def save(fig, name):
        fig.savefig(FIG_DIR/f'{name}.jpg', dpi=200, bbox_inches='tight', pil_kwargs={'quality': 95})
        plt.close(fig)

    for sc in dict.fromkeys(s for s, _ in PATHS):
        # (a) 피처 개수별 validation 성능 (튜닝 전, 공통 설정)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for fam in FAMS:
            if (sc, fam) not in forward_results:
                continue
            df = forward_results[sc, fam]; k = pick_k(df)[0]
            ax.plot(df.k, df.val_key, marker='o', ms=4, color=shade(fam, .75), label=f'{LABEL[fam]} (k={k})')
            ax.plot(k, df.loc[df.k == k, 'val_key'].iloc[0], marker='*', ms=14, color=shade(fam, .9))
        ax.set(title=f'{PROBLEM[sc]} | Bottom-up | Before tuning', xlabel='Number of features (k)',
               ylabel=f'{METRIC[sc]} @ FPR<=1% (validation)', ylim=(0, None))
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.grid(alpha=.3); ax.legend(); save(fig, f'{sc}_bottomup_before_tuning_curve')

        # (b) 튜닝 전·후 (선택한 k, validation). 연한 막대 = 전, 진한 막대 = 후
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for i, fam in enumerate(f for f in FAMS if (sc, f) in forward_results):
            for j, stage in enumerate(['before', 'after']):
                s = summary[(summary.scenario == sc) & (summary.family == fam) & (summary.stage == stage)].iloc[0]
                ax.bar(i + (j - .5) * .38, s.val_mean, .36, yerr=s.val_std if s.n_seeds > 1 else None, capsize=3,
                       color=shade(fam, [.45, .85][j]), label=f'{LABEL[fam]} {stage}')
                label_bar(ax, i + (j - .5) * .38, s.val_mean, s.val_mean + (s.val_std if s.n_seeds > 1 else 0))
        names = [f for f in FAMS if (sc, f) in forward_results]
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f'{LABEL[f]} (k={int(selected_k[(selected_k.scenario == sc) & (selected_k.family == f)].k_selected.iloc[0])})' for f in names])
        ax.set(title=f'{PROBLEM[sc]} | Bottom-up | Before vs after tuning', ylabel=f'{METRIC[sc]} @ FPR<=1% (validation)', ylim=(0, None))
        ax.margins(y=.12); ax.legend(fontsize=7, ncol=len(names), loc='upper center', bbox_to_anchor=(.5, -.1)); ax.grid(axis='y', alpha=.3)
        fig.text(0, -.12, 'RF: mean ± std over 5 seeds. LR/SVM: 1 seed.', fontsize=8)
        save(fig, f'{sc}_bottomup_before_after_tuning')

    """## 9. 최종 test 평가 (튜닝 전·후)

    선택한 시나리오에서 모델 3개 × 튜닝 전·후를 평가합니다.
    시드 반복은 validation 비교에만 적용하며 test는 원본과 같이 시드 42로 평가합니다.

    - **튜닝 전:** 팀 공통 하이퍼파라미터. **튜닝 후:** validation으로 고른 하이퍼파라미터. 피처는 둘 다 선택한 k개.
    - 시드 42 모델에 validation FPR 1%에서 정한 그 단계의 임계값을 그대로 쓴다.
    - **binary:** precision, recall의 양성 클래스는 monitored.
    - **multiclass96:** precision, recall은 unmonitored를 포함한 96개 클래스의 macro 평균. accuracy도 96개 클래스 전체 기준.
    - **ROC:** 두 과제 모두 monitored와 unmonitored를 구분하는 탐지 점수 기준.
    """

    # 9. test 평가 (튜닝 전·후)
    TAB = {'RF': '#1f77b4', 'SVM_RBF': '#ff7f0e', 'LR': '#2ca02c'}
    FULL = {'RF': 'Random Forest', 'SVM_RBF': 'RBF-SVM', 'LR': 'Logistic Regression'}
    STAGE = {'before': 'Before tuning', 'after': 'After tuning'}
    if RUN_TEST:
        test = parts['test']
        CLASSES = sorted(set(train.site_label))   # -1(unmonitored) + 0~94
        test_csv = RUN_DIR/'test_results.csv'
        rows = pd.read_csv(test_csv).to_dict('records') if test_csv.exists() else []
        done = {(r['scenario'], r['family'], r['stage'], r['k']) for r in rows}
        rocs = {}
        for r in selected_k.itertuples():
            sc, fam, feats = r.scenario, r.family, r.features.split('|')
            for stage, params in [('before', BASE_PARAMS[fam]), ('after', tuned[sc, fam])]:
                pred_csv = RUN_DIR/f'test_predictions_{sc}_{fam}_{stage}.csv'
                if (sc, fam, stage, len(feats)) in done and pred_csv.exists():
                    out = pd.read_csv(pred_csv)
                else:
                    th = float(results[(results.scenario == sc) & (results.family == fam) & (results.stage == stage)
                                       & (results.seed == RANDOM_STATE)].threshold.iloc[0])
                    m = build_model(fam, params, RANDOM_STATE).fit(train[feats], labels(train, sc))
                    out = score_table(m, test, feats, sc)
                    flag = out.monitor_score >= th
                    out['prediction'] = np.where(flag, out.candidate_site if sc == 'multiclass96' else 1, -1)
                    mon = out.is_monitored.eq(1).to_numpy(); pred = out.prediction.to_numpy()
                    hit = flag.to_numpy() & mon
                    rows = [x for x in rows if (x['scenario'], x['family'], x['stage']) != (sc, fam, stage)]
                    rows.append(dict(scenario=sc, family=fam, stage=stage, k=len(feats), threshold=th,
                                     accuracy=(pred == out.y_true.to_numpy()).mean(),
                                     **(dict(precision=hit.sum() / max(flag.sum(), 1), recall=hit.sum() / mon.sum()) if sc == 'binary' else
                                        dict(precision=precision_score(out.y_true, pred, labels=CLASSES, average='macro', zero_division=0),
                                             recall=recall_score(out.y_true, pred, labels=CLASSES, average='macro', zero_division=0))),
                                     FPR=(flag.to_numpy() & ~mon).sum() / (~mon).sum(),
                                     ROC_AUC=roc_auc_score(out.is_monitored, out.monitor_score)))
                    out.to_csv(pred_csv, index=False)
                    pd.DataFrame(rows).to_csv(test_csv, index=False)
                rocs[sc, fam, stage] = roc_curve(out.is_monitored, out.monitor_score)
        test_table = pd.DataFrame(rows)
        print(test_table.round(4))

        for sc in dict.fromkeys(s for s, _ in PATHS):
            names = [f for f in FAMS if (sc, f) in forward_results]
            note = ('Precision / Recall: positive class = monitored' if sc == 'binary' else
                    'Precision / Recall: macro average over 96 classes (incl. unmonitored)')
            for stage in STAGE:
                # (c) 지표별 막대 (모델별 색)
                fig, ax = plt.subplots(figsize=(8, 5))
                for j, fam in enumerate(names):
                    s = test_table[(test_table.scenario == sc) & (test_table.family == fam) & (test_table.stage == stage)].iloc[0]
                    for i, mt in enumerate(['accuracy', 'precision', 'recall']):
                        x = i + (j - 1) * .27
                        ax.bar(x, s[mt] * 100, .25, color=TAB[fam], label=f'{FULL[fam]} (k={int(s.k)})' if i == 0 else None)
                        ax.annotate(f'{s[mt]*100:.1f}', (x, s[mt] * 100), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=9)
                ax.set_xticks(range(3)); ax.set_xticklabels(['Accuracy', 'Precision', 'Recall'])
                ax.set(title=f'{PROBLEM[sc]} | Bottom-up | {STAGE[stage]}', ylabel='Test score (%)', ylim=(0, 105),
                       xlabel=note + '\nThreshold fixed on validation at FPR <= 1%')
                ax.legend(loc='upper right'); ax.grid(axis='y', alpha=.3)
                save(fig, f'{sc}_bottomup_{stage}_tuning_test_bars')

                # (d) ROC (범례에 AUC)
                fig, ax = plt.subplots(figsize=(6, 5.5))
                for fam in names:
                    fpr, tpr, _ = rocs[sc, fam, stage]
                    s = test_table[(test_table.scenario == sc) & (test_table.family == fam) & (test_table.stage == stage)].iloc[0]
                    ax.plot(fpr, tpr, color=TAB[fam], lw=2, label=f'{FULL[fam]} (k={int(s.k)}, AUC={s.ROC_AUC:.3f})')
                ax.plot([0, 1], [0, 1], ls=':', color='gray', lw=1)
                ax.set(title=f'{PROBLEM[sc]} | Bottom-up | {STAGE[stage]} (ROC)', xlabel='False positive rate\nROC target: monitored vs unmonitored (detection score)',
                       ylabel='True positive rate')
                ax.legend(loc='lower right'); ax.grid(alpha=.3)
                save(fig, f'{sc}_bottomup_{stage}_tuning_test_roc')
    else:
        print('test는 아직 평가하지 않음 (RUN_TEST = False)')

    # 10. 결과 ZIP (그래프 JPEG 포함)
    archive = Path(str(RUN_DIR) + '.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(RUN_DIR.rglob('*')):
            if f.is_file():
                z.write(f, Path(RUN_DIR.name) / f.relative_to(RUN_DIR))
    print('결과:', archive, f'({archive.stat().st_size / 1e6:.1f} MB)')
    print('그래프:', sorted(p.name for p in FIG_DIR.glob('*.jpg')))
    return RUN_DIR
