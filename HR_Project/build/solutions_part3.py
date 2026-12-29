#%% Q87
log_bal = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE).fit(X_train_c_scaled, y_train_c)
m_lrb = evaluate('Logistic Regression (balanced)', y_test_c, log_bal.predict_proba(X_test_c_scaled)[:, 1])
answer(f'Yes. Recall rises from {m_lr["Recall"]:.3f} to {m_lrb["Recall"]:.3f}, but precision falls from {m_lr["Precision"]:.3f} to {m_lrb["Precision"]:.3f}. More leavers are caught, at the cost of more false alarms.')
#%% Q88
fig, ax = plt.subplots(figsize=(6.4, 4.2))
PrecisionRecallDisplay.from_predictions(y_test_c, probs_c['Tuned Random Forest'], name='Tuned Random Forest', ax=ax, curve_kwargs={'color': BLUE, 'lw': 2})
ax.axhline(y_test_c.mean(), color='#999999', lw=1.5, label=f'Random guessing ({y_test_c.mean():.2f})'); ax.legend(loc='lower left')
ax.set(title='Precision and recall', xlabel='Recall', ylabel='Precision'); show('17_precision_recall')
answer('ROC includes the many employees who stayed and were easy to classify, which makes the curve look good. Precision-recall looks only at leavers: how many were caught and how many alarms were real.')
#%% Q89
oof_train = cross_val_predict(best_clf, X_train_c, y_train_c, cv=cv5, method='predict_proba')[:, 1]
sweep = pd.DataFrame([{'threshold': round(t, 1), 'precision': precision_score(y_train_c, oof_train >= t, zero_division=np.nan), 'recall': recall_score(y_train_c, oof_train >= t), 'F1': f1_score(y_train_c, oof_train >= t),
                       'flagged': (oof_train >= t).mean()} for t in np.arange(.1, .95, .1)]).round(3)
display(sweep)
fig, ax = plt.subplots(figsize=(7, 3.6))
for c, col in (('precision', BLUE), ('recall', ORANGE)): ax.plot(sweep.threshold, sweep[c], marker='o', lw=2, color=col, label=c.title())
ax.legend(); ax.set(title='Effect of the decision threshold', xlabel='Threshold', ylabel='Score'); show('18_threshold_sweep')
low = sweep[sweep.threshold == .3].iloc[0]; mid = sweep[sweep.threshold == .5].iloc[0]
answer(f'At 0.9 nobody is flagged, so precision is undefined. If missing a leaver costs much more than a false alarm, I would use 0.3: recall is {low.recall:.1%} with {low.flagged:.0%} of staff flagged. For the normal monthly list I keep 0.5 (recall {mid.recall:.1%}, precision {mid.precision:.1%}), '
       'because the brief says the retention budget is limited. The thresholds are compared on training folds, so the test set is not used to choose one.')
#%% Q90
perm = permutation_importance(best_clf, X_test_c, y_test_c, scoring='roc_auc', n_repeats=5, random_state=RANDOM_STATE, n_jobs=N_JOBS)
perm_s = pd.Series(perm.importances_mean, index=X_clf.columns).sort_values(ascending=False)
gini_s = pd.Series(best_clf.feature_importances_, index=X_clf.columns).sort_values(ascending=False)
display(pd.DataFrame({'Permutation: feature': perm_s.index[:5], 'AUC lost': perm_s.values[:5].round(4), 'Gini: feature': gini_s.index[:5], 'Gini importance': gini_s.values[:5].round(4)}))
shared = set(perm_s.index[:5]) & set(gini_s.index[:5])
answer(f'They agree on first place, `{perm_s.index[0]}`, and share {len(shared)} of the top 5. Shuffling income costs {perm_s.iloc[0]:.3f} of ROC-AUC; shuffling the next feature costs only {perm_s.iloc[1]:.3f}. '
       'Gini gives the smaller features more credit than they deserve, because it favours columns with many distinct values.')
#%% Q91
fig, ax = plt.subplots(figsize=(7, 3.8))
PartialDependenceDisplay.from_estimator(best_clf, X_train_c.astype(float).sample(800, random_state=RANDOM_STATE), ['monthly_income'], ax=ax, line_kw={'color': BLUE, 'lw': 2})
plt.gcf().axes[-1].set(xlabel='Monthly income', ylabel='Average predicted risk'); plt.gcf().suptitle('How income changes predicted attrition risk', fontweight='bold', fontsize=12); show('19_income_dependence')
bands = pd.cut(df_clean.monthly_income, [0, 30000, 45000, 60000, 75000, np.inf], labels=['Under 30k', '30-45k', '45-60k', '60-75k', 'Over 75k'])
band_rate = df_clean.attrition.eq('Yes').groupby(bands, observed=True).agg(['mean', 'size']).rename(columns={'mean': 'attrition rate', 'size': 'employees'}); display(band_rate.round(3))
answer(f'Risk falls steeply as income rises, then flattens. The raw data shows the same pattern: {band_rate.iloc[0,0]:.0%} of employees earning under 30,000 left, against {band_rate.iloc[-1,0]:.1%} of those earning over 75,000.')
#%% Q92
sizes, tr, va = learning_curve(best_clf, X_train_c, y_train_c, cv=cv5, scoring='f1', train_sizes=[.1, .25, .5, .75, 1.], n_jobs=N_JOBS)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(sizes, tr.mean(1), marker='o', lw=2, color=ORANGE, label='Training data'); ax.plot(sizes, va.mean(1), marker='o', lw=2, color=BLUE, label='Unseen folds')
ax.legend(); ax.set(title='Learning curve', xlabel='Training employees', ylabel='F1', ylim=(.4, 1.03)); show('20_learning_curve')
#%% Q93
gain = va.mean(1)[-1] - va.mean(1)[-3]
answer(f'Doubling the training data from {sizes[-3]:,} to {sizes[-1]:,} employees changed F1 on unseen folds by only {gain:+.3f}. More rows of the same kind would help little. The training score ({tr.mean(1)[-1]:.2f}) stays far above the unseen score ({va.mean(1)[-1]:.2f}), so the forest also memorises some noise. '
       'Better information would help more: for example pay compared with the market, reasons for leaving, or changes in workload over time.')
#%% Q94
cols = ['age', 'years_at_company', 'years_in_current_role', 'performance_score_next_year']
short = {'years_at_company': 'company years', 'years_in_current_role': 'role years', 'performance_score_next_year': 'performance'}
g = sns.pairplot(df_clean.sample(1000, random_state=RANDOM_STATE)[cols + ['attrition']].rename(columns=short), hue='attrition', hue_order=['No', 'Yes'], palette=PALETTE, plot_kws={'alpha': .3, 's': 10}, height=1.9)
g.savefig('charts/21_pairplot.png'); plt.show()
answer('No separate clusters appear. Leavers and stayers overlap in every panel, which agrees with these columns having almost no importance in the classifier.')
#%% Q95
inter = df['distance_from_home_km'] * df['salary_hike_percent']
display(pd.Series({'distance_from_home_km': df.distance_from_home_km.corr(df.attrition), 'salary_hike_percent': df.salary_hike_percent.corr(df.attrition), 'distance x salary hike': inter.corr(df.attrition)}).round(4).to_frame('correlation with attrition'))
answer('`salary_hike_percent` is a percentage, not a binary flag, but the product can still be tested. All three correlations are close to zero, so the interaction adds nothing useful and I did not add it to the models.')
#%% Q96
numeric_features = [c for c in df_clean.select_dtypes(include=np.number) if c != 'performance_score_next_year']
skew_table = df_clean[numeric_features].skew().sort_values(ascending=False); display(skew_table.round(2).to_frame('skew'))
answer('Log-transform candidates (skew above 1): ' + ', '.join(f'`{c}`' for c in skew_table[skew_table > 1].index) + '.')
#%% Q97
c = skew_table.index[0]; logged = np.log1p(df_clean[c])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3)); sns.histplot(df_clean[c], bins=30, color=BLUE, ax=ax[0]); sns.histplot(logged, bins=30, color=GREEN, ax=ax[1])
ax[0].set(title='Original', ylabel='Employees'); ax[1].set(title='After log1p', xlabel=f'log(1 + {c})', ylabel='Employees'); show('22_log_transform')
answer(f'The skew of `{c}` falls from {df_clean[c].skew():.2f} to {logged.skew():.2f}. I kept the original column in the models, because this feature has almost no influence on either target.')
#%% Q98
seed_f1 = {}
for seed in (1, 2, 3):
    a, b, ya, yb = train_test_split(X_clf, y_clf, test_size=.2, stratify=y_clf, random_state=seed)
    m = RandomForestClassifier(**{**best_clf.get_params(), 'n_jobs': N_JOBS}).fit(a, ya); seed_f1[seed] = f1_score(yb, m.predict(b))
print({k: round(v, 3) for k, v in seed_f1.items()}, f'| range {min(seed_f1.values()):.3f} to {max(seed_f1.values()):.3f}')
inside = min(seed_f1.values()) <= m_best['F1'] <= max(seed_f1.values())
answer(f'The original split gave {m_best["F1"]:.3f}, ' + ('inside this range, so it is representative.' if inside else f'just outside this range. It is therefore fairer to quote the cross-validated mean of {cv_scores.mean():.3f}.'))
#%% Q99
row = X_clf.median().to_frame().T
row[[c for c in X_clf if set(X_clf[c].unique()) <= {0, 1}]] = 0
row = row.assign(monthly_income=X_clf.monthly_income.min(), job_satisfaction=1, environment_satisfaction=1, work_life_balance=1, overtime_Yes=1, overtime_strain=5, salary_hike_percent=0,
                 engagement_survey_score=X_clf.engagement_survey_score.min(), promotion_last_5years=0, absenteeism_days=X_clf.absenteeism_days.max())[X_clf.columns]
risky = best_clf.predict_proba(row)[0, 1]; safe = best_clf.predict_proba(row.assign(monthly_income=100000))[0, 1]
print(f'Extreme-risk employee: {risky:.1%} | Same employee earning 100,000: {safe:.1%}')
answer(f'The model gives this extreme profile a {risky:.0%} risk of leaving, as expected. Raising only the income to 100,000 cuts it to {safe:.0%}, even though every satisfaction score is still at its worst. That shows how much the model relies on pay.')
#%% Q100
vote = VotingClassifier([('lr', make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))), ('rf', RandomForestClassifier(**{**best_clf.get_params(), 'n_jobs': N_JOBS})),
                         ('nb', make_pipeline(StandardScaler(), GaussianNB()))], voting='soft').fit(X_train_c, y_train_c)
m_vote = evaluate('Voting Ensemble', y_test_c, vote.predict_proba(X_test_c)[:, 1])
display(pd.DataFrame({'Tuned Random Forest': m_best, 'Voting Ensemble': m_vote}).round(3))
answer(f'The ensemble scores F1 {m_vote["F1"]:.3f} and ROC-AUC {m_vote["ROC-AUC"]:.3f}, against {m_best["F1"]:.3f} and {m_best["ROC-AUC"]:.3f} for the tuned forest. ' +
       ('It does not beat the single model on F1, so the extra complexity is not justified.' if m_vote['F1'] <= m_best['F1'] else 'It is slightly better on F1, but the gain is small and three models are harder to explain and maintain, so I keep the single forest.'))
#%% Q101
answer(f'The most damaging problem was `monthly_income`: missing values, currency text, negative amounts and extreme values, all in the one column that decides the attrition model. At collection I would store the amount as a number and the currency in a '
       'separate field, and reject amounts outside an agreed range. Dates should use one format (YYYY-MM-DD), and tenure should be calculated from the joining date so that the two can never disagree.')
#%% Q102
display(pd.DataFrame({'Algorithm': ['Logistic Regression', 'Linear Regression', 'Decision Tree', 'Random Forest', 'KNN', 'Naive Bayes'],
                      'Attrition': ['yes', '-', 'yes', 'yes', 'yes', 'yes'], 'Performance': ['-', 'yes', 'yes', 'yes', 'yes', '-']}).set_index('Algorithm'))
answer('All six required families were trained. A soft-voting ensemble was added as an extra.')
#%% EXTRA1 | ## Section 33 — Using Both Models Together\n\nThe brief says this step is "the actual business ask": find employees who are **both** likely to leave **and** likely to perform well. Every score below comes from a model that did not see that employee during training (5-fold out-of-fold prediction).
RISK_CUT = 0.5
risk = cross_val_predict(best_clf, X_clf, y_clf, cv=cv5, method='predict_proba')[:, 1]
perf = cross_val_predict(best_reg, X_reg, y_reg, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))
PERF_CUT = float(np.quantile(perf, 2/3))          # high potential = top third of predicted performance
scored = df_clean.assign(attrition_risk=risk.round(4), predicted_performance=perf.round(2))
hi_r, hi_p = risk >= RISK_CUT, perf >= PERF_CUT
scored['segment'] = np.select([hi_r & hi_p, hi_r & ~hi_p, ~hi_r & hi_p], ['Priority: retain now', 'At risk, lower potential', 'High potential, stable'], 'Stable')
summary = scored.assign(left=scored.attrition.eq('Yes')).groupby('segment').agg(employees=('left', 'size'), actually_left=('left', 'mean'), actual_performance=('performance_score_next_year', 'mean'),
                                                                                still_employed=('left', lambda s: int((~s).sum())), median_income=('monthly_income', 'median')).round(3).sort_values('actually_left', ascending=False)
display(summary)
pri = summary.loc['Priority: retain now']; base_left = y_clf.mean(); base_perf = y_reg.mean()
answer(f'The priority segment has {int(pri.employees)} employees. {pri.actually_left:.0%} of them really left, against {base_left:.0%} overall, and their average performance was {pri.actual_performance:.1f} against {base_perf:.1f}. '
       f'So the targeting works on both sides. {int(pri.still_employed)} of them are still employed, and they are the people to spend the retention budget on first.')
#%% EXTRA2 | ### Priority list and chart
priority = scored[(scored.segment == 'Priority: retain now') & (scored.attrition == 'No')].sort_values('attrition_risk', ascending=False)
display(priority[['employee_id', 'department', 'job_role', 'monthly_income', 'attrition_risk', 'predicted_performance']].head(10))
fig, ax = plt.subplots(figsize=(8, 4.4)); rest = scored.segment != 'Priority: retain now'
ax.scatter(scored.attrition_risk[rest], scored.predicted_performance[rest], s=10, alpha=.3, color='#9c9c9c', linewidths=0, label='All other employees')
ax.scatter(scored.attrition_risk[~rest], scored.predicted_performance[~rest], s=16, alpha=.75, color=ORANGE, linewidths=0, label='Priority: retain now')
ax.axvline(RISK_CUT, color='#666666', lw=1); ax.axhline(PERF_CUT, color='#666666', lw=1); ax.legend(loc='lower right')
ax.set(title='Who to retain first', xlabel='Predicted risk of leaving', ylabel='Predicted performance'); show('23_priority_segment')
#%% EXTRA3 | ### Leakage check\n\nThe notebook fills and caps values on the full dataset before splitting, as Q25 allows. This cell repeats the work with every cleaning statistic learned from training rows only.
leak = raw.drop(columns=['attrition', 'performance_score_next_year', 'employee_id', 'date_of_joining']).copy()
leak['monthly_income'] = raw['monthly_income'].apply(clean_money).where(lambda s: s > 0)
leak['age'] = leak['age'].where(leak['age'].between(18, 65)); leak['distance_from_home_km'] = leak['distance_from_home_km'].where(leak['distance_from_home_km'] >= 0)
leak = leak.select_dtypes(include=np.number)
for part in [X_train_c.index]:
    fill = leak.loc[part].median(); q1, q3 = leak.loc[part].quantile(.25), leak.loc[part].quantile(.75)
    leak = leak.fillna(fill)
    for c in ('monthly_income', 'distance_from_home_km'): leak[c] = leak[c].clip(upper=q3[c] + 1.5*(q3[c]-q1[c]))
X_strict = X_clf.copy(); X_strict[leak.columns] = leak
strict = RandomForestClassifier(**{**best_clf.get_params(), 'n_jobs': N_JOBS}).fit(X_strict.loc[X_train_c.index], y_train_c)
m_strict = evaluate('Strict cleaning', y_test_c, strict.predict_proba(X_strict.loc[X_test_c.index])[:, 1], store=False)
answer(f'ROC-AUC is {m_strict["ROC-AUC"]:.3f} with strict cleaning and {m_best["ROC-AUC"]:.3f} in the main notebook, so the simpler method did not inflate the result.')
#%% EXTRA4 | ### Save everything the dashboard and report need
scored.to_csv('data/scored_employees.csv', index=False); audit.to_csv('data/data_cleaning_log.csv', index=False)
meta = {'features': X_clf.columns.tolist(), 'risk_cut': RISK_CUT, 'perf_cut': PERF_CUT, 'raw_shape': raw_shape, 'clean_rows': len(df_clean), 'n_features': X_clf.shape[1],
        'classification': pd.DataFrame(results_c).T.to_dict('index'), 'regression': pd.DataFrame(results_r).T.to_dict('index'),
        'best_params': grid.best_params_, 'cv_f1_mean': cv_scores.mean(), 'cv_f1_std': cv_scores.std(), 'cv_f1_tuned': grid.best_score_, 'cv_f1_default': default_cv, 'cv_f1_logistic': lr_cv, 'seed_f1': list(seed_f1.values()),
        'no_income_auc': no_income, 'strict_auc': m_strict['ROC-AUC'], 'confusion': cm_best.tolist(), 'baseline_rmse': baseline_rmse, 'rmse_needed': rmse_needed, 'lin_cv_r2': lin_cv, 'rf_cv_r2': grid_r.best_score_,
        'attrition_rate': base_left, 'perf_mean': base_perf, 'segments': summary.reset_index().to_dict('records'), 'sweep': sweep.to_dict('records'),
        'income_bands': band_rate.reset_index(names='band').astype({'band': str}).to_dict('records'), 'departments': dep.reset_index().to_dict('records'), 'top_reg': lin_coef.reindex(lin_coef.abs().sort_values(ascending=False).index).head(8).round(3).to_dict(),
        'perm': perm_s.head(6).round(4).to_dict(), 'fairness': fair.reset_index().to_dict('records'), 'tenure_corr': tenure_corr, 'joined_young': young, 'risky': risky, 'safe': safe, 'capped': capped, 'n_bad_rows': n_bad_rows}
json.dump(meta, open('models/results.json', 'w'), indent=1, default=float)
print('Saved scored_employees.csv, data_cleaning_log.csv and results.json')
