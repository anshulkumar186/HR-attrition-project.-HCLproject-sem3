#%% Q49
X_clf = df.drop(columns=['attrition', 'performance_score_next_year'])
y_clf = df['attrition']
print('Features:', X_clf.shape, '| Target:', y_clf.shape)
#%% Q50
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_clf, y_clf, test_size=0.2, stratify=y_clf, random_state=RANDOM_STATE)
print(f'Train {X_train_c.shape}, leavers {y_train_c.mean():.1%} | Test {X_test_c.shape}, leavers {y_test_c.mean():.1%}')
#%% Q51
scaler_c = StandardScaler().fit(X_train_c)
X_train_c_scaled, X_test_c_scaled = scaler_c.transform(X_train_c), scaler_c.transform(X_test_c)
answer('The test set stands in for employees the model has never seen. If the scaler used their mean and spread, information about them would leak into training '
       'and the score would no longer be a fair estimate.')
#%% Q52
results_c, probs_c = {}, {}
def evaluate(name, y_true, prob, threshold=0.5, store=True):
    pred = (np.asarray(prob) >= threshold).astype(int)
    m = {'Accuracy': accuracy_score(y_true, pred), 'Precision': precision_score(y_true, pred, zero_division=0),
         'Recall': recall_score(y_true, pred), 'F1': f1_score(y_true, pred), 'ROC-AUC': roc_auc_score(y_true, prob)}
    if store: results_c[name], probs_c[name] = m, prob
    print(f'{name}: ' + ' | '.join(f'{k} {v:.3f}' for k, v in m.items()))
    return m

log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X_train_c_scaled, y_train_c)
m_lr = evaluate('Logistic Regression', y_test_c, log_reg.predict_proba(X_test_c_scaled)[:, 1])
#%% Q53
def plot_confusion(prob, title, name, threshold=0.5):
    cm = confusion_matrix(y_test_c, (prob >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    sns.heatmap(cm, annot=True, fmt='d', cbar=False, cmap=sns.light_palette(BLUE, as_cmap=True), linewidths=2,
                xticklabels=['Stayed', 'Left'], yticklabels=['Stayed', 'Left'], ax=ax)
    ax.set(title=title, xlabel='Predicted', ylabel='Actual'); show(name); return cm
cm = plot_confusion(probs_c['Logistic Regression'], 'Logistic Regression', '09_confusion_logistic')
answer(f'It struggles with leavers: it misses {cm[1,0]} of {cm[1].sum()}, but wrongly flags only {cm[0,1]} of {cm[0].sum()} stayers. That matters, because a missed leaver gets no '
       'retention offer at all.')
#%% Q54
coef = pd.Series(log_reg.coef_[0], index=X_train_c.columns)
top_coef = coef.reindex(coef.abs().sort_values(ascending=False).index).head(10)
display(top_coef.round(3).to_frame('coefficient (scaled)'))
answer(f'`{top_coef.index[0]}` dominates with a coefficient of {top_coef.iloc[0]:.2f}; the next largest is `{top_coef.index[1]}` at {top_coef.iloc[1]:.2f}. The negative sign means that higher income lowers the chance of leaving.')
#%% Q55
tree = DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE).fit(X_train_c, y_train_c)
m_dt = evaluate('Decision Tree', y_test_c, tree.predict_proba(X_test_c)[:, 1])
#%% Q56
deep_tree = DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE).fit(X_train_c, y_train_c)
gaps = pd.DataFrame({n: {'Train accuracy': m.score(X_train_c, y_train_c), 'Test accuracy': m.score(X_test_c, y_test_c)} for n, m in
                     {'max_depth=6': tree, 'max_depth=None': deep_tree}.items()}).T
gaps['Gap'] = gaps['Train accuracy'] - gaps['Test accuracy']
display(gaps.round(3))
answer(f'The limited tree overfits only slightly (gap {gaps.Gap.iloc[0]:.3f}). The unlimited tree memorises the training data (accuracy {gaps.iloc[1,0]:.3f}) and does worse on new data, '
       f'so its gap grows to {gaps.Gap.iloc[1]:.3f}. That is classic overfitting.')
#%% Q57
display(pd.Series(tree.feature_importances_, index=X_train_c.columns).sort_values(ascending=False).head(10).round(4).to_frame('Gini importance'))
#%% Q58
rf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=N_JOBS).fit(X_train_c, y_train_c)
m_rf = evaluate('Random Forest', y_test_c, rf.predict_proba(X_test_c)[:, 1])
display(pd.DataFrame({'Decision Tree': m_dt, 'Random Forest': m_rf}).round(3))
answer(f'The forest is not better yet. ROC-AUC is about the same ({m_rf["ROC-AUC"]:.3f} against {m_dt["ROC-AUC"]:.3f}) and F1 is {m_rf["F1"]:.3f} against {m_dt["F1"]:.3f} for the single tree. Its precision is higher ({m_rf["Precision"]:.3f}) but recall is only {m_rf["Recall"]:.3f}: without class weights it is cautious about predicting the smaller class. '
       'Sections 24 and 27 deal with that.')
#%% Q59
imp = pd.Series(rf.feature_importances_, index=X_train_c.columns).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8, 4.6)); sns.barplot(x=imp.values, y=imp.index, color=BLUE, width=.6, ax=ax)
ax.set(title='What drives attrition (Random Forest)', xlabel='Gini importance', ylabel=''); show('10_attrition_importance')
#%% Q60
answer('Each tree is trained on a different random sample of rows (bagging) and may use only a random subset of features at each split. The trees therefore make different mistakes, '
       'and averaging them cancels much of the error. A single tree has nothing to balance its mistakes, so it overfits more easily.')
#%% Q61
knn = KNeighborsClassifier(n_neighbors=5).fit(X_train_c_scaled, y_train_c)
m_knn = evaluate('KNN', y_test_c, knn.predict_proba(X_test_c_scaled)[:, 1])
#%% Q62
ks = list(range(1, 26, 2))
acc = [KNeighborsClassifier(n_neighbors=k).fit(X_train_c_scaled, y_train_c).score(X_test_c_scaled, y_test_c) for k in ks]
cv_f1 = [cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)), X_train_c, y_train_c, cv=5, scoring='f1').mean() for k in ks]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(ks, acc, marker='o', lw=2, color=BLUE); ax[0].set(title='Test accuracy', xlabel='k', ylabel='Accuracy')
ax[1].plot(ks, cv_f1, marker='o', lw=2, color=BLUE); ax[1].set(title='F1 on training folds', xlabel='k', ylabel='F1')
show('11_knn_elbow')
answer(f'Test accuracy is highest at k={ks[int(np.argmax(acc))]} ({max(acc):.3f}), but that is close to the {1-y_test_c.mean():.3f} from always guessing "stayed", and as k grows KNN gets there by predicting that almost nobody leaves. '
       f'F1, measured only on training data, is best at k={ks[int(np.argmax(cv_f1))]}. I would choose by F1, although KNN is weak at every k.')
#%% Q63
answer('KNN measures distance across all features together. Without scaling, `monthly_income` (tens of thousands) would swamp a 1-5 satisfaction score, so "nearest" would mean "similar income" and little else. '
       'Trees look at one feature at a time, so the units do not matter. In this dataset income happens to be the main driver, so unscaled KNN could even look better by luck; scaling is still the correct method.')
#%% Q64
nb = GaussianNB().fit(X_train_c_scaled, y_train_c)
m_nb = evaluate('Naive Bayes', y_test_c, nb.predict_proba(X_test_c_scaled)[:, 1])
#%% Q65
pair = X_train_c[['years_at_company', 'years_in_current_role']].corr().iloc[0, 1]
answer(f'`years_at_company` and `years_in_current_role` are clearly related (correlation {pair:.2f}), because nobody can be in a role longer than in the company. Naive Bayes counts them as two separate pieces of evidence. '
       f'The damage is limited, since neither says much about attrition. Its ROC-AUC is {m_nb["ROC-AUC"]:.3f} and F1 {m_nb["F1"]:.3f}, against {m_lr["ROC-AUC"]:.3f} and {m_lr["F1"]:.3f} for Logistic Regression.')
#%% Q66
comparison_c = pd.DataFrame(results_c).T.sort_values('F1', ascending=False)
display(comparison_c.round(3))
#%% Q67
TARGET_C = {'Accuracy': .83, 'ROC-AUC': .78, 'Recall': .60}
passed = comparison_c[(comparison_c.Accuracy >= .83) & (comparison_c['ROC-AUC'] >= .78) & (comparison_c.Recall >= .60)]
display(comparison_c[list(TARGET_C)].ge(pd.Series(TARGET_C)).replace({True: 'met', False: 'missed'}))
answer(('With default settings, these models meet all three targets: ' + ', '.join(passed.index) + '. ' if len(passed) else 'With default settings, no model meets all three targets. ') +
       'Recall is the hard one, because default models lean towards the majority class. The final recommendation is made after tuning and imbalance handling (Sections 24 and 27).')
#%% Q68
fig, ax = plt.subplots(figsize=(6.4, 5))
for (n, p), c, ls in zip(probs_c.items(), [BLUE, ORANGE, GREEN, '#6a4ce2', '#191919'], ['-', '-', '-', '--', ':']):
    RocCurveDisplay.from_predictions(y_test_c, p, name=n, ax=ax, curve_kwargs={'color': c, 'lw': 2, 'ls': ls})
ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=1); ax.set(title='ROC curves', xlabel='False positive rate', ylabel='True positive rate (recall)')
show('12_roc_curves')
#%% Q69
X_reg = df.drop(columns=['attrition', 'performance_score_next_year']); y_reg = df['performance_score_next_year']
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=RANDOM_STATE)
print(X_train_r.shape, X_test_r.shape)
#%% Q70
scaler_r = StandardScaler().fit(X_train_r)
X_train_r_scaled, X_test_r_scaled = scaler_r.transform(X_train_r), scaler_r.transform(X_test_r)
#%% Q71
results_r = {}
def evaluate_r(name, pred, store=True):
    m = {'R2': r2_score(y_test_r, pred), 'RMSE': np.sqrt(mean_squared_error(y_test_r, pred)), 'MAE': mean_absolute_error(y_test_r, pred)}
    if store: results_r[name] = m
    print(f'{name}: ' + ' | '.join(f'{k} {v:.3f}' for k, v in m.items())); return m
lin = LinearRegression().fit(X_train_r_scaled, y_train_r); pred_lin = lin.predict(X_test_r_scaled)
m_lin = evaluate_r('Linear Regression', pred_lin)
#%% Q72
fig, ax = plt.subplots(figsize=(5.4, 4.8)); lims = [40, 100]
ax.scatter(y_test_r, pred_lin, s=14, alpha=.4, color=BLUE, linewidths=0); ax.plot(lims, lims, color='#191919', lw=1.5)
ax.set(title='Predicted and actual performance', xlabel='Actual score', ylabel='Predicted score', xlim=lims, ylim=lims); show('13_predicted_actual')
answer(f'The points follow the line only loosely. Predictions stay between {pred_lin.min():.0f} and {pred_lin.max():.0f} while real scores run from {y_test_r.min():.0f} to {y_test_r.max():.0f}, so the model is too cautious about very high and very low performers.')
#%% Q73
fig, ax = plt.subplots(figsize=(7, 3.6)); res = y_test_r - pred_lin
ax.scatter(pred_lin, res, s=14, alpha=.4, color=BLUE, linewidths=0); ax.axhline(0, color='#191919', lw=1.5)
ax.set(title='Residuals', xlabel='Predicted score', ylabel='Actual minus predicted'); show('14_residuals')
halves = res.groupby(pred_lin > np.median(pred_lin)).std()
answer(f'There is no funnel or curve. The spread is similar for low and high predictions ({halves[False]:.1f} and {halves[True]:.1f} points), so the assumptions of Linear Regression look reasonable.')
#%% Q74
tree_r = DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE).fit(X_train_r, y_train_r)
rf_r = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=N_JOBS).fit(X_train_r, y_train_r)
m_dtr = evaluate_r('Decision Tree Regressor', tree_r.predict(X_test_r)); m_rfr = evaluate_r('Random Forest Regressor', rf_r.predict(X_test_r))
#%% Q75
imp_r = pd.Series(rf_r.feature_importances_, index=X_reg.columns).sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 3.8)); sns.barplot(x=imp_r.values, y=imp_r.index, color=BLUE, width=.6, ax=ax)
ax.set(title='What drives next year\'s performance (Random Forest)', xlabel='Importance', ylabel=''); show('15_performance_importance')
answer('Yes. The leading drivers are ' + ', '.join(f'`{c}`' for c in imp_r.index[:4]) + '. It is reasonable that satisfied, well-trained employees with a healthy workload perform better, and a company can act on all of these.')
#%% Q76
from sklearn.neighbors import KNeighborsRegressor
knn_r = KNeighborsRegressor(n_neighbors=7).fit(X_train_r_scaled, y_train_r)
m_knnr = evaluate_r('KNN Regressor', knn_r.predict(X_test_r_scaled))
answer(f'KNN explains far less than Linear Regression (R² {m_knnr["R2"]:.3f} against {m_lin["R2"]:.3f}). With {X_reg.shape[1]} features, most of them irrelevant, the nearest neighbours are not truly similar employees.')
#%% Q77
comparison_r = pd.DataFrame(results_r).T.sort_values('R2', ascending=False); display(comparison_r.round(3))
#%% Q78
baseline_rmse = np.sqrt(mean_squared_error(y_test_r, np.full(len(y_test_r), y_train_r.mean())))
rmse_needed = y_test_r.std(ddof=0) * np.sqrt(1 - .68)
best_r = comparison_r.index[0]
answer(f'No model meets both. {best_r} is best with RMSE {comparison_r.RMSE.iloc[0]:.2f} (target ≤ 10.5, met) but R² {comparison_r.R2.iloc[0]:.3f} (target ≥ 0.68, missed). '
       f'The two targets are not equally hard: predicting the average score for everyone already gives RMSE {baseline_rmse:.2f}, while R² 0.68 would need an RMSE of about {rmse_needed:.1f}. '
       'So meeting the RMSE target proves little, and R² is the honest measure. I would deploy Linear Regression: here it is both the most accurate and the easiest to explain, so there is no trade-off to make.')
#%% Q79
cv5 = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE),
                    {'n_estimators': [100, 200, 300], 'max_depth': [6, 10, 14]}, cv=cv5, scoring='f1', n_jobs=N_JOBS).fit(X_train_c, y_train_c)
default_cv = cross_val_score(RandomForestClassifier(n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=N_JOBS), X_train_c, y_train_c, cv=cv5, scoring='f1').mean()
lr_cv = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X_train_c, y_train_c, cv=cv5, scoring='f1').mean()
print('Best parameters:', grid.best_params_, f'\nBest cross-validated F1: {grid.best_score_:.3f} (untuned forest: {default_cv:.3f}, Logistic Regression: {lr_cv:.3f})')
answer('I set `class_weight="balanced"` inside the search, so that tuning and imbalance handling are judged together.')
#%% Q80
best_clf = grid.best_estimator_
m_best = evaluate('Tuned Random Forest', y_test_c, best_clf.predict_proba(X_test_c)[:, 1])
display(pd.DataFrame({'Before tuning': m_rf, 'After tuning': m_best}).assign(Change=lambda d: d.iloc[:, 1] - d.iloc[:, 0]).round(3))
cm_best = plot_confusion(probs_c['Tuned Random Forest'], 'Tuned Random Forest', '16_confusion_best')
ok_all = m_best['Accuracy'] >= .83 and m_best['ROC-AUC'] >= .78 and m_best['Recall'] >= .60
answer(f'F1 rises from {m_rf["F1"]:.3f} to {m_best["F1"]:.3f} and recall from {m_rf["Recall"]:.3f} to {m_best["Recall"]:.3f}, while ROC-AUC moves only from {m_rf["ROC-AUC"]:.3f} to {m_best["ROC-AUC"]:.3f}. '
       f'So the ranking of employees barely improved; the gain comes mainly from class weighting, which makes the model more willing to flag leavers. '
       + ('The tuned model meets all three classification targets.' if ok_all else 'It still misses at least one classification target.')
       + f' **Logistic Regression is a close rival:** its test ROC-AUC is higher ({m_lr["ROC-AUC"]:.3f}) and it is easier to explain. I choose the forest because it has the best cross-validated F1 on training data ({grid.best_score_:.3f} against {lr_cv:.3f}), but the margin is small.')
#%% Q81
grid_r = GridSearchCV(RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE), {'max_depth': [4, 8, 12]}, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
                      scoring='r2', n_jobs=N_JOBS).fit(X_train_r, y_train_r)
m_rfr_t = evaluate_r('Tuned Random Forest Regressor', grid_r.best_estimator_.predict(X_test_r))
lin_cv = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()), X_train_r, y_train_r, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE), scoring='r2').mean()
print('Best parameters:', grid_r.best_params_, f'| CV R² forest {grid_r.best_score_:.3f}, Linear Regression {lin_cv:.3f}')
best_reg = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train_r, y_train_r)
answer(f'Test R² for the tuned forest is {m_rfr_t["R2"]:.3f}, still below Linear Regression ({m_lin["R2"]:.3f}). Cross-validation on training data agrees, so Linear Regression is the final regressor.')
#%% Q82
cv_scores = cross_val_score(best_clf, X_clf, y_clf, cv=cv5, scoring='f1')
print('F1 per fold:', cv_scores.round(3), f'| mean {cv_scores.mean():.3f}, std {cv_scores.std():.3f}')
#%% Q83
answer(f'The standard deviation is {cv_scores.std():.3f}, ' + ('which is small, so the single test score is a fair estimate. ' if cv_scores.std() < .03 else 'which is noticeable, so a range is safer than one number. ') +
       f'The test F1 of {m_best["F1"]:.3f} compares with a cross-validated mean of {cv_scores.mean():.3f}. This only holds while future employees resemble those in this dataset.')
#%% Q84
top3_c = pd.Series(best_clf.feature_importances_, index=X_clf.columns).sort_values(ascending=False).head(3).index.tolist()
lin_coef = pd.Series(lin.coef_, index=X_reg.columns); top3_r = lin_coef.reindex(lin_coef.abs().sort_values(ascending=False).index).head(3).index.tolist()
flagged = cm_best[:, 1].sum()
answer(f'**Executive summary.** We can now give HR a monthly list of employees likely to leave. On {len(y_test_c):,} employees the model had never seen, it caught {cm_best[1,1]} of the {cm_best[1].sum()} who left, and '
       f'{cm_best[1,1]/flagged:.0%} of the people it flagged really did leave (accuracy {m_best["Accuracy"]:.1%}, ROC-AUC {m_best["ROC-AUC"]:.2f}). We recommend the tuned Random Forest for this. Pay is by far the strongest signal; '
       f'the top three features are {", ".join(top3_c)}, but the second and third add very little. For next year\'s performance we recommend Linear Regression (R² {m_lin["R2"]:.2f}, typical error {m_lin["MAE"]:.1f} points), '
       f'driven by {", ".join(top3_r)}. It is useful for ranking groups of employees, but not precise enough to judge one individual.')
#%% Q85
test_view = pd.DataFrame({'gender': df_clean.loc[X_test_c.index, 'gender'], 'actual': y_test_c, 'flag': best_clf.predict(X_test_c)})
fair = test_view.groupby('gender').apply(lambda g: pd.Series({'employees': len(g), 'left': g.actual.mean(), 'flagged': g.flag.mean(), 'recall': g.loc[g.actual == 1, 'flag'].mean()}), include_groups=False).round(3)
display(fair)
no_income = cross_val_score(best_clf, X_clf.drop(columns='monthly_income'), y_clf, cv=cv5, scoring='roc_auc').mean()
answer(f'**The model depends on one column.** Without `monthly_income`, cross-validated ROC-AUC falls to {no_income:.2f}, close to guessing (0.50). If pay data is late, wrong or recorded after someone resigns, the predictions fail. '
       'HR must confirm that income is captured before the decision to leave. The table also compares genders: "Other" is too small a group to judge, so fairness should be reviewed again on more data before launch.')
#%% Q86
joblib.dump(best_clf, 'models/attrition_classifier.pkl', compress=3); joblib.dump(best_reg, 'models/performance_regressor.pkl')
same = np.allclose(joblib.load('models/attrition_classifier.pkl').predict_proba(X_test_c), best_clf.predict_proba(X_test_c))
print('Saved. Reloaded model gives identical predictions:', same)
