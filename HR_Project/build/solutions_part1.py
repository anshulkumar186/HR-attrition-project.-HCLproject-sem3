#%% Q1
import os, re, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from IPython.display import display, Markdown

from sklearn.model_selection import (train_test_split, GridSearchCV, cross_val_score, cross_val_predict,
                                     StratifiedKFold, KFold, learning_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay,
                             r2_score, mean_squared_error, mean_absolute_error)

RANDOM_STATE = 42
N_JOBS = 4
joblib.parallel_config(backend='threading')     # threads share memory, so this also runs on small laptops
np.random.seed(RANDOM_STATE)
warnings.filterwarnings('ignore', category=FutureWarning)
pd.set_option('display.width', 160, 'display.max_columns', 40)

BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'
PALETTE = {'No': BLUE, 'Yes': ORANGE}
sns.set_theme(style='whitegrid', rc={'grid.color': '#e7e7e7', 'axes.edgecolor': '#cccccc', 'axes.titleweight': 'bold',
                                     'axes.titlesize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                                     'figure.dpi': 110, 'savefig.dpi': 170, 'savefig.bbox': 'tight'})
os.makedirs('charts', exist_ok=True); os.makedirs('models', exist_ok=True)

def answer(text):
    """Show a written answer whose numbers come straight from the code."""
    display(Markdown('**Answer:** ' + text))

def show(name):
    """Save the current chart for the report, then display it."""
    plt.tight_layout(); plt.savefig(f'charts/{name}.png'); plt.show()

print('Libraries ready')
#%% Q2
df = pd.read_csv('data/hr_attrition_performance.csv')
raw_shape = df.shape
print('Shape (rows, columns):', raw_shape)
display(df.iloc[:5, :9]); display(df.iloc[:5, 9:18]); display(df.iloc[:5, 18:])
#%% Q3
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
print(list(df.columns))
#%% Q4
deep = df.memory_usage(deep=True).sum() / 1024**2
shallow = df.memory_usage(deep=False).sum() / 1024**2
print(f'deep=True : {deep:.2f} MB\ndeep=False: {shallow:.2f} MB')
answer('A text column stores references to its strings. With `deep=False` pandas may count only those references, so memory '
       'can be under-reported. `deep=True` also measures the strings themselves. The size of the gap depends on the pandas version, '
       'because newer versions store text more compactly.')
#%% Q5
print(df.dtypes.to_string())
answer('`monthly_income` should be numeric but is stored as text, because some values carry `$`, commas or `INR`. '
       '`date_of_joining` is also text and should be a date.')
#%% Q6
num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
display(df[num_cols].describe().T.round(2))
display(df[cat_cols].describe().T)
answer(f'Yes. `age` runs from {df.age.min():.0f} to {df.age.max():.0f}, outside 18-65. `distance_from_home_km` has a minimum of '
       f'{df.distance_from_home_km.min():.1f}, and a distance cannot be negative.')
#%% Q7
n_dup = int(df.duplicated().sum())
print(f'Duplicate rows: {n_dup} ({n_dup/len(df):.2%} of the data)')
#%% Q8
df = df.drop_duplicates().reset_index(drop=True)
raw = df.copy()            # untouched copy, used later for before/after checks
print('Shape after removing duplicates:', df.shape)
#%% Q9
print('Unique IDs:', df['employee_id'].nunique(), '| Rows:', len(df))
answer('Every ID appears once. If not, the same employee would have two conflicting records (likely after merging three HR systems), '
       'and copies could fall in both the training and test sets, making the scores look better than they are.')
#%% Q10
miss = pd.DataFrame({'missing': df.isna().sum(), 'percent': (df.isna().mean()*100).round(2)}).sort_values('missing', ascending=False)
n_missing = int(miss.missing.sum())
display(miss[miss.missing > 0])
answer('Columns above 5% missing: ' + ', '.join(f'`{c}` ({p}%)' for c, p in miss[miss.percent > 5].percent.items()) + '.')
#%% Q11
text_cols = [c for c in cat_cols if c not in ('employee_id', 'monthly_income', 'date_of_joining')]
for c in text_cols:
    print(f'{c}: {[str(v) for v in df[c].dropna().unique()]}')
def n_messy(s):
    s = s.dropna(); standard = s.str.strip().str.lower().map(s.groupby(s.str.strip().str.lower()).agg(lambda g: g.mode()[0]))
    return int((s != standard).sum())
messy = {c: n_messy(df[c]) for c in ('department', 'overtime')}
answer(f'`department` ({messy["department"]} affected rows) and `overtime` ({messy["overtime"]} rows) repeat the same category in '
       'different casing or with extra spaces.')
#%% Q12
print(df['business_travel'].value_counts().to_string())
typos = df['business_travel'].isin(['Travel_Rarly', 'NonTravel']).sum()
answer(f'Two misspellings affect {typos} rows: `Travel_Rarly` ({(df.business_travel=="Travel_Rarly").sum()}) and '
       f'`NonTravel` ({(df.business_travel=="NonTravel").sum()}).')
#%% Q13
as_number = pd.to_numeric(df['monthly_income'], errors='coerce')
bad_income = as_number.isna() & df['monthly_income'].notna()
print('Income values stored as text:', bad_income.sum())
display(df.loc[bad_income, ['employee_id', 'monthly_income']].head(15))
tag = np.select([df.monthly_income.astype(str).str.contains('INR'), df.monthly_income.astype(str).str.contains(r'\$')], ['INR', '$'], 'plain')
amount = pd.to_numeric(df.monthly_income.astype(str).str.replace(r'[^0-9.\-]', '', regex=True), errors='coerce')
med = amount.groupby(tag).median()
display(med.rename('median amount').round(0).to_frame())
answer(f'Some values say `$` and others `INR`, so I checked whether they are really different currencies. They are not: the medians are almost '
       f'equal ({med["$"]:,.0f}, {med["INR"]:,.0f} and {med["plain"]:,.0f} for unlabelled values). The symbols are formatting noise, so no conversion is applied.')
#%% Q14
naive = pd.to_datetime(df['date_of_joining'], errors='coerce')
lost = naive.isna()
display(pd.DataFrame({'original': df.loc[lost, 'date_of_joining'], 'naive result': naive[lost]}).head(10))
print('Dates lost by naive parsing:', lost.sum())
answer(f'A plain `pd.to_datetime()` guesses one format from the first value and turns {lost.sum()} valid dates into missing values. '
       'The column mixes `MM/DD/YYYY`, `DD-MM-YYYY` and `DD-Mon-YY`.')
#%% Q15
rows = []
for c in num_cols:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    out = ((df[c] < q1 - 1.5*iqr) | (df[c] > q3 + 1.5*iqr)).sum()
    rows.append((c, out, round(out/len(df)*100, 2)))
outliers = pd.DataFrame(rows, columns=['column', 'outliers', 'percent']).sort_values('outliers', ascending=False)
display(outliers.head(8))
answer('The highest outlier shares are in ' + ', '.join(f'`{r.column}` ({r.percent}%)' for r in outliers.head(3).itertuples()) +
       '. The tenure columns are naturally right-skewed (few people stay very long), so those outliers are real people, not errors.')
#%% Q16
bad_age = (df['age'] < 18) | (df['age'] > 65)
bad_dist = df['distance_from_home_km'] < 0
bad_inc = amount <= 0
print(f'Impossible ages: {bad_age.sum()} | Negative distances: {bad_dist.sum()} | Negative incomes: {bad_inc.sum()}')
display(df.loc[bad_age | bad_dist, ['employee_id', 'age', 'distance_from_home_km']].head(10))
# two extra consistency checks that the brief does not list
joined = pd.to_datetime(df['date_of_joining'], errors='coerce', format='mixed')
date_tenure = (joined.max() - joined).dt.days / 365.25
tenure_corr = date_tenure.corr(df['years_at_company'])
young = int(((df.age.between(18, 65)) & (df.age - df.years_at_company < 18)).sum())
answer(f'{bad_age.sum()} ages and {bad_dist.sum()} distances are impossible. I also found {bad_inc.sum()} negative incomes, which the brief does not mention. '
       f'Two further problems cannot be repaired, only reported: `date_of_joining` does not agree with `years_at_company` (correlation {tenure_corr:.2f}, '
       f'when it should be close to 1), and {young} employees would have joined before turning 18.')
#%% Q17
audit = pd.DataFrame([
    ['Duplicate rows', 'all columns', n_dup, 'Removed'],
    ['Missing values', ', '.join(miss[miss.missing > 0].index), n_missing, 'Median (numbers) / most frequent (text)'],
    ['Numbers stored as text', 'monthly_income', int(bad_income.sum()), 'Symbols removed, converted to number'],
    ['Mixed date formats', 'date_of_joining', int(lost.sum()), 'Each format parsed with its own rule'],
    ['Casing / extra spaces', 'department, overtime', sum(messy.values()), 'Trimmed and standardised'],
    ['Spelling mistakes', 'business_travel', int(typos), 'Corrected with a mapping'],
    ['Impossible ages', 'age', int(bad_age.sum()), 'Replaced with median'],
    ['Negative distances', 'distance_from_home_km', int(bad_dist.sum()), 'Replaced with median'],
    ['Negative incomes', 'monthly_income', int(bad_inc.sum()), 'Replaced with median'],
    ['Date and tenure disagree', 'date_of_joining, years_at_company', len(df), 'Reported, cannot be repaired'],
    ['Joined before age 18', 'age, years_at_company', young, 'Reported, cannot be repaired'],
], columns=['Problem', 'Column(s)', 'Values affected', 'Action'])
display(audit)
#%% Q18
def clean_money(x):
    if pd.isna(x):
        return np.nan
    text = re.sub(r'[^0-9.\-]', '', str(x))
    return float(text) if text else np.nan

df['monthly_income_clean'] = df['monthly_income'].apply(clean_money)
df[['monthly_income', 'monthly_income_clean']].head(8)
#%% Q19
before, after = df['monthly_income'].isna().sum(), df['monthly_income_clean'].isna().sum()
print(f'Missing before: {before} | after: {after}')
assert before == after, 'Cleaning created new missing values'
answer('The counts match, so no value was lost while cleaning.')
#%% Q20
df = df.drop(columns='monthly_income').rename(columns={'monthly_income_clean': 'monthly_income'})
print(df['monthly_income'].dtype)
#%% Q21
def standardise(s):
    return s.str.strip().str.title()

df['department'] = standardise(df['department']).replace({'Hr': 'HR', 'It': 'IT'})   # .title() breaks abbreviations
df['overtime'] = standardise(df['overtime'])
print(df['department'].value_counts().to_string(), '\n'); print(df['overtime'].value_counts().to_string())
#%% Q22
df['business_travel'] = df['business_travel'].replace({'Travel_Rarly': 'Travel_Rarely', 'NonTravel': 'Non-Travel'})
print(df['business_travel'].value_counts().to_string())
#%% Q23
for c in text_cols:
    print(f'{c}: {sorted(str(v) for v in df[c].dropna().unique())}')
answer('Each category now appears once. Six departments remain, matching the brief.')
#%% Q24
num_missing = [c for c in df.select_dtypes(include=np.number) if df[c].isna().any()]
skews = df[num_missing].skew().round(2)
display(skews.rename('skew').to_frame())
answer(f'`monthly_income` (skew {skews["monthly_income"]}) and `distance_from_home_km` (skew {skews["distance_from_home_km"]}) are strongly skewed, so the median is '
       'safer than the mean. The satisfaction and engagement scores are nearly symmetric, where mean and median are close; I use the median there too because '
       'it keeps the 1-5 ratings as valid whole numbers.')
#%% Q25
df[num_missing] = SimpleImputer(strategy='median').fit_transform(df[num_missing])
cat_missing = [c for c in text_cols if df[c].isna().any()]
df[cat_missing] = SimpleImputer(strategy='most_frequent').fit_transform(df[cat_missing].astype(object))
print('Filled numeric:', num_missing, '\nFilled text   :', cat_missing)
#%% Q26
print('Missing values left:', int(df.isna().sum().sum()))
assert df.isna().sum().sum() == 0
#%% Q27
rules = {'age': df['age'].between(18, 65), 'distance_from_home_km': df['distance_from_home_km'] >= 0, 'monthly_income': df['monthly_income'] > 0}
n_bad_rows = int((~pd.DataFrame(rules).all(axis=1)).sum())
for c, valid in rules.items():
    df.loc[~valid, c] = df.loc[valid, c].median()
    print(f'{c}: corrected {(~valid).sum()} values')
answer(f'I corrected these values instead of deleting the rows. Only {n_bad_rows} rows ({n_bad_rows/len(df):.1%}) are affected, but each still has more than 20 other valid fields, and the brief asks us '
       'not to discard more data than necessary. Capping would be wrong here: an age of -86 tells us nothing, so 18 would be no better a guess than the median.')
#%% Q28
before_cap = df[['distance_from_home_km', 'monthly_income']].copy()
capped = {}
for c in before_cap:
    q1, q3 = df[c].quantile([.25, .75]); low, high = max(0, q1 - 1.5*(q3-q1)), q3 + 1.5*(q3-q1)
    capped[c] = int((~df[c].between(low, high)).sum())
    df[c] = df[c].clip(low, high)
    print(f'{c}: {capped[c]} values capped at {high:,.1f} (largest was {before_cap[c].max():,.1f})')
answer('`monthly_income` gets the same treatment. The brief does not list it, but it contained values as high as '
       f'{before_cap.monthly_income.max():,.0f}, more than 20 times the median.')
#%% Q29
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
sns.boxplot(y=before_cap['distance_from_home_km'], ax=ax[0], color=BLUE, width=.35, fliersize=3); ax[0].set_title('Before capping')
sns.boxplot(y=df['distance_from_home_km'], ax=ax[1], color=GREEN, width=.35, fliersize=3); ax[1].set_title('After capping')
for a in ax: a.set_ylabel('Distance from home (km)')
show('01_outlier_treatment')
#%% Q30
s = df['date_of_joining'].str.strip()
parsed = pd.to_datetime(s, format='%m/%d/%Y', errors='coerce')
for fmt in ('%d-%m-%Y', '%d-%b-%y'):
    parsed = parsed.fillna(pd.to_datetime(s, format=fmt, errors='coerce'))
dash_days = s[s.str.match(r'^\d{1,2}-\d{1,2}-\d{4}$')].str.split('-').str[0].astype(int)
df['date_of_joining'] = parsed
print('Failed to parse:', parsed.isna().sum(), '| Range:', parsed.min().date(), 'to', parsed.max().date())
print('Smallest day in the DD-MM-YYYY group:', dash_days.min())
answer(f'All dates parse when each format has its own rule. One hidden issue: the `DD-MM-YYYY` group has no day below {dash_days.min()}. This suggests that dates such as 05-06-2021 '
       'were already turned into month-first dates by a spreadsheet before we received the file. Those day/month swaps cannot be detected now, so this column is only approximate.')
#%% Q31
df['date_of_joining'] = df['date_of_joining'].fillna(df['date_of_joining'].median())
df['days_since_reference'] = (df['date_of_joining'].max() - df['date_of_joining']).dt.days
df[['date_of_joining', 'days_since_reference']].head()
#%% Q32
joining_date = df['date_of_joining'].copy()        # kept only for the exported clean file
df = df.drop(columns='date_of_joining')
print('date_of_joining' in df.columns)
#%% Q33
rate = df['attrition'].value_counts(normalize=True)
fig, ax = plt.subplots(figsize=(6, 3.4))
sns.countplot(x='attrition', hue='attrition', data=df, order=['No', 'Yes'], palette=PALETTE, width=.5, legend=False, ax=ax)
for i, k in enumerate(['No', 'Yes']):
    ax.text(i, (df.attrition == k).sum() + 60, f'{(df.attrition == k).sum():,} ({rate[k]:.1%})', ha='center')
ax.set(title='Employees who stayed and left', xlabel='Left the company', ylabel='Employees', ylim=(0, 5000)); show('02_attrition_balance')
answer(f'{rate["Yes"]:.1%} of employees left, about 1 leaver for every {rate["No"]/rate["Yes"]:.1f} who stayed. A model that always says "No" would already be '
       f'{rate["No"]:.1%} accurate, so accuracy alone is misleading here.')
#%% Q34
fig, ax = plt.subplots(figsize=(7, 3.4))
sns.histplot(df['performance_score_next_year'], kde=True, color=BLUE, ax=ax)
ax.set(title="Next year's performance score", xlabel='Score (0-100)', ylabel='Employees'); show('03_performance_distribution')
answer(f'It is approximately normal (skew {df.performance_score_next_year.skew():.2f}), centred on {df.performance_score_next_year.mean():.1f}.')
#%% Q35
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for a, c in zip(axes, ['age', 'years_at_company', 'years_in_current_role']):
    sns.histplot(df[c], ax=a, color=BLUE, bins=range(18, 68, 3) if c == 'age' else 25); a.set(title=c, xlabel='Years', ylabel='Employees')
show('04_age_tenure')
answer('Age is spread widely across working life. Both tenure columns are right-skewed: most employees are fairly new and few have stayed very long.')
#%% Q36
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
for a, c in zip(axes, ['gender', 'department']):
    sns.countplot(y=c, data=df, order=df[c].value_counts().index, color=BLUE, width=.6, ax=a); a.set(title=f'Employees by {c}', xlabel='Employees', ylabel='')
show('05_gender_department')
#%% Q37
corr = df.select_dtypes(include=np.number).corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, cmap=sns.blend_palette(['#257de0', '#efefef', '#ec4647'], as_cmap=True), center=0, vmin=-1, vmax=1, linewidths=.5, ax=ax)
ax.set_title('Correlation between numeric columns'); show('06_correlation')
top_corr = corr['performance_score_next_year'].drop('performance_score_next_year').sort_values(key=abs, ascending=False).head(5)
display(top_corr.round(3).to_frame('correlation with performance'))
answer('Performance is most related to ' + ', '.join(f'`{k}` ({v:.2f})' for k, v in top_corr.head(4).items()) + '. All are moderate at best.')
#%% Q38
means = df.groupby('attrition')[['age', 'distance_from_home_km', 'monthly_income']].mean().round(2)
display(means)
answer(f'Age and distance barely differ between the two groups, so neither explains why people leave. I added income because it does differ: leavers earned '
       f'{means.loc["Yes","monthly_income"]:,.0f} on average, against {means.loc["No","monthly_income"]:,.0f} for those who stayed.')
#%% Q39
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for a, c in zip(axes, ['years_at_company', 'monthly_income']):
    sns.boxplot(x='attrition', y=c, hue='attrition', data=df, order=['No', 'Yes'], palette=PALETTE, width=.45, fliersize=2, legend=False, ax=a)
    a.set(title=f'{c} by attrition', xlabel='Left the company')
show('07_boxplots_attrition')
g = df.groupby('attrition')['years_at_company'].median()
answer(f'Tenure looks almost the same for both groups (median {g["No"]:.1f} years for stayers, {g["Yes"]:.1f} for leavers). Income separates them clearly.')
#%% Q40
ct = pd.crosstab(df['gender'], df['attrition'], normalize='index').round(3); ct['employees'] = df['gender'].value_counts()
display(ct)
dep = df.assign(left=df.attrition.eq('Yes')).groupby('department').agg(attrition_rate=('left', 'mean'), median_engagement=('engagement_survey_score', 'median'), employees=('left', 'size')).round(3).sort_values('attrition_rate', ascending=False)
display(dep)
top_g = ct['Yes'].idxmax()
answer(f'`{top_g}` has the highest rate ({ct.loc[top_g,"Yes"]:.1%}) but has only {ct.loc[top_g,"employees"]} employees, so the difference is not reliable. '
       f'I also checked the brief\'s claim that attrition spiked in two high-engagement units. The data does not show it: department rates only range from {dep.attrition_rate.min():.1%} to '
       f'{dep.attrition_rate.max():.1%}, and the highest, {dep.index[0]}, does not have unusually high engagement ({dep.median_engagement.iloc[0]:.1f}).')
#%% Q41
fig, ax = plt.subplots(figsize=(8, 4))
sns.scatterplot(x='age', y='performance_score_next_year', hue='attrition', hue_order=['No', 'Yes'], palette=PALETTE, data=df, alpha=.4, s=16, ax=ax)
ax.set(title='Age and next year\'s performance', xlabel='Age', ylabel='Performance score'); show('08_age_performance')
answer(f'There is no visible relationship (correlation {df.age.corr(df.performance_score_next_year):.2f}), and leavers are mixed evenly among those who stayed.')
#%% Q42
df['role_stagnation_ratio'] = df['years_in_current_role'] / (df['years_at_company'] + 1)
df['overtime_strain'] = (df['overtime'] == 'Yes') * (6 - df['work_life_balance'])
display(df[['role_stagnation_ratio', 'overtime_strain']].describe().T.round(2))
answer('`role_stagnation_ratio` shows how much of an employee\'s time here was spent in the same role. `overtime_strain` is 0 without overtime and rises to 5 when '
       'someone works overtime and also rates work-life balance at 1. Both test ideas raised in the exit interviews.')
#%% Q43
df['tenure_band'] = pd.qcut(df['years_at_company'], q=4, labels=['Low', 'Medium', 'High', 'Very High']).astype(str)
print(df['tenure_band'].value_counts().to_string())
#%% Q44
answer('A tree only asks whether a value is above or below a cut-off, so rescaling a column does not change the possible splits. Logistic Regression, KNN and Naive Bayes '
       'use the actual size of the numbers (weights, distances and bell curves), so scaling and binning change their results.')
#%% Q45
df_clean = df.copy()                                       # readable version for export and dashboard
df_clean.insert(df_clean.columns.get_loc('days_since_reference'), 'date_of_joining', joining_date.dt.strftime('%Y-%m-%d'))
df_clean.to_csv('data/Cleaned_Dataset.csv', index=False)
df['attrition'] = df['attrition'].map({'No': 0, 'Yes': 1})
print(df['attrition'].value_counts().to_string())
#%% Q46
employee_ids = df['employee_id'].copy()
df = df.drop(columns='employee_id')
print(df.shape)
#%% Q47
nominal = df.select_dtypes(exclude=np.number).columns.tolist()
df = pd.get_dummies(df, columns=nominal, drop_first=True, dtype=int)
print('Encoded:', nominal, '\nNew shape:', df.shape)
#%% Q48
print(df.dtypes.value_counts().to_string())
assert df.select_dtypes(exclude=np.number).empty
