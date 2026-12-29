# Exported from hr_attrition_project.ipynb. The notebook is the main version.

# ======================================================================
# Section 0 — Environment Setup
# ======================================================================
# Q1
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


# ======================================================================
# Section 1 — Data Loading & Initial Inspection
# ======================================================================
# Q2
df = pd.read_csv('data/hr_attrition_performance.csv')
raw_shape = df.shape
print('Shape (rows, columns):', raw_shape)
display(df.iloc[:5, :9]); display(df.iloc[:5, 9:18]); display(df.iloc[:5, 18:])

# Q3
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
print(list(df.columns))

# Q4
deep = df.memory_usage(deep=True).sum() / 1024**2
shallow = df.memory_usage(deep=False).sum() / 1024**2
print(f'deep=True : {deep:.2f} MB\ndeep=False: {shallow:.2f} MB')
answer('A text column stores references to its strings. With `deep=False` pandas may count only those references, so memory '
       'can be under-reported. `deep=True` also measures the strings themselves. The size of the gap depends on the pandas version, '
       'because newer versions store text more compactly.')

# Q5
print(df.dtypes.to_string())
answer('`monthly_income` should be numeric but is stored as text, because some values carry `$`, commas or `INR`. '
       '`date_of_joining` is also text and should be a date.')

# Q6
num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
display(df[num_cols].describe().T.round(2))
display(df[cat_cols].describe().T)
answer(f'Yes. `age` runs from {df.age.min():.0f} to {df.age.max():.0f}, outside 18-65. `distance_from_home_km` has a minimum of '
       f'{df.distance_from_home_km.min():.1f}, and a distance cannot be negative.')

# Q7
n_dup = int(df.duplicated().sum())
print(f'Duplicate rows: {n_dup} ({n_dup/len(df):.2%} of the data)')

# Q8
df = df.drop_duplicates().reset_index(drop=True)
raw = df.copy()            # untouched copy, used later for before/after checks
print('Shape after removing duplicates:', df.shape)

# Q9
print('Unique IDs:', df['employee_id'].nunique(), '| Rows:', len(df))
answer('Every ID appears once. If not, the same employee would have two conflicting records (likely after merging three HR systems), '
       'and copies could fall in both the training and test sets, making the scores look better than they are.')


# ======================================================================
# Section 2 — Data Quality & Anomaly Audit
# ======================================================================
# Q10
miss = pd.DataFrame({'missing': df.isna().sum(), 'percent': (df.isna().mean()*100).round(2)}).sort_values('missing', ascending=False)
n_missing = int(miss.missing.sum())
display(miss[miss.missing > 0])
answer('Columns above 5% missing: ' + ', '.join(f'`{c}` ({p}%)' for c, p in miss[miss.percent > 5].percent.items()) + '.')

# Q11
text_cols = [c for c in cat_cols if c not in ('employee_id', 'monthly_income', 'date_of_joining')]
for c in text_cols:
    print(f'{c}: {[str(v) for v in df[c].dropna().unique()]}')
def n_messy(s):
    s = s.dropna(); standard = s.str.strip().str.lower().map(s.groupby(s.str.strip().str.lower()).agg(lambda g: g.mode()[0]))
    return int((s != standard).sum())
messy = {c: n_messy(df[c]) for c in ('department', 'overtime')}
answer(f'`department` ({messy["department"]} affected rows) and `overtime` ({messy["overtime"]} rows) repeat the same category in '
       'different casing or with extra spaces.')

# Q12
print(df['business_travel'].value_counts().to_string())
typos = df['business_travel'].isin(['Travel_Rarly', 'NonTravel']).sum()
answer(f'Two misspellings affect {typos} rows: `Travel_Rarly` ({(df.business_travel=="Travel_Rarly").sum()}) and '
       f'`NonTravel` ({(df.business_travel=="NonTravel").sum()}).')

# Q13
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

# Q14
naive = pd.to_datetime(df['date_of_joining'], errors='coerce')
lost = naive.isna()
display(pd.DataFrame({'original': df.loc[lost, 'date_of_joining'], 'naive result': naive[lost]}).head(10))
print('Dates lost by naive parsing:', lost.sum())
answer(f'A plain `pd.to_datetime()` guesses one format from the first value and turns {lost.sum()} valid dates into missing values. '
       'The column mixes `MM/DD/YYYY`, `DD-MM-YYYY` and `DD-Mon-YY`.')

# Q15
rows = []
for c in num_cols:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    out = ((df[c] < q1 - 1.5*iqr) | (df[c] > q3 + 1.5*iqr)).sum()
    rows.append((c, out, round(out/len(df)*100, 2)))
outliers = pd.DataFrame(rows, columns=['column', 'outliers', 'percent']).sort_values('outliers', ascending=False)
display(outliers.head(8))
answer('The highest outlier shares are in ' + ', '.join(f'`{r.column}` ({r.percent}%)' for r in outliers.head(3).itertuples()) +
       '. The tenure columns are naturally right-skewed (few people stay very long), so those outliers are real people, not errors.')

# Q16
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

# Q17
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


# ======================================================================
# Section 3 — Cleaning Numeric-as-Text Columns
# ======================================================================
# Q18
def clean_money(x):
    if pd.isna(x):
        return np.nan
    text = re.sub(r'[^0-9.\-]', '', str(x))
    return float(text) if text else np.nan

df['monthly_income_clean'] = df['monthly_income'].apply(clean_money)
df[['monthly_income', 'monthly_income_clean']].head(8)

# Q19
before, after = df['monthly_income'].isna().sum(), df['monthly_income_clean'].isna().sum()
print(f'Missing before: {before} | after: {after}')
assert before == after, 'Cleaning created new missing values'
answer('The counts match, so no value was lost while cleaning.')

# Q20
df = df.drop(columns='monthly_income').rename(columns={'monthly_income_clean': 'monthly_income'})
print(df['monthly_income'].dtype)


# ======================================================================
# Section 4 — Standardizing Categorical Text
# ======================================================================
# Q21
def standardise(s):
    return s.str.strip().str.title()

df['department'] = standardise(df['department']).replace({'Hr': 'HR', 'It': 'IT'})   # .title() breaks abbreviations
df['overtime'] = standardise(df['overtime'])
print(df['department'].value_counts().to_string(), '\n'); print(df['overtime'].value_counts().to_string())

# Q22
df['business_travel'] = df['business_travel'].replace({'Travel_Rarly': 'Travel_Rarely', 'NonTravel': 'Non-Travel'})
print(df['business_travel'].value_counts().to_string())

# Q23
for c in text_cols:
    print(f'{c}: {sorted(str(v) for v in df[c].dropna().unique())}')
answer('Each category now appears once. Six departments remain, matching the brief.')


# ======================================================================
# Section 5 — Missing Value Treatment
# ======================================================================
# Q24
num_missing = [c for c in df.select_dtypes(include=np.number) if df[c].isna().any()]
skews = df[num_missing].skew().round(2)
display(skews.rename('skew').to_frame())
answer(f'`monthly_income` (skew {skews["monthly_income"]}) and `distance_from_home_km` (skew {skews["distance_from_home_km"]}) are strongly skewed, so the median is '
       'safer than the mean. The satisfaction and engagement scores are nearly symmetric, where mean and median are close; I use the median there too because '
       'it keeps the 1-5 ratings as valid whole numbers.')

# Q25
df[num_missing] = SimpleImputer(strategy='median').fit_transform(df[num_missing])
cat_missing = [c for c in text_cols if df[c].isna().any()]
df[cat_missing] = SimpleImputer(strategy='most_frequent').fit_transform(df[cat_missing].astype(object))
print('Filled numeric:', num_missing, '\nFilled text   :', cat_missing)

# Q26
print('Missing values left:', int(df.isna().sum().sum()))
assert df.isna().sum().sum() == 0


# ======================================================================
# Section 6 — Outlier Detection & Treatment
# ======================================================================
# Q27
rules = {'age': df['age'].between(18, 65), 'distance_from_home_km': df['distance_from_home_km'] >= 0, 'monthly_income': df['monthly_income'] > 0}
n_bad_rows = int((~pd.DataFrame(rules).all(axis=1)).sum())
for c, valid in rules.items():
    df.loc[~valid, c] = df.loc[valid, c].median()
    print(f'{c}: corrected {(~valid).sum()} values')
answer(f'I corrected these values instead of deleting the rows. Only {n_bad_rows} rows ({n_bad_rows/len(df):.1%}) are affected, but each still has more than 20 other valid fields, and the brief asks us '
       'not to discard more data than necessary. Capping would be wrong here: an age of -86 tells us nothing, so 18 would be no better a guess than the median.')

# Q28
before_cap = df[['distance_from_home_km', 'monthly_income']].copy()
capped = {}
for c in before_cap:
    q1, q3 = df[c].quantile([.25, .75]); low, high = max(0, q1 - 1.5*(q3-q1)), q3 + 1.5*(q3-q1)
    capped[c] = int((~df[c].between(low, high)).sum())
    df[c] = df[c].clip(low, high)
    print(f'{c}: {capped[c]} values capped at {high:,.1f} (largest was {before_cap[c].max():,.1f})')
answer('`monthly_income` gets the same treatment. The brief does not list it, but it contained values as high as '
       f'{before_cap.monthly_income.max():,.0f}, more than 20 times the median.')

# Q29
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
sns.boxplot(y=before_cap['distance_from_home_km'], ax=ax[0], color=BLUE, width=.35, fliersize=3); ax[0].set_title('Before capping')
sns.boxplot(y=df['distance_from_home_km'], ax=ax[1], color=GREEN, width=.35, fliersize=3); ax[1].set_title('After capping')
for a in ax: a.set_ylabel('Distance from home (km)')
show('01_outlier_treatment')


# ======================================================================
# Section 7 — Date Parsing & Feature Extraction
# ======================================================================
# Q30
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

# Q31
df['date_of_joining'] = df['date_of_joining'].fillna(df['date_of_joining'].median())
df['days_since_reference'] = (df['date_of_joining'].max() - df['date_of_joining']).dt.days
df[['date_of_joining', 'days_since_reference']].head()

# Q32
joining_date = df['date_of_joining'].copy()        # kept only for the exported clean file
df = df.drop(columns='date_of_joining')
print('date_of_joining' in df.columns)


# ======================================================================
# Section 8 — Exploratory Data Analysis: Univariate
# ======================================================================
# Q33
rate = df['attrition'].value_counts(normalize=True)
fig, ax = plt.subplots(figsize=(6, 3.4))
sns.countplot(x='attrition', hue='attrition', data=df, order=['No', 'Yes'], palette=PALETTE, width=.5, legend=False, ax=ax)
for i, k in enumerate(['No', 'Yes']):
    ax.text(i, (df.attrition == k).sum() + 60, f'{(df.attrition == k).sum():,} ({rate[k]:.1%})', ha='center')
ax.set(title='Employees who stayed and left', xlabel='Left the company', ylabel='Employees', ylim=(0, 5000)); show('02_attrition_balance')
answer(f'{rate["Yes"]:.1%} of employees left, about 1 leaver for every {rate["No"]/rate["Yes"]:.1f} who stayed. A model that always says "No" would already be '
       f'{rate["No"]:.1%} accurate, so accuracy alone is misleading here.')

# Q34
fig, ax = plt.subplots(figsize=(7, 3.4))
sns.histplot(df['performance_score_next_year'], kde=True, color=BLUE, ax=ax)
ax.set(title="Next year's performance score", xlabel='Score (0-100)', ylabel='Employees'); show('03_performance_distribution')
answer(f'It is approximately normal (skew {df.performance_score_next_year.skew():.2f}), centred on {df.performance_score_next_year.mean():.1f}.')

# Q35
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for a, c in zip(axes, ['age', 'years_at_company', 'years_in_current_role']):
    sns.histplot(df[c], ax=a, color=BLUE, bins=range(18, 68, 3) if c == 'age' else 25); a.set(title=c, xlabel='Years', ylabel='Employees')
show('04_age_tenure')
answer('Age is spread widely across working life. Both tenure columns are right-skewed: most employees are fairly new and few have stayed very long.')

# Q36
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
for a, c in zip(axes, ['gender', 'department']):
    sns.countplot(y=c, data=df, order=df[c].value_counts().index, color=BLUE, width=.6, ax=a); a.set(title=f'Employees by {c}', xlabel='Employees', ylabel='')
show('05_gender_department')


# ======================================================================
# Section 9 — Exploratory Data Analysis: Bivariate & Multivariate
# ======================================================================
# Q37
corr = df.select_dtypes(include=np.number).corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, cmap=sns.blend_palette(['#257de0', '#efefef', '#ec4647'], as_cmap=True), center=0, vmin=-1, vmax=1, linewidths=.5, ax=ax)
ax.set_title('Correlation between numeric columns'); show('06_correlation')
top_corr = corr['performance_score_next_year'].drop('performance_score_next_year').sort_values(key=abs, ascending=False).head(5)
display(top_corr.round(3).to_frame('correlation with performance'))
answer('Performance is most related to ' + ', '.join(f'`{k}` ({v:.2f})' for k, v in top_corr.head(4).items()) + '. All are moderate at best.')

# Q38
means = df.groupby('attrition')[['age', 'distance_from_home_km', 'monthly_income']].mean().round(2)
display(means)
answer(f'Age and distance barely differ between the two groups, so neither explains why people leave. I added income because it does differ: leavers earned '
       f'{means.loc["Yes","monthly_income"]:,.0f} on average, against {means.loc["No","monthly_income"]:,.0f} for those who stayed.')

# Q39
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for a, c in zip(axes, ['years_at_company', 'monthly_income']):
    sns.boxplot(x='attrition', y=c, hue='attrition', data=df, order=['No', 'Yes'], palette=PALETTE, width=.45, fliersize=2, legend=False, ax=a)
    a.set(title=f'{c} by attrition', xlabel='Left the company')
show('07_boxplots_attrition')
g = df.groupby('attrition')['years_at_company'].median()
answer(f'Tenure looks almost the same for both groups (median {g["No"]:.1f} years for stayers, {g["Yes"]:.1f} for leavers). Income separates them clearly.')

# Q40
ct = pd.crosstab(df['gender'], df['attrition'], normalize='index').round(3); ct['employees'] = df['gender'].value_counts()
display(ct)
dep = df.assign(left=df.attrition.eq('Yes')).groupby('department').agg(attrition_rate=('left', 'mean'), median_engagement=('engagement_survey_score', 'median'), employees=('left', 'size')).round(3).sort_values('attrition_rate', ascending=False)
display(dep)
top_g = ct['Yes'].idxmax()
answer(f'`{top_g}` has the highest rate ({ct.loc[top_g,"Yes"]:.1%}) but has only {ct.loc[top_g,"employees"]} employees, so the difference is not reliable. '
       f'I also checked the brief\'s claim that attrition spiked in two high-engagement units. The data does not show it: department rates only range from {dep.attrition_rate.min():.1%} to '
       f'{dep.attrition_rate.max():.1%}, and the highest, {dep.index[0]}, does not have unusually high engagement ({dep.median_engagement.iloc[0]:.1f}).')

# Q41
fig, ax = plt.subplots(figsize=(8, 4))
sns.scatterplot(x='age', y='performance_score_next_year', hue='attrition', hue_order=['No', 'Yes'], palette=PALETTE, data=df, alpha=.4, s=16, ax=ax)
ax.set(title='Age and next year\'s performance', xlabel='Age', ylabel='Performance score'); show('08_age_performance')
answer(f'There is no visible relationship (correlation {df.age.corr(df.performance_score_next_year):.2f}), and leavers are mixed evenly among those who stayed.')


# ======================================================================
# Section 10 — Feature Engineering
# ======================================================================
# Q42
df['role_stagnation_ratio'] = df['years_in_current_role'] / (df['years_at_company'] + 1)
df['overtime_strain'] = (df['overtime'] == 'Yes') * (6 - df['work_life_balance'])
display(df[['role_stagnation_ratio', 'overtime_strain']].describe().T.round(2))
answer('`role_stagnation_ratio` shows how much of an employee\'s time here was spent in the same role. `overtime_strain` is 0 without overtime and rises to 5 when '
       'someone works overtime and also rates work-life balance at 1. Both test ideas raised in the exit interviews.')

# Q43
df['tenure_band'] = pd.qcut(df['years_at_company'], q=4, labels=['Low', 'Medium', 'High', 'Very High']).astype(str)
print(df['tenure_band'].value_counts().to_string())

# Q44
answer('A tree only asks whether a value is above or below a cut-off, so rescaling a column does not change the possible splits. Logistic Regression, KNN and Naive Bayes '
       'use the actual size of the numbers (weights, distances and bell curves), so scaling and binning change their results.')


# ======================================================================
# Section 11 — Encoding Categorical Variables
# ======================================================================
# Q45
df_clean = df.copy()                                       # readable version for export and dashboard
df_clean.insert(df_clean.columns.get_loc('days_since_reference'), 'date_of_joining', joining_date.dt.strftime('%Y-%m-%d'))
df_clean.to_csv('data/Cleaned_Dataset.csv', index=False)
df['attrition'] = df['attrition'].map({'No': 0, 'Yes': 1})
print(df['attrition'].value_counts().to_string())

# Q46
employee_ids = df['employee_id'].copy()
df = df.drop(columns='employee_id')
print(df.shape)

# Q47
nominal = df.select_dtypes(exclude=np.number).columns.tolist()
df = pd.get_dummies(df, columns=nominal, drop_first=True, dtype=int)
print('Encoded:', nominal, '\nNew shape:', df.shape)

# Q48
print(df.dtypes.value_counts().to_string())
assert df.select_dtypes(exclude=np.number).empty


# ======================================================================
# Section 12 — Train/Test Split for Classification Target attrition
# ======================================================================
# Q49
X_clf = df.drop(columns=['attrition', 'performance_score_next_year'])
y_clf = df['attrition']
print('Features:', X_clf.shape, '| Target:', y_clf.shape)

# Q50
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_clf, y_clf, test_size=0.2, stratify=y_clf, random_state=RANDOM_STATE)
print(f'Train {X_train_c.shape}, leavers {y_train_c.mean():.1%} | Test {X_test_c.shape}, leavers {y_test_c.mean():.1%}')

# Q51
scaler_c = StandardScaler().fit(X_train_c)
X_train_c_scaled, X_test_c_scaled = scaler_c.transform(X_train_c), scaler_c.transform(X_test_c)
answer('The test set stands in for employees the model has never seen. If the scaler used their mean and spread, information about them would leak into training '
       'and the score would no longer be a fair estimate.')


# ======================================================================
# Section 13 — Logistic Regression
# ======================================================================
# Q52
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

# Q53
def plot_confusion(prob, title, name, threshold=0.5):
    cm = confusion_matrix(y_test_c, (prob >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    sns.heatmap(cm, annot=True, fmt='d', cbar=False, cmap=sns.light_palette(BLUE, as_cmap=True), linewidths=2,
                xticklabels=['Stayed', 'Left'], yticklabels=['Stayed', 'Left'], ax=ax)
    ax.set(title=title, xlabel='Predicted', ylabel='Actual'); show(name); return cm
cm = plot_confusion(probs_c['Logistic Regression'], 'Logistic Regression', '09_confusion_logistic')
answer(f'It struggles with leavers: it misses {cm[1,0]} of {cm[1].sum()}, but wrongly flags only {cm[0,1]} of {cm[0].sum()} stayers. That matters, because a missed leaver gets no '
       'retention offer at all.')

# Q54
coef = pd.Series(log_reg.coef_[0], index=X_train_c.columns)
top_coef = coef.reindex(coef.abs().sort_values(ascending=False).index).head(10)
display(top_coef.round(3).to_frame('coefficient (scaled)'))
answer(f'`{top_coef.index[0]}` dominates with a coefficient of {top_coef.iloc[0]:.2f}; the next largest is `{top_coef.index[1]}` at {top_coef.iloc[1]:.2f}. The negative sign means that higher income lowers the chance of leaving.')


# ======================================================================
# Section 14 — Decision Tree Classifier
# ======================================================================
# Q55
tree = DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE).fit(X_train_c, y_train_c)
m_dt = evaluate('Decision Tree', y_test_c, tree.predict_proba(X_test_c)[:, 1])

# Q56
deep_tree = DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE).fit(X_train_c, y_train_c)
gaps = pd.DataFrame({n: {'Train accuracy': m.score(X_train_c, y_train_c), 'Test accuracy': m.score(X_test_c, y_test_c)} for n, m in
                     {'max_depth=6': tree, 'max_depth=None': deep_tree}.items()}).T
gaps['Gap'] = gaps['Train accuracy'] - gaps['Test accuracy']
display(gaps.round(3))
answer(f'The limited tree overfits only slightly (gap {gaps.Gap.iloc[0]:.3f}). The unlimited tree memorises the training data (accuracy {gaps.iloc[1,0]:.3f}) and does worse on new data, '
       f'so its gap grows to {gaps.Gap.iloc[1]:.3f}. That is classic overfitting.')

# Q57
display(pd.Series(tree.feature_importances_, index=X_train_c.columns).sort_values(ascending=False).head(10).round(4).to_frame('Gini importance'))


# ======================================================================
# Section 15 — Random Forest Classifier
# ======================================================================
# Q58
rf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=N_JOBS).fit(X_train_c, y_train_c)
m_rf = evaluate('Random Forest', y_test_c, rf.predict_proba(X_test_c)[:, 1])
display(pd.DataFrame({'Decision Tree': m_dt, 'Random Forest': m_rf}).round(3))
answer(f'The forest is not better yet. ROC-AUC is about the same ({m_rf["ROC-AUC"]:.3f} against {m_dt["ROC-AUC"]:.3f}) and F1 is {m_rf["F1"]:.3f} against {m_dt["F1"]:.3f} for the single tree. Its precision is higher ({m_rf["Precision"]:.3f}) but recall is only {m_rf["Recall"]:.3f}: without class weights it is cautious about predicting the smaller class. '
       'Sections 24 and 27 deal with that.')

# Q59
imp = pd.Series(rf.feature_importances_, index=X_train_c.columns).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8, 4.6)); sns.barplot(x=imp.values, y=imp.index, color=BLUE, width=.6, ax=ax)
ax.set(title='What drives attrition (Random Forest)', xlabel='Gini importance', ylabel=''); show('10_attrition_importance')

# Q60
answer('Each tree is trained on a different random sample of rows (bagging) and may use only a random subset of features at each split. The trees therefore make different mistakes, '
       'and averaging them cancels much of the error. A single tree has nothing to balance its mistakes, so it overfits more easily.')


# ======================================================================
# Section 16 — K-Nearest Neighbours
# ======================================================================
# Q61
knn = KNeighborsClassifier(n_neighbors=5).fit(X_train_c_scaled, y_train_c)
m_knn = evaluate('KNN', y_test_c, knn.predict_proba(X_test_c_scaled)[:, 1])

# Q62
ks = list(range(1, 26, 2))
acc = [KNeighborsClassifier(n_neighbors=k).fit(X_train_c_scaled, y_train_c).score(X_test_c_scaled, y_test_c) for k in ks]
cv_f1 = [cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)), X_train_c, y_train_c, cv=5, scoring='f1').mean() for k in ks]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(ks, acc, marker='o', lw=2, color=BLUE); ax[0].set(title='Test accuracy', xlabel='k', ylabel='Accuracy')
ax[1].plot(ks, cv_f1, marker='o', lw=2, color=BLUE); ax[1].set(title='F1 on training folds', xlabel='k', ylabel='F1')
show('11_knn_elbow')
answer(f'Test accuracy is highest at k={ks[int(np.argmax(acc))]} ({max(acc):.3f}), but that is close to the {1-y_test_c.mean():.3f} from always guessing "stayed", and as k grows KNN gets there by predicting that almost nobody leaves. '
       f'F1, measured only on training data, is best at k={ks[int(np.argmax(cv_f1))]}. I would choose by F1, although KNN is weak at every k.')

# Q63
answer('KNN measures distance across all features together. Without scaling, `monthly_income` (tens of thousands) would swamp a 1-5 satisfaction score, so "nearest" would mean "similar income" and little else. '
       'Trees look at one feature at a time, so the units do not matter. In this dataset income happens to be the main driver, so unscaled KNN could even look better by luck; scaling is still the correct method.')


# ======================================================================
# Section 17 — Naive Bayes
# ======================================================================
# Q64
nb = GaussianNB().fit(X_train_c_scaled, y_train_c)
m_nb = evaluate('Naive Bayes', y_test_c, nb.predict_proba(X_test_c_scaled)[:, 1])

# Q65
pair = X_train_c[['years_at_company', 'years_in_current_role']].corr().iloc[0, 1]
answer(f'`years_at_company` and `years_in_current_role` are clearly related (correlation {pair:.2f}), because nobody can be in a role longer than in the company. Naive Bayes counts them as two separate pieces of evidence. '
       f'The damage is limited, since neither says much about attrition. Its ROC-AUC is {m_nb["ROC-AUC"]:.3f} and F1 {m_nb["F1"]:.3f}, against {m_lr["ROC-AUC"]:.3f} and {m_lr["F1"]:.3f} for Logistic Regression.')


# ======================================================================
# Section 18 — Classification Model Comparison
# ======================================================================
# Q66
comparison_c = pd.DataFrame(results_c).T.sort_values('F1', ascending=False)
display(comparison_c.round(3))

# Q67
TARGET_C = {'Accuracy': .83, 'ROC-AUC': .78, 'Recall': .60}
passed = comparison_c[(comparison_c.Accuracy >= .83) & (comparison_c['ROC-AUC'] >= .78) & (comparison_c.Recall >= .60)]
display(comparison_c[list(TARGET_C)].ge(pd.Series(TARGET_C)).replace({True: 'met', False: 'missed'}))
answer(('With default settings, these models meet all three targets: ' + ', '.join(passed.index) + '. ' if len(passed) else 'With default settings, no model meets all three targets. ') +
       'Recall is the hard one, because default models lean towards the majority class. The final recommendation is made after tuning and imbalance handling (Sections 24 and 27).')

# Q68
fig, ax = plt.subplots(figsize=(6.4, 5))
for (n, p), c, ls in zip(probs_c.items(), [BLUE, ORANGE, GREEN, '#6a4ce2', '#191919'], ['-', '-', '-', '--', ':']):
    RocCurveDisplay.from_predictions(y_test_c, p, name=n, ax=ax, curve_kwargs={'color': c, 'lw': 2, 'ls': ls})
ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=1); ax.set(title='ROC curves', xlabel='False positive rate', ylabel='True positive rate (recall)')
show('12_roc_curves')


# ======================================================================
# Section 19 — Train/Test Split for Regression Target performance_score_next_year
# ======================================================================
# Q69
X_reg = df.drop(columns=['attrition', 'performance_score_next_year']); y_reg = df['performance_score_next_year']
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=RANDOM_STATE)
print(X_train_r.shape, X_test_r.shape)

# Q70
scaler_r = StandardScaler().fit(X_train_r)
X_train_r_scaled, X_test_r_scaled = scaler_r.transform(X_train_r), scaler_r.transform(X_test_r)


# ======================================================================
# Section 20 — Linear Regression
# ======================================================================
# Q71
results_r = {}
def evaluate_r(name, pred, store=True):
    m = {'R2': r2_score(y_test_r, pred), 'RMSE': np.sqrt(mean_squared_error(y_test_r, pred)), 'MAE': mean_absolute_error(y_test_r, pred)}
    if store: results_r[name] = m
    print(f'{name}: ' + ' | '.join(f'{k} {v:.3f}' for k, v in m.items())); return m
lin = LinearRegression().fit(X_train_r_scaled, y_train_r); pred_lin = lin.predict(X_test_r_scaled)
m_lin = evaluate_r('Linear Regression', pred_lin)

# Q72
fig, ax = plt.subplots(figsize=(5.4, 4.8)); lims = [40, 100]
ax.scatter(y_test_r, pred_lin, s=14, alpha=.4, color=BLUE, linewidths=0); ax.plot(lims, lims, color='#191919', lw=1.5)
ax.set(title='Predicted and actual performance', xlabel='Actual score', ylabel='Predicted score', xlim=lims, ylim=lims); show('13_predicted_actual')
answer(f'The points follow the line only loosely. Predictions stay between {pred_lin.min():.0f} and {pred_lin.max():.0f} while real scores run from {y_test_r.min():.0f} to {y_test_r.max():.0f}, so the model is too cautious about very high and very low performers.')

# Q73
fig, ax = plt.subplots(figsize=(7, 3.6)); res = y_test_r - pred_lin
ax.scatter(pred_lin, res, s=14, alpha=.4, color=BLUE, linewidths=0); ax.axhline(0, color='#191919', lw=1.5)
ax.set(title='Residuals', xlabel='Predicted score', ylabel='Actual minus predicted'); show('14_residuals')
halves = res.groupby(pred_lin > np.median(pred_lin)).std()
answer(f'There is no funnel or curve. The spread is similar for low and high predictions ({halves[False]:.1f} and {halves[True]:.1f} points), so the assumptions of Linear Regression look reasonable.')


# ======================================================================
# Section 21 — Decision Tree & Random Forest Regressors
# ======================================================================
# Q74
tree_r = DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE).fit(X_train_r, y_train_r)
rf_r = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=N_JOBS).fit(X_train_r, y_train_r)
m_dtr = evaluate_r('Decision Tree Regressor', tree_r.predict(X_test_r)); m_rfr = evaluate_r('Random Forest Regressor', rf_r.predict(X_test_r))

# Q75
imp_r = pd.Series(rf_r.feature_importances_, index=X_reg.columns).sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 3.8)); sns.barplot(x=imp_r.values, y=imp_r.index, color=BLUE, width=.6, ax=ax)
ax.set(title='What drives next year\'s performance (Random Forest)', xlabel='Importance', ylabel=''); show('15_performance_importance')
answer('Yes. The leading drivers are ' + ', '.join(f'`{c}`' for c in imp_r.index[:4]) + '. It is reasonable that satisfied, well-trained employees with a healthy workload perform better, and a company can act on all of these.')


# ======================================================================
# Section 22 — KNN Regressor
# ======================================================================
# Q76
from sklearn.neighbors import KNeighborsRegressor
knn_r = KNeighborsRegressor(n_neighbors=7).fit(X_train_r_scaled, y_train_r)
m_knnr = evaluate_r('KNN Regressor', knn_r.predict(X_test_r_scaled))
answer(f'KNN explains far less than Linear Regression (R² {m_knnr["R2"]:.3f} against {m_lin["R2"]:.3f}). With {X_reg.shape[1]} features, most of them irrelevant, the nearest neighbours are not truly similar employees.')


# ======================================================================
# Section 23 — Regression Model Comparison
# ======================================================================
# Q77
comparison_r = pd.DataFrame(results_r).T.sort_values('R2', ascending=False); display(comparison_r.round(3))

# Q78
baseline_rmse = np.sqrt(mean_squared_error(y_test_r, np.full(len(y_test_r), y_train_r.mean())))
rmse_needed = y_test_r.std(ddof=0) * np.sqrt(1 - .68)
best_r = comparison_r.index[0]
answer(f'No model meets both. {best_r} is best with RMSE {comparison_r.RMSE.iloc[0]:.2f} (target ≤ 10.5, met) but R² {comparison_r.R2.iloc[0]:.3f} (target ≥ 0.68, missed). '
       f'The two targets are not equally hard: predicting the average score for everyone already gives RMSE {baseline_rmse:.2f}, while R² 0.68 would need an RMSE of about {rmse_needed:.1f}. '
       'So meeting the RMSE target proves little, and R² is the honest measure. I would deploy Linear Regression: here it is both the most accurate and the easiest to explain, so there is no trade-off to make.')


# ======================================================================
# Section 24 — Hyperparameter Tuning
# ======================================================================
# Q79
cv5 = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE),
                    {'n_estimators': [100, 200, 300], 'max_depth': [6, 10, 14]}, cv=cv5, scoring='f1', n_jobs=N_JOBS).fit(X_train_c, y_train_c)
default_cv = cross_val_score(RandomForestClassifier(n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=N_JOBS), X_train_c, y_train_c, cv=cv5, scoring='f1').mean()
lr_cv = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X_train_c, y_train_c, cv=cv5, scoring='f1').mean()
print('Best parameters:', grid.best_params_, f'\nBest cross-validated F1: {grid.best_score_:.3f} (untuned forest: {default_cv:.3f}, Logistic Regression: {lr_cv:.3f})')
answer('I set `class_weight="balanced"` inside the search, so that tuning and imbalance handling are judged together.')

# Q80
best_clf = grid.best_estimator_
m_best = evaluate('Tuned Random Forest', y_test_c, best_clf.predict_proba(X_test_c)[:, 1])
display(pd.DataFrame({'Before tuning': m_rf, 'After tuning': m_best}).assign(Change=lambda d: d.iloc[:, 1] - d.iloc[:, 0]).round(3))
cm_best = plot_confusion(probs_c['Tuned Random Forest'], 'Tuned Random Forest', '16_confusion_best')
ok_all = m_best['Accuracy'] >= .83 and m_best['ROC-AUC'] >= .78 and m_best['Recall'] >= .60
answer(f'F1 rises from {m_rf["F1"]:.3f} to {m_best["F1"]:.3f} and recall from {m_rf["Recall"]:.3f} to {m_best["Recall"]:.3f}, while ROC-AUC moves only from {m_rf["ROC-AUC"]:.3f} to {m_best["ROC-AUC"]:.3f}. '
       f'So the ranking of employees barely improved; the gain comes mainly from class weighting, which makes the model more willing to flag leavers. '
       + ('The tuned model meets all three classification targets.' if ok_all else 'It still misses at least one classification target.')
       + f' **Logistic Regression is a close rival:** its test ROC-AUC is higher ({m_lr["ROC-AUC"]:.3f}) and it is easier to explain. I choose the forest because it has the best cross-validated F1 on training data ({grid.best_score_:.3f} against {lr_cv:.3f}), but the margin is small.')

# Q81
grid_r = GridSearchCV(RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE), {'max_depth': [4, 8, 12]}, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
                      scoring='r2', n_jobs=N_JOBS).fit(X_train_r, y_train_r)
m_rfr_t = evaluate_r('Tuned Random Forest Regressor', grid_r.best_estimator_.predict(X_test_r))
lin_cv = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()), X_train_r, y_train_r, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE), scoring='r2').mean()
print('Best parameters:', grid_r.best_params_, f'| CV R² forest {grid_r.best_score_:.3f}, Linear Regression {lin_cv:.3f}')
best_reg = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train_r, y_train_r)
answer(f'Test R² for the tuned forest is {m_rfr_t["R2"]:.3f}, still below Linear Regression ({m_lin["R2"]:.3f}). Cross-validation on training data agrees, so Linear Regression is the final regressor.')


# ======================================================================
# Section 25 — Cross-Validation & Stability Check
# ======================================================================
# Q82
cv_scores = cross_val_score(best_clf, X_clf, y_clf, cv=cv5, scoring='f1')
print('F1 per fold:', cv_scores.round(3), f'| mean {cv_scores.mean():.3f}, std {cv_scores.std():.3f}')

# Q83
answer(f'The standard deviation is {cv_scores.std():.3f}, ' + ('which is small, so the single test score is a fair estimate. ' if cv_scores.std() < .03 else 'which is noticeable, so a range is safer than one number. ') +
       f'The test F1 of {m_best["F1"]:.3f} compares with a cross-validated mean of {cv_scores.mean():.3f}. This only holds while future employees resemble those in this dataset.')


# ======================================================================
# Section 26 — Business Recommendation & Deployment Considerations
# ======================================================================
# Q84
top3_c = pd.Series(best_clf.feature_importances_, index=X_clf.columns).sort_values(ascending=False).head(3).index.tolist()
lin_coef = pd.Series(lin.coef_, index=X_reg.columns); top3_r = lin_coef.reindex(lin_coef.abs().sort_values(ascending=False).index).head(3).index.tolist()
flagged = cm_best[:, 1].sum()
answer(f'**Executive summary.** We can now give HR a monthly list of employees likely to leave. On {len(y_test_c):,} employees the model had never seen, it caught {cm_best[1,1]} of the {cm_best[1].sum()} who left, and '
       f'{cm_best[1,1]/flagged:.0%} of the people it flagged really did leave (accuracy {m_best["Accuracy"]:.1%}, ROC-AUC {m_best["ROC-AUC"]:.2f}). We recommend the tuned Random Forest for this. Pay is by far the strongest signal; '
       f'the top three features are {", ".join(top3_c)}, but the second and third add very little. For next year\'s performance we recommend Linear Regression (R² {m_lin["R2"]:.2f}, typical error {m_lin["MAE"]:.1f} points), '
       f'driven by {", ".join(top3_r)}. It is useful for ranking groups of employees, but not precise enough to judge one individual.')

# Q85
test_view = pd.DataFrame({'gender': df_clean.loc[X_test_c.index, 'gender'], 'actual': y_test_c, 'flag': best_clf.predict(X_test_c)})
fair = test_view.groupby('gender').apply(lambda g: pd.Series({'employees': len(g), 'left': g.actual.mean(), 'flagged': g.flag.mean(), 'recall': g.loc[g.actual == 1, 'flag'].mean()}), include_groups=False).round(3)
display(fair)
no_income = cross_val_score(best_clf, X_clf.drop(columns='monthly_income'), y_clf, cv=cv5, scoring='roc_auc').mean()
answer(f'**The model depends on one column.** Without `monthly_income`, cross-validated ROC-AUC falls to {no_income:.2f}, close to guessing (0.50). If pay data is late, wrong or recorded after someone resigns, the predictions fail. '
       'HR must confirm that income is captured before the decision to leave. The table also compares genders: "Other" is too small a group to judge, so fairness should be reviewed again on more data before launch.')

# Q86
joblib.dump(best_clf, 'models/attrition_classifier.pkl', compress=3); joblib.dump(best_reg, 'models/performance_regressor.pkl')
same = np.allclose(joblib.load('models/attrition_classifier.pkl').predict_proba(X_test_c), best_clf.predict_proba(X_test_c))
print('Saved. Reloaded model gives identical predictions:', same)


# ======================================================================
# Section 27 — Handling Class Imbalance
# ======================================================================
# Q87
log_bal = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE).fit(X_train_c_scaled, y_train_c)
m_lrb = evaluate('Logistic Regression (balanced)', y_test_c, log_bal.predict_proba(X_test_c_scaled)[:, 1])
answer(f'Yes. Recall rises from {m_lr["Recall"]:.3f} to {m_lrb["Recall"]:.3f}, but precision falls from {m_lr["Precision"]:.3f} to {m_lrb["Precision"]:.3f}. More leavers are caught, at the cost of more false alarms.')

# Q88
fig, ax = plt.subplots(figsize=(6.4, 4.2))
PrecisionRecallDisplay.from_predictions(y_test_c, probs_c['Tuned Random Forest'], name='Tuned Random Forest', ax=ax, curve_kwargs={'color': BLUE, 'lw': 2})
ax.axhline(y_test_c.mean(), color='#999999', lw=1.5, label=f'Random guessing ({y_test_c.mean():.2f})'); ax.legend(loc='lower left')
ax.set(title='Precision and recall', xlabel='Recall', ylabel='Precision'); show('17_precision_recall')
answer('ROC includes the many employees who stayed and were easy to classify, which makes the curve look good. Precision-recall looks only at leavers: how many were caught and how many alarms were real.')

# Q89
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


# ======================================================================
# Section 28 — Deeper Model Interpretability
# ======================================================================
# Q90
perm = permutation_importance(best_clf, X_test_c, y_test_c, scoring='roc_auc', n_repeats=5, random_state=RANDOM_STATE, n_jobs=N_JOBS)
perm_s = pd.Series(perm.importances_mean, index=X_clf.columns).sort_values(ascending=False)
gini_s = pd.Series(best_clf.feature_importances_, index=X_clf.columns).sort_values(ascending=False)
display(pd.DataFrame({'Permutation: feature': perm_s.index[:5], 'AUC lost': perm_s.values[:5].round(4), 'Gini: feature': gini_s.index[:5], 'Gini importance': gini_s.values[:5].round(4)}))
shared = set(perm_s.index[:5]) & set(gini_s.index[:5])
answer(f'They agree on first place, `{perm_s.index[0]}`, and share {len(shared)} of the top 5. Shuffling income costs {perm_s.iloc[0]:.3f} of ROC-AUC; shuffling the next feature costs only {perm_s.iloc[1]:.3f}. '
       'Gini gives the smaller features more credit than they deserve, because it favours columns with many distinct values.')

# Q91
fig, ax = plt.subplots(figsize=(7, 3.8))
PartialDependenceDisplay.from_estimator(best_clf, X_train_c.astype(float).sample(800, random_state=RANDOM_STATE), ['monthly_income'], ax=ax, line_kw={'color': BLUE, 'lw': 2})
plt.gcf().axes[-1].set(xlabel='Monthly income', ylabel='Average predicted risk'); plt.gcf().suptitle('How income changes predicted attrition risk', fontweight='bold', fontsize=12); show('19_income_dependence')
bands = pd.cut(df_clean.monthly_income, [0, 30000, 45000, 60000, 75000, np.inf], labels=['Under 30k', '30-45k', '45-60k', '60-75k', 'Over 75k'])
band_rate = df_clean.attrition.eq('Yes').groupby(bands, observed=True).agg(['mean', 'size']).rename(columns={'mean': 'attrition rate', 'size': 'employees'}); display(band_rate.round(3))
answer(f'Risk falls steeply as income rises, then flattens. The raw data shows the same pattern: {band_rate.iloc[0,0]:.0%} of employees earning under 30,000 left, against {band_rate.iloc[-1,0]:.1%} of those earning over 75,000.')


# ======================================================================
# Section 29 — Learning Curves & Sample Efficiency
# ======================================================================
# Q92
sizes, tr, va = learning_curve(best_clf, X_train_c, y_train_c, cv=cv5, scoring='f1', train_sizes=[.1, .25, .5, .75, 1.], n_jobs=N_JOBS)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(sizes, tr.mean(1), marker='o', lw=2, color=ORANGE, label='Training data'); ax.plot(sizes, va.mean(1), marker='o', lw=2, color=BLUE, label='Unseen folds')
ax.legend(); ax.set(title='Learning curve', xlabel='Training employees', ylabel='F1', ylim=(.4, 1.03)); show('20_learning_curve')

# Q93
gain = va.mean(1)[-1] - va.mean(1)[-3]
answer(f'Doubling the training data from {sizes[-3]:,} to {sizes[-1]:,} employees changed F1 on unseen folds by only {gain:+.3f}. More rows of the same kind would help little. The training score ({tr.mean(1)[-1]:.2f}) stays far above the unseen score ({va.mean(1)[-1]:.2f}), so the forest also memorises some noise. '
       'Better information would help more: for example pay compared with the market, reasons for leaving, or changes in workload over time.')


# ======================================================================
# Section 30 — Extended Multivariate Analysis
# ======================================================================
# Q94
cols = ['age', 'years_at_company', 'years_in_current_role', 'performance_score_next_year']
short = {'years_at_company': 'company years', 'years_in_current_role': 'role years', 'performance_score_next_year': 'performance'}
g = sns.pairplot(df_clean.sample(1000, random_state=RANDOM_STATE)[cols + ['attrition']].rename(columns=short), hue='attrition', hue_order=['No', 'Yes'], palette=PALETTE, plot_kws={'alpha': .3, 's': 10}, height=1.9)
g.savefig('charts/21_pairplot.png'); plt.show()
answer('No separate clusters appear. Leavers and stayers overlap in every panel, which agrees with these columns having almost no importance in the classifier.')

# Q95
inter = df['distance_from_home_km'] * df['salary_hike_percent']
display(pd.Series({'distance_from_home_km': df.distance_from_home_km.corr(df.attrition), 'salary_hike_percent': df.salary_hike_percent.corr(df.attrition), 'distance x salary hike': inter.corr(df.attrition)}).round(4).to_frame('correlation with attrition'))
answer('`salary_hike_percent` is a percentage, not a binary flag, but the product can still be tested. All three correlations are close to zero, so the interaction adds nothing useful and I did not add it to the models.')

# Q96
numeric_features = [c for c in df_clean.select_dtypes(include=np.number) if c != 'performance_score_next_year']
skew_table = df_clean[numeric_features].skew().sort_values(ascending=False); display(skew_table.round(2).to_frame('skew'))
answer('Log-transform candidates (skew above 1): ' + ', '.join(f'`{c}`' for c in skew_table[skew_table > 1].index) + '.')

# Q97
c = skew_table.index[0]; logged = np.log1p(df_clean[c])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3)); sns.histplot(df_clean[c], bins=30, color=BLUE, ax=ax[0]); sns.histplot(logged, bins=30, color=GREEN, ax=ax[1])
ax[0].set(title='Original', ylabel='Employees'); ax[1].set(title='After log1p', xlabel=f'log(1 + {c})', ylabel='Employees'); show('22_log_transform')
answer(f'The skew of `{c}` falls from {df_clean[c].skew():.2f} to {logged.skew():.2f}. I kept the original column in the models, because this feature has almost no influence on either target.')


# ======================================================================
# Section 31 — Robustness & Sanity Checks
# ======================================================================
# Q98
seed_f1 = {}
for seed in (1, 2, 3):
    a, b, ya, yb = train_test_split(X_clf, y_clf, test_size=.2, stratify=y_clf, random_state=seed)
    m = RandomForestClassifier(**{**best_clf.get_params(), 'n_jobs': N_JOBS}).fit(a, ya); seed_f1[seed] = f1_score(yb, m.predict(b))
print({k: round(v, 3) for k, v in seed_f1.items()}, f'| range {min(seed_f1.values()):.3f} to {max(seed_f1.values()):.3f}')
inside = min(seed_f1.values()) <= m_best['F1'] <= max(seed_f1.values())
answer(f'The original split gave {m_best["F1"]:.3f}, ' + ('inside this range, so it is representative.' if inside else f'just outside this range. It is therefore fairer to quote the cross-validated mean of {cv_scores.mean():.3f}.'))

# Q99
row = X_clf.median().to_frame().T
row[[c for c in X_clf if set(X_clf[c].unique()) <= {0, 1}]] = 0
row = row.assign(monthly_income=X_clf.monthly_income.min(), job_satisfaction=1, environment_satisfaction=1, work_life_balance=1, overtime_Yes=1, overtime_strain=5, salary_hike_percent=0,
                 engagement_survey_score=X_clf.engagement_survey_score.min(), promotion_last_5years=0, absenteeism_days=X_clf.absenteeism_days.max())[X_clf.columns]
risky = best_clf.predict_proba(row)[0, 1]; safe = best_clf.predict_proba(row.assign(monthly_income=100000))[0, 1]
print(f'Extreme-risk employee: {risky:.1%} | Same employee earning 100,000: {safe:.1%}')
answer(f'The model gives this extreme profile a {risky:.0%} risk of leaving, as expected. Raising only the income to 100,000 cuts it to {safe:.0%}, even though every satisfaction score is still at its worst. That shows how much the model relies on pay.')


# ======================================================================
# Section 32 — Voting Ensemble & Final Wrap-Up
# ======================================================================
# Q100
vote = VotingClassifier([('lr', make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))), ('rf', RandomForestClassifier(**{**best_clf.get_params(), 'n_jobs': N_JOBS})),
                         ('nb', make_pipeline(StandardScaler(), GaussianNB()))], voting='soft').fit(X_train_c, y_train_c)
m_vote = evaluate('Voting Ensemble', y_test_c, vote.predict_proba(X_test_c)[:, 1])
display(pd.DataFrame({'Tuned Random Forest': m_best, 'Voting Ensemble': m_vote}).round(3))
answer(f'The ensemble scores F1 {m_vote["F1"]:.3f} and ROC-AUC {m_vote["ROC-AUC"]:.3f}, against {m_best["F1"]:.3f} and {m_best["ROC-AUC"]:.3f} for the tuned forest. ' +
       ('It does not beat the single model on F1, so the extra complexity is not justified.' if m_vote['F1'] <= m_best['F1'] else 'It is slightly better on F1, but the gain is small and three models are harder to explain and maintain, so I keep the single forest.'))

# Q101
answer(f'The most damaging problem was `monthly_income`: missing values, currency text, negative amounts and extreme values, all in the one column that decides the attrition model. At collection I would store the amount as a number and the currency in a '
       'separate field, and reject amounts outside an agreed range. Dates should use one format (YYYY-MM-DD), and tenure should be calculated from the joining date so that the two can never disagree.')

# Q102
display(pd.DataFrame({'Algorithm': ['Logistic Regression', 'Linear Regression', 'Decision Tree', 'Random Forest', 'KNN', 'Naive Bayes'],
                      'Attrition': ['yes', '-', 'yes', 'yes', 'yes', 'yes'], 'Performance': ['-', 'yes', 'yes', 'yes', 'yes', '-']}).set_index('Algorithm'))
answer('All six required families were trained. A soft-voting ensemble was added as an extra.')


# ======================================================================
# Section 33 — Using Both Models Together
# ======================================================================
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

priority = scored[(scored.segment == 'Priority: retain now') & (scored.attrition == 'No')].sort_values('attrition_risk', ascending=False)
display(priority[['employee_id', 'department', 'job_role', 'monthly_income', 'attrition_risk', 'predicted_performance']].head(10))
fig, ax = plt.subplots(figsize=(8, 4.4)); rest = scored.segment != 'Priority: retain now'
ax.scatter(scored.attrition_risk[rest], scored.predicted_performance[rest], s=10, alpha=.3, color='#9c9c9c', linewidths=0, label='All other employees')
ax.scatter(scored.attrition_risk[~rest], scored.predicted_performance[~rest], s=16, alpha=.75, color=ORANGE, linewidths=0, label='Priority: retain now')
ax.axvline(RISK_CUT, color='#666666', lw=1); ax.axhline(PERF_CUT, color='#666666', lw=1); ax.legend(loc='lower right')
ax.set(title='Who to retain first', xlabel='Predicted risk of leaving', ylabel='Predicted performance'); show('23_priority_segment')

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
