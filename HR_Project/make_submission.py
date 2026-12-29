"""Create the eight submission files in Submission/.  First fill in student_details.txt, then run:  python make_submission.py"""
import html, json, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

import nbformat
import pandas as pd
from nbconvert import HTMLExporter
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Submission"
OUT.mkdir(exist_ok=True)
info = dict((k.strip().lower(), v.strip()) for k, v in (l.split("=", 1) for l in (ROOT / "student_details.txt").read_text(encoding="utf-8").splitlines() if "=" in l))
NAME, COLLEGE, LINK = (info.get(k, "") for k in ("name", "college", "github_link"))
ROLL_LABEL, ROLL = ("ERP", info["erp"]) if "erp" in info else ("Roll number", info.get("roll_number", ""))
LINK = LINK.removesuffix(".git")          # the web page address
PREFIX = re.sub(r"[^A-Za-z0-9]", "", NAME.title()) + "_" + re.sub(r"[^A-Za-z0-9]", "", ROLL)
R = json.loads((ROOT / "models" / "results.json").read_text())
C, G = R["classification"], R["regression"]
best, base_rf, logit, lin = C["Tuned Random Forest"], C["Random Forest"], C["Logistic Regression"], G["Linear Regression"]
cm = R["confusion"]; caught, leavers, flagged = cm[1][1], sum(cm[1]), cm[0][1] + cm[1][1]
seg = {s["segment"]: s for s in R["segments"]}; pri = seg["Priority: retain now"]
bands = R["income_bands"]; deps = R["departments"]
clean = pd.read_csv(ROOT / "data" / "Cleaned_Dataset.csv"); raw = pd.read_csv(ROOT / "data" / "hr_attrition_performance.csv").drop_duplicates()
log = pd.read_csv(ROOT / "data" / "data_cleaning_log.csv")
esc = html.escape
TITLE = "Employee Attrition and Forward Performance Modelling"

CSS = """
@page { size: A4; margin: 18mm 17mm 18mm; @bottom-center { content: counter(page); font: 9pt Arial; color: #666; } }
* { box-sizing: border-box; } body { font: 10.5pt/1.5 Arial, sans-serif; color: #191919; margin: 0; }
h1 { font-size: 22pt; line-height: 1.2; margin: 0 0 6pt; } h2 { font-size: 15pt; margin: 20pt 0 6pt; break-after: avoid; } h3 { font-size: 11.5pt; margin: 13pt 0 4pt; break-after: avoid; }
p { margin: 0 0 8pt; } ul, ol { margin: 0 0 8pt; padding-left: 18pt; } li { margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 12pt; font-size: 9.2pt; } tr { break-inside: avoid; }
th { text-align: left; border-bottom: 1.5pt solid #191919; padding: 4pt 6pt; } td { border-bottom: .5pt solid #ddd; padding: 4pt 6pt; vertical-align: top; } .n { text-align: right; white-space: nowrap; }
figure { margin: 8pt 0 12pt; break-inside: avoid; text-align: center; } figure img { max-width: 100%; max-height: 74mm; } figcaption { font-size: 9pt; color: #555; margin-top: 3pt; }
.meta { color: #555; margin-bottom: 14pt; } .cover { height: 245mm; display: flex; flex-direction: column; justify-content: center; break-after: page; } .cover h1 { font-size: 30pt; } .cover p { font-size: 12pt; }
pre { font: 8pt/1.4 Consolas, monospace; white-space: pre-wrap; overflow-wrap: anywhere; margin: 0 0 8pt; } code { font: 9pt Consolas, monospace; } .q { font-weight: bold; margin: 12pt 0 3pt; break-after: avoid; }
"""


def page(title, body, extra=""):
    return f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title><style>{CSS}{extra}</style></head><body>{body}</body></html>'


def table(rows, head, numeric=()):
    cell = lambda t, i, v: f'<{t}{" class=n" if i in numeric else ""}>{v}</{t}>'
    return "<table><thead><tr>" + "".join(cell("th", i, h) for i, h in enumerate(head)) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(cell("td", i, v) for i, v in enumerate(r)) + "</tr>" for r in rows) + "</tbody></table>"


def fig(name, caption):
    return f'<figure><img src="{(ROOT / "charts" / (name + ".png")).as_uri()}" alt="{esc(caption)}"><figcaption>{esc(caption)}</figcaption></figure>'


def browser():
    names = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    found = next((n for n in names if Path(n).exists()), None) or shutil.which("google-chrome") or shutil.which("chromium")
    return found or sys.exit("Microsoft Edge or Google Chrome is needed to create the PDFs.")


def finished(path):
    """A complete PDF ends with the marker %%EOF."""
    try:
        return path.stat().st_size > 1000 and b"%%EOF" in path.read_bytes()[-1024:]
    except OSError:
        return False


def close(process):
    """Close the browser copy opened by this script, and nothing else."""
    if process.poll() is None:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
        else:
            process.kill()
    process.wait(timeout=20)


def to_pdf(job):
    name, text = job
    target = OUT / name
    for attempt in range(2):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            source, draft = Path(tmp) / "page.html", Path(tmp) / "page.pdf"
            source.write_text(text, encoding="utf-8")
            process = subprocess.Popen([browser(), "--headless", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
                                        f"--print-to-pdf={draft}", source.as_uri()], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            end = time.time() + 60
            while time.time() < end and not finished(draft):      # the browser sometimes stays open after the PDF is done
                time.sleep(0.3)
            done = finished(draft)
            close(process)
            if done:
                try:
                    shutil.copy(draft, target)
                except PermissionError:
                    sys.exit(f"{name} is open in another program. Close it and run this again.")
                print("  made", name, flush=True)
                return
    sys.exit(f"{name} could not be created. Close some programs to free memory and run this again.")


pct = lambda v, d=0: f"{v:.{d}%}"
met = lambda ok: "Met" if ok else "<b>Missed</b>"
who = f"{esc(NAME)} &nbsp;|&nbsp; {ROLL_LABEL}: {esc(ROLL)} &nbsp;|&nbsp; {esc(COLLEGE)}"
targets = table([["Attrition: accuracy", "≥ 0.83", f'{best["Accuracy"]:.3f}', met(best["Accuracy"] >= .83)], ["Attrition: ROC-AUC", "≥ 0.78", f'{best["ROC-AUC"]:.3f}', met(best["ROC-AUC"] >= .78)],
                 ["Attrition: recall on leavers", "≥ 0.60", f'{best["Recall"]:.3f}', met(best["Recall"] >= .60)], ["Performance: R²", "≥ 0.68", f'{lin["R2"]:.3f}', met(lin["R2"] >= .68)],
                 ["Performance: RMSE", "≤ 10.5", f'{lin["RMSE"]:.2f}', met(lin["RMSE"] <= 10.5)]], ["Measure", "Target", "Result", "Status"], (1, 2))

# ---------------------------------------------------------------- synopsis
synopsis = page("Project synopsis", f"""
<h1>{TITLE}</h1><p class="meta">Project synopsis<br>{who}</p>
<h2>Problem</h2><p>A manufacturing client is losing employees and has a limited retention budget. Its reports treat attrition and performance separately, so HR cannot see which employees are both likely to leave and likely to perform well. Those are the people worth spending the budget on.</p>
<h2>Objective</h2><ul><li>Predict which employees are likely to leave (classification).</li><li>Predict each employee's performance score for next year (regression).</li><li>Use both predictions together to produce a priority list for retention.</li></ul>
<h2>Data</h2><p>The file <code>hr_attrition_performance.csv</code> has {R["raw_shape"][0]:,} rows and {R["raw_shape"][1]} columns from three merged HR systems. It contains duplicates, missing values, salaries stored as text, mixed date formats, spelling variations and impossible values. After cleaning, {R["clean_rows"]:,} employees remain.</p>
<h2>Method</h2><ol><li>Audit the data and record every problem found.</li><li>Clean the data without deleting valid employees.</li><li>Explore the data and create new features.</li><li>Train Logistic Regression, Decision Tree, Random Forest, KNN and Naive Bayes for attrition, and Linear Regression, Decision Tree, Random Forest and KNN for performance.</li><li>Handle class imbalance, tune with 5-fold cross-validation and explain the models.</li><li>Combine both models and present the result in a dashboard.</li></ol>
<h2>Tools</h2><p>Python, pandas, scikit-learn, Matplotlib, Seaborn, Plotly and Streamlit.</p>
<h2>Outcome</h2>{targets}
<p>The attrition model caught {caught} of {leavers} leavers in the test set. Combining both models identified {pri["employees"]} priority employees, of whom {pct(pri["actually_left"])} actually left, compared with {pct(R["attrition_rate"])} overall. The R² target was missed; the report explains why.</p>""", "h1{font-size:18pt} h2{font-size:12pt;margin:10pt 0 3pt} body{font-size:9.6pt;line-height:1.42} p,ul,ol{margin-bottom:4pt} li{margin-bottom:1pt} .meta{margin-bottom:6pt} td,th{padding:2.5pt 6pt}")

# ---------------------------------------------------------------- report
clf_rows = [[k, *(f"{v[m]:.3f}" for m in ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC"))] for k, v in sorted(C.items(), key=lambda kv: -kv[1]["F1"])]
reg_rows = [[k, f'{v["R2"]:.3f}', f'{v["RMSE"]:.2f}', f'{v["MAE"]:.2f}'] for k, v in sorted(G.items(), key=lambda kv: -kv[1]["R2"])]
low = next(s for s in R["sweep"] if s["threshold"] == .3); mid = next(s for s in R["sweep"] if s["threshold"] == .5)
report = page("Project report", f"""
<div class="cover"><p>Machine Learning Capstone Project</p><h1>{TITLE}</h1><p>Finding the employees who are most likely to leave and most worth keeping</p><p style="margin-top:40mm"><b>{esc(NAME)}</b><br>{ROLL_LABEL}: {esc(ROLL)}<br>{esc(COLLEGE)}</p></div>
<h2 style="margin-top:0">1. Summary</h2>
<p>This project predicts which employees are likely to leave, predicts how well they will perform next year, and combines the two to show HR whom to retain first.</p>
<ul><li><b>Leavers can be found early.</b> On {sum(map(sum, cm)):,} employees kept aside for testing, the model caught {caught} of the {leavers} who left. Of the {flagged} it flagged, {pct(caught / flagged)} really did leave.</li>
<li><b>Pay is the dominant signal.</b> {pct(bands[0]["attrition rate"])} of employees earning under 30,000 a month left, against {pct(bands[-1]["attrition rate"], 1)} of those earning over 75,000.</li>
<li><b>Using both models together works.</b> In the priority group, {pct(pri["actually_left"])} left (against {pct(R["attrition_rate"])} overall) and average performance was {pri["actual_performance"]:.1f} (against {R["perf_mean"]:.1f}). {pri["still_employed"]} of these employees are still with the company.</li>
<li><b>One target was missed.</b> Performance can be predicted only partly (R² {lin["R2"]:.2f}, target 0.68).</li></ul>{targets}
<h2>2. Business problem</h2><p>HCLTech's People Analytics team was asked to help a manufacturing client with rising voluntary attrition. The client's reports treat attrition and performance as separate subjects. The CHRO wants the retention budget spent only on employees who are both at risk of leaving and likely to perform well, with evidence that the targeting is accurate.</p>
<h2>3. Data and cleaning</h2><p>The raw file has {R["raw_shape"][0]:,} rows and {R["raw_shape"][1]} columns. The audit found the following problems.</p>
{table([[esc(a), esc(b).replace(", ", "<br>"), f"{c:,}", esc(d)] for a, b, c, d in log.itertuples(index=False)], ["Problem", "Column", "Values", "Action"], (2,))}
<h3>Decisions worth explaining</h3><ul>
<li><b>Impossible values were replaced, not deleted.</b> Only {R["n_bad_rows"]} rows ({pct(R["n_bad_rows"] / R["clean_rows"], 1)}) were affected, and their other fields were still valid. No employee was removed except exact duplicates.</li>
<li><b>Currency symbols were removed without conversion.</b> Some salaries were marked <code>$</code> and others <code>INR</code>, but their typical amounts are almost the same, so the symbols are formatting noise.</li>
<li><b>Extreme incomes were capped.</b> {R["capped"]["monthly_income"]} salaries were above the normal range, some more than 20 times the median. The brief did not list this problem.</li>
<li><b>Dates needed a separate rule for each format.</b> Reading them with default settings would have lost 639 joining dates.</li></ul>
<h3>Problems that could not be repaired</h3><p>Joining dates do not agree with the recorded years at the company (correlation {abs(R["tenure_corr"]):.2f}; it should be close to 1), and {R["joined_young"]} employees would have joined before turning 18. Some dates also appear to have had their day and month swapped before the file was received. These columns have almost no influence on the models, but the client should check them at source.</p>
<h2>4. What the data shows</h2>{fig("02_attrition_balance", "Figure 1. About one employee in five left, so accuracy alone would be misleading.")}
<p>A model that always predicts "stayed" would be {pct(1 - R["attrition_rate"], 1)} accurate and completely useless. Recall, F1 and ROC-AUC are therefore reported alongside accuracy.</p>
{fig("07_boxplots_attrition", "Figure 2. Years at the company barely differ between the groups. Income clearly does.")}
{table([[b["band"], f'{b["employees"]:,}', pct(b["attrition rate"], 1)] for b in bands], ["Monthly income", "Employees", "Attrition rate"], (1, 2))}
<p><b>The spike described in the brief is not visible.</b> The brief says attrition rose in two units with high engagement. In this data, department rates range only from {pct(deps[-1]["attrition_rate"], 1)} ({esc(deps[-1]["department"])}) to {pct(deps[0]["attrition_rate"], 1)} ({esc(deps[0]["department"])}), and engagement is almost the same everywhere. Overtime, manager changes and promotions, suggested in exit interviews, have only small effects.</p>
{fig("06_correlation", "Figure 3. Performance is related to satisfaction, work-life balance and training. Most other pairs are unrelated.")}
<h2>5. Method</h2><p>Three features were created: the share of time spent in the current role, an overtime strain score that combines overtime with poor work-life balance, and a tenure band. Text categories were one-hot encoded, giving {R["n_features"]} features. The data was split 80/20, keeping the same share of leavers in both parts. Scaling was learned from training data only. Each target was removed from the inputs of the other model.</p>
<p>Model choices and tuning used 5-fold cross-validation on the training data. Missing values were filled before splitting, as the project notebook allows. Repeating the work with cleaning rules learned only from training rows gave a ROC-AUC of {R["strict_auc"]:.3f}, against {best["ROC-AUC"]:.3f}, so this did not inflate the results.</p>
<h2>6. Predicting attrition</h2>{table(clf_rows, ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], (1, 2, 3, 4, 5))}
<p>The first Random Forest was cautious and found only {pct(base_rf["Recall"])} of leavers. Giving more weight to leavers and tuning the forest raised this to {pct(best["Recall"])}, with precision falling from {pct(base_rf["Precision"])} to {pct(best["Precision"])}. The final settings are {R["best_params"]["n_estimators"]} trees with a maximum depth of {R["best_params"]["max_depth"]}.</p>
<p><b>Logistic Regression is a close alternative.</b> Its ROC-AUC is higher ({logit["ROC-AUC"]:.3f}) and it is easier to explain. The forest was chosen for its better cross-validated F1 ({R["cv_f1_tuned"]:.3f} against {R["cv_f1_logistic"]:.3f}), but the gap is small.</p>
{fig("16_confusion_best", f"Figure 4. The final model caught {caught} of {leavers} leavers and raised {cm[0][1]} false alarms.")}{fig("12_roc_curves", "Figure 5. ROC curves for the five models before tuning.")}
<h3>Is the result stable?</h3><p>F1 across five folds averaged {R["cv_f1_mean"]:.3f} (standard deviation {R["cv_f1_std"]:.3f}). Three new random splits gave {min(R["seed_f1"]):.3f} to {max(R["seed_f1"]):.3f}. The test result of {best["F1"]:.3f} is in line with these.</p>
<h3>Choosing the threshold</h3><p>At the standard threshold of 0.5, the model finds {pct(mid["recall"])} of leavers in cross-validation and flags {pct(mid["flagged"])} of staff. Lowering it to 0.3 finds {pct(low["recall"])} but flags {pct(low["flagged"])}. Because the budget is limited, 0.5 is recommended. The dashboard lets HR change it.</p>{fig("18_threshold_sweep", "Figure 6. A lower threshold finds more leavers but raises more false alarms. At 0.9 nobody is flagged.")}
<h3>What drives the prediction</h3><p>Shuffling the income column lowers ROC-AUC by {R["perm"]["monthly_income"]:.2f}. No other column lowers it by more than {max(v for k, v in R["perm"].items() if k != "monthly_income"):.3f}.</p>{fig("19_income_dependence", "Figure 7. Predicted risk falls steeply until a monthly income of about 65,000, then levels off.")}
<h2>7. Predicting performance</h2>{table(reg_rows, ["Model", "R²", "RMSE", "MAE"], (1, 2, 3))}
<p>Linear Regression is the most accurate model and the easiest to explain. The strongest drivers are job satisfaction, work-life balance, environment satisfaction and training hours.</p>{fig("13_predicted_actual", "Figure 8. Predictions follow the actual scores, but only loosely.")}
<h3>Why the R² target was missed</h3><p>No model came close to 0.68, and tuning the forest did not close the gap (cross-validated R² {R["rf_cv_r2"]:.2f}, against {R["lin_cv_r2"]:.2f} for Linear Regression). The residuals show no pattern left to learn. The likely reason is that much of next year's performance depends on things this dataset does not record.</p>
<p>The RMSE target was met, but that proves little: predicting the average score for everyone already gives {R["baseline_rmse"]:.2f}. An R² of 0.68 would need an RMSE of about {R["rmse_needed"]:.1f}.</p>
<h2>8. Whom to retain first</h2><p>An employee is a priority if the predicted risk of leaving is at least 50% and predicted performance is in the top third. Each prediction was made by a model that had not seen that employee.</p>
{table([[esc(s["segment"]), f'{s["employees"]:,}', pct(s["actually_left"]), f'{s["actual_performance"]:.1f}', f'{s["still_employed"]:,}', f'{s["median_income"]:,.0f}'] for s in R["segments"]], ["Group", "Employees", "Actually left", "Average performance", "Still employed", "Median income"], (1, 2, 3, 4, 5))}
{fig("23_priority_segment", "Figure 9. Priority employees are both likely to leave and likely to perform well.")}
<h2>9. Recommendations</h2><ol><li><b>Start with the {pri["still_employed"]} priority employees who are still here.</b> Review their pay first: their group's median income is {pri["median_income"]:,.0f}, against {seg["High potential, stable"]["median_income"]:,.0f} for high-potential employees who are stable.</li>
<li><b>Review pay below 45,000 a month.</b> Attrition falls sharply above this level. Test pay changes on a small group before a wider rollout.</li><li><b>Invest in satisfaction, work-life balance and training to raise performance.</b> These relate to performance, but have little link to attrition in this data.</li><li><b>Fix salary and date entry at source,</b> with one number format, one date format and range checks.</li></ol>
<h2>10. Limitations</h2><ul><li><b>The attrition model depends on income.</b> Without it, ROC-AUC falls to {R["no_income_auc"]:.2f}, close to guessing. HR must confirm that income was recorded before each person decided to leave.</li><li><b>The model shows patterns, not causes.</b> It does not prove that a pay rise would make someone stay.</li><li><b>The dataset is synthetic.</b> The brief describes it as deliberately noisy, so the model must be retested on real records.</li><li><b>Fairness needs more checking.</b> The model caught {" and ".join(f"{pct(f['recall'])} of {f['gender'].lower()} leavers" for f in R["fairness"] if f["gender"] != "Other")} in the test set. The "Other" group had only {next(int(f["employees"]) for f in R["fairness"] if f["gender"] == "Other")} people, too few to judge.</li><li><b>Predictions should support a conversation,</b> not decide anything about one person.</li></ul>
<h2>11. Conclusion</h2><p>The project met all three attrition targets and one of the two performance targets. Its main result is the combined view: a short, tested list of employees who are both likely to leave and likely to perform well, which the client's current reports cannot provide.</p>""")

# ---------------------------------------------------------------- code, output and link
nb = nbformat.read(ROOT / "hr_attrition_project.ipynb", as_version=4)
fmt = HtmlFormatter(style="default", nowrap=False); code_css = fmt.get_style_defs(".highlight") + ".highlight{background:none}"
paint = lambda code: highlight(code, PythonLexer(), fmt)
parts, script = [], []
for c in nb.cells:
    if c.cell_type == "markdown":
        for line in re.findall(r"(?m)^## (.+)$", c.source.replace("`", "")): parts.append(f"<h2>{esc(line)}</h2>"); script.append(f"\n# {'=' * 70}\n# {line}\n# {'=' * 70}")
    else: parts.append(paint(c.source)); script.append(c.source + "\n")
(ROOT / "hr_attrition_project.py").write_text("# Exported from hr_attrition_project.ipynb. The notebook is the main version.\n" + "\n".join(script), encoding="utf-8")
source = page("Source code", f'<h1>Source code</h1><p class="meta">{TITLE}<br>{who}</p>' + "".join(parts), code_css)
dashboard = page("Dashboard code", f'<h1>Dashboard code</h1><p class="meta">{TITLE}<br>{who}</p><p>Streamlit app. Run with <code>streamlit run app.py</code>.</p>' + paint((ROOT / "app.py").read_text(encoding="utf-8")), code_css)

show = nbformat.from_dict(nb)
for c in show.cells:
    if c.cell_type == "markdown": c.source = re.sub(r"(?s)\n+\*Hint:\*.*", "", c.source)
exporter = HTMLExporter(template_name="basic", exclude_input=True, exclude_output_prompt=True)
body, _ = exporter.from_notebook_node(show)
execution = page("Execution output", f'<h1>Execution output</h1><p class="meta">{TITLE}<br>{who}</p><p>Results of running every cell of the project notebook, in order.</p>' + body,
                 ".jp-RenderedImage img,.output_png img,img{max-width:100%;max-height:95mm} table{width:auto;font-size:6.6pt} td,th{padding:2pt 3pt} pre{font-size:7.6pt} .anchor-link{display:none} h1{font-size:18pt} .jp-MarkdownCell,.text_cell{break-after:avoid} h2,h3{break-after:avoid}")
if LINK:
    link_body = f'<p>The project repository is available at:</p><p style="font-size:14pt"><a href="{esc(LINK)}">{esc(LINK)}</a></p>'
else:
    link_body = '<p style="font-size:14pt"><b>LINK NOT ADDED YET</b></p><p>Upload the project, add the link to <code>student_details.txt</code>, then run <code>python make_submission.py</code> again.</p>'
github = page("GitHub link", f'<h1>GitHub link</h1><p class="meta">{TITLE}<br>{who}</p>{link_body}<h2>Contents</h2><ul><li><code>hr_attrition_project.ipynb</code>: all 102 questions, solved and run</li><li><code>app.py</code>: Streamlit dashboard</li><li><code>data/</code>: raw, cleaned and scored data, and the cleaning log</li><li><code>models/</code>: saved models and results</li><li><code>requirements.txt</code>: libraries needed</li></ul>')

# ---------------------------------------------------------------- data dictionary and dataset
D = {"employee_id": ("Unique employee code", "Identifier, not used in models"), "age": ("Age in years", "Feature"), "gender": ("Gender", "Feature"), "department": ("Department", "Feature"), "job_role": ("Job level", "Feature"),
     "years_at_company": ("Years with the company", "Feature"), "years_in_current_role": ("Years in the current role", "Feature"), "distance_from_home_km": ("Distance from home to work in km", "Feature"), "education_field": ("Field of study", "Feature"),
     "job_satisfaction": ("Satisfaction with the job, 1 to 5", "Feature"), "environment_satisfaction": ("Satisfaction with the work environment, 1 to 5", "Feature"), "work_life_balance": ("Work-life balance rating, 1 to 5", "Feature"),
     "overtime": ("Whether the employee works overtime", "Feature"), "business_travel": ("How often the employee travels for work", "Feature"), "num_companies_worked": ("Number of companies worked for", "Feature"),
     "training_hours_last_year": ("Training hours in the last year", "Feature"), "performance_rating_last_review": ("Rating at the last review, 1 to 5", "Feature"), "promotion_last_5years": ("Promotions in the last five years", "Feature"),
     "manager_changes_count": ("Number of times the manager changed", "Feature"), "remote_work_ratio": ("Share of work done remotely, 0 to 1", "Feature"), "engagement_survey_score": ("Engagement survey score, 0 to 100", "Feature"),
     "absenteeism_days": ("Days absent", "Feature"), "salary_hike_percent": ("Last salary increase in percent", "Feature"), "performance_score_next_year": ("Performance score next year, 0 to 100", "Regression target"),
     "attrition": ("Whether the employee left", "Classification target"), "monthly_income": ("Monthly income in currency units", "Feature"), "date_of_joining": ("Joining date (YYYY-MM-DD)", "Used only to create days_since_reference"),
     "days_since_reference": ("Days between joining and the latest joining date in the data", "Engineered feature"), "role_stagnation_ratio": ("Years in current role / (years at company + 1)", "Engineered feature"),
     "overtime_strain": ("0 without overtime, otherwise 6 minus work-life balance", "Engineered feature"), "tenure_band": ("Years at company in four equal-sized groups", "Engineered feature")}
FIX = {"age": "Values outside 18-65 replaced with median", "department": "Casing and spaces standardised", "overtime": "Casing and spaces standardised", "business_travel": "Spelling corrected",
       "monthly_income": "Symbols removed; negative values replaced with median; high values capped", "distance_from_home_km": "Negative values replaced with median; high values capped", "date_of_joining": "Three formats parsed separately"}
assert set(D) == set(clean.columns), set(D) ^ set(clean.columns)
rows = []
for c in clean:
    s, number = clean[c], pd.api.types.is_numeric_dtype(clean[c])
    values = f"{s.min():g} to {s.max():g}" if number else f"{s.min()} to {s.max()}" if c in ("employee_id", "date_of_joining") else "; ".join(sorted(s.unique()))
    gaps = int(raw[c].isna().sum()) if c in raw else 0
    steps = [f"{gaps} missing values filled with {'median' if number else 'most frequent value'}"] if gaps else []
    rows.append([c, "Date" if c == "date_of_joining" else "Number" if number else "Text", D[c][0], values, "; ".join(steps + ([FIX[c]] if c in FIX else [])) or "None needed", D[c][1]])
dictionary = pd.DataFrame(rows, columns=["Column", "Type", "Description", "Values", "Cleaning", "Role"])

if __name__ == "__main__":
    jobs = [(f"{PREFIX}_Dashboard_Code.pdf", dashboard), (f"{PREFIX}_GitHub_Link.pdf", github), (f"{PREFIX}_Project_synopsis.pdf", synopsis), (f"{PREFIX}_Source_Code.pdf", source), ("Execution_Output.pdf", execution), ("Project_Report.pdf", report)]
    for job in jobs: to_pdf(job)
    for old in OUT.glob("*_*.pdf"):           # remove earlier versions made under another name
        if old.name not in [j[0] for j in jobs] and re.search(r"_(Dashboard_Code|GitHub_Link|Project_synopsis|Source_Code)\.pdf$", old.name): old.unlink()
    shutil.copy(ROOT / "data" / "Cleaned_Dataset.csv", OUT / "Cleaned_Dataset.csv")
    dictionary.to_csv(OUT / "Data_Dictionary.csv", index=False, encoding="utf-8-sig")
    print("Created in", OUT); [print("  ", f.name) for f in sorted(OUT.iterdir())]
    if "YOUR" in NAME + ROLL + COLLEGE: print("\nStill to do: put your name, roll number and college in student_details.txt, then run this again.")
    if not LINK: print("Still to do: add your GitHub link to student_details.txt.")
