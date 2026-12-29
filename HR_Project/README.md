# Employee Attrition and Forward Performance Modelling

Predicts which employees are likely to leave, predicts next year's performance, and combines both to show HR whom to retain first.

## Run the dashboard

```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Results

| Measure | Target | Result |
|---|---|---|
| Attrition accuracy | ≥ 0.83 | 0.880 |
| Attrition ROC-AUC | ≥ 0.78 | 0.911 |
| Attrition recall | ≥ 0.60 | 0.738 |
| Performance R² | ≥ 0.68 | 0.376 (missed) |
| Performance RMSE | ≤ 10.5 | 7.89 |

The attrition model depends almost entirely on monthly income. See the limitations in `Submission/Project_Report.pdf`.

## Files

- `hr_attrition_project.ipynb`: all 102 questions, solved and run. Open it here to change the analysis.
- `app.py`: Streamlit dashboard
- `data/`: raw, cleaned and scored data, and the cleaning log
- `models/`: saved models and results
- `charts/`: charts used in the report
- `make_submission.py`: creates the files in `Submission/` from `student_details.txt`, the notebook and the saved results
- `build/`: the script that filled in the original question notebook. Running it replaces the notebook.
