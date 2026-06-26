import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
from zenml import step

@step
def detect_drift(reference_data: pd.DataFrame, current_data: pd.DataFrame) -> str:
    """Detects data and target drift using Evidently."""
    report = Report(metrics=[
        DataDriftPreset(),
        TargetDriftPreset()
    ])
    
    report.run(reference_data=reference_data, current_data=current_data)
    report_path = "drift_report.html"
    report.save_html(report_path)
    
    # In production, this would upload the report to S3 and potentially 
    # trigger alerts if drift is detected.
    print(f"Drift report generated and saved to {report_path}")
    return report_path
