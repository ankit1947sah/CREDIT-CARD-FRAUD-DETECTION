from __future__ import annotations

from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils import REPORT_DIR


def generate_prediction_report(prediction: dict, inputs: dict, output_path: str | Path | None = None) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(output_path) if output_path else REPORT_DIR / f"prediction_report_{datetime.now():%Y%m%d_%H%M%S}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    styles = getSampleStyleSheet()
    pred_rows = [["Metric", "Value"]] + [[key, str(value)] for key, value in prediction.items()]
    input_rows = [["Field", "Value"]] + [[key, str(value)] for key, value in inputs.items()]
    elements = [Paragraph("Credit Card Fraud Detection Report", styles["Title"]), Spacer(1, 16), Paragraph("Prediction Summary", styles["Heading2"]), Table(pred_rows, hAlign="LEFT"), Spacer(1, 16), Paragraph("Transaction Inputs", styles["Heading2"]), Table(input_rows, hAlign="LEFT")]
    for element in elements:
        if isinstance(element, Table):
            element.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("PADDING", (0, 0), (-1, -1), 7)]))
    doc.build(elements)
    return path
