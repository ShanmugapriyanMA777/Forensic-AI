"""Professional PDF Forensic Report Generator (ReportLab).

Embeds metadata, SHA-256 hash, EXIF tags, authenticity & manipulation-type
assessments, quantitative pixel/confidence statistics, visual evidence grid
(clearly separating localization mask from XAI Grad-CAM++), region table, and
an explicit scientific limitations & non-definitive-proof disclaimer.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.app.core.config import settings
from backend.app.db.models import AnalysisRecord


def generate_forensic_pdf(rec: AnalysisRecord) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"AIML-FIS Forensic Report {rec.id}",
        author="AIML-FIS Engine",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#111318"), spaceAfter=4)
    sub_style = ParagraphStyle("S", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#525866"), spaceAfter=10)
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#111318"), spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle("B", parent=styles["Normal"], fontSize=9, leading=13, textColor=colors.HexColor("#22262e"))
    warn_style = ParagraphStyle("W", parent=styles["Normal"], fontSize=8.5, leading=12, textColor=colors.HexColor("#7f1d1d"))

    story: List = []

    story.append(Paragraph("AIML-FIS Digital Image Forensic Analysis Report", title_style))
    story.append(Paragraph(f"Analysis ID: {rec.id}  |  Generated: {rec.created_at.strftime('%Y-%m-%d %H:%M UTC') if rec.created_at else 'N/A'}  |  Model: {rec.model_version}", sub_style))

    # Important probabilistic disclaimer banner right on page 1
    disclaimer = Table(
        [[Paragraph(
            "<b>IMPORTANT LIMITATION NOTICE:</b> Model outputs represent probabilistic forensic estimates, "
            "<b>not definitive proof of authenticity or tampering</b>. Re-compression, heavy editing, screenshots, "
            "social-media rescaling, or unseen generative methods can cause false positives or false negatives. "
            "Always corroborate automated localization findings with independent provenance and expert review.",
            warn_style,
        )]],
        colWidths=[178 * mm],
    )
    disclaimer.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#dc2626")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(disclaimer)
    story.append(Spacer(1, 8))

    # Executive Summary Table
    story.append(Paragraph("1. Case & File Metadata", h2_style))
    meta_rows = [
        ["Filename", rec.filename, "Format", rec.image_format],
        ["File Size", f"{rec.file_size_bytes / 1024:.1f} KB", "Dimensions", f"{rec.original_width} x {rec.original_height} px"],
        ["SHA-256 Digest", rec.file_sha256[:32] + "...", "Analysis Size", f"{rec.analysis_width} x {rec.analysis_height} px"],
        ["Model Arch", f"{rec.model_arch} ({rec.model_backbone})", "Device / Latency", f"{rec.device} / {rec.inference_ms:.1f} ms"],
    ]
    meta_tbl = Table(meta_rows, colWidths=[30 * mm, 64 * mm, 30 * mm, 54 * mm])
    meta_tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f3f4f6")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f3f4f6")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_tbl)

    # Prediction summary
    story.append(Paragraph("2. Forensic Assessment Summary", h2_style))
    pred_rows = [
        ["Metric", "Value", "Interpretation"],
        ["Authenticity Estimate", rec.authenticity_label.upper(), f"Calibrated confidence: {rec.authenticity_confidence * 100:.1f}%"],
        ["Predicted Manipulation Type", rec.manipulation_type.replace("_", " ").title(), f"Category score: {rec.type_confidence * 100:.1f}%"],
        ["Manipulated Pixel Area", f"{rec.manipulated_percent:.2f}%", f"Threshold: {rec.threshold_used:.2f}"],
        ["Uncertain / Boundary Area", f"{rec.uncertain_percent:.2f}%", "Pixels within ambiguity band around threshold"],
        ["Authentic Background Area", f"{rec.authentic_percent:.2f}%", "Pixels below lower uncertainty bound"],
        ["OOD / Energy Indicator", f"{rec.ood_energy_score:.3f}", "FLAGGED — review carefully" if rec.ood_flag else "Within nominal training distribution"],
        ["Whole-Image Warning", "YES" if rec.whole_image_warning else "NO", "Potential over-segmentation alert" if rec.whole_image_warning else "Localized spatial contrast normal"],
    ]
    pred_tbl = Table(pred_rows, colWidths=[50 * mm, 44 * mm, 84 * mm])
    pred_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111318")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(pred_tbl)

    # Embedded Visual Evidence Grid (page 1 bottom / page 2)
    abs_dir = settings.STORAGE_DIR / rec.storage_rel_dir

    def _img_cell(filename: str, caption: str, w_mm: float = 55, h_mm: float = 42):
        p = abs_dir / filename
        if not p.exists():
            return Paragraph(f"<i>{caption}<br/>(unavailable)</i>", body_style)
        im = RLImage(str(p), width=w_mm * mm, height=h_mm * mm, kind="proportional")
        return [im, Paragraph(f"<b>{caption}</b>", ParagraphStyle("C", fontSize=7.3, alignment=1, textColor=colors.HexColor("#374151")))]

    story.append(Paragraph("3. Pixel-Level Manipulation Localization Evidence", h2_style))
    ev_tbl = Table(
        [
            [_img_cell("original.png", "Original Image"), _img_cell("mask.png", "Predicted Binary Mask"), _img_cell("heatmap.png", "Probability Heatmap")],
            [_img_cell("overlay.png", "Overlay + Bounding Boxes"), _img_cell("trimap.png", "Tri-Map (Auth/Uncert/Manip)"), _img_cell("confidence.png", "Pixel Confidence Map")],
        ],
        colWidths=[59 * mm, 59 * mm, 59 * mm],
    )
    ev_tbl.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("BOX", (0, 0), (-1, -1), 0.3, colors.HexColor("#e5e7eb")),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#e5e7eb")),
    ]))
    story.append(ev_tbl)

    # Page 2: Forensic Signal Analysis, XAI, Regions, EXIF & Limitations
    story.append(PageBreak())
    story.append(Paragraph("4. Spatial & Frequency-Domain Forensic Signals", h2_style))
    fs_tbl = Table(
        [
            [_img_cell("ela.png", "Error Level Analysis (ELA)"), _img_cell("fft.png", "2D FFT Log Spectrum"), _img_cell("srm.png", "SRM Noise Residual")],
            [_img_cell("noise.png", "Local Noise Inconsistency"), _img_cell("dct.png", "8x8 DCT High-Freq Ratio"), _img_cell("gradcam.png", "Grad-CAM++ (XAI Attribution)")],
        ],
        colWidths=[59 * mm, 59 * mm, 59 * mm],
    )
    fs_tbl.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("BOX", (0, 0), (-1, -1), 0.3, colors.HexColor("#e5e7eb")),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#e5e7eb")),
    ]))
    story.append(fs_tbl)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<i>Note on Explainable AI: Grad-CAM++ visualizes spatial regions that influenced the neural network's internal "
        "representations; it is <b>not</b> identical to the pixel-level segmentation mask above.</i>",
        ParagraphStyle("Note", fontSize=8, textColor=colors.HexColor("#4b5563")),
    ))

    # Signal stats table
    fstats = rec.forensic_stats or {}
    if fstats:
        story.append(Paragraph("5. Quantitative Forensic Signal Metrics", h2_style))
        s_rows = [["Signal Indicator", "Measured Value"]] + [[k.replace("_", " ").title(), f"{v}"] for k, v in fstats.items()]
        s_tbl = Table(s_rows, colWidths=[89 * mm, 89 * mm])
        s_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d1d5db")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
        ]))
        story.append(s_tbl)

    # Suspicious regions table
    story.append(Paragraph("6. Detected Suspicious Regions (Connected Components)", h2_style))
    regions = rec.regions or []
    if regions:
        r_rows = [["ID", "BBox (x, y, w, h)", "Area (px)", "Area %", "Mean Conf.", "Max Conf."]]
        for r in regions[:15]:
            r_rows.append([
                f"R{r['id']}",
                f"({r['x']}, {r['y']}, {r['width']}, {r['height']})",
                str(r["area_pixels"]),
                f"{r['area_percent']:.2f}%",
                f"{r['mean_confidence'] * 100:.1f}%",
                f"{r['max_confidence'] * 100:.1f}%",
            ])
        r_tbl = Table(r_rows, colWidths=[16 * mm, 50 * mm, 26 * mm, 26 * mm, 30 * mm, 30 * mm])
        r_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d1d5db")),
            ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
        ]))
        story.append(r_tbl)
    else:
        story.append(Paragraph("No connected suspicious regions exceeded the minimum area threshold.", body_style))

    # EXIF Summary
    story.append(Paragraph("7. EXIF Metadata Inspection", h2_style))
    exif = rec.exif_summary or {}
    exif_rows = [[str(k), str(v)] for k, v in exif.items()] or [["Status", "No EXIF metadata available"]]
    ex_tbl = Table(exif_rows, colWidths=[48 * mm, 130 * mm])
    ex_tbl.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d1d5db")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f3f4f6")),
    ]))
    story.append(ex_tbl)

    story.append(Paragraph("8. Known Detection Limitations", h2_style))
    story.append(Paragraph(
        "• Low-resolution thumbnails, heavy JPEG re-compression, screenshots, and messaging-app pipelines attenuate SRM, CFA, and DCT cues.<br/>"
        "• Small local retouches covering less than ~0.1% of the frame may fall below post-processing area filters.<br/>"
        "• Novel generative-editing pipelines absent from training data can produce uncertain or out-of-distribution scores.<br/>"
        "• Full SHA-256 file hash for chain-of-custody verification: " + rec.file_sha256,
        body_style,
    ))

    doc.build(story)
    return buf.getvalue()
