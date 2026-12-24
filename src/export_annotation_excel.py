"""Export the blind + pre-annotated review sheet to a formatted Excel workbook (.xlsx).

Features:
- Ergonomic column layout (original_text, draft suggestions, highlighted human input columns).
- Excel Data Validation dropdowns for `human_label` (positive/negative/neutral) and `is_relevant` (1/0).
- Color-coded confidence (`low`, `medium`, `high`) and draft sentiment badges.
- Auto-calculated row heights with text wrap, frozen header/ID panes, and AutoFilter.
- Companion `Panduan_Ringkas` sheet with guidelines and live progress formulas.

Usage:
    python src/export_annotation_excel.py
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

INPUT_CSV = Path("data/interim/annotation_review_priority.csv")
OUTPUT_XLSX = Path("data/interim/annotation_review.xlsx")

THIN_BORDER = Border(
    left=Side(style="thin", color="D9E1EC"),
    right=Side(style="thin", color="D9E1EC"),
    top=Side(style="thin", color="D9E1EC"),
    bottom=Side(style="thin", color="D9E1EC"),
)

FILL_HEADER_DARK = PatternFill("solid", fgColor="1F3864")
FILL_HEADER_INPUT = PatternFill("solid", fgColor="0F766E")
FILL_INPUT_CELL = PatternFill("solid", fgColor="FFFBEB")

CONF_FILLS = {
    "low": PatternFill("solid", fgColor="FEE2E2"),
    "medium": PatternFill("solid", fgColor="FEF3C7"),
    "high": PatternFill("solid", fgColor="DCFCE7"),
}
CONF_FONTS = {
    "low": Font(name="Calibri", size=10, bold=True, color="991B1B"),
    "medium": Font(name="Calibri", size=10, bold=True, color="92400E"),
    "high": Font(name="Calibri", size=10, bold=True, color="166534"),
}

LABEL_FILLS = {
    "positive": PatternFill("solid", fgColor="DCFCE7"),
    "negative": PatternFill("solid", fgColor="FEE2E2"),
    "neutral": PatternFill("solid", fgColor="E2E8F0"),
}


def estimate_row_height(texts: list[tuple[str, int]]) -> float:
    max_lines = 1
    for text, col_width in texts:
        if not text:
            continue
        chars_per_line = max(col_width - 4, 15)
        lines = sum(max(1, math.ceil(len(part) / chars_per_line)) for part in str(text).splitlines())
        max_lines = max(max_lines, lines)
    return max(24.0, min(140.0, max_lines * 15.5 + 8.0))


def build_workbook() -> None:
    df = pd.read_csv(INPUT_CSV, dtype=str).fillna("")

    col_spec = [
        ("sample_id", "ID", 10, "center", False),
        ("draft_confidence", "Prioritas", 12, "center", False),
        ("original_text", "Teks Asli (Tweet)", 64, "left", False),
        ("draft_label", "Draf Label", 13, "center", False),
        ("draft_is_relevant", "Draf Relevan", 13, "center", False),
        ("draft_reason", "Alasan Draf", 34, "left", False),
        ("human_label", "human_label", 15, "center", True),
        ("is_relevant", "is_relevant", 13, "center", True),
        ("notes", "notes", 30, "left", True),
        ("clean_text", "Teks Bersih (Referensi)", 46, "left", False),
    ]

    wb = Workbook()
    ws = wb.active
    ws.title = "Review_Anotasi"
    ws.views.sheetView[0].showGridLines = True

    # Header row
    ws.row_dimensions[1].height = 28
    for col_idx, (field, title, width, align, is_input) in enumerate(col_spec, start=1):
        cell = ws.cell(row=1, column=col_idx, value=title)
        cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        cell.fill = FILL_HEADER_INPUT if is_input else FILL_HEADER_DARK
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    # Data rows
    for row_idx, row in enumerate(df.itertuples(index=False), start=2):
        row_dict = row._asdict()
        for col_idx, (field, _title, _width, align, is_input) in enumerate(col_spec, start=1):
            val = row_dict.get(field, "")
            if field in ("draft_is_relevant", "is_relevant") and val in ("0", "1"):
                val = int(val)
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.font = Font(name="Calibri", size=10.5, color="111827")
            cell.alignment = Alignment(
                horizontal=align,
                vertical="top" if align == "left" else "center",
                wrap_text=True,
            )
            cell.border = THIN_BORDER

            if is_input:
                cell.fill = FILL_INPUT_CELL
            elif field == "draft_confidence" and str(val).lower() in CONF_FILLS:
                key = str(val).lower()
                cell.fill = CONF_FILLS[key]
                cell.font = CONF_FONTS[key]
            elif field == "draft_label" and str(val).lower() in LABEL_FILLS:
                cell.fill = LABEL_FILLS[str(val).lower()]
                cell.font = Font(name="Calibri", size=10, bold=True, color="1E293B")

        ws.row_dimensions[row_idx].height = estimate_row_height(
            [
                (row_dict.get("original_text", ""), 64),
                (row_dict.get("draft_reason", ""), 34),
                (row_dict.get("clean_text", ""), 46),
            ]
        )

    last_row = len(df) + 1
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(col_spec))}{last_row}"

    # Dropdown validations for human_label (col G) and is_relevant (col H)
    dv_label = DataValidation(
        type="list",
        formula1='"positive,negative,neutral"',
        allow_blank=True,
    )
    dv_label.errorTitle = "Label tidak valid"
    dv_label.error = "Pilih salah satu: positive, negative, atau neutral."
    dv_label.promptTitle = "Sentimen"
    dv_label.prompt = "Pilih: positive / negative / neutral"
    ws.add_data_validation(dv_label)
    dv_label.add(f"G2:G{last_row}")

    dv_rel = DataValidation(
        type="list",
        formula1='"1,0"',
        allow_blank=True,
    )
    dv_rel.errorTitle = "Nilai tidak valid"
    dv_rel.error = "Pilih 1 (relevan ke Presiden/pemerintahan RI) atau 0 (off-topic)."
    dv_rel.promptTitle = "Relevansi"
    dv_rel.prompt = "1 = relevan, 0 = off-topic"
    ws.add_data_validation(dv_rel)
    dv_rel.add(f"H2:H{last_row}")

    # Companion sheet: Panduan_Ringkas + Live Progress
    guide = wb.create_sheet("Panduan_Ringkas")
    guide.column_dimensions["A"].width = 24
    guide.column_dimensions["B"].width = 76

    guide_rows = [
        ("PANDUAN ANOTASI CEPAT", "Isi kolom hijau (human_label, is_relevant, notes) di sheet Review_Anotasi."),
        ("", ""),
        ("PROGRES LIVE", "Jumlah"),
        ("Total sampel", f"=COUNTA(Review_Anotasi!A2:A{last_row})"),
        ("Sudah diberi human_label", f"=COUNTA(Review_Anotasi!G2:G{last_row})"),
        ("Sisa belum diisi", f"=B4-B5"),
        ("Label: positive", f'=COUNTIF(Review_Anotasi!G2:G{last_row},"positive")'),
        ("Label: negative", f'=COUNTIF(Review_Anotasi!G2:G{last_row},"negative")'),
        ("Label: neutral", f'=COUNTIF(Review_Anotasi!G2:G{last_row},"neutral")'),
        ("Off-topic (is_relevant=0)", f"=COUNTIF(Review_Anotasi!H2:H{last_row},0)"),
        ("", ""),
        ("ATURAN KELAS", "Definisi singkat"),
        ("positive", "Dukungan, pujian, apresiasi, kepuasan, atau optimisme terhadap Presiden/pemerintahannya."),
        ("negative", "Kritik, kekecewaan, kemarahan, keraguan tajam, atau sindiran/sarkasme terhadap Presiden/pemerintahannya."),
        ("neutral", "Berita faktual, kutipan/survei tanpa opini pribadi, pertanyaan murni, atau sentimen seimbang."),
        ("is_relevant = 0", "Tweet off-topic (hiburan/bola/iklan/bukan soal Presiden RI). Set human_label = neutral."),
        ("Tips cepat", "Baris sudah diurutkan dari prioritas low -> medium -> high. Cek low (14 baris) & medium dulu."),
    ]

    for r_idx, (col_a, col_b) in enumerate(guide_rows, start=1):
        ca = guide.cell(row=r_idx, column=1, value=col_a)
        cb = guide.cell(row=r_idx, column=2, value=col_b)
        ca.font = Font(name="Calibri", size=10.5, bold=(r_idx in (1, 3, 12, 13, 14, 15, 16, 17)))
        cb.font = Font(name="Calibri", size=10.5, bold=(r_idx in (1, 3, 12)))
        ca.alignment = Alignment(vertical="center", wrap_text=True)
        cb.alignment = Alignment(vertical="center", wrap_text=True)
        if r_idx in (1, 3, 12):
            ca.fill = FILL_HEADER_DARK
            cb.fill = FILL_HEADER_DARK
            ca.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
            cb.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
            guide.row_dimensions[r_idx].height = 25
        elif col_a:
            ca.border = THIN_BORDER
            cb.border = THIN_BORDER
            guide.row_dimensions[r_idx].height = 24

    wb.save(OUTPUT_XLSX)
    print(f"[saved] formatted Excel workbook: {OUTPUT_XLSX} ({len(df)} rows)")


if __name__ == "__main__":
    build_workbook()
