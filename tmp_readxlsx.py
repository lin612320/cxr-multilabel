import openpyxl
wb = openpyxl.load_workbook(r"docs/官方规则2026/模型核验材料与数据申明清单模板.xlsx")
print("sheets:", wb.sheetnames)
for ws in wb.worksheets:
    print("="*70)
    print("SHEET:", ws.title, ws.max_row, "x", ws.max_column)
    for row in ws.iter_rows(values_only=True):
        cells = [("" if c is None else str(c)).strip() for c in row]
        if any(cells):
            print(" | ".join(cells))
