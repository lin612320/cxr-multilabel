import pymupdf
d = pymupdf.open(r"docs/官方规则2026/比赛参赛规则.pdf")
print("页数:", d.page_count)
txt = "\n".join(p.get_text() for p in d)
open("tmp/rules_2026.txt","w",encoding="utf-8").write(txt)
print("字符数:", len(txt))
