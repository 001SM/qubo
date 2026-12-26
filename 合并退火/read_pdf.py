
import pdfplumber
import sys

with pdfplumber.open(r'D:\玻色\合并退火\docs\papers\qaoa_in_qaoa.pdf') as pdf:
    total = len(pdf.pages)
    out = []
    out.append(f'总页数: {total}')
    for i, page in enumerate(pdf.pages[:10]):
        text = page.extract_text()
        if text:
            out.append(f'=== 第{i+1}页 ===')
            out.append(text[:3000])

with open(r'D:\玻色\合并退火\pdf_extract.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(out))

print('done')
