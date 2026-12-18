"""Page count of an RLJ build: total pages, and the pages of main text (cover page excluded, up to the references).

    python independent/tools/pdf_pages.py <main.pdf>

RLJ recommends 8 pages of main text and allows at most 12. The cover page, the references and the supplementary
material after them do not count. Requires pymupdf or pypdf; with pymupdf it also warns when a page has content
below the text area.
"""

import re
import sys

try:
    import pymupdf as fitz  # pymupdf keeps the heading on its own line
except ImportError:
    fitz = None
if fitz is not None:
    pages = [p.get_text() for p in fitz.open(sys.argv[1])]
else:
    from pypdf import PdfReader

    pages = [p.extract_text() or "" for p in PdfReader(sys.argv[1]).pages]
# submissions carry line numbers, so the heading may be preceded or followed by one
ref = next((i for i, t in enumerate(pages) if i > 0 and re.search(r"^\s*(?:\d+\s+)?References\s*(?:\d+\s*)?$", t, flags=re.M)), None)
sup = next((i for i, t in enumerate(pages) if "Supplementary Materials" in t and i > 0), None)
print(f"{len(pages)} pages in total; page 1 is the cover page")
if ref is None:
    print("no 'References' heading found")
else:
    # the references start on PDF page ref+1; the main text occupies PDF pages 2..ref+1 (the last one partly)
    print(f"references start on PDF page {ref + 1}: main text is {ref} pages (the last one shared with the references)")
if sup is not None:
    print(f"supplementary material starts on PDF page {sup + 1}")

# Text or a figure below the text area means LaTeX pushed content off the page (it has happened with floating
# figures next to long tables). The page number in the footer is not counted.
if fitz is not None:
    for i, page in enumerate(fitz.open(sys.argv[1])):
        low = max((b[3] for b in page.get_text("blocks") if not re.fullmatch(r"\s*\d{1,3}\s*", b[4])), default=0.0)
        low = max([low] + [r.y1 for im in page.get_images(full=True) for r in page.get_image_rects(im[0])])
        if low > page.rect.height - 62:
            print(f"WARNING: PDF page {i + 1} has content below the text area (at {low:.0f} of {page.rect.height:.0f} pt)")
