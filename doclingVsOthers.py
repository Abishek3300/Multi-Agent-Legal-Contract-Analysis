# import streamlit as st
# import fitz
# import pdfplumber
# import tempfile
# import time

# st.set_page_config(
#     page_title="PDF Parser Comparison",
#     layout="wide"
# )

# st.title("PDF Parser Comparison")
# st.write("Compare PyMuPDF, PDFPlumber and Docling")


# uploaded_file = st.file_uploader(
#     "Upload PDF",
#     type=["pdf"]
# )


# # --------------------------------------------------
# # PyMuPDF
# # --------------------------------------------------
# def extract_pymupdf(pdf_path):
#     start = time.time()

#     doc = fitz.open(pdf_path)

#     output = []
#     page_count = len(doc)

#     for page_num, page in enumerate(doc, start=1):
#         text = page.get_text()

#         output.append(
#             f"\n\n{'=' * 40}\n"
#             f"PAGE {page_num}\n"
#             f"{'=' * 40}\n\n"
#             f"{text}"
#         )

#     doc.close()

#     return {
#         "text": "\n".join(output),
#         "pages": page_count,
#         "time": round(time.time() - start, 2)
#     }


# # --------------------------------------------------
# # PDFPlumber
# # --------------------------------------------------
# def extract_pdfplumber(pdf_path):
#     start = time.time()

#     output = []

#     with pdfplumber.open(pdf_path) as pdf:

#         page_count = len(pdf.pages)

#         for page_num, page in enumerate(pdf.pages, start=1):

#             text = page.extract_text()

#             if not text:
#                 text = "[NO TEXT FOUND]"

#             output.append(
#                 f"\n\n{'=' * 40}\n"
#                 f"PAGE {page_num}\n"
#                 f"{'=' * 40}\n\n"
#                 f"{text}"
#             )

#     return {
#         "text": "\n".join(output),
#         "pages": page_count,
#         "time": round(time.time() - start, 2)
#     }


# # --------------------------------------------------
# # Docling
# # --------------------------------------------------
# def extract_docling(pdf_path):
#     start = time.time()

#     try:
#         from docling.document_converter import DocumentConverter

#         converter = DocumentConverter()

#         result = converter.convert(pdf_path)

#         markdown_text = result.document.export_to_markdown()

#         return {
#             "text": markdown_text,
#             "pages": "N/A",
#             "time": round(time.time() - start, 2)
#         }

#     except Exception as e:

#         return {
#             "text": f"Docling Error:\n\n{str(e)}",
#             "pages": "N/A",
#             "time": round(time.time() - start, 2)
#         }


# # --------------------------------------------------
# # Main App
# # --------------------------------------------------
# if uploaded_file:

#     with tempfile.NamedTemporaryFile(
#         delete=False,
#         suffix=".pdf"
#     ) as tmp:

#         tmp.write(uploaded_file.read())
#         pdf_path = tmp.name

#     with st.spinner("Running parsers..."):

#         pymupdf_result = extract_pymupdf(pdf_path)

#         pdfplumber_result = extract_pdfplumber(pdf_path)

#         docling_result = extract_docling(pdf_path)

#     st.subheader("Performance")

#     c1, c2, c3 = st.columns(3)

#     with c1:
#         st.metric(
#             "PyMuPDF",
#             f"{pymupdf_result['time']} sec"
#         )

#     with c2:
#         st.metric(
#             "PDFPlumber",
#             f"{pdfplumber_result['time']} sec"
#         )

#     with c3:
#         st.metric(
#             "Docling",
#             f"{docling_result['time']} sec"
#         )

#     tab1, tab2, tab3, tab4 = st.tabs(
#         [
#             "PyMuPDF",
#             "PDFPlumber",
#             "Docling",
#             "Side By Side"
#         ]
#     )

#     # --------------------------------------------------
#     # PyMuPDF Tab
#     # --------------------------------------------------
#     with tab1:

#         st.write(
#             f"Pages: {pymupdf_result['pages']}"
#         )

#         st.download_button(
#             "Download Output",
#             pymupdf_result["text"],
#             file_name="pymupdf_output.txt"
#         )

#         st.text_area(
#             "PyMuPDF Output",
#             pymupdf_result["text"],
#             height=800
#         )

#     # --------------------------------------------------
#     # PDFPlumber Tab
#     # --------------------------------------------------
#     with tab2:

#         st.write(
#             f"Pages: {pdfplumber_result['pages']}"
#         )

#         st.download_button(
#             "Download Output",
#             pdfplumber_result["text"],
#             file_name="pdfplumber_output.txt"
#         )

#         st.text_area(
#             "PDFPlumber Output",
#             pdfplumber_result["text"],
#             height=800
#         )

#     # --------------------------------------------------
#     # Docling Tab
#     # --------------------------------------------------
#     with tab3:

#         st.download_button(
#             "Download Output",
#             docling_result["text"],
#             file_name="docling_output.txt"
#         )

#         st.text_area(
#             "Docling Output",
#             docling_result["text"],
#             height=800
#         )

#     # --------------------------------------------------
#     # Side-by-Side Comparison
#     # --------------------------------------------------
#     with tab4:

#         left, center, right = st.columns(3)

#         with left:
#             st.markdown("### PyMuPDF")

#             st.text_area(
#                 "",
#                 pymupdf_result["text"][:30000],
#                 height=900,
#                 key="pymupdf_compare"
#             )

#         with center:
#             st.markdown("### PDFPlumber")

#             st.text_area(
#                 "",
#                 pdfplumber_result["text"][:30000],
#                 height=900,
#                 key="pdfplumber_compare"
#             )

#         with right:
#             st.markdown("### Docling")

#             st.text_area(
#                 "",
#                 docling_result["text"][:30000],
#                 height=900,
#                 key="docling_compare"
#             )

from docling.document_converter import DocumentConverter

pdf_path = "C:/MyEDrive/Abi/projects/Rag/uploaded_docs/contract_002.pdf"
converter = DocumentConverter()
result = converter.convert(pdf_path)
doc = result.document

print("\nALL LABELS FOUND")
print("=" * 80)
for item in doc.iterate_items():
    obj = item[0]
    if hasattr(obj, "label"):
        text = getattr(obj, "text", "")
        print(f"label={obj.label!r}  text={text[:60]!r}")
print("\nSECTIONS FOUND")
print("=" * 80)
for item in doc.iterate_items():
    obj = item[0]
    if hasattr(obj, "label"):
        label = str(obj.label).lower()
        if label in ("section_header", "title", "page_header") or "header" in label:
            text = getattr(obj, "text", None)
            if text:
                print(text)
