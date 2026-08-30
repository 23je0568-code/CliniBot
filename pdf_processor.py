import fitz


def extract_text_from_pdf(file):
    document = fitz.open(stream=file.read(), filetype="pdf")

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text()

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    document.close()

    return pages