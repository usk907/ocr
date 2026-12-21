import unittest

from fastapi import HTTPException
import pymupdf

from bill_ocr import process_pdf


class BillResourceTests(unittest.TestCase):
    def test_pdf_render_bound_is_enforced_before_pixmap_allocation(self):
        with pymupdf.open() as doc:
            doc.new_page(width=10000, height=10000)
            content = doc.tobytes()
        with self.assertRaises(HTTPException) as error:
            process_pdf(content, 'written')
        self.assertEqual(error.exception.status_code, 413)

    def test_embedded_pdf_preserves_text(self):
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((40, 40), 'INVOICE 12345')
            page.insert_text((40, 60), 'Vendor Example and Total Amount 125.00')
            content = doc.tobytes()
        pages = process_pdf(content, 'auto')
        self.assertEqual(pages[0]['processing_method'], 'embedded_text')
        self.assertIn('Total Amount 125.00', pages[0]['raw_text'])
