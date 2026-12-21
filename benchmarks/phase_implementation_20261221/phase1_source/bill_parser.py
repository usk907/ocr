"""Layout-tolerant invoice / receipt extraction.

No vendor-specific coordinates or mandatory HSN/GST columns. Values not evidenced by
an invoice are left null. Keep extract_bill_data(pages) -> (data, validation).
"""
import re
from decimal import Decimal, InvalidOperation
from statistics import median

AMOUNT_RE = r"-?\d[\d,]*(?:\.\d{1,2})?"
DATE_RE = r"(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})"
GST_RE = r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b"
TOTAL_LABEL = r"(?:grand\s*total|net\s*(?:amount|payable|total)|amount\s*(?:payable|due)|total\s*amount|balance\s*due|total\s*due|bill\s*total|invoice\s*total|total)"
STOP_ROW = re.compile(r"^(?:(?:grand|sub|net)\s*total|total\s*(?:tax|amount|payable)|amount\s*(?:due|payable)|round\s*off|gst\s*summary|payment\s*mode|thank\s*you|balance\s*due)\b", re.I)
CURRENCY = r"(?:₹|Rs\.?|INR|\$)?"


def dec(value):
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().replace("\u00a0", " ")
    text = re.sub(r"^(?:Rs\.?|INR|₹|\$)\s*", "", text, flags=re.I)
    text = text.replace(",", "").replace(" ", "")
    if re.fullmatch(r"\(-?\d+(?:\.\d+)?\)", text):
        text = "-" + text[1:-1]
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def num(value):
    return float(value) if value is not None else None


def clean(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def field_match(text, patterns):
    for pattern in patterns:
        found = re.search(pattern, text, re.I | re.M)
        if found:
            return clean(found.group(1))
    return None


def cell_num(value):
    text = clean(value).replace("%", "")
    return dec(text)


def key_for_header(text):
    s = re.sub(r"[^a-z0-9%]+", " ", clean(text).lower()).strip()
    s = re.sub(r"\s+", " ", s)
    if not s:
        return None
    if re.fullmatch(r"(?:sr|sr no|s no|sl no|serial|serial no|#)", s):
        return "serial"
    if re.search(r"\b(?:description|particulars|product|medicine|service|details|item|article|goods|menu|name of goods)\b", s):
        if re.search(r"\b(?:code|hsn|sku|id)\b", s) and "description" not in s:
            return "sku"
        return "description"
    if re.search(r"\b(?:qty|quantity|qnty|units|pcs|pieces|nos)\b", s):
        return "quantity"
    if re.search(r"\b(?:rate|unit price|unit rate|mrp|selling price|price per|price unit)\b", s):
        return "rate"
    if re.search(r"\b(?:disc|discount|rebate)\b", s):
        return "discount"
    if re.search(r"\b(?:taxable|assessable|base value)\b", s):
        return "taxable_value"
    for tax in ("cgst", "sgst", "igst"):
        if tax in s:
            return tax
    if re.search(r"\b(?:gst|tax rate|vat %|tax %)\b", s):
        return "gst_percent"
    if "hsn" in s or "sac" in s:
        return "hsn"
    if "size" in s or "colour" in s or "color" in s:
        return "size_colour"
    if re.search(r"\b(?:amount|total|value|price|net|sales|extended)\b", s):
        return "amount"
    return None


def _number(value):
    d = cell_num(value)
    if d is None:
        return None
    return int(d) if d == d.to_integral_value() else float(d)


def _parse_grid(grid):
    """Recognize table by its header, not by its column count or exact order."""
    if not isinstance(grid, (list, tuple)) or len(grid) < 2:
        return [], None, None, None
    best = None
    for idx, row in enumerate(grid[:min(10, len(grid))]):
        mapping = {}
        for col, value in enumerate(row):
            key = key_for_header(value)
            if key and key not in mapping:
                mapping[key] = col
        if "description" not in mapping or "amount" not in mapping:
            continue
        score = len(mapping) + (3 if "quantity" in mapping else 0) + (2 if "rate" in mapping else 0)
        if best is None or score > best[0]:
            best = (score, idx, mapping)
    if best is None:
        return [], None, None, None
    _, header_idx, mapping = best
    results = []
    total = subtotal = tax = None
    for row in grid[header_idx + 1:]:
        if not row:
            continue
        def get(k):
            ix = mapping.get(k)
            return clean(row[ix]) if ix is not None and ix < len(row) else ""
        description = get("description")
        joined = " ".join(clean(v) for v in row if v)
        if STOP_ROW.match(description) or STOP_ROW.match(joined):
            last = cell_num(get("amount"))
            if re.search(r"\b(?:grand|net|total)\b", joined, re.I) and last is not None:
                total = last
            taxable = cell_num(get("taxable_value"))
            if taxable is not None:
                subtotal = taxable
            taxes = [cell_num(get(k)) for k in ("cgst", "sgst", "igst")]
            if any(x is not None for x in taxes):
                tax = sum((x for x in taxes if x is not None), Decimal("0"))
            continue
        amount = cell_num(get("amount"))
        if not description or amount is None or not re.search(r"[A-Za-z]", description):
            continue
        qty = cell_num(get("quantity"))
        rate = cell_num(get("rate"))
        # Some receipts have just item / amount; never infer missing quantity.
        if qty is not None and qty <= 0:
            continue
        item = {"description": description,
                "quantity": _number(qty),
                "rate": num(rate),
                "amount": num(amount)}
        for k in ("hsn", "size_colour", "sku"):
            if get(k):
                item[k] = get(k)
        for k in ("discount", "taxable_value", "gst_percent", "cgst", "sgst", "igst"):
            value = cell_num(get(k))
            if value is not None:
                item[k] = num(value)
        results.append(item)
    return results, total, subtotal, tax


def _bounds(line):
    box = line.get("box")
    if not box:
        return None
    try:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
    except (ValueError, TypeError, IndexError):
        return None
    if not xs or not ys:
        return None
    return {"text": clean(line.get("text")), "x0": min(xs), "x1": max(xs),
            "y0": min(ys), "y1": max(ys), "cx": (min(xs)+max(xs))/2,
            "cy": (min(ys)+max(ys))/2, "h": max(ys)-min(ys)}


def _positioned(page):
    return [g for x in page.get("ocr_lines", []) if (g := _bounds(x)) and g["text"]]


def _rows(boxes):
    if not boxes:
        return []
    heights = [b["h"] for b in boxes if b["h"] > 0]
    tol = max(3.0, min(12., median(heights) * 0.55 if heights else 6.))
    groups = []
    for b in sorted(boxes, key=lambda v: (v["cy"], v["cx"])):
        if groups and abs(b["cy"]-sum(x["cy"] for x in groups[-1])/len(groups[-1])) <= tol:
            groups[-1].append(b)
        else:
            groups.append([b])
    for row in groups:
        row.sort(key=lambda x: x["cx"])
    return groups


def _visual_table(page):
    """Fall back to OCR coordinates for variable-order table columns."""
    rows = _rows(_positioned(page))
    best = None
    for i, row in enumerate(rows):
        cols = []
        for x in row:
            key = key_for_header(x["text"])
            if key:
                cols.append((key, x["cx"]))
        keys = {k for k, _ in cols}
        if "description" in keys and "amount" in keys:
            score = len(keys) + (2 if "quantity" in keys else 0)
            if best is None or score > best[0]:
                best = (score, i, cols)
    if best is None:
        return []
    _, idx, cols = best
    cols.sort(key=lambda kv: kv[1])
    # Adjacent center midpoints produce boundaries for each named column.
    boundaries = [(cols[i][1]+cols[i+1][1])/2 for i in range(len(cols)-1)]
    grid = [[k for k, _ in cols]]
    for row in rows[idx+1:]:
        if not row:
            continue
        cells = [[] for _ in cols]
        for token in row:
            pos = next((i for i, boundary in enumerate(boundaries) if token["cx"] < boundary), len(cols)-1)
            cells[pos].append(token["text"])
        joined = [clean(" ".join(cell)) for cell in cells]
        if STOP_ROW.match(" ".join(joined)):
            break
        grid.append(joined)
    result, _, _, _ = _parse_grid(grid)
    return result


def _receipt_lines(page):
    """Conservative fallback for narrow receipts lacking table/grid lines."""
    rows = _rows(_positioned(page))
    if not rows:
        rows = [[{"text": line}] for line in str(page.get("raw_text", "")).splitlines()]
    texts = [clean(" ".join(t["text"] for t in row)) for row in rows]
    items = []
    started = False
    for line in texts:
        if STOP_ROW.match(line):
            if started:
                break
            continue
        if re.search(r"\b(?:description|particulars|items?|qty|quantity|rate|price|amount)\b", line, re.I) and len(line) < 95:
            started = True
            continue
        if not started:
            continue
        # Description + quantity x rate + amount (e.g. 'Coffee 2 x 80 160.00')
        m = re.match(r"^(.{2,85}?)\s+(\d+(?:\.\d+)?)\s*[xX*]\s*(\d[\d,.]*)\s+(\d[\d,]*(?:\.\d{1,2})?)$", line)
        if m and re.search(r"[A-Za-z]", m.group(1)):
            items.append({"description":clean(m.group(1)), "quantity":_number(dec(m.group(2))),
                          "rate":num(dec(m.group(3))), "amount":num(dec(m.group(4)))})
            continue
        # Description + amount. Never guess quantity or unit price.
        m = re.match(r"^(.{3,85}?[A-Za-z].*?)\s+(?:₹|Rs\.?\s*)?(\d[\d,]*(?:\.\d{1,2})?)$", line)
        if m and not re.search(r"(?:invoice|bill|phone|mobile|date|gst|tax|discount|cash|upi|card|paid|address|subtotal|round)\b", m.group(1), re.I):
            items.append({"description":clean(m.group(1)), "quantity":None, "rate":None,
                          "amount":num(dec(m.group(2)))})
    return items


LABELS = {
    "vendor_name": r"(?:shop|store|business|seller|vendor|merchant|supplier)\s*(?:name)?",
    "vendor_address": r"(?:shop\s+address|seller\s+address|vendor\s+address|address)",
    "invoice_number": r"(?:tax\s+invoice\s*(?:no|number|#)?|invoice\s*(?:no\.?|number|#)|bill\s*(?:no\.?|number|#)|receipt\s*(?:no\.?|number|#)|voucher\s*(?:no\.?|number|#)|ref\s*(?:no|number))",
    "invoice_date": r"(?:invoice\s+date|bill\s+date|receipt\s+date|date)",
    "customer_name": r"(?:customer|buyer|billed\s*to|bill\s*to|sold\s*to|client)\s*(?:name)?",
    "gstin": r"(?:gstin|gst\s*(?:no|number)|seller\s+gstin|supplier\s+gstin)",
}


def _nearby_fields(pages):
    result = {}
    if not pages:
        return result
    # Look up explicit labels within same row, optionally nearest text below.
    boxes = _positioned(pages[0])
    if not boxes:
        return result
    max_x = max(x["x1"] for x in boxes)
    min_x = min(x["x0"] for x in boxes)
    midpoint = (max_x + min_x)/2
    for field, label_re in LABELS.items():
        matches = [x for x in boxes if re.fullmatch(label_re, x["text"], re.I)]
        for label in matches:
            candidates = []
            for v in boxes:
                if v is label or not v["text"] or v["text"] == label["text"]:
                    continue
                # Prefer same-line value following label.
                dy = abs(v["cy"] - label["cy"])
                if dy <= max(5, label["h"]*0.75) and v["x0"] >= label["x1"] - 1:
                    if label["cx"] < midpoint and v["cx"] > midpoint + 8:
                        continue  # another form column
                    if re.fullmatch(r"(?:" + "|".join(LABELS.values()) + r")", v["text"], re.I):
                        continue
                    candidates.append((dy + (v["x0"]-label["x1"])*0.1, v["text"]))
            if candidates:
                candidates.sort(key=lambda x:x[0])
                result[field] = candidates[0][1]
                break
    return result


def _inline_value(text, label_re, capture):
    pattern = rf"(?im)^\s*(?:{label_re})\s*[:#=\-]+\s*({capture})(?:\s|$)"
    return field_match(text, [pattern])


def _line_pairs(pages):
    """Use spatial rows for PDFs whose form labels and values are separate streams."""
    rows = _rows(_positioned(pages[0])) if pages else []
    return [clean(" ".join(x["text"] for x in row)) for row in rows]


def _find_labeled_amount(pages, labels):
    pattern = re.compile(r"^\s*(?:" + labels + r")\s*[:₹Rs. ]*\s*(" + AMOUNT_RE + r")\s*$", re.I)
    for page in reversed(pages):
        texts = _line_pairs([page]) + str(page.get("raw_text", "")).splitlines()
        for line in reversed(texts):
            m = pattern.search(clean(line))
            if m:
                val = dec(m.group(1))
                if val is not None:
                    return val
        boxes = _positioned(page)
        for label in reversed(boxes):
            if not re.fullmatch(labels, label["text"], re.I):
                continue
            matches = [(abs(v["cy"]-label["cy"]), v["x0"]-label["x1"], dec(v["text"]))
                       for v in boxes if v["x0"] >= label["x1"] and
                       abs(v["cy"]-label["cy"]) <= max(6, label["h"]*0.8)]
            matches = [m for m in matches if m[2] is not None]
            if matches:
                matches.sort(key=lambda m:(m[0], m[1]))
                return matches[0][2]
    return None



# Travel fields are deliberately conservative: "From" / "To" must identify
# stations, airports or cities, not dates, addresses or arbitrary prose.
ROUTE_VALUE = r"[A-Za-z][A-Za-z .,'()/-]{1,65}(?:\s*\([A-Z]{3}\))?"
ROUTE_STOP = re.compile(r"(?:date|time|fare|price|amount|ticket|pnr|booking|seat|class|gst|tax|mobile|phone|email|platform|number|no\.|address|total|passenger|departure\s*time|arrival\s*time)", re.I)


def _route_clean(value):
    value = clean(value).strip(" :-|\u2014\u2192")
    value = re.split(r"\s{2,}|\s+[|]\s+", value)[0].strip()
    if (not value or len(value) > 65 or len(value) < 2
            or not re.search(r"[A-Za-z]", value)
            or ROUTE_STOP.search(value)
            or re.fullmatch(r"(?:from|to|origin|destination|source|departure|arrival)", value, re.I)):
        return None
    return value


def extract_from_to_location(pages):
    """Return a single 'Origin -> Destination' field when both stops are evidenced."""
    raw_lines = []
    for page in pages:
        raw_lines.extend(str(page.get("raw_text", "")).splitlines())
        # Reconstructed geometry helps when PDF text stream order is misleading.
        raw_lines.extend(_line_pairs([page]))
    lines = [clean(line) for line in raw_lines if clean(line)]
    text = "\n".join(lines)
    # Named routing labels: prefer long labels over generic 'From' and 'To'.
    origin_label = r"(?:from\s+(?:station|city|airport|location)|boarding\s+(?:at|station|point)|origin|source\s+(?:station|city|airport)|departure\s+(?:station|city|airport|from)|from)"
    dest_label = r"(?:to\s+(?:station|city|airport|location)|destination|dropping\s+(?:at|station|point)|arrival\s+(?:station|city|airport|at)|to)"
    origin = dest = None
    for line in lines:
        # Covers "From: DELHI To: MUMBAI" and similar explicit same-line pairs.
        pair = re.search(r"(?i)\b"+origin_label+r"\s*[:=-]\s*(.{2,55}?)\s+"+dest_label+r"\s*[:=-]\s*(.{2,55})$", line)
        if pair:
            a, b = _route_clean(pair.group(1)), _route_clean(pair.group(2))
            if a and b and a.lower() != b.lower():
                return a + " -> " + b
    # Extract separately labeled city/station fields; never rely on plain adjacent words.
    for line in lines:
        if origin is None:
            m = re.match(r"(?i)^"+origin_label+r"\s*[:=-]\s*(.+)$", line)
            if m:
                origin = _route_clean(m.group(1))
        if dest is None:
            m = re.match(r"(?i)^"+dest_label+r"\s*[:=-]\s*(.+)$", line)
            if m:
                dest = _route_clean(m.group(1))
    if origin and dest and origin.lower() != dest.lower():
        return origin + " -> " + dest
    # Common compact ticket arrow notation when route is clearly labeled.
    m = re.search(r"(?im)^(?:route|journey|travel\s+route)\s*[:=-]\s*(.{2,45}?)\s*(?:->|\u2192|\bto\b)\s*(.{2,45})$", text)
    if m:
        a,b = _route_clean(m.group(1)), _route_clean(m.group(2))
        if a and b and a.lower() != b.lower():
            return a + " -> " + b
    return None

def extract_bill_data(pages):
    raw = "\n".join(str(p.get("raw_text", "")) for p in pages)
    rows = _line_pairs(pages)
    text = "\n".join(rows) + "\n" + raw
    found = _nearby_fields(pages)

    items = []
    table_total = table_subtotal = table_tax = None
    for page in pages:
        page_items = []
        for grid in page.get("pdf_tables", []):
            parsed, total, subtotal, tax = _parse_grid(grid)
            # Avoid overlapping table detections duplicating the same rows.
            if parsed and len(parsed) > len(page_items):
                page_items = parsed
            if total is not None:
                table_total = total
            if subtotal is not None:
                table_subtotal = subtotal
            if tax is not None:
                table_tax = tax
        if not page_items:
            page_items = _visual_table(page)
        if not page_items:
            page_items = _receipt_lines(page)
        items.extend(page_items)

    # Inline field extraction; avoid generic 'TAX INVOICE' as vendor name.
    vendor_name = found.get("vendor_name") or field_match(text, [
        r"(?im)^\s*(?:shop|store|vendor|seller|supplier|business)\s*name\s*[:\-]\s*(.+)$"
    ])
    if not vendor_name:
        for line in [clean(v) for v in raw.splitlines()[:22]]:
            if line and re.search(r"[A-Za-z]", line) and not re.search(
                r"^(?:tax invoice|invoice|receipt|bill|shop name|customer|address|gst|phone|date|mobile|amount|item|sr\b|total|original|duplicate|copy|thank)", line, re.I):
                vendor_name = line
                break
    address = found.get("vendor_address") or field_match(text, [
        r"(?im)^\s*(?:shop|seller|vendor)?\s*address\s*[:\-]\s*(.+)$"
    ])
    inv_number = found.get("invoice_number") or field_match(text, [
        r"(?im)\b(?:invoice|bill|receipt|voucher)\s*(?:no\.?|number|#)\s*[:#=\-]*\s*([A-Z0-9][A-Z0-9_./-]{1,35})"
    ])
    date = found.get("invoice_date") or field_match(text, [
        r"(?im)\b(?:invoice\s*date|bill\s*date|receipt\s*date|date)\s*[:=\-]*\s*("+DATE_RE+r")"
    ])
    customer = found.get("customer_name") or field_match(text, [
        r"(?im)^\s*(?:customer|buyer|bill\s*to|billed\s*to|sold\s*to|client)\s*(?:name)?\s*[:\-]\s*([^\n]+)"
    ])
    gstin = found.get("gstin")
    gst_match = re.search(GST_RE, gstin or "", re.I) or re.search(GST_RE, text, re.I)
    gstin = gst_match.group(0).upper() if gst_match else None

    # Check values before accepting candidate fields extracted by geometry.
    if inv_number:
        m = re.search(r"[A-Z0-9][A-Z0-9_./-]{1,35}", inv_number, re.I)
        inv_number = m.group(0) if m else None
    if date:
        m = re.search(DATE_RE, date, re.I)
        date = m.group(0) if m else None
    if vendor_name and re.fullmatch(r"(?:tax invoice|invoice|receipt|bill|shop name)", vendor_name, re.I):
        vendor_name = None

    subtotal = _find_labeled_amount(pages, r"(?:sub\s*total|taxable\s*(?:value|amount)|net\s*before\s*tax)") or table_subtotal
    tax_amount = _find_labeled_amount(pages, r"(?:total\s*(?:gst|tax|vat)|gst\s*amount|tax\s*amount)") or table_tax
    grand_total = _find_labeled_amount(pages, TOTAL_LABEL) or table_total

    if items and subtotal is None and all("taxable_value" in i for i in items):
        subtotal = sum((dec(i["taxable_value"]) for i in items), Decimal(0))
    if items and tax_amount is None and all(any(k in i for k in ("cgst", "sgst", "igst")) for i in items):
        tax_amount = sum((sum((dec(i[k]) for k in ("cgst", "sgst", "igst") if k in i), Decimal(0)) for i in items), Decimal(0))

    data = {"vendor_name": vendor_name, "vendor_address": address,
            "invoice_number": inv_number, "invoice_date": date,
            "customer_name": customer, "gstin": gstin,
            "subtotal": num(subtotal), "tax_amount": num(tax_amount),
            "total_amount": num(grand_total), "items": items,
            "fromToLocation": extract_from_to_location(pages)}
    return data, validate_bill(data)


def validate_bill(data):
    items = data.get("items") or []
    total = dec(data.get("total_amount"))
    row_sum = sum((dec(i.get("amount")) or Decimal(0) for i in items), Decimal(0)) if items else None
    mismatches = []
    for item in items:
        qty, rate, amount = dec(item.get("quantity")), dec(item.get("rate")), dec(item.get("amount"))
        if qty is None or rate is None or amount is None:
            continue
        discount = dec(item.get("discount")) or Decimal(0)
        taxable = dec(item.get("taxable_value"))
        taxes = [dec(item.get(k)) for k in ("cgst", "sgst", "igst")]
        tax_parts = [v for v in taxes if v is not None]
        expected = ((taxable if taxable is not None else qty*rate-discount) +
                    sum(tax_parts, Decimal(0)))
        # Without item tax/discount distinction, do not flag potential tax-inclusive pricing as wrong.
        if tax_parts or taxable is not None or ("discount" in item):
            if abs(expected - amount) > Decimal("0.05"):
                mismatches.append({"description":item["description"],
                                   "expected_amount":num(expected), "printed_amount":num(amount)})
    matching = None
    if row_sum is not None and total is not None:
        tolerance = Decimal("0.05")
        if abs(row_sum - total) <= tolerance:
            matching = True
        else:
            subtotal, tax = dec(data.get("subtotal")), dec(data.get("tax_amount"))
            if subtotal is not None and tax is not None and abs(subtotal + tax - total) <= tolerance:
                # The printed rows could be taxable-only amounts rather than inclusive totals.
                if abs(row_sum - subtotal) <= tolerance:
                    matching = True
                else:
                    matching = False
            elif subtotal is not None and abs(row_sum - subtotal) <= tolerance:
                matching = None  # tax/extra charges not known, cannot assert mismatch
            else:
                matching = False
    return {"printed_items_sum":num(row_sum), "printed_total":num(total),
            "total_matches":matching, "item_mismatches":mismatches}
