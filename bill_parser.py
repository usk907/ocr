"""Layout-tolerant invoice / receipt extraction.

No vendor-specific coordinates or mandatory HSN/GST columns. Values not evidenced by
an invoice are left null. Keep extract_bill_data(pages) -> (data, validation).
"""
import re
from decimal import Decimal, InvalidOperation
from statistics import median

AMOUNT_RE = r"-?\d[\d,]*(?:\.\d{1,2})?"
DATE_RE = r"(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-\s][A-Za-z]{3,9}[-\s]\d{2,4})"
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


def _footer_total(pages):
    """Read a total printed with an Indian handwritten trailing dash (e.g. 7226-).

    Do not interpret the tiny paise-column `00` as the bill amount.
    """
    expression = re.compile(r"(?i)\b(?:grand\s+total|net\s+payable|total\s+amount|total)\s*[:=–—-]?\s*(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)\s*[-–—]?\s*(?:00)?\s*$")
    for page in reversed(pages):
        lines = _line_pairs([page]) + str(page.get("raw_text", "")).splitlines()
        for line in reversed(lines):
            match = expression.search(clean(line))
            if match:
                value = dec(match.group(1))
                if value is not None and value > 0:
                    return value
    return None


def _clean_line_items(items, total):
    """Eliminate footer rows; reject recognizably invalid OCR line-item amounts.

    Do not fabricate amounts for rows where handwriting was not recognized.
    """
    clean_items = []
    for item in items:
        description = clean(item.get("description", ""))
        if not description or STOP_ROW.match(description) or re.match(r"(?i)^\s*(?:(?:grand|sub|net)\s+)?total\b|^\s*(?:rupees\s+in\s+words|amount\s+in\s+words)\b", description):
            continue
        amount = dec(item.get("amount"))
        rate = dec(item.get("rate"))
        qty = dec(item.get("quantity"))
        if amount is None or amount <= 0:
            continue
        # A confidently recognized quantity and rate must reconcile with amount.
        # Without this, remove the misleading monetary value rather than fabricate one.
        if qty is not None and rate is not None and abs(qty * rate - amount) > max(Decimal("2"), amount * Decimal("0.03")):
            item = dict(item)
            item["amount"] = None
            item["ocrUncertain"] = True
        clean_items.append(item)
    return clean_items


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

# Travel documents use an entirely different schema from itemized invoices.
# Never interpret a passenger age/seat number as a purchased item.
TRAVEL_MARKERS = re.compile(
    r"(?i)\b(?:onward journey|e-ticket advance reservation|passenger details|"
    r"service code/name|from city|to city|boarding station|train number|"
    r"flight number|ticket status|date of journey)\b"
)
PRINT_WRAPPER = re.compile(
    r"(?i)^(?:\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}\s*[AP]M|"
    r"\d+\s*\(\d+x\d+\)|about:blank|https?://|\d+/\d+)"
)


def _is_travel_ticket(pages):
    raw = '\n'.join(str(p.get('raw_text', '')) for p in pages)
    return len(TRAVEL_MARKERS.findall(raw)) >= 2


def _travel_value(pages, label, *, max_chars=75):
    """Find a labeled value beside its label, with OCR coordinate support."""
    rx = re.compile(label, re.I)
    for page in pages:
        # OCR may keep label and value in one recognition token.
        lines = [clean(' '.join(v['text'] for v in row)) for row in _rows(_positioned(page))]
        lines += [clean(x) for x in str(page.get('raw_text', '')).splitlines()]
        for line in lines:
            m = re.search(r'(?i)(?:^|\s)(?:' + label + r')\s*[:=-]?\s+(.+)$', line)
            if m:
                candidate = clean(m.group(1))
                # Cut at next field label: e.g. 'From City HYDERABAD To City'.
                candidate = re.split(
                    r'\s+(?:To City|From City|Pickup Point|Service Category|'
                    r'Seat No\.?|UID Number|Arrival On|Depart On|Drop Point|'
                    r'Payment Gateway|Ticket Status|Start Time at Origin)\b',
                    candidate, flags=re.I
                )[0].strip(' :-')
                if candidate and len(candidate) <= max_chars:
                    return candidate
        boxes = _positioned(page)
        for box in boxes:
            text = box['text']
            # Exact label, or a label followed by value in a single token.
            m = rx.search(text)
            if not m:
                continue
            tail = clean(text[m.end():]).strip(' :-')
            if tail and len(tail) <= max_chars:
                return tail
            candidates = []
            for token in boxes:
                if token is box or token['x0'] < box['x1'] - 4:
                    continue
                dy = abs(token['cy'] - box['cy'])
                if dy > max(10, box['h'] * 0.8):
                    continue
                gap = token['x0'] - box['x1']
                if gap > 175:
                    continue
                candidate = clean(token['text'])
                if candidate and not rx.fullmatch(candidate):
                    candidates.append((dy + max(gap, 0) * 0.05, candidate))
            if candidates:
                return sorted(candidates)[0][1][:max_chars]
    return None


def _travel_city(pages, name):
    label = r'(?:' + name + r'\s+(?:city|station|airport|location)|' + (
        r'origin|boarding\s+station' if name == 'from' else
        r'destination|arrival\s+station') + r')'
    candidate = _travel_value(pages, label)
    if candidate:
        # The OCR might append other labels or numeric values.
        candidate = re.split(r'\s{2,}|\s+(?:From|To)\s+City\b', candidate, flags=re.I)[0]
        if (re.fullmatch(r'[A-Za-z][A-Za-z .()/,-]{1,65}', candidate)
                and not ROUTE_STOP.search(candidate)):
            return candidate.strip()
    return None


def _travel_ticket_data(pages):
    raw = '\n'.join(str(p.get('raw_text', '')) for p in pages)
    nonwrapper = [clean(x) for x in raw.splitlines() if clean(x)
                  and not PRINT_WRAPPER.match(clean(x))]
    vendor = next((v for v in nonwrapper if re.search(
        r'(?i)(?:transport corporation|railways?|airlines?|airways?|'
        r'travel(?:s| agency)?|bus corporation|road transport)', v)), None)
    if vendor:
        vendor = re.sub(r'(?i)^\s*(?:web|www|http)\s*[:=-]?\s*', '', vendor)
    origin = _travel_city(pages, 'from')
    dest = _travel_city(pages, 'to')
    if not origin or not dest:
        route = extract_from_to_location(pages)
        if route and ' -> ' in route:
            origin, dest = route.split(' -> ', 1)
    ticket_no = _travel_value(pages, r'(?:ticket\s*(?:no\.?|number|#)|pnr\s*(?:no\.?|number)?)', max_chars=45)
    if ticket_no:
        m = re.search(r'[A-Z0-9][A-Z0-9/-]{3,30}', ticket_no, re.I)
        ticket_no = m.group(0) if m else None
    fare = _travel_value(pages, r'(?:total\s*price|total\s*fare|ticket\s*fare|amount\s*paid|total\s*amount)', max_chars=60)
    fare_match = re.search(AMOUNT_RE, fare or '')
    total = dec(fare_match.group(0)) if fare_match else None
    if total is None:
        for line in raw.splitlines():
            m = re.search(r'(?i)\b(?:total\s*price|total\s*fare|ticket\s*fare|amount\s*paid)\s*[:₹Rs. ]*('+AMOUNT_RE+r')\b', line)
            if m:
                total = dec(m.group(1))
                break
    date = _travel_value(pages, r'(?:date\s*of\s*journey|journey\s*date|travel\s*date|departure\s*date)', max_chars=65)
    dm = re.search(DATE_RE, date or '')
    date = dm.group(0) if dm else None
    passenger = None
    for page in pages:
        rows = _rows(_positioned(page))
        for idx, row in enumerate(rows[:-1]):
            header = ' '.join(x['text'] for x in row)
            if re.search(r'(?i)passenger\s+name', header) and re.search(r'(?i)\bage\b', header):
                age_col = min((v['x0'] for v in row if re.fullmatch(r'age', v['text'], re.I)), default=float('inf'))
                below = rows[idx+1]
                values = [v['text'] for v in below if v['x0'] < age_col - 8]
                if values:
                    passenger = clean(' '.join(values))
                    break
        if passenger:
            break
    if not passenger:
        passenger = _travel_value(pages, r'(?:passenger\s*name|travell?er\s*name)', max_chars=65)
    if passenger:
        passenger = re.split(r'\s+(?:Age|Category|Gender|Seat\s*No\.?)(?:\s|$)', passenger, flags=re.I)[0]
        if not re.search(r'[A-Za-z]{3,}', passenger):
            passenger = None
    gst = re.search(GST_RE, raw, re.I)
    addr = None
    if vendor and vendor in nonwrapper:
        idx = nonwrapper.index(vendor)
        for line in nonwrapper[idx+1:idx+4]:
            if re.search(r'(?i)(?:hyderabad|india|\d{6}|road|street|city|telangana)', line) and not re.search(r'(?i)(?:telephone|email|web|GSTIN|ticket)', line):
                addr = line
                break
    data = dict(vendor_name=vendor, vendor_address=addr,
                invoice_number=ticket_no, invoice_date=date,
                customer_name=passenger, gstin=gst.group(0).upper() if gst else None,
                subtotal=None, tax_amount=None, total_amount=num(total),
                items=[], fromToLocation=(origin + ' -> ' + dest)
                if origin and dest and origin.casefold()!=dest.casefold() else None)
    return data, validate_bill(data)



# Journey dates and accommodation stay dates are represented by one field:
# travelDate = journey date OR "check-in date to check-out date".
# Never use browser print timestamps or infer dates from unrelated numbers.
DATE_VALUE_RE = re.compile(
    r"(?<!\d)(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|"
    r"\d{1,2}[-\s][A-Za-z]{3,9}[-\s,]+\d{2,4}|"
    r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})(?!\d)", re.I
)
JOURNEY_DATE_LABEL = r"(?:date\s+of\s+journey|journey\s+date|travel\s+date|departure\s+date|flight\s+date|trip\s+date|date\s+of\s+travel|boarding\s+date|depart\s+on)"
CHECKIN_DATE_LABEL = r"(?:check[ -]?in(?:\s+date)?|arrival\s+date|stay\s+from|booking\s+from|date\s+of\s+check[ -]?in)"
CHECKOUT_DATE_LABEL = r"(?:check[ -]?out(?:\s+date)?|departure\s+date|stay\s+to|booking\s+to|date\s+of\s+check[ -]?out)"
ACCOMMODATION_MARKERS = re.compile(
    r"(?i)\b(?:hotel|homestay|guest\s*house|resort|accommodation|"
    r"room\s*(?:no|number|type|rent)|check[ -]?in|check[ -]?out|nights?\b|"
    r"lodging|property\s*name)\b"
)


def _date_by_label(pages, label):
    """Only accept a date if it is directly associated with the target label."""
    rx = re.compile(r"(?:" + label + r")", re.I)
    for page in pages:
        lines = _line_pairs([page]) + str(page.get("raw_text", "")).splitlines()
        for line in lines:
            m = rx.search(clean(line))
            if not m:
                continue
            tail = clean(line[m.end():]).lstrip(" :=-|")
            found = DATE_VALUE_RE.search(tail)
            if found and found.start() < 70:
                return found.group(0)
        # OCR can separate a date and its label into two neighbouring tokens.
        boxes = _positioned(page)
        for box in boxes:
            if not rx.fullmatch(box["text"].strip(" :-")):
                continue
            neighbors = []
            for token in boxes:
                if token is box:
                    continue
                dy = abs(token["cy"] - box["cy"])
                dx = token["x0"] - box["x1"]
                match = DATE_VALUE_RE.search(token["text"])
                if match and dy <= max(8, box["h"] * 0.85) and -3 <= dx <= 250:
                    neighbors.append((dy + max(dx, 0)*0.02, match.group(0)))
            if neighbors:
                return min(neighbors)[1]
    return None


def extract_travel_date(pages):
    """Journey date for tickets; check-in/check-out range for accommodation."""
    raw = "\n".join(str(p.get("raw_text", "")) for p in pages)
    is_accommodation = bool(ACCOMMODATION_MARKERS.search(raw))
    if is_accommodation:
        start = _date_by_label(pages, CHECKIN_DATE_LABEL)
        end = _date_by_label(pages, CHECKOUT_DATE_LABEL)
        if start and end:
            return start + " to " + end
        if start or end:
            return start or end
    return _date_by_label(pages, JOURNEY_DATE_LABEL)


# Preserve document-specific labeled values without forcing every PDF into
# an invoice-only schema. No unsupported extrapolation from unlabeled numbers.
EXTRA_FIELD_LABELS = (
    ("pnr", r"PNR(?:\s+(?:No\.?|Number))?"),
    ("ticketNumber", r"Ticket\s*(?:No\.?|Number|#)"),
    ("bookingId", r"(?:Booking|Reservation)\s*(?:ID|No\.?|Number|Reference|Ref\.?)"),
    ("trainNumber", r"Train\s*(?:No\.?|Number)"),
    ("flightNumber", r"Flight\s*(?:No\.?|Number)"),
    ("busService", r"Service\s*(?:Code/Name|Name|No\.?|Number)"),
    ("passengerName", r"(?:Passenger|Traveller|Traveler)\s*Name"),
    ("seatNumber", r"Seat\s*(?:No\.?|Number)"),
    ("coach", r"Coach(?:\s*(?:No\.?|Number))?"),
    ("departureTime", r"(?:Departure|Depart|Start)\s*(?:Time|at)"),
    ("arrivalTime", r"Arrival\s*(?:Time|at)"),
    ("hotelName", r"(?:Hotel|Property|Accommodation)\s*Name"),
    ("roomNumber", r"Room\s*(?:No\.?|Number)"),
    ("roomType", r"Room\s*Type"),
    ("numberOfNights", r"(?:Number\s*of\s*)?Nights?"),
    ("numberOfGuests", r"(?:Number\s*of\s*Guests?|Guests?\s*(?:Count|Total|No\.?|Number)|Guests?(?!\s*(?:Name|Details)))"),
    ("checkInDate", CHECKIN_DATE_LABEL),
    ("checkOutDate", CHECKOUT_DATE_LABEL),
    ("journeyDate", JOURNEY_DATE_LABEL),
    ("paymentMode", r"(?:Payment\s*(?:Method|Mode)|Paid\s*By)"),
    ("transactionId", r"(?:Transaction|Payment)\s*(?:ID|No\.?|Reference|Ref\.?)"),
    ("pickupPoint", r"(?:Pickup|Boarding)\s*(?:Point|Location)"),
    ("dropPoint", r"(?:Drop|Dropping)\s*(?:Point|Location)"),
    ("fromCity", r"From\s*(?:City|Station|Airport)"),
    ("toCity", r"To\s*(?:City|Station|Airport)"),
)


def extract_additional_fields(pages):
    """Known optional fields supported by tickets, hotels, and general bills."""
    result = {}
    for name, label in EXTRA_FIELD_LABELS:
        if name in ("checkInDate", "checkOutDate", "journeyDate"):
            value = _date_by_label(pages, label)
        else:
            value = _travel_value(pages, label, max_chars=80)
        if value:
            # Date-only values legitimately begin with digits; browser-wrapper
            # filtering applies only to non-date fields.
            value = clean(value)
            is_date = name in ("checkInDate", "checkOutDate", "journeyDate")
            if (is_date or not PRINT_WRAPPER.match(value)) and not re.fullmatch(label, value, re.I):
                result[name] = value
    # Retain additional explicit "Label: Value" pairs found in the document.
    # Ignore unlabeled numbers, browser print wrappers, and lengthy OCR prose.
    for page in pages:
        lines = _line_pairs([page]) + str(page.get("raw_text", "")).splitlines()
        for line in lines:
            line = clean(line)
            if not line or PRINT_WRAPPER.match(line):
                continue
            pair = re.match(r"^([A-Za-z][A-Za-z0-9 /().#_-]{1,35})\s*[:=]\s*(.{1,100})$", line)
            if not pair:
                continue
            label, value = clean(pair.group(1)), clean(pair.group(2))
            if (not re.search(r"[A-Za-z]{2,}", label)
                    or re.match(r"(?i)^(?:https?|www|data|base64)$", label)
                    or re.search(r"(?i)(?:https?://|www\.|about:blank)", value)
                    or len(value) < 1):
                continue
            key = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
            if key and key not in result and len(result) < 70:
                result[key] = value
    return result



# Dynamically discovered fields: no ticket-, hotel-, or invoice-only key whitelist.
# Keep original labels and locations for auditability; never guess missing values.
DYNAMIC_IGNORE = re.compile(
    r"(?i)^(?:https?://|www\.|about:blank|page\s+\d+|"
    r"(?:tax\s+)?invoice$|receipt$|total$|passenger\s+details$|"
    r"onward\s+journey|thank\s+you|\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}\s*(?:AM|PM)?)"
)


def _dynamic_label(text):
    """Only real labels, never mixed content such as 'Total Price 680'."""
    text = clean(text).strip(' :-|')
    if not (2 <= len(text) <= 48) or DYNAMIC_IGNORE.search(text):
        return False
    if not re.search(r'[A-Za-z]{2,}', text):
        return False
    if re.search(r'(?i)(?:https?://|www\.|about:blank|\d{1,2}[-/]\w{3}[-/]\d{4}|\bGSTIN\s*[0-9A-Z]{15})', text):
        return False
    # Field labels may contain 'No. 1' but should not contain actual values.
    if sum(c.isdigit() for c in text) > 2 or len(text.split()) > 6:
        return False
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9 /().#_-]*', text):
        return False
    return True


def _dynamic_key(label):
    # Keys are derived from actual document labels, not a fixed vocabulary.
    parts = re.findall(r'[a-zA-Z0-9]+', label)
    if not parts:
        return None
    key = parts[0].lower() + ''.join(x[:1].upper() + x[1:] for x in parts[1:])
    return key[:65]


def extract_dynamic_fields(pages):
    """Flatten credible labeled values to a JSON dictionary, not a list.

    Rejects unlabeled numerical values and ambiguous unmarked text. The result
    is deliberately incomplete rather than inventing incorrect fields.
    """
    result = {}

    def add(label, value):
        label = clean(label).strip(' :-|')
        value = clean(value).strip(' :-|')
        if not _dynamic_label(label) or not value or len(value) > 110:
            return
        if PRINT_WRAPPER.match(value) or DYNAMIC_IGNORE.search(value):
            return
        if value.casefold() == label.casefold():
            return
        key = _dynamic_key(label)
        if not key or key in result or len(result) >= 80:
            return
        # Avoid accidentally pairing adjacent column headings or boilerplate.
        if re.fullmatch(r'(?i)(?:age|category|gender|seat\s*no\.?|amount|date|rate|qty|quantity|tax|gst|name|address|phone|city|invoice|bill)', value):
            return
        result[key] = value

    for page in pages:
        # Explicit colon pairs are the safest data source.
        for line in str(page.get('raw_text') or '').splitlines():
            m = re.fullmatch(r'\s*([A-Za-z][A-Za-z0-9 /().#_-]{1,47})\s*[:=]\s*(.{1,110})\s*', clean(line))
            if m:
                add(m.group(1), m.group(2))

        for row in _rows(_positioned(page)):
            # Table label/value cells: allow 2- or 4-column forms; never
            # interpret product/passenger grids with many columns as pairs.
            if 2 <= len(row) <= 4:
                for i in range(0, len(row)-1, 2):
                    left, right = row[i], row[i+1]
                    gap = right['x0'] - left['x1']
                    if -5 <= gap <= 175 and abs(right['cy']-left['cy']) <= max(9, left['h']):
                        if left['text'].strip().endswith(':'):
                            add(left['text'], right['text'])
            for box in row:
                m = re.fullmatch(r'\s*([A-Za-z][A-Za-z0-9 /().#_-]{1,47})\s*[:=]\s*(.{1,110})\s*', box['text'])
                if m:
                    add(m.group(1), m.group(2))

        for grid in page.get('pdf_tables', []):
            for row in grid or []:
                cells = [clean(v) for v in row]
                if len(cells) == 2:
                    add(cells[0],cells[1])
                elif len(cells) == 4:
                    add(cells[0], cells[1]); add(cells[2], cells[3])

    return result


def clean_extracted_fields(pages, data):
    """Return one clean dynamic map, preserving known fields when evidenced."""
    fields = {}
    raw_fields = extract_additional_fields(pages)
    raw_fields.update({k: v for k, v in extract_dynamic_fields(pages).items()
                       if k not in raw_fields})
    # Stable canonical keys for common labels, dynamic camelCase for others.
    aliases = {
        'bookingid': 'bookingId', 'bookingno': 'bookingId',
        'bookingnumber': 'bookingId', 'reservationid': 'bookingId',
        'roomno': 'roomNumber', 'roomnumber': 'roomNumber',
        'ticketno': 'ticketNumber', 'ticketnumber': 'ticketNumber',
        'serviceno': 'busService', 'servicecodename': 'busService',
        'journeydate': 'journeyDate', 'dateofjourney': 'journeyDate',
        'checkindate': 'checkInDate', 'checkoutdate': 'checkOutDate',
        'passengername': 'passengerName', 'numberofguests': 'numberOfGuests',
        'seatno': 'seatNumber', 'seatnumber': 'seatNumber',
        'fromcity': 'fromCity', 'tocity': 'toCity'
    }
    common = {'customer', 'customername', 'vendor', 'vendorname', 'shopname',
              'gstin', 'invoice', 'invoiceno', 'invoicenumber',
              'billno', 'billnumber', 'total', 'totalamount',
              'grandtotal', 'subtotal', 'taxamount', 'amount', 'date'}
    for k, raw_v in raw_fields.items():
        v = clean(raw_v)
        normalized = re.sub(r'[^a-z0-9]', '', k.lower())
        if normalized in common:
            continue  # already represented by standard data fields
        key = aliases.get(normalized, k)
        if key in fields:
            continue
        if (not v or PRINT_WRAPPER.match(v)
                or re.fullmatch(r'(?i)(?:age\s+category\s+gender|age|gender|category|TG)', v)
                or (key in ('numberOfGuests', 'numberOfNights', 'seatNumber')
                    and not re.search(r'\d', v))):
            continue
        fields[key] = v
    if data.get('customer_name') and _is_travel_ticket(pages):
        fields['passengerName'] = data['customer_name']
    if data.get('invoice_number') and _is_travel_ticket(pages):
        fields['ticketNumber'] = data['invoice_number']
    return fields


def extract_bill_data(pages):
    if _is_travel_ticket(pages):
        data, validation = _travel_ticket_data(pages)
        data["travelDate"] = extract_travel_date(pages)
        data["extractedFields"] = clean_extracted_fields(pages, data)
        return data, validation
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
    grand_total = _footer_total(pages) or _find_labeled_amount(pages, TOTAL_LABEL) or table_total
    items = _clean_line_items(items, grand_total)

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
    data["travelDate"] = extract_travel_date(pages)
    data["extractedFields"] = clean_extracted_fields(pages, data)
    return data, validate_bill(data)


def validate_bill(data):
    items = data.get("items") or []
    total = dec(data.get("total_amount"))
    amounts = [dec(i.get("amount")) for i in items]
    # A partial row sum cannot be called the printed item total.
    row_sum = sum(amounts, Decimal(0)) if items and all(a is not None for a in amounts) else None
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
