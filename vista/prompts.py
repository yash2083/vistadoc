PROMPT_VERSION = "v2"

KEYS = (
    "seller_name, seller_gstin, buyer_gstin, invoice_number, invoice_date, "
    "place_of_supply, line_items (list of description, qty, unit_price, "
    "tax_rate, amount), discount, taxable_value, cgst, sgst, igst, cess, "
    "other_charges, round_off, grand_total"
)

LABEL_NOTES = (
    "Map common invoice labels to the matching key "
    "(e.g., taxable_value may be printed as 'Sub Total', 'Subtotal', 'Taxable Amount', "
    "or 'Total before Tax'; grand_total may be printed as 'Grand Total', 'Amount Payable', "
    "'Net Payable', or 'Invoice Total'). "
)

R1 = (
    f"Extract this invoice as JSON with exactly these keys:\n{KEYS}.\n"
    f"{LABEL_NOTES}"
    "Copy values as printed. Do not calculate. Use null if a value is not "
    "visible or not readable. Return JSON only."
)

R2 = (
    "Find the line that states the invoice amount in words. Transcribe that "
    "line exactly, letter by letter. Do not convert it to digits and do not "
    "correct it. If there is no such line, answer: NONE"
)

R3 = (
    "Read the totals block, the header identifiers and the item table of this "
    "page. Report each value next to the label printed beside it, as JSON "
    f"with exactly these keys:\n{KEYS}.\n"
    f"{LABEL_NOTES}"
    "Use null for anything you cannot read. Return JSON only."
)

TARGETED = (
    "Look closely at the printed invoice and read ONLY the field '{field}'. "
    "Copy the value exactly as printed. Do not calculate or guess. "
    "Return JSON only: {{\"{field}\": <value or null>}}."
)
