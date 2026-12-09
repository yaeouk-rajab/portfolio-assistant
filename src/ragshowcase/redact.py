"""Strip contact details before text is indexed (and so never sent to the LLM)."""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Starts like a phone number (+cc, (area), or a national leading 0), so dates
# (2026-11-05), ports (8011/3002) and plain counts are left alone.
PHONE = re.compile(r"(?<![\w/:.])(?:\+\d|\(\d|0\d)[\d\s().-]{7,}\d(?!\w)")
PLACEHOLDER = "[contact details removed]"


def _phone(m: re.Match) -> str:
    return PLACEHOLDER if sum(c.isdigit() for c in m.group(0)) >= 9 else m.group(0)


def redact(text: str) -> str:
    return PHONE.sub(_phone, EMAIL.sub(PLACEHOLDER, text))
