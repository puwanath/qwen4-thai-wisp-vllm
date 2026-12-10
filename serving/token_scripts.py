"""Classify Qwen4 vocabulary tokens by script. Pure stdlib; used by the analysis and the logits guard."""
import json, unicodedata

def _byte_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

_DEC = _byte_decoder()

def _cp_class(cp):
    if cp < 0x80: return "ascii"
    if 0x0E00 <= cp <= 0x0E7F: return "thai"
    if (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x323AF
            or 0xF900 <= cp <= 0xFAFF or 0x2E80 <= cp <= 0x2FDF): return "han"
    if 0x3000 <= cp <= 0x303F or 0xFE30 <= cp <= 0xFE6F or 0xFF00 <= cp <= 0xFF65 or 0xFFE0 <= cp <= 0xFFEF:
        return "han"  # CJK / fullwidth punctuation travels with Chinese text
    if 0x20D0 <= cp <= 0x20FF: return "symbol"  # keycap emoji such as 1\uFE0F\u20E3
    if 0x0370 <= cp <= 0x03FF: return "symbol"  # Greek: maths and science
    return "foreign" if unicodedata.category(chr(cp))[0] in "LM" and cp not in (0xAA, 0xB5, 0xBA) and not (0xFE00 <= cp <= 0xFE0F) else "symbol"

def classify_bytes(raw):
    """'thai' | 'han' | 'foreign' | 'ascii' | 'symbol' | 'partial' (undecidable UTF-8 fragment)."""
    i, seen = 0, set()
    while i < len(raw):
        b = raw[i]
        n = 1 if b < 0x80 else 2 if 0xC2 <= b <= 0xDF else 3 if 0xE0 <= b <= 0xEF else 4 if 0xF0 <= b <= 0xF4 else 0
        if n == 0: seen.add("partial"); i += 1; continue
        try:
            seen.add(_cp_class(ord(raw[i:i + n].decode("utf-8")))); i += n
        except (UnicodeDecodeError, TypeError):
            # Truncated character. Lead bytes E4-E9 can only begin a CJK ideograph (U+4000-9FFF).
            seen.add("han" if 0xE4 <= b <= 0xE9 else "partial"); i = len(raw)
    for c in ("han", "foreign", "thai", "partial", "symbol", "ascii"):
        if c in seen: return c
    return "symbol"

def load_classes(vocab_json, vocab_size, tokenizer_json=None):
    """Return a list of class names by token id. Added/special and unused ids are 'special'."""
    out = ["special"] * vocab_size
    with open(vocab_json, encoding="utf-8") as f:
        for tok, i in json.load(f).items():
            out[i] = classify_bytes(bytes(_DEC[c] for c in tok)) if all(c in _DEC for c in tok) else "special"
    if tokenizer_json:
        with open(tokenizer_json, encoding="utf-8") as f:
            for a in json.load(f)["added_tokens"]: out[a["id"]] = "special"
    return out
