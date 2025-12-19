import string
from collections import Counter

def frequency_analysis(text):
    text = "".join([c for c in text if c.isalpha()])
    freq = Counter(text)
    return freq

def simple_substitution_decoder(encoded_text, symbol_map):
    decoded = ""
    for ch in encoded_text:
        decoded += symbol_map.get(ch, ch)
    return decoded