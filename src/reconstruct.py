# src/reconstruct.py
from pathlib import Path
import csv

CROPS = Path("crops")
labels_file = CROPS/"labels.csv"
boxes_file = CROPS/"boxes.csv"

# load labels
labels = {}
if labels_file.exists():
    with open(labels_file, newline="") as f:
        for row in csv.reader(f):
            if not row: continue
            fname, lbl = row[0].strip(), row[1].strip()
            labels[fname] = lbl
else:
    raise SystemExit("Create crops/labels.csv with lines like: crop_000.png,T")

# load order
rows = []
with open(boxes_file, newline="") as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        idx, x, y, w, h, fname = row
        rows.append((int(idx), int(x), int(y), int(w), int(h), fname))

rows = sorted(rows, key=lambda b: (b[2], b[1]))
# group into lines
lines = []
cur_line = []
prev_y = None
for rec in rows:
    _, x,y,w,h,fname = rec
    if prev_y is None:
        prev_y = y
    if abs(y - prev_y) > (h * 0.8):
        lines.append(cur_line)
        cur_line = []
        prev_y = y
    cur_line.append((x,fname))
if cur_line:
    lines.append(cur_line)

# reconstruct
out_lines = []
for line in lines:
    line_sorted = sorted(line, key=lambda t: t[0])
    s = ""
    for x,fname in line_sorted:
        lbl = labels.get(fname, "?")
        s += lbl
    out_lines.append(s)

print("Decoded lines:")
for L in out_lines:
    print(L)