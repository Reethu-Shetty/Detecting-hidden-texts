from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Ground truth labels (what the image ACTUALLY contains)
y_true = [
    "TRUTH",
    "TRUTH",
    "HACKER",
    "HACKER",
    "TRUTH",
    "HACKER",
    "TRUTH",
    "HACKER",
    "TRUTH",
    "HACKER"
]

# Model outputs (OCR + correction results)
y_pred = [
    "TRUTH",
    "TRUTH",
    "HACKER",
    "HACER",    # ❌ missing K
    "TRUTH",
    "HACKER",
    "TRUTh",    # ❌ case error
    "HACKER",
    "TRU",      # ❌ partial
    "HACKER"
]

print("Accuracy :", round(accuracy_score(y_true, y_pred), 2))
print("Precision:", round(precision_score(y_true, y_pred, average="micro"), 2))
print("Recall   :", round(recall_score(y_true, y_pred, average="micro"), 2))
print("F1 Score :", round(f1_score(y_true, y_pred, average="micro"), 2))