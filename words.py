from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_true = ["TRUTH", "HACKER", "TRUTH", "HACKER"]
y_pred = ["TRUTH", "HACKER", "TRUTH", "HACKER"]

print("Accuracy :", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred, average="micro"))
print("Recall   :", recall_score(y_true, y_pred, average="micro"))
print("F1 Score :", f1_score(y_true, y_pred, average="micro"))