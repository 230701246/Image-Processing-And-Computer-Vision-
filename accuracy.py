import pandas as pd
import os

log_folder = "output/results/logs"

TP = FP = FN = TN = 0

for file in os.listdir(log_folder):
    if file.endswith(".csv"):
        path = os.path.join(log_folder, file)
        df = pd.read_csv(path)

        detected = len(df) > 0   # detection happened or not

        filename = file.lower()

        # Ground truth from filename
        if "fire" in filename:
            if detected:
                TP += 1   # correct detection
            else:
                FN += 1   # missed fire

        elif "smoke" in filename:
            if detected:
                TP += 1
            else:
                FN += 1

        else:
            if detected:
                FP += 1   # wrong detection
            else:
                TN += 1

# Avoid division error
total = TP + FP + FN + TN if (TP+FP+FN+TN)!=0 else 1

accuracy = (TP + TN) / total
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0

print("\n===== RESULT =====")
print("TP:", TP)
print("FP:", FP)
print("FN:", FN)
print("TN:", TN)
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")