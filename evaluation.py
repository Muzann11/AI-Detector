import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

def evaluate():
    print("1. Memuat data test (.npy)...")
    X_test = np.load("X_test.npy")
    y_test = np.load("y_test.npy")
    print(f"   Shape X_test: {X_test.shape}")

    print("2. Memuat model XGBoost...")
    clf = XGBClassifier()
    clf.load_model("diveye_qwen32b.json")

    print("3. Menjalankan inferensi...\n")
    y_pred = clf.predict(X_test)
    y_pred_proba = clf.predict_proba(X_test)[:, 1]

    print("=== METRIK UTAMA ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"AUC      : {roc_auc_score(y_test, y_pred_proba):.4f}")
    print(f"F1-Score : {f1_score(y_test, y_pred):.4f}")

    print("\n=== DETAIL CLASSIFICATION REPORT ===")
    # 0 = Human, 1 = AI
    print(classification_report(y_test, y_pred, target_names=['Human (0)', 'AI (1)']))

if __name__ == "__main__":
    evaluate()