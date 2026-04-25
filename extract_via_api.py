import asyncio
import aiohttp
import pandas as pd
import numpy as np
from tqdm.asyncio import tqdm
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

# ================= KONFIGURASI =================
API_URL = "http://localhost:8000/v1/completions"
MODEL_NAME = "qwen3-32b"
# CONCURRENCY_LIMIT mengatur berapa banyak request paralel yang ditembakkan. 
# Jika vLLM/peladenmu kehabisan VRAM karena terlalu banyak request bersamaan, turunkan angka ini ke 20 atau 30.
CONCURRENCY_LIMIT = 30 
# ===============================================

async def get_text_statistics(session, text, sem):
    payload = {
        "model": MODEL_NAME,
        "prompt": text,
        "max_tokens": 1,
        "echo": True,
        "logprobs": 5
    }
    
    async with sem:
        try:
            async with session.post(API_URL, json=payload, timeout=60) as response:
                response.raise_for_status()
                data = await response.json()
                
                prompt_logprobs = data['choices'][0]['logprobs']['token_logprobs']
                valid_logprobs = [lp for lp in prompt_logprobs if lp is not None]
                
                if not valid_logprobs:
                    return None
                    
                avg_logprob = np.mean(valid_logprobs)
                std_logprob = np.std(valid_logprobs)
                min_logprob = np.min(valid_logprobs)
                
                return {
                    'avg_logprob': avg_logprob,
                    'std_logprob': std_logprob,
                    'min_logprob': min_logprob,
                    'length': len(valid_logprobs)
                }
        except Exception as e:
            return None

async def process_dataset(csv_path):
    print(f"\n[ASYNC] Mengekstrak fitur dari {csv_path}...")
    df = pd.read_csv(csv_path)
    
    sem = asyncio.Semaphore(CONCURRENCY_LIMIT)
    features = []
    labels = []
    
    async with aiohttp.ClientSession() as session:
        tasks = [get_text_statistics(session, row['text'], sem) for _, row in df.iterrows()]
        
        # Mengeksekusi task dengan progress bar asinkron
        results = await tqdm.gather(*tasks)
        
    for i, stats in enumerate(results):
        if stats is not None:
            features.append(list(stats.values()))
            labels.append(df.iloc[i]['label'])
            
    return np.array(features), np.array(labels)

async def main():
    # 1. Ekstraksi Fitur Paralel
    X_train, y_train = await process_dataset("train_dataset.csv")
    X_test, y_test = await process_dataset("test_dataset.csv")
    
    print(f"\nFitur diekstrak. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # [TAMBAHAN] Simpan fitur ke disk agar tidak perlu ekstrak ulang kalau mau retrain
    np.save("X_train.npy", X_train)
    np.save("y_train.npy", y_train)
    np.save("X_test.npy", X_test)
    np.save("y_test.npy", y_test)
    print("-> Fitur .npy berhasil disave.")
    
    # 2. Pelatihan DivEye (XGBoost)
    print("Melatih klasifikator XGBoost...")
    clf = XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=4, 
        random_state=42,
        eval_metric='logloss'
    )
    clf.fit(X_train, y_train)
    
    # 3. Evaluasi Kinerja
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)
    
    print("\n=== HASIL EVALUASI DENGAN QWEN3-32B (FULL DATASET) ===")
    print(f"AUC      : {roc_auc_score(y_test, y_pred_proba):.4f}")
    print(f"F1-Score : {f1_score(y_test, y_pred):.4f}")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")

    # [TAMBAHAN] Simpan model XGBoost
    clf.save_model("diveye_qwen32b.json")
    print("\n-> Model XGBoost berhasil disave ke: diveye_qwen32b.json")

if __name__ == "__main__":
    asyncio.run(main())