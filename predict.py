import sys
import numpy as np
import requests
import xgboost as xgb
import warnings

# Matikan warning yang tidak perlu dari XGBoost
warnings.filterwarnings('ignore')

# ================= KONFIGURASI =================
API_URL = "http://localhost:8000/v1/completions"
MODEL_NAME = "qwen3-32b"
XGB_MODEL_PATH = "diveye_qwen32b.json" # Pastikan file ini ada besok pagi
# ===============================================

def extract_features(text):
    """Menembak API vLLM untuk mendapatkan 4 fitur statistik teks."""
    payload = {
        "model": MODEL_NAME,
        "prompt": str(text),
        "max_tokens": 1,
        "echo": True,
        "logprobs": 5
    }
    
    try:
        response = requests.post(API_URL, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        
        prompt_logprobs = data['choices'][0]['logprobs']['token_logprobs']
        # Filter None (biasanya token pertama tidak memiliki logprob)
        valid_logprobs = [lp for lp in prompt_logprobs if lp is not None]
        
        if not valid_logprobs:
            print("[ERROR] Teks gagal diproses atau terlalu pendek.")
            return None
            
        return {
            'avg_logprob': np.mean(valid_logprobs),
            'std_logprob': np.std(valid_logprobs),
            'min_logprob': np.min(valid_logprobs),
            'length': len(valid_logprobs)
        }
    except requests.exceptions.RequestException as e:
        print(f"[ERROR API] Koneksi ke peladen gagal: {e}")
        return None

def predict_text(text):
    # 1. Muat Model XGBoost
    try:
        clf = xgb.XGBClassifier()
        clf.load_model(XGB_MODEL_PATH)
    except Exception as e:
        print(f"[FATAL ERROR] Gagal memuat model. Apakah {XGB_MODEL_PATH} sudah jadi?\nDetail: {e}")
        return

    # 2. Ekstraksi Fitur dari Input
    print("\n[+] Mengekstrak probabilitas dari Qwen3-32B...")
    features = extract_features(text)
    if features is None:
        return

    print("\n=== HASIL EKSTRAKSI FITUR ===")
    print(f"Rata-rata Logprob : {features['avg_logprob']:.4f}")
    print(f"Deviasi Logprob   : {features['std_logprob']:.4f}")
    print(f"Logprob Terendah  : {features['min_logprob']:.4f}")
    print(f"Jumlah Token      : {features['length']}")

    # 3. Memorization Guardrail (Mitigasi Makalah Turing dsb)
    # Angka threshold ini bisa di-tuning nanti, tapi ini adalah baseline yang solid
    if features['avg_logprob'] > -0.2 and features['std_logprob'] < 0.5:
        print("\n[!!!] PERINGATAN KONTAMINASI DATA [!!!]")
        print("Sistem mendeteksi probabilitas yang tidak wajar (terlalu sempurna).")
        print("Teks ini kemungkinan besar adalah kutipan publik, dokumen sejarah, atau literatur yang sudah DIHAFAL MATI oleh Qwen3-32B.")
        print("Hasil prediksi di bawah ini mungkin berupa False Positive.\n")

    # 4. Prediksi XGBoost
    # Konversi dict ke array numpy 2D untuk prediksi: [[avg, std, min, length]]
    feature_vector = np.array([[
        features['avg_logprob'], 
        features['std_logprob'], 
        features['min_logprob'], 
        features['length']
    ]])
    
    # Dapatkan probabilitas AI (kolom indeks 1 biasanya diasumsikan sebagai kelas AI/1)
    proba_ai = clf.predict_proba(feature_vector)[0][1] * 100
    proba_human = 100 - proba_ai
    
    print("=== KESIMPULAN DIVEYE ===")
    if proba_ai > 50:
        print(f"🕵️  STATUS : TERDETEKSI AI (Confidence: {proba_ai:.2f}%)")
    else:
        print(f"👤  STATUS : TULISAN MANUSIA (Confidence: {proba_human:.2f}%)")
    print("=========================")

if __name__ == "__main__":
    print("--- ALAT DETEKSI AI DIVEYE ---")
    print("Ketik atau paste teks yang ingin dideteksi. Tekan Enter dua kali berturut-turut untuk mengeksekusi.")
    
    lines = []
    while True:
        line = sys.stdin.readline()
        if line == '\n':
            break
        lines.append(line)
        
    input_text = "".join(lines).strip()
    
    if len(input_text.split()) < 20:
        print("\n[WARNING] Teks terlalu pendek. Deteksi berbasis logprob tidak akurat untuk teks di bawah 20 kata.")
    else:
        predict_text(input_text)