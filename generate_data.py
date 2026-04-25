import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from huggingface_hub import list_repo_files
import requests
import io
import gc  # Modul krusial untuk mencegah OOM

# Konstanta batas sampel per sumber agar RAM tetap aman
TARGET_SAMPLES_PER_CLASS_PER_SOURCE = 10000 

def clean_and_sample(df, source_name):
    """Fungsi utilitas untuk membersihkan dan mengambil sampel sedini mungkin"""
    print(f"   [{source_name}] Membersihkan dan menyaring data...")
    df.dropna(subset=['text', 'label'], inplace=True)
    df.drop_duplicates(subset=['text'], inplace=True)
    
    # Filter 50 kata
    df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))
    df = df[df['word_count'] >= 50].drop(columns=['word_count'])
    
    # Early Sampling
    df_human = df[df['label'] == 0]
    df_ai = df[df['label'] == 1]
    
    sample_human = min(len(df_human), TARGET_SAMPLES_PER_CLASS_PER_SOURCE)
    sample_ai = min(len(df_ai), TARGET_SAMPLES_PER_CLASS_PER_SOURCE)
    
    df_sampled = pd.concat([
        df_human.sample(n=sample_human, random_state=42),
        df_ai.sample(n=sample_ai, random_state=42)
    ])
    
    return df_sampled

def build_data():
    print("=== TAHAP 1: Ekstraksi & Sampling RAID ===")
    raid_ds = load_dataset("liamdugan/raid", "raid", split="train")
    
    # Jangan ubah seluruh dataset ke Pandas, cukup ekstrak kolom yang diperlukan
    df_raid = pd.DataFrame({
        'text': raid_ds['generation'],
        'label': [0 if str(x).strip().lower() == 'human' else 1 for x in raid_ds['model']]
    })
    
    # Hapus objek dataset asli dari memori dan panggil Garbage Collector
    del raid_ds 
    gc.collect() 
    
    df_raid_sampled = clean_and_sample(df_raid, "RAID")
    print(f"   RAID siap: {len(df_raid_sampled)} baris.")
    
    # Hapus df_raid mentah
    del df_raid
    gc.collect()

    print("\n=== TAHAP 2: Ekstraksi & Sampling HC3 ===")
    df_hc3_sampled = pd.DataFrame(columns=['text', 'label'])
    try:
        repo_id = "Hello-SimpleAI/HC3"
        all_files = list_repo_files(repo_id, repo_type="dataset")
        jsonl_files = [f for f in all_files if f.endswith('.jsonl')]
        
        all_dfs = []
        for file_name in jsonl_files:
            print(f"   -> Streaming {file_name}...")
            url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{file_name}"
            response = requests.get(url)
            response.raise_for_status()
            
            df_temp = pd.read_json(io.StringIO(response.text), lines=True)
            all_dfs.append(df_temp)
            
        df_hc3_raw = pd.concat(all_dfs, ignore_index=True)
        
        # Hapus variabel list memori besar
        del all_dfs 
        gc.collect()

        print("   [{HC3}] Meratakan array (Flattening)...")
        human_texts = [str(text) for answers in df_hc3_raw['human_answers'] if isinstance(answers, list) for text in answers]
        ai_texts = [str(text) for answers in df_hc3_raw['chatgpt_answers'] if isinstance(answers, list) for text in answers]

        # Buang raw DataFrame HC3 segera setelah flattened list terbentuk
        del df_hc3_raw
        gc.collect()

        df_hc3 = pd.concat([
            pd.DataFrame({'text': human_texts, 'label': 0}),
            pd.DataFrame({'text': ai_texts, 'label': 1})
        ])
        
        # Hapus list sementara
        del human_texts, ai_texts
        gc.collect()
        
        df_hc3_sampled = clean_and_sample(df_hc3, "HC3")
        
        # Hapus df_hc3 mentah
        del df_hc3
        gc.collect()
        print(f"   HC3 siap: {len(df_hc3_sampled)} baris.")
        
    except Exception as e:
        print(f"   Gagal memuat HC3: {e}")

    print("\n=== TAHAP 3: Penggabungan Akhir ===")
    df_final = pd.concat([df_raid_sampled, df_hc3_sampled], ignore_index=True)
    
    # Acak ulang (shuffle) sebelum di-split
    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)

    print("=== TAHAP 4: Memisahkan Train/Test dan Menyimpan ke CSV ===")
    train_df, test_df = train_test_split(
        df_final, 
        test_size=0.2, 
        random_state=42, 
        stratify=df_final['label']
    )

    train_df.to_csv("train_dataset.csv", index=False)
    test_df.to_csv("test_dataset.csv", index=False)

    print("\n--- Ringkasan Dataset Akhir ---")
    print(f"Total Data Train : {len(train_df)} baris")
    print(f"Total Data Test  : {len(test_df)} baris")
    print("Format siap digunakan oleh diveye.py!")

if __name__ == "__main__":
    build_data()