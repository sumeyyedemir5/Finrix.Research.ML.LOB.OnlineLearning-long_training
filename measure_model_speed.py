"""
Model Hız Performans Ölçüm Scripti
Model_20251110_230328 için tahmin hızı ölçümleri ve performans raporu oluşturur.
"""

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json
import time
from pathlib import Path

# Türkçe karakter desteği için matplotlib ayarları
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

def load_model(model_path):
    """Modeli yükle"""
    try:
        # Custom objects için focal loss'u yükle
        from online_traning import focal_loss
        model = tf.keras.models.load_model(model_path, custom_objects={'focal_loss_fixed': focal_loss()})
        return model
    except Exception as e:
        print(f"Model yüklenirken hata: {e}")
        # Focal loss olmadan dene
        try:
            model = tf.keras.models.load_model(model_path)
            return model
        except Exception as e2:
            print(f"Model yüklenemedi: {e2}")
            return None

def create_dummy_data(model, batch_size, num_features=None):
    """Model için dummy test verisi oluştur"""
    # Model input shape'ini al
    input_shape = model.input_shape
    
    if isinstance(input_shape, list):
        # Multiple inputs
        input_shape = input_shape[0]
    
    # Sequence length ve feature sayısını al
    if len(input_shape) == 3:  # (batch, timesteps, features)
        timesteps = input_shape[1]
        features = input_shape[2] if num_features is None else num_features
    else:
        timesteps = 10  # Default
        features = num_features if num_features else 100  # Default
    
    # Dummy data oluştur
    dummy_data = np.random.randn(batch_size, timesteps, features).astype(np.float32)
    return dummy_data

def measure_prediction_speed(model, batch_size, num_iterations=1000, warmup_iterations=10):
    """
    Model tahmin hızını ölç
    
    Args:
        model: Yüklenmiş model
        batch_size: Batch boyutu
        num_iterations: Ölçüm için tekrar sayısı
        warmup_iterations: Warm-up için tekrar sayısı
    
    Returns:
        average_time_ms: Ortalama tahmin süresi (milisaniye)
        predictions_per_sec: Saniyede tahmin sayısı
    """
    # Dummy data oluştur
    dummy_data = create_dummy_data(model, batch_size)
    
    # Warm-up: Model'i GPU/CPU'ya yükle
    for _ in range(warmup_iterations):
        _ = model.predict(dummy_data, verbose=0)
    
    # Gerçek ölçümler
    times = []
    for _ in range(num_iterations):
        start_time = time.time()
        _ = model.predict(dummy_data, verbose=0)
        end_time = time.time()
        times.append((end_time - start_time) * 1000)  # Convert to milliseconds
    
    # Ortalama hesapla
    average_time_ms = np.mean(times)
    predictions_per_sec = (batch_size / (average_time_ms / 1000))
    
    return average_time_ms, predictions_per_sec

def measure_model_performance(model_path, model_name="Model"):
    """
    Model performansını farklı batch size'larda ölç
    
    Args:
        model_path: Model dosya yolu
        model_name: Model adı (rapor için)
    
    Returns:
        results_df: Sonuçlar DataFrame'i
    """
    print(f"\n{'='*60}")
    print(f"Model Hız Performans Ölçümü: {model_name}")
    print(f"{'='*60}")
    
    # Modeli yükle
    print(f"\nModel yükleniyor: {model_path}")
    model = load_model(model_path)
    
    if model is None:
        print("Model yüklenemedi!")
        return None
    
    print(f"Model başarıyla yüklendi!")
    print(f"Model input shape: {model.input_shape}")
    
    # Batch size'lar
    batch_sizes = [1, 10, 100, 1000]
    
    results = []
    
    for batch_size in batch_sizes:
        print(f"\nBatch size {batch_size} ölçülüyor...")
        try:
            avg_time_ms, pred_per_sec = measure_prediction_speed(
                model, 
                batch_size, 
                num_iterations=1000,
                warmup_iterations=10
            )
            
            results.append({
                'Batch Boyutu': batch_size,
                'Ortalama Süre (ms)': round(avg_time_ms, 2),
                'Performans (tahmin/sn)': round(pred_per_sec, 2)
            })
            
            print(f"  Ortalama Süre: {avg_time_ms:.2f} ms")
            print(f"  Performans: {pred_per_sec:.2f} tahmin/sn")
            
        except Exception as e:
            print(f"  Hata: {e}")
            results.append({
                'Batch Boyutu': batch_size,
                'Ortalama Süre (ms)': None,
                'Performans (tahmin/sn)': None
            })
    
    # Modeli temizle
    del model
    tf.keras.backend.clear_session()
    
    results_df = pd.DataFrame(results)
    return results_df

def create_performance_table(results_df, model_name, output_dir):
    """Performans tablosu oluştur ve kaydet"""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')
    
    # Tablo oluştur
    table = ax.table(
        cellText=results_df.values,
        colLabels=results_df.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Tablo stilini ayarla
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Başlık satırını vurgula
    for i in range(len(results_df.columns)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Veri satırlarını renklendir
    for i in range(1, len(results_df) + 1):
        for j in range(len(results_df.columns)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    plt.title(f'{model_name} - Genel Karşılaştırma', 
              fontsize=14, fontweight='bold', pad=20)
    
    # Kaydet
    table_path = os.path.join(output_dir, f'{model_name}_performance_table.png')
    plt.savefig(table_path, dpi=150, bbox_inches='tight')
    print(f"\nTablo kaydedildi: {table_path}")
    plt.close()
    
    return table_path

def create_performance_plot(results_df, model_name, output_dir):
    """Performans grafiği oluştur"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    batch_sizes = results_df['Batch Boyutu'].values
    performance = results_df['Performans (tahmin/sn)'].values
    
    # Log scale için x ekseni
    ax.semilogx(batch_sizes, performance, marker='o', linewidth=2, markersize=8, label=model_name)
    
    ax.set_xlabel('Batch Boyutu', fontsize=12, fontweight='bold')
    ax.set_ylabel('Performans (tahmin/sn)', fontsize=12, fontweight='bold')
    ax.set_title('Batch Boyutuna Göre Model Performansı', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    # X ekseni tick'lerini ayarla
    ax.set_xticks(batch_sizes)
    ax.set_xticklabels(batch_sizes)
    
    # Kaydet
    plot_path = os.path.join(output_dir, f'{model_name}_performance_plot.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Grafik kaydedildi: {plot_path}")
    plt.close()
    
    return plot_path

def generate_report(results_df, model_name, model_info, output_dir):
    """Rapor metni oluştur ve kaydet"""
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("Çıktı 3: Yapay Zeka Modellerinin Yanıt Hız Raporu")
    report_lines.append("="*80)
    report_lines.append("")
    
    # Model bilgileri
    report_lines.append(f"Model: {model_name}")
    if model_info:
        report_lines.append(f"GRU Units: {model_info.get('gru_units', 'N/A')}")
        report_lines.append(f"Batch Size: {model_info.get('batch_size', 'N/A')}")
        report_lines.append(f"Learning Rate: {model_info.get('learning_rate', 'N/A')}")
    report_lines.append("")
    
    # Özet
    report_lines.append("Özet:")
    report_lines.append("-" * 80)
    
    min_batch = results_df.loc[results_df['Batch Boyutu'] == 1, 'Performans (tahmin/sn)'].values[0]
    max_batch = results_df.loc[results_df['Batch Boyutu'] == 1000, 'Performans (tahmin/sn)'].values[0]
    
    report_lines.append(f"Küçük batch (1) performansı: {min_batch:.2f} tahmin/sn")
    report_lines.append(f"Büyük batch (1000) performansı: {max_batch:.2f} tahmin/sn")
    report_lines.append(f"Performans artışı: {max_batch/min_batch:.2f}x")
    report_lines.append("")
    
    # Detaylı sonuçlar
    report_lines.append("Detaylı Sonuçlar:")
    report_lines.append("-" * 80)
    for _, row in results_df.iterrows():
        report_lines.append(f"Batch {row['Batch Boyutu']:4d}: "
                          f"{row['Ortalama Süre (ms)']:6.2f} ms, "
                          f"{row['Performans (tahmin/sn)']:8.2f} tahmin/sn")
    report_lines.append("")
    
    # Yorumlar
    report_lines.append("Yorumlar:")
    report_lines.append("-" * 80)
    report_lines.append("1. Batch boyutu arttıkça model performansı önemli ölçüde artmaktadır.")
    report_lines.append("2. Büyük batch işlemlerinde sistem daha verimli çalışmaktadır.")
    report_lines.append("3. Gerçek zamanlı uygulamalar için küçük batch'ler, ")
    report_lines.append("   toplu işlemler için büyük batch'ler tercih edilmelidir.")
    report_lines.append("")
    
    report_text = "\n".join(report_lines)
    
    # Kaydet
    report_path = os.path.join(output_dir, f'{model_name}_speed_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"\nRapor kaydedildi: {report_path}")
    print("\n" + report_text)
    
    return report_path

def main():
    """Ana fonksiyon"""
    # Model ID
    model_id = '20251110_230328'
    
    # Yollar
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(script_dir, 'output'))
    model_dir = os.path.join(base_dir, f'model_{model_id}')
    model_path = os.path.join(model_dir, f'final_model_model_{model_id}.h5')
    
    # Çıktı dizini
    output_dir = model_dir
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*80)
    print("Model Hız Performans Ölçüm Scripti")
    print("="*80)
    print(f"Model ID: {model_id}")
    print(f"Model Path: {model_path}")
    print(f"Output Directory: {output_dir}")
    
    # Model parametrelerini yükle
    params_path = os.path.join(model_dir, 'chromosome_params.json')
    model_info = None
    if os.path.exists(params_path):
        with open(params_path, 'r') as f:
            model_info = json.load(f)
    
    # Model adını belirle
    if model_info and 'gru_units' in model_info:
        gru_units = model_info['gru_units']
        if gru_units == "[64, 32]":
            model_name = "Transfer Learning Model_20251011_230328"
        elif gru_units == "[128, 64]":
            model_name = "orta_model [128,64]"
        elif "256" in gru_units:
            model_name = "büyük_model [256,128,16]"
        else:
            model_name = f"model_{model_id}"
    else:
        model_name = f"model_{model_id}"
    
    # Model performansını ölç
    if not os.path.exists(model_path):
        print(f"\nHATA: Model dosyası bulunamadı: {model_path}")
        return
    
    results_df = measure_model_performance(model_path, model_name)
    
    if results_df is None:
        print("\nHATA: Performans ölçümü başarısız!")
        return
    
    # Sonuçları CSV olarak kaydet
    csv_path = os.path.join(output_dir, f'{model_name}_speed_results.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\nSonuçlar CSV olarak kaydedildi: {csv_path}")
    
    # Tablo oluştur
    create_performance_table(results_df, model_name, output_dir)
    
    # Grafik oluştur
    create_performance_plot(results_df, model_name, output_dir)
    
    # Rapor oluştur
    generate_report(results_df, model_name, model_info, output_dir)
    
    print("\n" + "="*80)
    print("Tüm işlemler tamamlandı!")
    print("="*80)

if __name__ == "__main__":
    main()

