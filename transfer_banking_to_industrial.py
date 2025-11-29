"""
Bankacılık verileri ile eğitilmiş model ağırlıklarını kullanarak
Sanayi verileri üzerinde eğitime devam etmek için örnek script.

Kullanım:
    python transfer_banking_to_industrial.py
"""

from online_traning import transfer_from_banking_to_industrial

# Bankacılık verileri ile eğitilmiş model dosyasının yolu
# Bu yolu kendi modelinize göre güncelleyin
pretrained_model_path = 'output/model_20251029_172521/final_model_model_20251029_172521.h5'

# Transfer learning parametreleri
num_rounds = 4  # Kaç round eğitim yapılacağı

if __name__ == "__main__":
    print("=" * 60)
    print("Bankacılık → Sanayi Transfer Learning")
    print("=" * 60)
    print(f"Önceden eğitilmiş model: {pretrained_model_path}")
    print(f"Eğitim round sayısı: {num_rounds}")
    print("=" * 60)
    
    try:
        final_model_path = transfer_from_banking_to_industrial(
            pretrained_model_path=pretrained_model_path,
            num_rounds=num_rounds
        )
        
        print("\n" + "=" * 60)
        print("✅ Transfer learning başarıyla tamamlandı!")
        print(f"💾 Final model: {final_model_path}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Hata oluştu: {e}")
        import traceback
        traceback.print_exc()


