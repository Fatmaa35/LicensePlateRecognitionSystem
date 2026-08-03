# Araç Plaka Tanıma Paneli

YOLOv8 ve EasyOCR kullanan Streamlit tabanlı Türk plaka tanıma uygulaması. Video yüklenir, plaka bölgeleri algılanır, OCR ile okunur, tekrar eden kayıtlar filtrelenir ve tespit edilen plaka görselleri `plaka_fotograflari/` klasörüne kaydedilir.

## Yenilenen Yapı

- `app.py`: Streamlit arayüzü, kullanıcı ayarları, video işleme ekranı, son tespitler ve kayıt tablosu.
- `plate_pipeline.py`: YOLO tespiti, plaka kırpma, OCR önişleme varyantları, Türk plaka format düzeltmesi, çizim ve loglama yardımcıları.
- `tests/test_plate_pipeline.py`: OCR metninden plaka adayı çıkarma ve düzeltme kuralları için birim testleri.

## Başlıca İyileştirmeler

- Video analizi artık dosya yüklenince otomatik tekrar başlamaz; kullanıcı `Analizi başlat` düğmesiyle süreci kontrol eder.
- Arayüz daha dengeli iki kolonlu düzene, üst metriklere, sade ayarlara, son tespit kartlarına ve kayıt tablosuna ayrıldı.
- YOLO tarafında daha düşük varsayılan güven eşiği, ayarlanabilir `imgsz`, IoU, kare aralığı ve kırpma payı eklendi.
- OCR artık tek denemeye bağlı değil; renkli, kontrastlı, keskinleştirilmiş ve eşiklenmiş plaka varyantlarını deneyebilir.
- OCR parçalı okuma yaptığında `34`, `ABC`, `123` gibi gruplar birleştirilir.
- `O/0`, `I/1`, `S/5`, `Z/2`, `T/7` gibi karışıklıklar plakanın il kodu, harf grubu ve seri numarası konumuna göre düzeltilir.
- Model sınıflarında plaka sınıfı bulunursa yalnızca o sınıf OCR'a gönderilir; tek sınıflı özel modeller doğrudan plaka modeli kabul edilir.

## Kurulum

Python 3.8 veya daha yeni bir sürüm önerilir.

```bash
pip install -r requirements.txt
```

Varsayılan model yolu:

```text
runs/detect/train2/weights/best.pt
```

Farklı bir `.pt` modeli kullanmak için arayüzde `Model > Özel yol` seçilebilir.

## Çalıştırma

```bash
streamlit run app.py
```

## Video İçin Ayar Önerileri

Plaka kaçırılıyorsa:

- `Kare aralığı`: `1`
- `Analiz çözünürlüğü`: `1120` veya `1280`
- `YOLO güven eşiği`: `0.12 - 0.18`
- `Plaka kırpma payı`: `0.14 - 0.20`
- `OCR deneme sayısı`: `5`

İşlem yavaşsa:

- `Kare aralığı`: `3 - 4`
- `Analiz çözünürlüğü`: `640` veya `800`
- `OCR deneme sayısı`: `2 - 3`

## Test

```bash
python -m py_compile app.py plate_pipeline.py tests/test_plate_pipeline.py
python -m unittest tests.test_plate_pipeline
```

Windows'ta `python` komutu tanınmıyorsa Python kurulumu PATH'e eklenmelidir.
