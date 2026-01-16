# Koyun Sayım Sistemi 🐑

YOLO tabanlı basit bir koyun sayım uygulaması. Video içerisindeki koyunları tespit eder ve sayar.

## Özellikler

- Video'dan koyun tespiti ve sayımı
- Otomatik görüntü kırpma
- Merkezi sayım bölgesi
- Gerçek zamanlı görselleştirme
- İşlenmiş video çıktısı

## Gereksinimler
```bash
pip install opencv-python numpy ultralytics
```

## Kullanım
```python
python koyun_sayim.py
```

Video yolu: `~/İndirilenler/koyunlar.mp4`  
Çıktı: `koyun_sayim_cikti.avi`

## Ayarlar

- **Model**: YOLO26n
- **Sayım Bölgesi**: 400x400 piksel (merkez)
- **Kırpma Marjini**: %8
- **Tespit Sınıfı**: Koyun (COCO #18)

## Çıktı

Program videoyu işleyerek her karedeki koyun sayısını tespit eder ve ekranda gösterir.
