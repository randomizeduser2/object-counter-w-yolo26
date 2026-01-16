import cv2
import numpy as np
from pathlib import Path
from ultralytics import solutions

# Video dosyasını yükle
video_yolu = Path("~/İndirilenler/koyunlar.mp4").expanduser()
assert video_yolu.exists(), f"Video dosyası bulunamadı: {video_yolu}"

video_yakalayici = cv2.VideoCapture(str(video_yolu))
assert video_yakalayici.isOpened(), f"Video dosyası açılamadı: {video_yolu}"

# Video özelliklerini al
genislik = int(video_yakalayici.get(cv2.CAP_PROP_FRAME_WIDTH))
yukseklik = int(video_yakalayici.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(video_yakalayici.get(cv2.CAP_PROP_FPS))

# Görüntüyü kırpma ayarları (kenarlardan %8 boşluk bırak)
kirpma_marjin_orani = 0.08
marjin_x = int(genislik * kirpma_marjin_orani)
marjin_y = int(yukseklik * kirpma_marjin_orani)
kirpma_x1, kirpma_y1 = marjin_x, marjin_y
kirpma_x2, kirpma_y2 = genislik - marjin_x, yukseklik - marjin_y
kirpilmis_genislik = kirpma_x2 - kirpma_x1
kirpilmis_yukseklik = kirpma_y2 - kirpma_y1

# Merkezde 400x400 boyutunda sayım bölgesi oluştur
bolge_boyutu = 400
merkez_x = kirpilmis_genislik // 2
merkez_y = kirpilmis_yukseklik // 2
bolge_x1 = merkez_x - bolge_boyutu // 2
bolge_y1 = merkez_y - bolge_boyutu // 2
bolge_x2 = bolge_x1 + bolge_boyutu
bolge_y2 = bolge_y1 + bolge_boyutu

sayim_bolgesi = [
    (bolge_x1, bolge_y1),
    (bolge_x2, bolge_y1),
    (bolge_x2, bolge_y2),
    (bolge_x1, bolge_y2)
]

# Video yazıcıyı başlat
video_yazici = cv2.VideoWriter(
    "koyun_sayim_cikti.avi",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (kirpilmis_genislik, kirpilmis_yukseklik)
)

# Nesne sayıcıyı başlat
sayici = solutions.ObjectCounter(
    show=True,
    model="yolo26n.pt",
    region=sayim_bolgesi,
    classes=[18]  # COCO veri setinde koyun sınıfı
)


# Video işleme döngüsü
while video_yakalayici.isOpened():
    basarili, kare = video_yakalayici.read()
    
    if not basarili:
        print("Video işleme tamamlandı.")
        break
    
    # Kareyi kırp
    kare = kare[kirpma_y1:kirpma_y2, kirpma_x1:kirpma_x2]
    kare = np.ascontiguousarray(kare)
    
    # Nesne sayımı yap
    sonuclar = sayici(kare)
    
    # Toplam sayıyı al
    toplam_sayi = getattr(sayici, "total_count", None)
    if toplam_sayi is None:
        giren = getattr(sayici, "in_count", 0)
        cikan = getattr(sayici, "out_count", 0)
        toplam_sayi = giren + cikan
    
    # Sayıyı merkezde göster
    etiket = f"Koyun Sayısı: {toplam_sayi}"
    cizilmis_kare = sonuclar.plot_im
    
    # Yazı özelliklerini ayarla
    yazi_tipi = cv2.FONT_HERSHEY_SIMPLEX
    yazi_olcegi = 1.0
    yazi_kalinligi = 2
    
    # Yazı boyutunu hesapla
    (yazi_genisligi, yazi_yuksekligi), taban_cizgisi = cv2.getTextSize(
        etiket, yazi_tipi, yazi_olcegi, yazi_kalinligi
    )
    
    # Yazının konumunu belirle (ekranın üst ortasında)
    yazi_x = max(10, (kirpilmis_genislik - yazi_genisligi) // 2)
    yazi_y = max(yazi_yuksekligi + 10, 40)
    
    # Arka plan dikdörtgeni çiz
    cv2.rectangle(
        cizilmis_kare,
        (yazi_x - 10, yazi_y - yazi_yuksekligi - 10),
        (yazi_x + yazi_genisligi + 10, yazi_y + taban_cizgisi + 10),
        (0, 0, 0),
        -1
    )
    
    # Yazıyı çiz
    cv2.putText(
        cizilmis_kare,
        etiket,
        (yazi_x, yazi_y),
        yazi_tipi,
        yazi_olcegi,
        (255, 255, 255),
        yazi_kalinligi,
        cv2.LINE_AA
    )
    
    # İşlenmiş kareyi kaydet
    video_yazici.write(cizilmis_kare)

# Kaynakları temizle
video_yakalayici.release()
video_yazici.release()
cv2.destroyAllWindows()
