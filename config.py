# ══════════════════════════════════════════════════════════════════════════════
#  config.py  —  Global tema, sabitler, sınıf renkleri (Endüstriyel Tema)
# ══════════════════════════════════════════════════════════════════════════════

# ── Gece Mavisi / Neon Tema (Midnight Teal) ──────────────────────────────────
C_BG0 = "#090B10"   # En alt katman koyu mavi/siyah
C_BG1 = "#111827"   # Paneller
C_BG2 = "#1F2937"   # Satır ve liste içi
C_BG3 = "#374151"   # Hover durumu
C_CYN = "#00F0FF"   # Ana Vurgu Rengi: Neon Turkuaz
C_GRN = "#00FFAA"   # Başarılı / Normal (Açık Yeşil)
C_RED = "#FF1A55"   # Kritik Alarm Rengi (Açık Kırmızı/Pembe)
C_YLW = "#FFD500"   # Sarı uyarı
C_ORG = "#FF7B00"   # Turuncu
C_PRP = "#B300FF"   # Segmentasyon için Mor
C_WHT = "#FFFFFF"   # Standart metin
C_DIM = "#8B949E"   # Pasif metin
C_BDR = "#1F2937"   # Kenar çizgileri

# ── Algılama Sabitleri ────────────────────────────────────────────────────────
RISK_M     = 6.0    # Kritik mesafe eşiği (metre) - biraz artırdık
BEV_R      = 60.0   # BEV görüntü yarıçapı (metre)
SYNTH_DENS = 750    # Sentetik nokta yoğunluğu (nokta/m³) - daha yoğun
RING_COUNT = 15     # LiDAR halka sayısı (varsayılan)
RING_MAX   = 60.0   # Maksimum halka mesafesi (metre)

# ── Font Tanımları (Modern) ───────────────────────────────────────────────────
FNT_TITLE = ("Segoe UI", 16, "bold")
FNT_HDR   = ("Segoe UI", 12, "bold")
FNT_MD    = ("Segoe UI", 11)
FNT_SM    = ("Segoe UI", 10)
FNT_XS    = ("Segoe UI",  9)

# ── Sınıf → BGR Rengi (OpenCV) (Tema uyumlu daha soft renkler) ────────────────
CLASS_BGR = {
    "Car":        ( 80, 180, 255),
    "Pedestrian": ( 80, 255, 150),
    "Cyclist":    ( 30, 150, 255),
    "Truck":      (255, 100, 200),
    "Van":        (200, 120, 255),
    "Tram":       ( 50, 200, 255),
    "Misc":       (180, 180, 180),
    "DontCare":   ( 80,  80,  80),
}

# ── Sınıf → Türkçe Görüntü Adı ───────────────────────────────────────────────
DISPLAY = {
    "Car":        "Otomobil",
    "Pedestrian": "Yaya",
    "Cyclist":    "Bisiklet",
    "Truck":      "Ağır Vasıta",
    "Van":        "Ticari Araç",
    "Tram":       "Raylı Sistem",
    "Misc":       "Belirsiz",
    "DontCare":   "Yok Sayılan",
}