# ══════════════════════════════════════════════════════════════════════════════
#  ai_engine.py  —  Yapay Zeka Karar Motoru
# ══════════════════════════════════════════════════════════════════════════════

import math
import random
from typing import Tuple

from config import DISPLAY
from data import KITTIObj


class AIEngine:
    """
    Seçili nesne için metin tabanlı otonom sürüş kararı üretir.
    Gerçek bir model değil; demo amaçlı şablon tabanlı sistem.
    """

    # ── Normal Durum Şablonları ───────────────────────────────────────────────
    _log_templates = {
        "Car": [
            ">> HEDEF KİLİDİ: Otomobil tespit edildi.\n"
            "   Tesis edilen takip mesafesi: {dist:.1f}m (Optimum: {safe:.1f}m)\n"
            "   SİSTEM: Otonom takip devrede.",

            ">> RADAR: Önde hareketli araç ({dist:.1f}m).\n"
            "   Tahmini Çarpışma Süresi (TTC) = {ttc:.1f}s\n"
            "   SİSTEM: Fren hidroliği %{brk:.0f} basınca hazırlandı.",

            ">> LİDAR: Şerit bütünlüğü korunuyor.\n"
            "   Yan sensörler: Temiz\n"
            "   SİSTEM: Sabit hızda otonom seyir.",
        ],
        "Pedestrian": [
            ">> UYARI: Yaya tespiti — {dist:.1f}m.\n"
            "   Risk Değerlendirmesi: Öncelik Yayada\n"
            "   SİSTEM: Motor devri düşürülüyor...",

            ">> UYARI: Hedef hareketli (Yaya, {dist:.1f}m).\n"
            "   Çakışma İhtimali: %{risk:.0f}\n"
            "   SİSTEM: Acil duruş prosedürü beklemede.",
        ],
        "Cyclist": [
            ">> HEDEF KİLİDİ: Bisikletli ({dist:.1f}m).\n"
            "   Geçiş yörüngesi hesaplanıyor...\n"
            "   SİSTEM: Yanal eksende {offset:.1f}m sapma uygulanacak.",

            ">> RADAR: İki tekerlekli hedef. Hız: ~{spd:.1f} km/h\n"
            "   Risk Değerlendirmesi: Yüksek\n"
            "   SİSTEM: Sollama iptal edildi, takipte kalın.",
        ],
        "Truck": [
            ">> LİDAR: Geniş hacimli araç / Ağır Vasıta ({dist:.1f}m).\n"
            "   Kör nokta taraması aktif.\n"
            "   SİSTEM: Sollama mesafesi yetersiz, hız sınırlandırıldı.",
        ],
        "default": [
            ">> SENSÖR: Nesne tespiti (Tip: {cls}, Mesafe: {dist:.1f}m)\n"
            "   Güven Skoru: Düşük. Veri toplanıyor.\n"
            "   SİSTEM: Temkinli sürüş modu devrede.",
        ],
    }

    # ── Kritik Durum Şablonları ───────────────────────────────────────────────
    _crit_templates = [
        "!!! ACİL MÜDAHALE !!!  Mesafe: {dist:.1f}m\n"
        "   SENSÖR: Çarpışma riski yüksek! TTC ≤ 1.2s\n"
        "   SİSTEM: Otonom acil frenleme başlatıldı.",

        "!!! KRİTİK YAKINLAŞMA !!!  Hedef: {cls} ({dist:.1f}m)\n"
        "   İHLAL: Asgari güvenlik mesafesi aşıldı.\n"
        "   SİSTEM: Manuel kontrole geçilmesi önerilir.",
    ]

    def analyze(self, obj: KITTIObj, frame_idx: int) -> Tuple[str, bool]:
        """
        Nesne için karar metni üretir.
        Döndürür: (mesaj_str, is_critical)
        """
        rnd    = random.Random(frame_idx * 31 + hash(obj.cls) % 97)
        params = dict(
            cls    = obj.label,
            dist   = obj.dist,
            safe   = obj.dist + 2.8,
            ttc    = max(0.5, obj.dist / max(0.1, 50 / 3.6)),
            brk    = rnd.uniform(15, 45),
            risk   = rnd.uniform(75, 99) if obj.critical else rnd.uniform(10, 70),
            offset = rnd.uniform(0.8, 1.6),
            spd    = rnd.uniform(8, 25),
        )
        if obj.critical:
            tmpl = rnd.choice(self._crit_templates)
            return tmpl.format(**params), True
        tmpl_list = self._log_templates.get(obj.cls, self._log_templates["default"])
        tmpl      = tmpl_list[frame_idx % len(tmpl_list)]
        return tmpl.format(**params), False

    def kinematic_line(self, obj: KITTIObj) -> str:
        """Nesnenin kinematik özetini tek satır olarak döndürür."""
        yaw_deg = math.degrees(obj.ry)
        status  = "KRİTİK" if obj.critical else "Normal"
        return (
            f"ID:{DISPLAY.get(obj.cls, obj.cls)}  ·  "
            f"Z={obj.z:.2f}m  ·  X={obj.x:.2f}m  ·  "
            f"Yaw={yaw_deg:.1f}°  ·  [{status}]"
        )