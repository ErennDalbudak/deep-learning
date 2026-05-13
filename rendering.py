# ══════════════════════════════════════════════════════════════════════════════
#  rendering.py  —  3D Bounding Box + BEV + Kamera görüntü üreticileri
# ══════════════════════════════════════════════════════════════════════════════

import math
import numpy as np
import cv2
from typing import List

from config import CLASS_BGR, BEV_R
from data import KITTIObj, KITTICalib


# ══════════════════════════════════════════════════════════════════════════════
#  3D BOUNDING BOX  ──  Köşe hesabı + kenar çizimi
# ══════════════════════════════════════════════════════════════════════════════

# Kutu kenar indeksleri (alt taban → üst taban → dikeyler)
EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),   # alt taban
    (4, 5), (5, 6), (6, 7), (7, 4),   # üst taban
    (0, 4), (1, 5), (2, 6), (3, 7),   # dikeyler
]
# Ön yüz kenarları (beyaz çizilir)
FRONT = {(0, 1), (0, 4), (1, 5), (4, 5)}


def box_corners_cam(obj: KITTIObj) -> np.ndarray:
    """Nesnenin 8 köşesini kamera koordinatında döndürür (8, 3)."""
    hl, hw = obj.l / 2, obj.w / 2
    xs = np.array([ hl,  hl, -hl, -hl,  hl,  hl, -hl, -hl])
    ys = np.array([-obj.h] * 4 + [0] * 4)
    zs = np.array([ hw, -hw, -hw,  hw,  hw, -hw, -hw,  hw])
    c, s = math.cos(obj.ry), math.sin(obj.ry)
    rx   =  c * xs + s * zs + obj.x
    rz   = -s * xs + c * zs + obj.z
    return np.stack([rx, ys + obj.y, rz], axis=1)


def draw_box3d(img: np.ndarray, uv: np.ndarray,
               valid: np.ndarray, color: tuple,
               highlight: bool = False) -> None:
    """Projekte edilmiş köşeleri kullanarak 3D kutu çizer."""
    t_edge  = 4 if highlight else 3
    t_front = 5 if highlight else 4

    def pt(i):
        return (int(uv[i, 0]), int(uv[i, 1]))

    for i, j in EDGES:
        if not (valid[i] and valid[j]):
            continue
        pair     = (min(i, j), max(i, j))
        is_front = pair in {(min(a, b), max(a, b)) for a, b in FRONT}
        cv2.line(
            img, pt(i), pt(j),
            (255, 255, 255) if is_front else color,
            t_front if is_front else t_edge,
            cv2.LINE_AA,
        )

    if highlight:
        for i, j in EDGES:
            if not (valid[i] and valid[j]):
                continue
            overlay = img.copy()
            cv2.line(overlay, pt(i), pt(j), (0, 240, 255), 8, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)


def draw_label_3d(img: np.ndarray, obj: KITTIObj,
                  uv: np.ndarray, valid: np.ndarray,
                  highlight: bool = False) -> None:
    """3D kutunun üstüne sınıf + mesafe etiketi çizer."""
    vc = uv[valid]
    if len(vc) == 0:
        return
    mx   = int(vc[:, 0].mean())
    ty   = max(int(vc[:, 1].min()) - 10, 16)
    text = f"{obj.cls}  {obj.dist:.1f}m"
    font = cv2.FONT_HERSHEY_DUPLEX
    sc   = 0.62 if highlight else 0.55
    (tw, th), bl = cv2.getTextSize(text, font, sc, 1)
    x0, y0 = mx - tw // 2 - 5, ty - th - bl - 2
    x1, y1 = mx + tw // 2 + 5, ty + bl + 1
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x1, y1), (25, 25, 25), -1)
    cv2.rectangle(ov, (x0, y0), (x1, y1), (100, 100, 100), 1)
    cv2.addWeighted(ov, 0.85, img, 0.15, 0, img)
    color = CLASS_BGR.get(obj.cls, (200, 200, 200))
    if highlight:
        color = (0, 240, 255)
    cv2.putText(img, text, (mx - tw // 2, ty), font, sc, color, 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
#  BEV RENDERER  ──  Kuş Bakışı Görünüm
# ══════════════════════════════════════════════════════════════════════════════

class BEVRenderer:
    def __init__(self, W: int = 560, H: int = 460, r: float = BEV_R):
        self.W, self.H, self.R = W, H, r
        self.sx = W / (2 * r)
        self.sz = H / r

    def _px(self, x, z):
        """Kamera koordinatını piksel konumuna çevirir."""
        return (
            (self.W // 2 + np.asarray(x) * self.sx).astype(np.int32),
            (self.H     - np.asarray(z) * self.sz).astype(np.int32),
        )

    def render(self, cloud: np.ndarray, rings: np.ndarray,
               objects: List[KITTIObj], sel: int = -1) -> np.ndarray:
        img = np.zeros((self.H, self.W, 3), np.uint8)

        # ── Radar Izgarası (Dairesel) ─────────────────────────────────────────
        cx, cy = self.W // 2, self.H
        for d in range(15, int(self.R) + 1, 15):
            r_px = int(d * self.sz)
            cv2.circle(img, (cx, cy), r_px, (30, 30, 35), 1)
            cv2.putText(img, f"{d}m", (cx + r_px - 25, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (70, 70, 80), 1)
        cv2.line(img, (cx, 0), (cx, self.H), (30, 30, 35), 1)

        # ── LiDAR halkaları (beyaz tonları) ──────────────────────────────
        if rings is not None and len(rings):
            mask = (
                (rings[:, 2] > 0.3) &
                (rings[:, 2] < self.R) &
                (np.abs(rings[:, 0]) < self.R)
            )
            rx, rz = rings[mask, 0], rings[mask, 2]
            px, py = self._px(rx, rz)
            v      = (px >= 0) & (px < self.W) & (py >= 0) & (py < self.H)
            intens = np.clip((rings[mask][v, 3] * 200).astype(np.uint8), 25, 200)
            img[py[v], px[v]] = np.stack([intens, intens, intens], axis=1)

        # ── Yoğun nesne nokta bulutu (mavi tonları) ──────────────────────
        if cloud is not None and len(cloud):
            mask = (
                (cloud[:, 2] > 0.2) &
                (cloud[:, 2] < self.R) &
                (np.abs(cloud[:, 0]) < self.R)
            )
            cx, cz = cloud[mask, 0], cloud[mask, 2]
            px, py = self._px(cx, cz)
            v      = (px >= 0) & (px < self.W) & (py >= 0) & (py < self.H)
            intens = np.clip((cloud[mask][v, 3] * 255).astype(np.uint8), 60, 255)
            col    = np.stack([intens // 4, intens // 2, intens], axis=1)
            img[py[v], px[v]] = col

        # ── Nesne kutuları + yaw okları ───────────────────────────────────
        for idx, obj in enumerate(objects):
            if obj.cls == "DontCare":
                continue
            color   = CLASS_BGR.get(obj.cls, (180, 180, 180))
            cx_px   = int(self.W // 2 + obj.x * self.sx)
            cz_px   = int(self.H     - obj.z * self.sz)
            hl, hw  = obj.l * self.sx / 2, obj.w * self.sx / 2
            c, s    = math.cos(-obj.ry), math.sin(-obj.ry)
            corners = []
            for sx2, sz2 in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                lx, lz = sx2 * hl, sz2 * hw
                corners.append((
                    int(cx_px + c * lx + s * lz),
                    int(cz_px - (-s * lx + c * lz)),
                ))
            pts     = np.array(corners, np.int32)
            thk     = 3 if idx == sel else 1
            box_col = (0, 40, 255) if obj.critical else color

            if idx == sel:
                ov = img.copy()
                cv2.fillPoly(ov, [pts], (0, 30, 60))
                cv2.addWeighted(ov, 0.35, img, 0.65, 0, img)
            cv2.polylines(img, [pts], True, box_col, thk, cv2.LINE_AA)

            # Yaw oku
            al  = max(int(hl * 1.8), 18)
            tip = (
                int(cx_px + math.sin(obj.ry) * al),
                int(cz_px - math.cos(obj.ry) * al),
            )
            oc = (0, 60, 255) if obj.critical else (0, 220, 255)
            cv2.arrowedLine(img, (cx_px, cz_px), tip, oc, 2,
                            cv2.LINE_AA, tipLength=0.42)
            if idx == sel:
                cv2.arrowedLine(img, (cx_px, cz_px), tip, (0, 255, 255),
                                3, cv2.LINE_AA, tipLength=0.45)

            # Yaya ise LiDAR üzerinde ekstra belirgin bir daire ile işaretle
            if obj.cls == "Pedestrian":
                cv2.circle(img, (cx_px, cz_px), 5, (0, 255, 255), -1)
                cv2.circle(img, (cx_px, cz_px), 8, (0, 150, 255), 1)

            cv2.putText(img, f"#{idx} {obj.dist:.0f}m",
                        (cx_px + 4, cz_px - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                        (180, 180, 180), 1, cv2.LINE_AA)

        # ── Ego araç simgesi (Endüstriyel Stil) ───────────────────────────────
        cx, cy = self.W // 2, self.H - 5
        rect = np.array([
            [cx - 8, cy],
            [cx + 8, cy],
            [cx + 8, cy - 24],
            [cx,     cy - 30],
            [cx - 8, cy - 24],
        ], np.int32)
        cv2.fillPoly(img, [rect], (0, 150, 255))
        cv2.putText(img, "SYS", (cx - 10, cy - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 150, 255), 1)
        return img


# ══════════════════════════════════════════════════════════════════════════════
#  CAMERA RENDERER  ──  3D BBox Projeksiyonu + Vision Efektleri
# ══════════════════════════════════════════════════════════════════════════════

class CameraRenderer:
    def render(self, img_bgr: np.ndarray,
               objects: List[KITTIObj],
               calib: KITTICalib,
               sel: int = -1,
               mode: str = "normal") -> np.ndarray:
        out = img_bgr.copy()

        # Isı haritası (Güvenilir ve çok daha şık olan TURBO renk haritası)
        if mode == "heatmap":
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            heat = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
            out  = cv2.addWeighted(heat, 0.8, out, 0.2, 0)
        elif mode == "segmentation":
            # Gelişmiş Taktiksel Gece Görüşü (Night Vision) Efekti
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray) # Kontrastı artır
            
            # Sadece yeşil kanala aktar
            nv = np.zeros_like(out)
            nv[:,:,1] = gray 
            
            # Gerçekçi TV kumlanması (noise) ekle
            noise = np.random.randint(0, 40, nv.shape, dtype='uint8')
            out = cv2.addWeighted(nv, 0.85, noise, 0.15, 0)

        for idx, obj in enumerate(objects):
            if obj.cls == "DontCare":
                continue
            highlight = (idx == sel)

            # Her nesneye farklı canlı renk (BGR paleti)
            color_palette = [
                (235, 85,  85),
                (85,  235, 235),
                (235, 85,  235),
                (85,  235, 85),
                (235, 165, 85),
                (85,  85,  235),
                (165, 85,  235),
                (85,  165, 235),
            ]
            color = color_palette[idx % len(color_palette)]
            if obj.critical:
                color = (0, 0, 230)

            # 3D Tel Kafes
            if calib:
                corners = box_corners_cam(obj)
                uv, valid = calib.project(corners)
                if valid.sum() >= 2:
                    draw_box3d(out, uv, valid, color, highlight)

            # 2D Label Kutusu (YOLO tarzı)
            x1, y1, x2, y2 = [int(v) for v in obj.bbox2d]
            h_img, w_img   = out.shape[:2]
            x1 = max(0, min(x1, w_img - 1))
            x2 = max(0, min(x2, w_img - 1))
            y1 = max(0, min(y1, h_img - 1))
            y2 = max(0, min(y2, h_img - 1))

            if x2 > x1 and y2 > y1:
                box_col   = (255, 255, 255) if highlight else color
                thickness = 3 if highlight else 2
                cv2.rectangle(out, (x1, y1), (x2, y2), box_col, thickness, cv2.LINE_AA)

                lbl = f"{obj.label}  {obj.dist:.0f}m"
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                tag_y = y1 - th - 8 if y1 - th - 8 >= 0 else y2 + 4
                cv2.rectangle(out, (x1, tag_y), (x1 + tw + 8, tag_y + th + 6), box_col, -1)
                cv2.putText(out, lbl, (x1 + 4, tag_y + th + 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)

        return out

    @staticmethod
    def _segment_road(img: np.ndarray) -> np.ndarray:
        """Gri yol piksellerini mor renk katmanıyla vurgular."""
        hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array([0,   0,  60]),
            np.array([180, 50, 180]),
        )
        H, W      = img.shape[:2]
        road_mask = np.zeros((H, W), np.uint8)
        road_mask[H // 3:, :] = mask[H // 3:, :]
        road_mask = cv2.morphologyEx(
            road_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
        )
        out          = img.copy()
        purple_layer = np.zeros_like(img)
        purple_layer[:] = (180, 0, 180)
        out[road_mask > 0] = cv2.addWeighted(
            img, 0.35, purple_layer, 0.65, 0
        )[road_mask > 0]
        return out