# ══════════════════════════════════════════════════════════════════════════════
#  dashboard.py  —  NeuroScan Perception Suite  (2-Sayfa: Setup → Analiz)
# ══════════════════════════════════════════════════════════════════════════════

import os
import sys
import numpy as np
import cv2
from PIL import Image
from tkinter import filedialog
from typing import Optional, List

import customtkinter as ctk

from config import (
    C_BG0, C_BG1, C_BG2, C_BG3, C_CYN, C_GRN, C_RED,
    C_YLW, C_DIM, C_BDR, C_ORG, C_PRP, C_WHT,
    FNT_HDR, FNT_MD, FNT_SM, FNT_XS, RING_COUNT,
)
from data import KITTIDataset, KITTIObj
from lidar import PseudoLiDAR
from rendering import BEVRenderer, CameraRenderer
from ai_engine import AIEngine

ctk.set_appearance_mode("light")           # Açık tema!
ctk.set_default_color_theme("blue")

# Projenin kök dizini (dashboard.py neredeyse orası)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Açık Tema Renkleri ────────────────────────────────────────────────────────
BG   = "#F0F4F8"   # Sayfa arka planı (açık gri-mavi)
CARD = "#FFFFFF"   # Kart arka planı
BDR  = "#CBD5E1"   # Kenarlık
TXT  = "#1E293B"   # Ana metin
DIM  = "#64748B"   # Pasif metin
ACC  = "#2563EB"   # Mavi vurgu (primary)
GRN  = "#16A34A"   # Yeşil
RED  = "#DC2626"   # Kırmızı
ORG  = "#EA580C"   # Turuncu
SEL  = "#DBEAFE"   # Seçili satır (açık mavi)
FONT = "Segoe UI"


class Dashboard(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("NeuroScan Perception Suite  v2.0")
        self.geometry("900x600")
        self.minsize(800, 500)
        self.configure(fg_color=BG)
        self.resizable(True, True)

        # ── State ─────────────────────────────────────────────────────────────
        self.dataset   : Optional[KITTIDataset] = None
        self.cur_idx   : int = 0
        self.objects   : List[KITTIObj] = []
        self.sel_id    : int = 0
        self.playing   : bool = False
        self._play_job = None
        self.cam_mode  : str = "normal"
        self._defer_job = None

        # ── Render Motorları ──────────────────────────────────────────────────
        self.cam_rndr = CameraRenderer()
        self.bev_rndr = BEVRenderer(W=560, H=440)
        self.ai_eng   = AIEngine()

        # ── İlk Sayfa: Setup ─────────────────────────────────────────────────
        self._current_page = None
        self._show_setup()

    # ══════════════════════════════════════════════════════════════════════════
    #  SAYFA 1 — SETUP (Dosya Seçimi)
    # ══════════════════════════════════════════════════════════════════════════

    def _show_setup(self):
        if self._current_page:
            self._current_page.destroy()

        self.geometry("720x520")
        self.resizable(False, False)

        page = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        page.pack(fill="both", expand=True)
        self._current_page = page

        # Başlık
        hdr = ctk.CTkFrame(page, fg_color=ACC, corner_radius=0, height=80)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(hdr, text="🧠  NeuroScan Perception Suite",
                     font=(FONT, 22, "bold"), text_color="#FFFFFF").pack(side="left", padx=28, pady=20)
        ctk.CTkLabel(hdr, text="v2.0", font=(FONT, 12), text_color="#BFDBFE").pack(side="right", padx=20)

        # İçerik kartı
        card = ctk.CTkFrame(page, fg_color=CARD, corner_radius=12,
                            border_width=1, border_color=BDR)
        card.pack(fill="both", expand=True, padx=40, pady=30)

        ctk.CTkLabel(card, text="Veri Seti Klasörlerini Seçin",
                     font=(FONT, 15, "bold"), text_color=TXT).pack(pady=(24, 4))
        ctk.CTkLabel(card, text="KITTI formatındaki image_2, label_2 ve calib klasörlerini seçin.",
                     font=(FONT, 11), text_color=DIM).pack(pady=(0, 18))

        # Dizin seçici satırları
        self.img_ent = self._setup_dir_row(card, "📷  Görüntüler  (image_2)")
        self.lbl_ent = self._setup_dir_row(card, "🏷️  Etiketler   (label_2)")
        self.cal_ent = self._setup_dir_row(card, "📐  Kalibrasyon (calib)  ")

        # Hata etiketi
        self.err_lbl = ctk.CTkLabel(card, text="", font=(FONT, 11), text_color=RED)
        self.err_lbl.pack(pady=(8, 0))

        # Başlat butonu
        ctk.CTkButton(
            card, text="▶  ANALİZİ BAŞLAT",
            fg_color=ACC, hover_color="#1D4ED8",
            text_color="#FFFFFF", font=(FONT, 13, "bold"),
            height=44, corner_radius=10,
            command=self._launch,
        ).pack(fill="x", padx=40, pady=(12, 28))

        # Otomatik yol doldurucu (KITTI klasörü varsa)
        self._autofill_paths()

    def _setup_dir_row(self, parent, label: str) -> ctk.CTkEntry:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=40, pady=5)
        ctk.CTkLabel(row, text=label, font=(FONT, 11), text_color=DIM, width=200, anchor="w").pack(side="left")
        e = ctk.CTkEntry(row, font=(FONT, 11), height=32,
                         fg_color="#F8FAFC", border_color=BDR,
                         text_color=TXT, corner_radius=6, placeholder_text="Klasör seçin...")
        e.pack(side="left", fill="x", expand=True, padx=(8, 4))
        ctk.CTkButton(row, text="…", width=36, height=32,
                      fg_color="#E2E8F0", hover_color=BDR,
                      text_color=DIM, font=(FONT, 13), corner_radius=6,
                      command=lambda en=e: self._browse(en)).pack(side="right")
        return e

    def _autofill_paths(self):
        base = os.path.join(BASE_DIR, "KITTI")
        # Windows'ta büyük/küçük harf duyarsız ama os.path.isdir için doğru isim olmalı
        # Gerçek klasör adları: IMAGE_2, LABEL_2, CALIB (büyük harf)
        candidates = [
            (self.img_ent, ["image_2", "IMAGE_2"]),
            (self.lbl_ent, ["label_2", "LABEL_2"]),
            (self.cal_ent, ["calib",   "CALIB"]),
        ]
        for ent, names in candidates:
            for name in names:
                p = os.path.join(base, name)
                if os.path.isdir(p):
                    ent.delete(0, "end")
                    ent.insert(0, p)
                    break

    @staticmethod
    def _browse(entry: ctk.CTkEntry):
        d = filedialog.askdirectory(title="Klasör Seç")
        if d:
            entry.delete(0, "end")
            entry.insert(0, d)

    def _launch(self):
        img = self.img_ent.get().strip()
        lbl = self.lbl_ent.get().strip()
        cal = self.cal_ent.get().strip()

        # Eğer boşsa, script yoluna göre KITTI klasörüne otomatik bak
        if not img:
            img = os.path.join(BASE_DIR, "KITTI", "image_2")
        if not lbl:
            lbl = os.path.join(BASE_DIR, "KITTI", "label_2")
        if not cal:
            cal = os.path.join(BASE_DIR, "KITTI", "calib")

        if not os.path.isdir(img):
            self.err_lbl.configure(text=f"⚠  Klasör bulunamadı: {img}")
            return
        if not os.path.isdir(lbl):
            self.err_lbl.configure(text=f"⚠  Klasör bulunamadı: {lbl}")
            return
        if not os.path.isdir(cal):
            self.err_lbl.configure(text=f"⚠  Klasör bulunamadı: {cal}")
            return

        try:
            self.dataset = KITTIDataset(img, lbl, cal)
            if len(self.dataset) == 0:
                self.err_lbl.configure(text="⚠  Klasörde hiç resim bulunamadı (.png/.jpg)")
                return
            self.cur_idx = 0
            self._show_dashboard()
        except Exception as exc:
            self.err_lbl.configure(text=f"⚠  {exc}")

    # ══════════════════════════════════════════════════════════════════════════
    #  SAYFA 2 — DASHBOARD (Analiz)
    # ══════════════════════════════════════════════════════════════════════════

    def _show_dashboard(self):
        if self._current_page:
            self._current_page.destroy()

        self.geometry("1500x900")
        self.minsize(1200, 700)
        self.resizable(True, True)

        page = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        page.pack(fill="both", expand=True)
        self._current_page = page

        # ── Header ────────────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(page, fg_color=ACC, corner_radius=0, height=52)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        ctk.CTkButton(hdr, text="← Geri", width=70, height=32,
                      fg_color="#1D4ED8", hover_color="#1E40AF",
                      text_color="#BFDBFE", font=(FONT, 11), corner_radius=6,
                      command=self._show_setup).pack(side="left", padx=14, pady=10)

        ctk.CTkLabel(hdr, text="🧠  NeuroScan  —  Analiz Paneli",
                     font=(FONT, 15, "bold"), text_color="#FFFFFF").pack(side="left", padx=10)

        self.status_lbl = ctk.CTkLabel(hdr, text="● Yüklendi",
                                       font=(FONT, 11), text_color="#BBF7D0")
        self.status_lbl.pack(side="right", padx=18)

        self.frame_lbl = ctk.CTkLabel(hdr, text="", font=(FONT, 11), text_color="#BFDBFE")
        self.frame_lbl.pack(side="right", padx=10)

        # ── Ana Grid ──────────────────────────────────────────────────────────
        body = ctk.CTkFrame(page, fg_color=BG, corner_radius=0)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        body.columnconfigure(0, weight=5)
        body.columnconfigure(1, weight=2, minsize=300)
        body.rowconfigure(0, weight=3)
        body.rowconfigure(1, weight=2)

        self._build_cam_panel(body)
        self._build_bev_panel(body)
        self._build_side_panel(body)

        self._refresh()
        self._pulse()

    # ── Sol Üst: Kamera ───────────────────────────────────────────────────────

    def _build_cam_panel(self, parent):
        f = self._card(parent, "📷  Kamera Görüntüsü")
        f.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 6))
        self.cam_lbl = ctk.CTkLabel(f, text="", fg_color="#0F172A", corner_radius=6)
        self.cam_lbl.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        f.bind("<Configure>", lambda e: self._deferred_refresh())

    # ── Sol Alt: BEV ──────────────────────────────────────────────────────────

    def _build_bev_panel(self, parent):
        f = self._card(parent, "📡  LiDAR Radar (Kuş Bakışı)")
        f.grid(row=1, column=0, sticky="nsew", padx=(0, 6), pady=0)
        self.bev_lbl = ctk.CTkLabel(f, text="", fg_color="#0F172A", corner_radius=6)
        self.bev_lbl.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    # ── Sağ: Kontrol + Analiz Paneli ─────────────────────────────────────────

    def _build_side_panel(self, parent):
        side = ctk.CTkFrame(parent, fg_color="transparent")
        side.grid(row=0, column=1, rowspan=2, sticky="nsew")

        # Navigasyon kartı
        nav_card = self._card(side, "⏯  Navigasyon")
        nav_card.pack(fill="x", pady=(0, 6))

        self.frame_nav_lbl = ctk.CTkLabel(nav_card, text="Frame — / —",
                                           font=(FONT, 12, "bold"), text_color=ACC)
        self.frame_nav_lbl.pack(pady=(4, 6))

        btns = ctk.CTkFrame(nav_card, fg_color="transparent")
        btns.pack(pady=(0, 8))
        for txt, fn, w in [("◀◀", self._p10, 46), ("◀", self._p1, 38),
                            ("▶", self._n1, 38), ("▶▶", self._n10, 46)]:
            ctk.CTkButton(btns, text=txt, width=w, height=34, corner_radius=6,
                          fg_color="#E2E8F0", hover_color=BDR,
                          text_color=TXT, font=(FONT, 13), command=fn).pack(side="left", padx=2)

        self.play_btn = ctk.CTkButton(nav_card, text="▶  Oynat", height=32,
                                       fg_color=ACC, hover_color="#1D4ED8",
                                       text_color="#FFF", font=(FONT, 11, "bold"),
                                       corner_radius=6, command=self._toggle_play)
        self.play_btn.pack(fill="x", padx=12, pady=(0, 10))

        # Görüntü modu kartı
        mode_card = self._card(side, "🎨  Görüntü Modu")
        mode_card.pack(fill="x", pady=(0, 6))

        mode_row = ctk.CTkFrame(mode_card, fg_color="transparent")
        mode_row.pack(pady=10, padx=10)

        self.heat_btn = ctk.CTkButton(mode_row, text="🌡 Termal",
                                       width=90, height=34, corner_radius=8,
                                       fg_color="#FEF3C7", hover_color="#FDE68A",
                                       text_color=ORG, font=(FONT, 11, "bold"),
                                       border_width=1, border_color="#FCD34D",
                                       command=lambda: self._set_mode("heatmap"))
        self.heat_btn.pack(side="left", padx=4)

        self.seg_btn = ctk.CTkButton(mode_row, text="🌒 Gece",
                                      width=90, height=34, corner_radius=8,
                                      fg_color="#DCFCE7", hover_color="#BBF7D0",
                                      text_color=GRN, font=(FONT, 11, "bold"),
                                      border_width=1, border_color="#86EFAC",
                                      command=lambda: self._set_mode("segmentation"))
        self.seg_btn.pack(side="left", padx=4)

        ctk.CTkButton(mode_row, text="☀ Normal",
                      width=90, height=34, corner_radius=8,
                      fg_color="#F1F5F9", hover_color="#E2E8F0",
                      text_color=DIM, font=(FONT, 11, "bold"),
                      border_width=1, border_color=BDR,
                      command=lambda: self._set_mode("normal")).pack(side="left", padx=4)

        # Nesne listesi kartı
        obj_card = self._card(side, "🎯  Tespit Edilen Nesneler")
        obj_card.pack(fill="both", expand=True, pady=(0, 6))

        self.obj_scroll = ctk.CTkScrollableFrame(
            obj_card, fg_color="transparent",
            scrollbar_fg_color="#E2E8F0", scrollbar_button_color=BDR)
        self.obj_scroll.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # AI analiz kartı
        ai_card = self._card(side, "🤖  Sensör Analizi")
        ai_card.pack(fill="x")

        self.kinematic_lbl = ctk.CTkLabel(ai_card, text="— nesne seçin —",
                                           font=(FONT, 10), text_color=DIM,
                                           anchor="w", wraplength=260)
        self.kinematic_lbl.pack(fill="x", padx=10, pady=(4, 2))

        self.ai_box = ctk.CTkTextbox(ai_card, height=100,
                                      fg_color="#F8FAFC", text_color=TXT,
                                      font=(FONT, 10), border_width=1,
                                      border_color=BDR, corner_radius=6,
                                      state="disabled", wrap="word")
        self.ai_box.pack(fill="x", padx=8, pady=(0, 10))

    # ── Yardımcılar ───────────────────────────────────────────────────────────

    def _card(self, parent, title: str) -> ctk.CTkFrame:
        f = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=10,
                         border_width=1, border_color=BDR)
        ctk.CTkLabel(f, text=title, font=(FONT, 12, "bold"),
                     text_color=TXT, anchor="w").pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkFrame(f, fg_color=BDR, height=1).pack(fill="x", padx=12)
        return f

    # ══════════════════════════════════════════════════════════════════════════
    #  VERİ GÜNCELLEME
    # ══════════════════════════════════════════════════════════════════════════

    def _refresh(self):
        if not self.dataset or not len(self.dataset):
            return
        self.cur_idx = max(0, min(self.cur_idx, len(self.dataset) - 1))
        img_bgr, objects, calib, fid = self.dataset.get(self.cur_idx)
        self.objects = [o for o in objects if o.cls != "DontCare"]

        self.frame_lbl.configure(text=f"Frame {self.cur_idx+1}/{len(self.dataset)}  ·  {fid}")
        self.frame_nav_lbl.configure(text=f"Frame: {self.cur_idx+1} / {len(self.dataset)}")

        if self.sel_id >= len(self.objects):
            self.sel_id = 0

        self._rebuild_table()
        self._update_ai()

        cloud = PseudoLiDAR.generate(self.objects)
        rings = PseudoLiDAR.lidar_rings(n_rings=RING_COUNT)

        cam_out = self.cam_rndr.render(
            img_bgr if img_bgr is not None else np.zeros((375, 1242, 3), np.uint8),
            self.objects, calib, sel=self.sel_id, mode=self.cam_mode)
        W_c = max(self.cam_lbl.winfo_width(), 100)
        H_c = max(self.cam_lbl.winfo_height(), 80)
        self._set_img(self.cam_lbl, cam_out, W_c, H_c)

        bev_out = self.bev_rndr.render(cloud, rings, self.objects, self.sel_id)
        W_b = max(self.bev_lbl.winfo_width(), 100)
        H_b = max(self.bev_lbl.winfo_height(), 80)
        self._set_img(self.bev_lbl, bev_out, W_b, H_b)

    def _rebuild_table(self):
        for w in self.obj_scroll.winfo_children():
            w.destroy()
        for idx, obj in enumerate(self.objects[:40]):
            is_sel  = (idx == self.sel_id)
            is_crit = obj.critical
            bg = SEL if is_sel else CARD
            row = ctk.CTkFrame(self.obj_scroll, fg_color=bg, corner_radius=6,
                               border_width=1, border_color=BDR if not is_sel else ACC,
                               height=32)
            row.pack(fill="x", pady=2, padx=2)
            row.pack_propagate(False)
            row.bind("<Button-1>", lambda e, i=idx: self._select(i))
            for txt, col, wid in [
                (f"#{idx:02d}", ACC, 32),
                (obj.label,     TXT, 90),
                (f"{obj.dist:.1f}m", DIM, 52),
                ("⚠ KRİTİK" if is_crit else "✓ Normal",
                 RED if is_crit else GRN, 72),
            ]:
                lbl = ctk.CTkLabel(row, text=txt, font=(FONT, 11),
                                   text_color=col, width=wid, anchor="w")
                lbl.pack(side="left", padx=4)
                lbl.bind("<Button-1>", lambda e, i=idx: self._select(i))

    def _update_ai(self):
        if not self.objects:
            return
        obj = self.objects[self.sel_id]
        msg, is_crit = self.ai_eng.analyze(obj, self.cur_idx)
        self.ai_box.configure(state="normal")
        self.ai_box.delete("1.0", "end")
        self.ai_box.insert("end", msg)
        self.ai_box.configure(state="disabled", text_color=RED if is_crit else TXT)
        self.kinematic_lbl.configure(text=self.ai_eng.kinematic_line(obj),
                                     text_color=RED if is_crit else DIM)

    def _select(self, idx: int):
        self.sel_id = idx
        self._refresh()

    @staticmethod
    def _set_img(label: ctk.CTkLabel, bgr: np.ndarray, max_w: int, max_h: int):
        rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        sc   = min(max_w / w, max_h / h, 1.0)
        nw, nh = max(1, int(w * sc)), max(1, int(h * sc))
        rgb  = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pil  = Image.fromarray(rgb)
        cim  = ctk.CTkImage(light_image=pil, dark_image=pil, size=(nw, nh))
        label.configure(image=cim, text="")
        label._cim = cim

    # ══════════════════════════════════════════════════════════════════════════
    #  NAVİGASYON
    # ══════════════════════════════════════════════════════════════════════════

    def _p1(self):
        if self.dataset: self.cur_idx = max(0, self.cur_idx - 1); self._refresh()

    def _n1(self):
        if self.dataset: self.cur_idx = min(self.cur_idx + 1, len(self.dataset) - 1); self._refresh()

    def _p10(self):
        if self.dataset: self.cur_idx = max(0, self.cur_idx - 10); self._refresh()

    def _n10(self):
        if self.dataset: self.cur_idx = min(self.cur_idx + 10, len(self.dataset) - 1); self._refresh()

    def _toggle_play(self):
        self.playing = not self.playing
        if self.playing:
            self.play_btn.configure(text="⏸  Durdur", fg_color=ORG, hover_color="#C2410C")
            self._play_loop()
        else:
            self.play_btn.configure(text="▶  Oynat", fg_color=ACC, hover_color="#1D4ED8")
            if self._play_job: self.after_cancel(self._play_job)

    def _play_loop(self):
        if not self.playing: return
        self._n1()
        if self.dataset and self.cur_idx < len(self.dataset) - 1:
            self._play_job = self.after(130, self._play_loop)
        else:
            self._toggle_play()

    # ══════════════════════════════════════════════════════════════════════════
    #  VISION MODU + ANİMASYON
    # ══════════════════════════════════════════════════════════════════════════

    def _set_mode(self, mode: str):
        self.cam_mode = mode
        self._refresh()

    def _deferred_refresh(self):
        if self._defer_job: self.after_cancel(self._defer_job)
        self._defer_job = self.after(80, self._refresh)

    def _pulse(self):
        if hasattr(self, "status_lbl"):
            colors = ["#BBF7D0", "#6EE7B7"]
            cur = self.status_lbl.cget("text_color")
            nxt = colors[1] if cur == colors[0] else colors[0]
            self.status_lbl.configure(text_color=nxt)
        self.after(900, self._pulse)