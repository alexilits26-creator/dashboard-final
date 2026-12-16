"""
Hotel CRM Dashboard — Prediksi Pembatalan Reservasi & Segmentasi Tamu
Final Project Data Mining dan Visualisasi 2026  ·  Tema: Obsidian & Champagne Gold

Jalankan:  streamlit run app.py
Membutuhkan artefak hasil notebook Hotel_CRM_Analysis.ipynb:
  models/cancel_model.joblib, models/cluster_model.joblib, models/metadata.json,
  data/dashboard_data.csv, data/sample_upcoming_bookings.csv
Opsional: assets/hero_hotel.svg (ilustrasi skyline hotel untuk header halaman)
"""
import base64
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

BASE = Path(__file__).parent
st.set_page_config(page_title="Hotel CRM · Obsidian", page_icon="🏨", layout="wide")

# ============================================================================
# Palet obsidian & champagne gold
# ============================================================================
BG, PANEL, INK, STEEL, GRID = "#08090B", "#121419", "#E8EBF0", "#8F96A3", "#232730"
GOLD, GOLD_HI, GOLD_LO = "#D4AF6A", "#F3DDA6", "#8A7140"
TEAL, CORAL, SKY, ROSE, AMBER = "#3AD2B8", "#E8736C", "#6EA8FE", "#E06C94", "#F08A4B"
C_CANCEL, C_OK = CORAL, TEAL
STATUS_COLORS = {"Canceled": C_CANCEL, "Not_Canceled": C_OK}
RISK_COLORS = {"Rendah": TEAL, "Sedang": GOLD, "Tinggi": CORAL}
PERSONA = {
    "Last-Minute & Corporate": dict(warna=TEAL, tier="EXPRESS CHECK-IN", kamar="ROOM 0712"),
    "Engaged Planner": dict(warna=SKY, tier="SIGNATURE GUEST", kamar="ROOM 1408"),
    "Premium Family": dict(warna=ROSE, tier="FAMILY SUITE", kamar="SUITE 2201"),
    "Uncommitted Early Booker": dict(warna=AMBER, tier="FLEXIBLE HOLD", kamar="ROOM 0930"),
}
PERSONA_COLORS = {k: v["warna"] for k, v in PERSONA.items()}
DIVERGING = [[0, SKY], [0.5, "#1A1D24"], [1, CORAL]]
SCALE_GOLD = [[0, "#16181E"], [1, GOLD]]
SCALE_HEAT = [[0, "#2A2620"], [0.5, GOLD], [1, CORAL]]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
LEAD_ORDER = ["0-7 hari", "8-30 hari", "31-90 hari", "91-180 hari", ">180 hari"]
RAW_COLUMNS = [
    "no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights", "type_of_meal_plan",
    "required_car_parking_space", "room_type_reserved", "lead_time", "arrival_year", "arrival_month",
    "arrival_date", "market_segment_type", "repeated_guest", "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled", "avg_price_per_room", "no_of_special_requests",
]
FEATURE_LABELS = {
    "lead_time": "Lead time (hari sebelum kedatangan)", "avg_price_per_room": "Harga kamar per malam",
    "no_of_special_requests": "Jumlah special request", "market_segment_type": "Market segment",
    "arrival_month": "Bulan kedatangan", "arrival_date": "Tanggal kedatangan", "arrival_weekday": "Hari kedatangan",
    "total_nights": "Total malam", "total_guests": "Total tamu", "no_of_week_nights": "Malam hari kerja",
    "no_of_weekend_nights": "Malam akhir pekan", "weekend_ratio": "Porsi malam akhir pekan",
    "no_of_adults": "Jumlah dewasa", "no_of_children": "Jumlah anak", "repeated_guest": "Tamu berulang",
    "no_of_previous_cancellations": "Riwayat pembatalan",
    "no_of_previous_bookings_not_canceled": "Riwayat menginap (tidak batal)",
    "required_car_parking_space": "Butuh parkir", "type_of_meal_plan": "Paket makan", "room_type_reserved": "Tipe kamar",
}
ACTIONS = {
    "Tinggi": ["Minta deposit atau tawarkan tarif non-refundable dengan diskon kecil",
               "Kirim email/WA konfirmasi pada H-14 dan H-3", "Masukkan ke perhitungan kuota overbooking"],
    "Sedang": ["Kirim pengingat kedatangan dan tawarkan add-on (sarapan, transfer bandara)",
               "Ajak tamu mengisi preferensi kamar / special request", "Pantau jika ada perubahan tanggal"],
    "Rendah": ["Kirim email sambutan dan ucapan terima kasih", "Tawarkan pendaftaran program loyalitas",
               "Tawarkan upgrade berbayar saat check-in"],
}


def ribuan(n):
    return f"{int(n):,}".replace(",", ".")


def pct(x, d=1):
    return f"{x*100:.{d}f}%".replace(".", ",")


def fmt_eur(x):
    return "€" + ribuan(round(x))


def fmt_k(x):
    if abs(x) >= 1e6:
        return f"€{x/1e6:.2f} jt".replace(".", ",")
    if abs(x) >= 1e3:
        return f"€{x/1e3:.1f} rb".replace(".", ",")
    return f"€{x:.0f}"


# ============================================================================
# Plotly: transparan, font Manrope
# ============================================================================
_axis = dict(gridcolor=GRID, zerolinecolor="#3A404D", linecolor="#2A2F3A", automargin=True,
             tickfont=dict(color="#A3AAB8"), title_font=dict(color="#A3AAB8"))
pio.templates["obsidian"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Manrope, sans-serif", color=INK, size=12),
    title=dict(font=dict(size=15, color="#F3F5F8"), x=0.01, xanchor="left"),
    xaxis=_axis, yaxis=_axis, colorway=[GOLD, TEAL, CORAL, SKY, ROSE, AMBER],
    legend=dict(bgcolor="rgba(0,0,0,0)", title_text=""),
    hoverlabel=dict(bgcolor="#151820", bordercolor=GOLD, font=dict(color="#F2F4F8")),
    polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(gridcolor=GRID, linecolor=GRID),
               angularaxis=dict(gridcolor=GRID, linecolor="#3A404D")),
    margin=dict(l=60, r=25, t=55, b=50),
))
pio.templates.default = "plotly_dark+obsidian"


def chart(fig, height=400):
    fig.update_layout(height=height, legend_title_text="")
    st.plotly_chart(fig, theme=None, config={"displaylogo": False, "displayModeBar": False})


# ============================================================================
# File & data
# ============================================================================
REQUIRED_FILES = {
    "cancel_model.joblib": "models", "cluster_model.joblib": "models", "metadata.json": "models",
    "dashboard_data.csv": "data", "sample_upcoming_bookings.csv": "data",
}


def find_file(name: str, folder: str = "") -> Path | None:
    """Cari file di folder seharusnya, di folder app.py, lalu di seluruh subfolder repo."""
    for p in (BASE / (folder or REQUIRED_FILES.get(name, "")) / name, BASE / name):
        if p.is_file():
            return p
    return next((p for p in BASE.rglob(name) if p.is_file()), None)


@st.cache_data
def skyline_uri() -> str:
    for name, mime in [("hero.jpg", "image/jpeg"), ("hero.png", "image/png"), ("hero_hotel.svg", "image/svg+xml")]:
        p = find_file(name, "assets")
        if p:
            return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    return ""


# ============================================================================
# CSS global
# ============================================================================
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&family=JetBrains+Mono:wght@500;700&family=Cormorant+Garamond:ital,wght@0,600;1,600&display=swap');
.stApp{background:radial-gradient(circle at 18% 0%,#1D1A14 0%,#121419 34%,#08090B 100%);color:__INK__;}
.stApp,.stMarkdown p,.stMarkdown li,h1,h2,h3,h4,label,button,input,textarea{font-family:'Manrope',sans-serif;}
header[data-testid="stHeader"]{background:rgba(8,9,11,.86);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  border-bottom:1px solid rgba(212,175,106,.28);}
.block-container{max-width:1360px;padding-top:4.2rem;padding-bottom:4rem;animation:masuk .6s ease-out;}
h1,h2,h3{color:#F3F5F8;} h2,h3{letter-spacing:-.02em;font-weight:800;}

/* ---------- navigasi atas (st.navigation) ---------- */
header [data-testid="stTopNavLink"]{border-radius:999px!important;
  transition:transform .2s cubic-bezier(.22,1,.36,1),background .2s!important;}
header [data-testid="stTopNavLink"]:hover{transform:scale(1.08);background:rgba(212,175,106,.12)!important;}
header [data-testid="stTopNavLink"][aria-current="page"]{background:linear-gradient(135deg,__GOLD_HI__,__GOLD__)!important;}
header [data-testid="stTopNavLink"][aria-current="page"] *{color:#0B0C10!important;font-weight:800!important;}

/* ---------- running text / ticker ---------- */
.ticker{position:relative;overflow:hidden;border:1px solid rgba(212,175,106,.30);border-radius:999px;margin:0 0 22px;
  background:linear-gradient(90deg,#0B0C10,#15130F 50%,#0B0C10);}
.ticker .track{display:inline-flex;white-space:nowrap;animation:jalan 60s linear infinite;padding:10px 0;}
.ticker:hover .track{animation-play-state:paused;}
.ticker span{font:700 .74rem/1 'JetBrains Mono',monospace;letter-spacing:.14em;color:#C9CED8;padding:0 26px;}
.ticker span b{color:__GOLD_HI__;font-weight:700;}
.ticker span i{font-style:normal;color:__GOLD__;margin-right:10px;}
.ticker span.up b{color:__TEAL__;} .ticker span.dn b{color:__CORAL__;}
.ticker .live{position:absolute;left:0;top:0;bottom:0;z-index:2;display:flex;align-items:center;gap:8px;padding:0 26px 0 16px;
  background:linear-gradient(90deg,#0B0C10 80%,transparent);font:800 .68rem/1 'Manrope',sans-serif;letter-spacing:.22em;color:__GOLD__;}
.ticker .live:before{content:"";width:8px;height:8px;border-radius:50%;background:__CORAL__;box-shadow:0 0 10px __CORAL__;animation:kedip 1.4s infinite;}
.ticker:after{content:"";position:absolute;right:0;top:0;bottom:0;width:70px;background:linear-gradient(270deg,#0B0C10,transparent);}

/* ---------- header halaman ---------- */
.kepala{position:relative;overflow:hidden;border:1px solid rgba(212,175,106,.30);border-radius:26px;padding:30px 34px 26px;
  margin-bottom:22px;background:linear-gradient(125deg,#07080B 0%,#16140F 26%,#0B0D11 48%,#221F18 70%,#0A0C10 100%);
  background-size:260% 260%;animation:logam 14s ease-in-out infinite alternate;
  box-shadow:inset 0 1px 0 rgba(243,221,166,.18),0 22px 48px rgba(0,0,0,.55);}
.kepala .sky{position:absolute;right:0;top:0;bottom:0;width:58%;background:__SKY__ right bottom/cover no-repeat;
  opacity:.6;-webkit-mask-image:linear-gradient(90deg,transparent,#000 55%);mask-image:linear-gradient(90deg,transparent,#000 55%);
  filter:saturate(.7) sepia(.3);}
.kepala .isi{position:relative;max-width:720px;}
.kicker{color:__STEEL__;letter-spacing:.24em;font-size:.72rem;font-weight:700;text-transform:uppercase;}
.kepala h1{font-size:clamp(28px,3.4vw,46px);line-height:1.1;letter-spacing:-.03em;font-weight:800;margin:10px 0 8px;padding:0;}
.kilau{background:linear-gradient(100deg,#8A7140 10%,#FFF4D6 34%,#C9A45E 52%,#F7E7BE 72%,#8A7140 92%);background-size:250% 100%;
  -webkit-background-clip:text;background-clip:text;color:transparent;animation:kilau 7s linear infinite;}
.serif{font-family:'Cormorant Garamond',serif;font-style:italic;font-weight:600;letter-spacing:0;color:#F1E6CF;}
.kepala p{color:#A3AAB8;font-size:.95rem;line-height:1.65;margin:0;}
.lencana{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px;}
.lencana span{font-size:.72rem;font-weight:700;letter-spacing:.08em;padding:6px 12px;border-radius:999px;color:#D9DDE5;
  border:1px solid rgba(212,175,106,.30);background:rgba(18,20,25,.7);transition:transform .2s cubic-bezier(.22,1,.36,1),border-color .2s;}
.lencana span:hover{transform:scale(1.08);border-color:__GOLD__;}
.lencana span.ok{color:#8EEBDC;border-color:rgba(58,210,184,.4);} .lencana span.no{color:#F5A9A4;border-color:rgba(232,115,108,.4);}
.lencana span.au{color:__GOLD_HI__;border-color:rgba(212,175,106,.55);}

/* ---------- section ---------- */
.bagian{margin:30px 0 8px;} .bagian h3{margin:2px 0 0;padding:0;font-size:1.45rem;}

/* ---------- insight (kilatan saat hover) ---------- */
.ins{position:relative;overflow:hidden;background:linear-gradient(135deg,#17161A 0%,#0E1015 58%,#1E1B15 100%);
  border:1px solid rgba(212,175,106,.26);border-left:4px solid __GOLD__;border-radius:14px;padding:14px 20px;margin:.4rem 0 1.4rem;
  color:__INK__;line-height:1.65;transition:transform .2s cubic-bezier(.22,1,.36,1),border-color .2s,box-shadow .25s;}
.ins::after{content:"";position:absolute;inset:0;pointer-events:none;
  background:linear-gradient(110deg,transparent 30%,rgba(243,221,166,.10) 50%,transparent 70%);transform:translateX(-110%);transition:transform .7s ease;}
.ins:hover{border-color:rgba(243,221,166,.6);box-shadow:0 12px 28px rgba(0,0,0,.48);transform:translateY(-2px);}
.ins:hover::after{transform:translateX(110%);}
.ins b{color:__GOLD_HI__;}

/* ---------- metric ---------- */
[data-testid="stMetric"]{position:relative;overflow:hidden;background:linear-gradient(145deg,#1A1A1F 0%,#0D0F14 60%,#211E17 100%);
  border:1px solid rgba(212,175,106,.28);border-radius:16px;padding:14px 18px;cursor:pointer;
  transition:transform .22s cubic-bezier(.22,1,.36,1),box-shadow .22s,border-color .22s;}
[data-testid="stMetric"]::after{content:"";position:absolute;top:-60%;left:-70%;width:40%;height:220%;transform:rotate(22deg);
  background:linear-gradient(90deg,transparent,rgba(243,221,166,.18),transparent);transition:left .7s;pointer-events:none;}
[data-testid="stMetric"]:hover{transform:translateY(-4px) scale(1.02);border-color:__GOLD__;
  box-shadow:0 14px 30px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.15);}
[data-testid="stMetric"]:hover::after{left:140%;}
[data-testid="stMetric"]:active{transform:scale(.965);}
[data-testid="stMetricLabel"] *{color:__STEEL__!important;}
[data-testid="stMetricValue"]{color:#F7F3EA!important;font-weight:800!important;}

/* ---------- grafik ---------- */
[data-testid="stPlotlyChart"]{background:linear-gradient(180deg,#14151A,#0D0F14);border-radius:16px;
  box-shadow:0 0 0 1px rgba(212,175,106,.20),0 14px 32px rgba(0,0,0,.42);transition:box-shadow .25s ease,transform .25s ease;}
[data-testid="stPlotlyChart"]:hover{box-shadow:0 0 0 1px rgba(243,221,166,.5),0 18px 36px rgba(0,0,0,.55);transform:translateY(-3px);}

/* ---------- tombol: membesar & efek tekan ---------- */
.stButton button,.stDownloadButton button,.stFormSubmitButton button,[data-testid="stPopover"] button{
  background:linear-gradient(135deg,#25231F,#121318)!important;color:#F4F1EA!important;
  border:1px solid rgba(212,175,106,.42)!important;border-radius:12px!important;font-weight:700!important;
  transition:transform .18s cubic-bezier(.22,1,.36,1),box-shadow .2s,border-color .2s,background .2s!important;}
.stButton button:hover,.stDownloadButton button:hover,.stFormSubmitButton button:hover,[data-testid="stPopover"] button:hover{
  transform:translateY(-2px) scale(1.06);border-color:__GOLD_HI__!important;background:linear-gradient(135deg,#353026,#1A1B21)!important;
  box-shadow:0 10px 22px rgba(0,0,0,.5),0 0 18px rgba(212,175,106,.25)!important;}
.stButton button:active,.stDownloadButton button:active,.stFormSubmitButton button:active,[data-testid="stPopover"] button:active{
  transform:translateY(1px) scale(.95)!important;box-shadow:0 2px 6px rgba(0,0,0,.65),inset 0 2px 6px rgba(0,0,0,.55)!important;}
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{
  background:linear-gradient(135deg,__GOLD_HI__,__GOLD__)!important;color:#0B0C10!important;border:none!important;}
button[data-testid="stBaseButton-primary"] *,button[data-testid="stBaseButton-primaryFormSubmit"] *{color:#0B0C10!important;}
button[data-baseweb="tab"]{transition:transform .16s,color .2s!important;}
button[data-baseweb="tab"] p{color:__STEEL__;font-weight:700;}
button[data-baseweb="tab"]:hover{transform:translateY(-2px) scale(1.05);}
button[data-baseweb="tab"][aria-selected="true"] p{color:__GOLD_HI__!important;}
[data-baseweb="tab-highlight"]{background:__GOLD__!important;}
[data-baseweb="slider"] [role="slider"]{background:__GOLD__!important;border:2px solid #08090B!important;
  box-shadow:0 0 10px rgba(212,175,106,.6)!important;transition:transform .14s ease!important;}
[data-baseweb="slider"] [role="slider"]:hover{transform:scale(1.25)!important;}
[data-testid="stPills"] button{transition:transform .18s cubic-bezier(.22,1,.36,1)!important;}
[data-testid="stPills"] button:hover{transform:scale(1.08);}
[data-testid="stFileUploaderDropzone"]{background:#0F1014;border:1px dashed rgba(212,175,106,.45);border-radius:14px;}
[data-testid="stForm"]{background:linear-gradient(145deg,#16161A,#0D0F14 60%,#1C1A15);border:1px solid rgba(212,175,106,.28)!important;
  border-radius:18px;padding:22px 24px!important;}
[data-testid="stExpander"] details{border:1px solid rgba(212,175,106,.25);border-radius:14px;background:#0F1014;}

/* ---------- kartu persona (kilatan sapuan) ---------- */
.grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;}
.k{position:relative;overflow:hidden;background:linear-gradient(145deg,#18181D,#0D0F14 58%,#1F1C16);
  border:1px solid rgba(212,175,106,.26);border-radius:20px;padding:18px 20px;cursor:pointer;
  transition:transform .22s cubic-bezier(.22,1,.36,1),box-shadow .25s,border-color .25s;}
.k::before{content:"";position:absolute;left:0;top:0;right:0;height:4px;background:var(--c);box-shadow:0 0 16px var(--c);}
.k::after{content:"";position:absolute;top:-60%;left:-70%;width:40%;height:220%;transform:rotate(22deg);
  background:linear-gradient(90deg,transparent,rgba(243,236,220,.22),transparent);transition:left .7s;pointer-events:none;}
.k:hover{transform:translateY(-6px);box-shadow:0 18px 34px rgba(0,0,0,.6);border-color:var(--c);}
.k:hover::after{left:140%;}
.k:active{transform:translateY(-1px) scale(.965);}
.k-tier{display:flex;justify-content:space-between;align-items:center;font-size:.64rem;letter-spacing:.2em;color:#9A9FAB;font-weight:700;margin-bottom:8px;}
.k-key{width:26px;height:17px;border-radius:4px;background:linear-gradient(135deg,#F5E6C2,#9C8452);position:relative;}
.k-key:after{content:"";position:absolute;left:4px;right:4px;top:7px;height:2px;background:#4A3D22;border-radius:2px;}
.k h4{font-size:.95rem;color:#F3F5F9;display:flex;gap:8px;align-items:center;margin:0 0 2px;padding:0;}
.k h4 i{flex:0 0 11px;height:11px;border-radius:50%;background:var(--c);box-shadow:0 0 10px var(--c);}
.k .p{font-size:2.3rem;font-weight:800;letter-spacing:-.03em;color:#fff;line-height:1.1;}
.k .p small{font-size:.8rem;color:#9CA4B2;font-weight:600;letter-spacing:0;margin-left:6px;}
.k .j{font-size:.8rem;color:#A3AAB8;margin:4px 0 10px;min-height:52px;}
.k dl{display:grid;grid-template-columns:1fr auto;gap:4px 8px;font-size:.8rem;border-top:1px solid rgba(212,175,106,.20);padding-top:10px;margin:0;}
.k dt{color:#969EAD;} .k dd{font-weight:700;text-align:right;color:#EAEDF3;margin:0;}
.k .s{font-size:.8rem;color:#D9DDE5;margin-top:10px;padding:10px 12px;border-radius:12px;background:rgba(212,175,106,.06);
  border:1px solid rgba(212,175,106,.14);}

/* ---------- kartu kunci kamar ---------- */
.keycard{position:relative;overflow:hidden;border-radius:20px;padding:20px 22px;margin-bottom:14px;
  background:linear-gradient(135deg,#26231C 0%,#0B0C10 46%,#2C281F 80%,#0F1014 100%);
  border:1px solid rgba(243,221,166,.42);box-shadow:0 18px 38px rgba(0,0,0,.6),inset 0 1px 0 rgba(255,255,255,.2);
  transition:transform .35s cubic-bezier(.22,1,.36,1),box-shadow .3s;}
.keycard:hover{transform:perspective(700px) rotateY(-8deg) rotateX(5deg) translateY(-4px);box-shadow:0 26px 50px rgba(0,0,0,.7),0 0 30px rgba(212,175,106,.18);}
.keycard::after{content:"";position:absolute;top:-60%;left:-80%;width:45%;height:220%;transform:rotate(22deg);
  background:linear-gradient(90deg,transparent,rgba(255,244,214,.20),transparent);transition:left .8s;pointer-events:none;}
.keycard:hover::after{left:150%;}
.kc-top{display:flex;justify-content:space-between;font-size:.66rem;letter-spacing:.22em;color:#C9C2B0;font-weight:700;}
.kc-mid{display:flex;align-items:center;gap:14px;margin:16px 0 10px;}
.kc-chip{width:42px;height:30px;border-radius:7px;background:linear-gradient(135deg,#FFF1CF,#B39457 52%,#F1DFB2);position:relative;
  box-shadow:inset 0 0 0 1px rgba(40,30,10,.35);}
.kc-chip::before{content:"";position:absolute;inset:6px 12px;border-left:1px solid rgba(40,30,10,.45);border-right:1px solid rgba(40,30,10,.45);}
.kc-chip::after{content:"";position:absolute;inset:10px 0;border-top:1px solid rgba(40,30,10,.45);border-bottom:1px solid rgba(40,30,10,.45);}
.kc-room{font-family:'JetBrains Mono',monospace;letter-spacing:.18em;font-size:1.05rem;color:#FFF7E4;}
.kc-strip{height:9px;border-radius:99px;background:#1E1C17;overflow:hidden;margin:10px 0 8px;}
.kc-strip div{height:100%;border-radius:99px;}
.kc-bot{display:flex;justify-content:space-between;font-size:.7rem;color:#A39F94;letter-spacing:.06em;}
.kc-bot b{color:#FFF7E4;}

/* ---------- animasi ---------- */
@keyframes masuk{from{opacity:0;transform:translateY(14px)}}
@keyframes naik{from{opacity:0;translate:0 26px;scale:.98}to{opacity:1;translate:0 0;scale:1}}
@keyframes logam{to{background-position:100% 100%}}
@keyframes kilau{to{background-position:-250% 0}}
@keyframes jalan{to{transform:translateX(-50%)}}
@keyframes kedip{0%,100%{opacity:1}50%{opacity:.25}}
[data-testid="stPlotlyChart"],[data-testid="stMetric"],.ins,.k,.keycard{animation:naik .8s cubic-bezier(.22,1,.36,1) both;}
@supports (animation-timeline: view()){
  [data-testid="stPlotlyChart"],[data-testid="stMetric"],.ins,.k,.keycard{animation:naik linear both;animation-timeline:view();animation-range:entry 0% entry 40%;}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>"""


def inject_css():
    css = CSS
    sky = skyline_uri()
    for k, v in {"__INK__": INK, "__STEEL__": STEEL, "__GOLD_HI__": GOLD_HI, "__GOLD__": GOLD, "__TEAL__": TEAL,
                 "__CORAL__": CORAL, "__SKY__": f"url('{sky}')" if sky else "none"}.items():
        css = css.replace(k, v)
    st.markdown(css, unsafe_allow_html=True)


inject_css()

_missing = [f"{folder}/{name}" for name, folder in REQUIRED_FILES.items() if find_file(name) is None]
if _missing:
    st.error("File berikut tidak ditemukan di repositori: **" + ", ".join(_missing) + "**")
    st.markdown("Pastikan struktur repositori GitHub seperti ini (folder `models/` dan `data/` berada satu folder "
                "dengan `app.py`):\n\n```\napp.py\nrequirements.txt\nmodels/\n  cancel_model.joblib\n  cluster_model.joblib\n"
                "  metadata.json\ndata/\n  dashboard_data.csv\n  sample_upcoming_bookings.csv\n```")
    st.caption(f"Folder app.py di server: {BASE}")
    st.stop()


@st.cache_resource
def load_models():
    model = joblib.load(find_file("cancel_model.joblib"))
    cluster = joblib.load(find_file("cluster_model.joblib"))
    with open(find_file("metadata.json")) as f:
        meta = json.load(f)
    return model, cluster, meta


@st.cache_data
def load_data():
    d = pd.read_csv(find_file("dashboard_data.csv"), parse_dates=["arrival_dt"])
    d["status"] = np.where(d.is_canceled == 1, "Canceled", "Not_Canceled")
    d["year_month"] = d.arrival_dt.dt.to_period("M").astype(str)
    return d


@st.cache_data
def load_sample():
    return pd.read_csv(find_file("sample_upcoming_bookings.csv"))


model, cluster_bundle, META = load_models()
DATA = load_data()
FEATURES = META["features"]
CAT_FEATURES = META["cat_features"]
RISK_BINS, RISK_LABELS = META["risk_bins"], META["risk_labels"]
PERSONA_INFO = META["persona_info"]


# ============================================================================
# Fungsi inti (sama dengan notebook)
# ============================================================================
def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["arrival_dt"] = pd.to_datetime(dict(year=d.arrival_year, month=d.arrival_month, day=d.arrival_date), errors="coerce")
    d["total_nights"] = d.no_of_weekend_nights + d.no_of_week_nights
    d["total_guests"] = d.no_of_adults + d.no_of_children
    d["arrival_weekday"] = d.arrival_dt.dt.dayofweek
    d["weekend_ratio"] = d.no_of_weekend_nights / d.total_nights.replace(0, np.nan)
    d["est_revenue"] = d.avg_price_per_room * d.total_nights
    d["lead_time_group"] = pd.cut(d.lead_time, [-1, 7, 30, 90, 180, 10_000], labels=LEAD_ORDER).astype(str)
    return d


def validate(d: pd.DataFrame) -> pd.Series:
    reason = pd.Series("", index=d.index)
    reason[d.arrival_dt.isna()] += "tanggal tidak valid; "
    reason[d.total_nights <= 0] += "total malam = 0; "
    reason[d.no_of_adults <= 0] += "tidak ada tamu dewasa; "
    return reason.str.rstrip("; ")


def assign_persona(d: pd.DataFrame) -> pd.Series:
    b = cluster_bundle
    Z = d[b["features"]].astype(float).copy()
    Z[b["log_features"]] = np.log1p(Z[b["log_features"]])
    return pd.Series(b["kmeans"].predict(b["scaler"].transform(Z)), index=d.index).map(b["names"])


def predict_proba(d: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(d[FEATURES])[:, 1]


def risk_tier(p):
    return pd.cut(pd.Series(p), RISK_BINS, labels=RISK_LABELS, right=False).astype(str).values


@st.cache_data
def background_sample(n=150):
    return DATA[FEATURES].sample(n, random_state=7).reset_index(drop=True)


def explain_single(row: pd.DataFrame, top=6) -> pd.DataFrame:
    """Kontribusi fitur = p(booking) − rata-rata p bila nilai fitur itu diganti nilai dari sampel data acak."""
    bg = background_sample()
    base_p = predict_proba(row)[0]
    rows = []
    for f in FEATURES:
        r = pd.concat([row] * len(bg), ignore_index=True)
        r[f] = bg[f].values
        rows.append(r)
    alt = predict_proba(pd.concat(rows, ignore_index=True)).reshape(len(FEATURES), len(bg)).mean(axis=1)

    def show(v):
        return f"{v:,.2f}".rstrip("0").rstrip(".") if isinstance(v, (float, np.floating)) else str(v)

    out = pd.DataFrame({"feature": FEATURES, "Faktor": [FEATURE_LABELS.get(f, f) for f in FEATURES],
                        "Nilai booking": [show(row.iloc[0][f]) for f in FEATURES], "Kontribusi": base_p - alt})
    out = out[out["Kontribusi"].abs() > 0.005]
    return out.reindex(out["Kontribusi"].abs().sort_values(ascending=False).index).head(top)


# ============================================================================
# Komponen UI
# ============================================================================
def header(kicker, title_html, sub, badges=()):
    b = "".join(f'<span class="{c}">{t}</span>' for t, c in badges)
    st.markdown(f'<div class="kepala"><div class="sky"></div><div class="isi"><div class="kicker">{kicker}</div>'
                f'<h1>{title_html}</h1><p>{sub}</p><div class="lencana">{b}</div></div></div>', unsafe_allow_html=True)


def bagian(kicker, judul):
    st.markdown(f'<div class="bagian"><div class="kicker">{kicker}</div><h3>{judul}</h3></div>', unsafe_allow_html=True)


def insight(html):
    st.markdown(f'<div class="ins">{html}</div>', unsafe_allow_html=True)


@st.cache_data
def ticker_html():
    d = DATA
    res = {r["Model"]: r for r in META["test_results"]}[META["best_model"]]
    lt = d.groupby("lead_time_group").is_canceled.mean()
    seg = d.groupby("market_segment_type").is_canceled.mean()
    rev_lost = d.loc[d.is_canceled == 1, "est_revenue"].sum()
    per = d.groupby("persona").is_canceled.mean().sort_values()
    items = [
        ("◆", f"<b>{ribuan(len(d))}</b> RESERVASI · JUL 2017 – DES 2018", ""),
        ("▼", f"CANCEL RATE <b>{pct(d.is_canceled.mean())}</b>", "dn"),
        ("€", f"PENDAPATAN HILANG <b>{fmt_k(rev_lost).upper()}</b>", "dn"),
        ("◷", f"LEAD TIME >180 HARI → <b>{pct(lt.get('>180 hari', 0), 0)}</b> BATAL", "dn"),
        ("◷", f"LEAD TIME ≤7 HARI → <b>{pct(lt.get('0-7 hari', 0), 0)}</b> BATAL", "up"),
        ("◉", f"ONLINE <b>{pct(seg.get('Online', 0))}</b> · CORPORATE <b>{pct(seg.get('Corporate', 0))}</b> BATAL", ""),
        ("♛", f"TAMU BERULANG HANYA <b>{pct(d[d.repeated_guest == 1].is_canceled.mean())}</b> BATAL", "up"),
        ("★", f"MODEL {META['best_model'].upper()} · F1 <b>{res['F1-score']:.3f}</b> · AUC <b>{res['ROC-AUC']:.3f}</b>", "up"),
    ] + [("●", f"{n.upper()} <b>{pct(v)}</b> BATAL", "dn" if v > .3 else "up") for n, v in per.items()]
    one = "".join(f'<span class="{c}"><i>{i}</i>{t}</span>' for i, t, c in items)
    return f'<div class="ticker"><div class="live">LIVE</div><div class="track">{one}{one}</div></div>'


def ticker():
    st.markdown(ticker_html(), unsafe_allow_html=True)


def filter_data():
    """Filter di popover; nilai disimpan di session_state agar tetap ada saat pindah halaman."""
    ss = st.session_state
    periods = sorted(DATA.year_month.unique())
    segs = sorted(DATA.market_segment_type.unique())
    rooms = sorted(DATA.room_type_reserved.unique())
    ss.setdefault("_fp", (periods[0], periods[-1]))
    ss.setdefault("_fs", segs)
    ss.setdefault("_fr", rooms)
    active = tuple(ss["_fp"]) != (periods[0], periods[-1]) or len(ss["_fs"]) < len(segs) or len(ss["_fr"]) < len(rooms)
    _, right = st.columns([5, 1])
    with right.popover("🎛️ Filter" + (" ●" if active else ""), width="stretch"):
        ss["_fp"] = st.select_slider("Periode kedatangan", options=periods, value=tuple(ss["_fp"]), key="w_fp")
        ss["_fs"] = st.multiselect("Market segment", segs, default=ss["_fs"], key="w_fs")
        ss["_fr"] = st.multiselect("Tipe kamar", rooms, default=ss["_fr"], key="w_fr")
        if st.button("Reset filter", width="stretch"):
            for k in ("_fp", "_fs", "_fr", "w_fp", "w_fs", "w_fr"):
                ss.pop(k, None)
            st.rerun()
    D = DATA[DATA.year_month.between(*ss["_fp"]) & DATA.market_segment_type.isin(ss["_fs"])
             & DATA.room_type_reserved.isin(ss["_fr"])]
    if D.empty:
        st.warning("Tidak ada data untuk filter yang dipilih. Ubah filter di tombol 🎛️ Filter.")
        st.stop()
    return D, active


# ============================================================================
# BERANDA: hero interaktif (kanvas partikel + kartu kunci kamar)
# ============================================================================
BERANDA = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&family=JetBrains+Mono:wght@500;700&family=Cormorant+Garamond:ital,wght@1,600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Manrope',sans-serif;color:#E8EBF0;background:transparent;overflow:hidden;padding:2px}
.panel{position:relative;border:1px solid rgba(212,175,106,.34);border-radius:28px;overflow:hidden;
  background:linear-gradient(125deg,#07080B 0%,#17150F 26%,#0B0D11 48%,#24201A 70%,#0A0C10 100%);
  background-size:260% 260%;animation:logam 14s ease-in-out infinite alternate;
  box-shadow:inset 0 1px 0 rgba(243,221,166,.2),0 22px 48px rgba(0,0,0,.55)}
.sky{position:absolute;left:0;right:0;bottom:0;height:70%;background:__SKYLINE__ center bottom/cover no-repeat;opacity:.18;
  -webkit-mask-image:linear-gradient(0deg,#000 20%,transparent);mask-image:linear-gradient(0deg,#000 20%,transparent);pointer-events:none;filter:sepia(.3)}
.kepala{position:relative;text-align:center;padding:34px 24px 6px}
.kicker{font-size:12px;letter-spacing:.3em;font-weight:700;color:#A39C8C}
h1{font-size:clamp(30px,4.5vw,60px);line-height:1.08;letter-spacing:-.035em;font-weight:800;margin:10px auto;
  background:linear-gradient(100deg,#8A7140 12%,#FFF4D6 36%,#C9A45E 54%,#F7E7BE 74%,#8A7140 92%);
  background-size:250% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:kilau 7s linear infinite}
h1 em{font-family:'Cormorant Garamond',serif;font-weight:600;letter-spacing:0}
.sub{color:#A9AEB9;max-width:660px;margin:0 auto;line-height:1.65;font-size:14px}
.kc{width:min(380px,92%);margin:18px auto 4px;padding:16px 20px;border-radius:18px;text-align:left;
  background:linear-gradient(135deg,#2A261D 0%,#0B0C10 48%,#302A1F 82%,#101114 100%);
  border:1px solid rgba(243,221,166,.45);box-shadow:0 16px 34px rgba(0,0,0,.65),inset 0 1px 0 rgba(255,255,255,.28);
  transition:transform .18s ease,border-color .25s;cursor:pointer;position:relative;overflow:hidden}
.kc::after{content:"";position:absolute;inset:0;background:radial-gradient(180px circle at var(--hx,50%) var(--hy,50%),rgba(255,244,214,.2),transparent 70%);pointer-events:none}
.kc:active{transform:scale(.97)}
.kc-top{display:flex;justify-content:space-between;align-items:center;font-size:10px;letter-spacing:.22em;color:#CFC6B2;font-weight:700}
.kc-mid{display:flex;align-items:center;gap:12px;margin:12px 0 8px}
.chip{width:34px;height:24px;border-radius:5px;background:linear-gradient(135deg,#FFF1CF,#B39457 55%,#F1DFB2);border:1px solid rgba(255,255,255,.5)}
.room{font-family:'JetBrains Mono',monospace;font-size:15px;letter-spacing:.2em;color:#FFF7E4}
.strip{height:6px;border-radius:99px;background:#1E1C17;overflow:hidden;margin:6px 0 8px}
.strip div{height:100%;width:33%;border-radius:99px;background:linear-gradient(90deg,#8A7140,#F3DDA6);transition:width .5s,background .5s}
.kc-bot{display:flex;justify-content:space-between;font-size:10px;color:#A39F94;letter-spacing:.08em}
.mode{display:inline-flex;gap:4px;background:#0C0D11;border:1px solid rgba(212,175,106,.3);border-radius:40px;
  padding:5px;margin-top:16px;flex-wrap:wrap;justify-content:center}
button{font-family:inherit;border:0;background:transparent;border-radius:30px;padding:9px 18px;font-weight:700;
  font-size:13px;color:#A3A8B2;cursor:pointer;transition:transform .16s cubic-bezier(.22,1,.36,1),background .2s,color .2s,box-shadow .2s}
button:hover{color:#fff;background:rgba(212,175,106,.12);transform:scale(1.07)}
button:active{transform:scale(.92)}
button.on{background:linear-gradient(135deg,#F3DDA6,#C9A45E);color:#0B0C10;box-shadow:0 6px 16px rgba(212,175,106,.3)}
.kanvas{position:relative;height:400px;touch-action:none}
canvas{width:100%;height:100%;display:block;cursor:grab} canvas:active{cursor:grabbing}
.tip{position:absolute;display:none;pointer-events:none;background:#14130F;color:#EDEAE2;border:1px solid rgba(212,175,106,.5);
  border-radius:12px;padding:9px 13px;font-size:12px;line-height:1.6;box-shadow:0 12px 28px rgba(0,0,0,.62);white-space:nowrap;z-index:5}
.ket{position:relative;text-align:center;font-size:12px;color:#A7ACB6;padding:0 16px 18px;min-height:36px}
.kartu{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:16px}
.k{--mx:50%;--my:50%;position:relative;overflow:hidden;
  background:radial-gradient(240px circle at var(--mx) var(--my),rgba(243,221,166,.15),transparent 65%),linear-gradient(145deg,#18181D,#0D0F14 58%,#211D16);
  border:1px solid rgba(212,175,106,.28);border-radius:20px;padding:18px 20px;cursor:pointer;
  transition:transform .22s cubic-bezier(.22,1,.36,1),box-shadow .25s,border-color .25s;animation:naik .7s both}
.k::before{content:"";position:absolute;left:0;top:0;right:0;height:4px;background:var(--c);box-shadow:0 0 16px var(--c)}
.k::after{content:"";position:absolute;top:-60%;left:-70%;width:40%;height:220%;transform:rotate(22deg);
  background:linear-gradient(90deg,transparent,rgba(243,236,220,.26),transparent);transition:left .7s}
.k:hover,.k.pilih{transform:translateY(-6px);box-shadow:0 18px 34px rgba(0,0,0,.6);border-color:var(--c)}
.k:hover::after{left:140%} .k:active{transform:translateY(-1px) scale(.965)}
.k-tier{display:flex;justify-content:space-between;align-items:center;font-size:10px;letter-spacing:.18em;color:#9A9FAB;margin-bottom:8px;font-weight:700}
.k-key{width:24px;height:15px;border-radius:3px;background:linear-gradient(135deg,#F5E6C2,#9C8452);position:relative}
.k-key:after{content:"";position:absolute;left:4px;right:4px;top:6px;height:2px;background:#4A3D22}
.k h3{font-size:14px;color:#F3F5F9;display:flex;gap:8px;align-items:center;min-height:36px}
.k h3 i{flex:0 0 11px;height:11px;border-radius:50%;background:var(--c);box-shadow:0 0 10px var(--c)}
.k .p{font-size:38px;font-weight:800;letter-spacing:-.03em;color:#fff}
.k .p small{font-size:13px;color:#9CA4B2;font-weight:600;letter-spacing:0;margin-left:6px}
.k .j{font-size:12px;color:#A3AAB8;margin-bottom:10px;min-height:52px}
.k dl{display:grid;grid-template-columns:1fr auto;gap:4px 8px;font-size:12px;border-top:1px solid rgba(212,175,106,.22);padding-top:10px}
.k dt{color:#969EAD}.k dd{font-weight:700;text-align:right;color:#EAEDF3}
@keyframes logam{to{background-position:100% 100%}}
@keyframes kilau{to{background-position:-250% 0}}
@keyframes naik{from{opacity:0;translate:0 22px}}
@media(max-width:900px){.kartu{grid-template-columns:1fr 1fr}.k{padding:14px}.k .p{font-size:28px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<div class="panel"><div class="sky"></div>
  <div class="kepala">
    <div class="kicker">HOTEL CRM · RESERVATION INTELLIGENCE</div>
    <h1>Setiap titik adalah<br><em>satu reservasi.</em></h1>
    <p class="sub">__NS__ titik mewakili sampel dari __N__ reservasi hotel. Geser atau tekan kanvas untuk menggerakkan sebaran,
      atau pilih kartu persona di bawah untuk menyorotinya.</p>
    <div class="kc" id="kc">
      <div class="kc-top"><span id="kcTier">GRAND OBSIDIAN · MASTER KEY</span><span>◉ RFID</span></div>
      <div class="kc-mid"><div class="chip"></div><div class="room" id="kcRoom">ALL ROOMS · __N__</div></div>
      <div class="strip"><div id="kcBar"></div></div>
      <div class="kc-bot"><span id="kcHolder">CANCEL RATE __CR__</span><span id="kcStat">RANDOM FOREST · K-MEANS K=4</span></div>
    </div>
    <div class="mode" id="mode">
      <button data-m="awan">Semua reservasi</button><button data-m="persona">4 persona</button>
      <button data-m="peta">Lead time × harga</button><button data-m="status">Datang vs batal</button></div>
  </div>
  <div class="kanvas"><canvas id="c"></canvas><div class="tip" id="tip"></div></div>
  <div class="ket" id="ket"></div>
</div>
<div class="kartu" id="kartu"></div>
<script>
const S=__SEG__, P=__TITIK__, CR=__CRV__;   // P = [id, persona, lead, harga, batal, malam]
const cv=document.getElementById('c'), x=cv.getContext('2d'), tip=document.getElementById('tip'), kc=document.getElementById('kc');
const tenang=matchMedia('(prefers-reduced-motion: reduce)').matches;
const N=P.length, pos=new Float32Array(N*2), tuju=new Float32Array(N*2), grup=S.map(()=>[]);
P.forEach((p,i)=>grup[p[1]].push(i));
const acak=P.map((_,i)=>[Math.sqrt(((i*7919)%N)/N),i*2.399963]);
const urutStatus=[...P.keys()].sort((a,b)=>P[a][4]-P[b][4]||P[a][1]-P[b][1]);
const nBatal=P.filter(p=>p[4]).length;
let W,H,mode='awan',sorot=-1,kunci=-1,t=0,seret=false,px=-999,py=-999,vx=0,vy=0,gx=0,gy=0,gel=null,kolA=0,kolB=0,jj=0,x0=0,gap=0;
const KET={awan:'Sebelum segmentasi: semua reservasi bercampur dalam satu pusaran.',
  persona:'K-Means (k = 4) mengelompokkan reservasi menjadi persona tamu. Luas lingkaran sebanding dengan jumlah.',
  peta:'Sumbu mendatar = lead time (0–450 hari), sumbu tegak = harga kamar per malam (€0–300). Warna = persona.',
  status:'Kiri: reservasi yang datang. Kanan: reservasi yang dibatalkan.'};
function kartuKunci(i){
  const e=id=>document.getElementById(id);
  if(i<0){e('kcTier').textContent='GRAND OBSIDIAN · MASTER KEY';e('kcRoom').textContent='ALL ROOMS · __N__';
    e('kcHolder').textContent='CANCEL RATE __CR__';e('kcStat').textContent='RANDOM FOREST · K-MEANS K=4';
    e('kcBar').style.width=(CR*100)+'%';e('kcBar').style.background='linear-gradient(90deg,#8A7140,#F3DDA6)';kc.style.borderColor='rgba(243,221,166,.45)';}
  else{const s=S[i];e('kcTier').textContent=s.tier;e('kcRoom').textContent=s.kamar;
    e('kcHolder').textContent=s.nama.toUpperCase()+' · '+s.porsi;e('kcStat').textContent='CANCEL '+s.batal;
    e('kcBar').style.width=s.batalv*100+'%';e('kcBar').style.background=s.warna;kc.style.borderColor=s.warna;}
}
kc.onmousemove=e=>{const r=kc.getBoundingClientRect(),dx=(e.clientX-r.left)/r.width-.5,dy=(e.clientY-r.top)/r.height-.5;
  kc.style.setProperty('--hx',(e.clientX-r.left)+'px');kc.style.setProperty('--hy',(e.clientY-r.top)+'px');
  kc.style.transform=`perspective(600px) rotateY(${dx*14}deg) rotateX(${-dy*14}deg)`;};
kc.onmouseleave=()=>{kc.style.transform='none';};
function susun(){
  const sempit=W<700;
  if(mode==='persona'){const kol=sempit?2:4,br=Math.ceil(4/kol),maks=Math.max(...grup.map(g=>g.length)),R=Math.min(W/kol*.42,H/br*.38);
    grup.forEach((g,s)=>{const cx=W/kol*(s%kol+.5),cy=H/br*(Math.floor(s/kol)+.5)-10,r=R*Math.sqrt(g.length/maks);
      g.forEach((i,n)=>{const d=r*Math.sqrt((n+.5)/g.length),a=n*2.399963;tuju[2*i]=cx+d*Math.cos(a);tuju[2*i+1]=cy+d*Math.sin(a);});});}
  else if(mode==='peta'){const m=34;P.forEach((p,i)=>{const jx=((i*37)%11-5)*.35,jy=((i*53)%11-5)*.35;
      tuju[2*i]=m+Math.min(p[2],450)/450*(W-2*m)+jx;tuju[2*i+1]=H-m-Math.min(p[3],300)/300*(H-2*m)+jy;});}
  else if(mode==='status'){gap=W*.06;const lw=W*.9-gap,lh=H*.76;jj=Math.sqrt(lw*lh/N);const br=Math.floor(lh/jj);
    kolA=Math.ceil((N-nBatal)/br);kolB=Math.ceil(nBatal/br);const tot=(kolA+kolB)*jj+gap;x0=(W-tot)/2;const y0=(H-br*jj)/2+10;
    urutStatus.forEach((i,n)=>{const b=P[i][4],k=b?n-(N-nBatal):n;
      tuju[2*i]=x0+(b?kolA*jj+gap:0)+Math.floor(k/br)*jj;tuju[2*i+1]=y0+(k%br)*jj;});}
}
function gambar(){
  t+=tenang?0:.0016;gx*=.94;gy*=.94;vx*=.88;vy*=.88;
  if(mode==='awan'){const rx=W*.46,ry=H*.45;for(let i=0;i<N;i++){const [r,a]=acak[i];
      tuju[2*i]=W/2+r*rx*Math.cos(a+t*(1.6-r));tuju[2*i+1]=H/2+r*ry*Math.sin(a+t*(1.6-r));}}
  for(let i=0;i<N;i++){const ix=2*i,iy=ix+1;let tx=tuju[ix]+gx,ty=tuju[iy]+gy;
    if(seret){const dx=pos[ix]-px,dy=pos[iy]-py,d2=dx*dx+dy*dy;
      if(d2<14400&&d2>1){const f=(1-Math.sqrt(d2)/120)*18;tx+=dx/Math.sqrt(d2)*f+vx*.45;ty+=dy/Math.sqrt(d2)*f+vy*.45;}}
    pos[ix]+=(tx-pos[ix])*(tenang?1:.085);pos[iy]+=(ty-pos[iy])*(tenang?1:.085);}
  x.clearRect(0,0,W,H);
  const aktif=kunci>=0?kunci:sorot,u=W<700?2:2.6;
  if(mode==='status'&&aktif<0){
    x.globalAlpha=.85;for(let i=0;i<N;i++){x.fillStyle=P[i][4]?'#E8736C':'#3AD2B8';x.fillRect(pos[2*i]-u/2,pos[2*i+1]-u/2,u,u);}
  }else{
    grup.forEach((g,s)=>{x.fillStyle=(mode==='awan'&&aktif<0)?'#D9BC82':S[s].warna;
      x.globalAlpha=aktif<0?.82:(aktif===s?.95:.07);for(const i of g)x.fillRect(pos[2*i]-u/2,pos[2*i+1]-u/2,u,u);});}
  if(gel){gel.r+=14;gel.a*=.91;x.globalAlpha=gel.a;x.strokeStyle='#F3DDA6';x.lineWidth=1.8;
    x.beginPath();x.arc(gel.x,gel.y,gel.r,0,Math.PI*2);x.stroke();if(gel.a<.02)gel=null;}
  x.globalAlpha=1;x.font='700 12px Manrope,sans-serif';
  if(mode==='persona'){const kol=W<700?2:4,br=Math.ceil(4/kol);x.textAlign='center';x.fillStyle='#EDE6D6';
    S.forEach((s,n)=>x.fillText(s.pendek+' · '+s.porsi,W/kol*(n%kol+.5)+gx,H/br*(Math.floor(n/kol)+1)-12+gy));}
  if(mode==='peta'){x.fillStyle='#A7ACB6';x.textAlign='right';x.fillText('lead time →',W-36,H-10);x.textAlign='left';x.fillText('↑ harga',10,22);}
  if(mode==='status'){x.textAlign='center';x.fillStyle='#8EEBDC';x.fillText('DATANG · '+((N-nBatal)/N*100).toFixed(1).replace('.',',')+'%',x0+kolA*jj/2,18);
    x.fillStyle='#F5A9A4';x.fillText('BATAL · '+(nBatal/N*100).toFixed(1).replace('.',',')+'%',x0+kolA*jj+gap+kolB*jj/2,18);}
  requestAnimationFrame(gambar);
}
function ukur(){const d=devicePixelRatio||1,r=cv.getBoundingClientRect();W=r.width;H=r.height;cv.width=W*d;cv.height=H*d;x.setTransform(d,0,0,d,0,0);susun();}
function setel(m){mode=m;document.getElementById('ket').textContent=KET[m];
  document.querySelectorAll('#mode button').forEach(b=>b.classList.toggle('on',b.dataset.m===m));susun();}
let putar=tenang?0:setInterval(()=>{const u=['awan','persona','peta','status'];setel(u[(u.indexOf(mode)+1)%4])},6500);
const henti=()=>clearInterval(putar);
document.querySelectorAll('#mode button').forEach(b=>b.onclick=()=>{henti();setel(b.dataset.m)});
cv.onpointerdown=e=>{henti();seret=true;const r=cv.getBoundingClientRect();px=e.clientX-r.left;py=e.clientY-r.top;gel={x:px,y:py,r:8,a:.75};};
addEventListener('pointerup',()=>{seret=false;});
cv.onpointermove=e=>{const r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
  if(seret){henti();vx=mx-px;vy=my-py;gx=Math.max(-55,Math.min(55,gx+vx*.45));gy=Math.max(-35,Math.min(35,gy+vy*.45));px=mx;py=my;}
  let dk=81,pilih=-1;for(let i=0;i<N;i++){if(kunci>=0&&P[i][1]!==kunci)continue;const d=(pos[2*i]-mx)**2+(pos[2*i+1]-my)**2;if(d<dk){dk=d;pilih=i}}
  if(pilih<0){tip.style.display='none';return}const p=P[pilih];
  tip.innerHTML=`<b>${p[0]}</b><br><span style="color:${S[p[1]].warna}">●</span> ${S[p[1]].nama}<br>Lead time ${p[2]} hari · ${p[5]} malam<br>Harga €${p[3]}/malam<br>Status: <b style="color:${p[4]?'#E8736C':'#3AD2B8'}">${p[4]?'Batal':'Datang'}</b>`;
  tip.style.display='block';tip.style.left=Math.min(mx+14,W-tip.offsetWidth-6)+'px';tip.style.top=Math.min(my+14,H-tip.offsetHeight-6)+'px';};
cv.onpointerleave=()=>tip.style.display='none';
document.getElementById('kartu').innerHTML=S.map((s,n)=>`<div class="k" style="--c:${s.warna};animation-delay:${n*.12}s">
  <div class="k-tier"><span>${s.tier}</span><div class="k-key"></div></div>
  <h3><i></i>${s.nama}</h3><div class="p">${s.batal}<small>batal</small></div><div class="j">${s.n} reservasi (${s.porsi}). ${s.ciri}</div>
  <dl><dt>Lead time (median)</dt><dd>${s.lead}</dd><dt>Harga/malam (median)</dt><dd>${s.harga}</dd>
  <dt>Special request (rata-rata)</dt><dd>${s.req}</dd><dt>Porsi pendapatan</dt><dd>${s.rev}</dd></dl></div>`).join('');
document.querySelectorAll('.k').forEach((k,n)=>{
  k.onmousemove=e=>{const r=k.getBoundingClientRect();k.style.setProperty('--mx',(e.clientX-r.left)+'px');k.style.setProperty('--my',(e.clientY-r.top)+'px');};
  k.onmouseenter=()=>{sorot=n;if(kunci<0)kartuKunci(n);};
  k.onmouseleave=()=>{sorot=-1;if(kunci<0)kartuKunci(-1);};
  k.onclick=()=>{henti();kunci=kunci===n?-1:n;document.querySelectorAll('.k').forEach((e,i)=>e.classList.toggle('pilih',i===kunci));
    kartuKunci(kunci);if(kunci>=0&&mode==='awan')setel('persona');};});
addEventListener('resize',ukur);ukur();kartuKunci(-1);
for(let i=0;i<N;i++){pos[2*i]=W/2;pos[2*i+1]=H/2}
setel('awan');gambar();
if(!tenang)setTimeout(()=>{if(mode==='awan')setel('persona')},2600);else setel('persona');
</script></body></html>"""


@st.cache_data
def hero_html(n_sample=6000):
    d = DATA
    order = d.groupby("persona").is_canceled.mean().sort_values().index.tolist()
    rev = d.groupby("persona").est_revenue.sum()
    seg = []
    for s in order:
        g = d[d.persona == s]
        seg.append(dict(nama=s, pendek=s.replace(" & Corporate", "").replace("Uncommitted ", ""),
                        warna=PERSONA[s]["warna"], tier=PERSONA[s]["tier"], kamar=PERSONA[s]["kamar"],
                        ciri=PERSONA_INFO[s]["desc"], n=ribuan(len(g)), porsi=pct(len(g) / len(d)),
                        batal=pct(g.is_canceled.mean()), batalv=round(float(g.is_canceled.mean()), 3),
                        lead=f"{g.lead_time.median():.0f} hari", harga=f"€{g.avg_price_per_room.median():.0f}",
                        req=f"{g.no_of_special_requests.mean():.2f}".replace(".", ","), rev=pct(rev[s] / rev.sum())))
    idx = {s: i for i, s in enumerate(order)}
    smp = d.sample(min(n_sample, len(d)), random_state=3)
    pts = [[b, idx[p], int(l), int(round(pr)), int(c), int(nn)] for b, p, l, pr, c, nn in
           zip(smp.Booking_ID, smp.persona, smp.lead_time, smp.avg_price_per_room, smp.is_canceled, smp.total_nights)]
    sky = skyline_uri()
    return (BERANDA.replace("__SKYLINE__", f"url('{sky}')" if sky else "none")
            .replace("__N__", ribuan(len(d))).replace("__NS__", ribuan(len(pts)))
            .replace("__CR__", pct(d.is_canceled.mean())).replace("__CRV__", f"{d.is_canceled.mean():.4f}")
            .replace("__SEG__", json.dumps(seg)).replace("__TITIK__", json.dumps(pts, separators=(",", ":"))))


def page_beranda():
    ticker()
    st.iframe(hero_html(), height="content")

    D, filtered = filter_data()
    n = len(D)
    cancel_rate = D.is_canceled.mean()
    rev_real = D.loc[D.is_canceled == 0, "est_revenue"].sum()
    rev_lost = D.loc[D.is_canceled == 1, "est_revenue"].sum()
    adr = D.loc[D.avg_price_per_room > 0, "avg_price_per_room"].mean()

    bagian("Ringkasan eksekutif" + (" · data terfilter" if filtered else ""), "Kinerja reservasi")
    c = st.columns(6)
    c[0].metric("Total reservasi", ribuan(n))
    c[1].metric("Cancel rate", pct(cancel_rate))
    c[2].metric("Pendapatan masuk", fmt_k(rev_real), help="Estimasi harga kamar × jumlah malam, reservasi tidak batal")
    c[3].metric("Pendapatan hilang", fmt_k(rev_lost), f"-{pct(rev_lost / (rev_real + rev_lost), 0)} dari potensi", delta_color="normal")
    c[4].metric("ADR", f"€{adr:.1f}".replace(".", ","), help="Average Daily Rate: rata-rata harga kamar per malam")
    c[5].metric("Rata-rata lead time", f"{D.lead_time.mean():.0f} hari")

    m = D.groupby("year_month").agg(
        canceled=("is_canceled", "sum"), total=("is_canceled", "size"), rate=("is_canceled", "mean"),
        rev_real=("est_revenue", lambda s: s[D.loc[s.index, "is_canceled"] == 0].sum()),
        rev_lost=("est_revenue", lambda s: s[D.loc[s.index, "is_canceled"] == 1].sum())).reset_index()
    m["not_canceled"] = m.total - m.canceled

    bagian("Tren bulanan", "Reservasi, pembatalan, dan pendapatan")
    left, right = st.columns(2)
    with left:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=m.year_month, y=m.not_canceled, name="Datang", marker_color=C_OK)
        fig.add_bar(x=m.year_month, y=m.canceled, name="Batal", marker_color=C_CANCEL)
        fig.add_scatter(x=m.year_month, y=m.rate * 100, name="Cancel rate (%)", mode="lines+markers",
                        line=dict(color=GOLD_HI, width=3, shape="spline"), marker=dict(size=7, color=GOLD), secondary_y=True)
        fig.update_layout(barmode="stack", title="Reservasi & cancel rate per bulan kedatangan", legend=dict(orientation="h", y=-0.2))
        fig.update_traces(marker_line_width=0, selector=dict(type="bar"))
        fig.update_yaxes(title_text="Jumlah reservasi", secondary_y=False)
        fig.update_yaxes(title_text="Cancel rate (%)", secondary_y=True, showgrid=False, range=[0, max(m.rate.max() * 115, 5)])
        chart(fig, 420)
    with right:
        fig = go.Figure()
        fig.add_bar(x=m.year_month, y=m.rev_real, name="Terealisasi", marker_color=C_OK)
        fig.add_bar(x=m.year_month, y=m.rev_lost, name="Hilang (batal)", marker_color=C_CANCEL)
        fig.update_layout(barmode="stack", title="Estimasi pendapatan kamar (€)", legend=dict(orientation="h", y=-0.2))
        chart(fig, 420)

    bagian("Segmen pasar", "Komposisi dan risiko pembatalan")
    s = D.groupby("market_segment_type").agg(n=("is_canceled", "size"), rate=("is_canceled", "mean")).reset_index()
    left, mid, right = st.columns(3)
    with left:
        fig = go.Figure(go.Pie(labels=s.market_segment_type, values=s.n, hole=.64, sort=True, textinfo="percent",
                               textposition="inside", marker=dict(colors=[GOLD, TEAL, SKY, CORAL, ROSE], line=dict(color=BG, width=2))))
        fig.update_layout(title="Market segment", uniformtext_minsize=11, uniformtext_mode="hide", legend=dict(orientation="h", y=-0.1),
                          annotations=[dict(text=f"<b>{ribuan(n)}</b><br>reservasi", showarrow=False, font=dict(size=15))])
        chart(fig, 380)
    with mid:
        s2 = s.sort_values("rate")
        fig = px.bar(s2, x="rate", y="market_segment_type", orientation="h", text=s2.rate.map(lambda v: pct(v, 0)),
                     title="Cancel rate per segmen", color="rate", color_continuous_scale=SCALE_HEAT)
        fig.update_layout(xaxis_tickformat=".0%", xaxis_title="", yaxis_title="", coloraxis_showscale=False)
        chart(fig, 380)
    with right:
        r = D.groupby("room_type_reserved").agg(n=("is_canceled", "size"), adr=("avg_price_per_room", "mean"),
                                                rate=("is_canceled", "mean")).reset_index()
        fig = px.scatter(r, x="adr", y="rate", size="n", text=r.room_type_reserved.str.replace("Room_Type ", "R"),
                         size_max=48, title="Tipe kamar: harga vs cancel rate", color_discrete_sequence=[GOLD])
        fig.update_traces(textposition="top center", textfont_size=10, marker=dict(opacity=.75, line=dict(width=0)))
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Rata-rata harga (€)", yaxis_title="Cancel rate")
        chart(fig, 380)

    worst = m.loc[m.rate.idxmax()]
    top_seg = s.sort_values("rate", ascending=False).iloc[0]
    insight(f"Dari {ribuan(n)} reservasi, <b>{pct(cancel_rate)} dibatalkan</b> dan menghilangkan sekitar <b>{fmt_k(rev_lost)}</b> "
            f"potensi pendapatan kamar. Bulan dengan cancel rate tertinggi adalah <b>{worst.year_month} ({pct(worst.rate, 0)})</b>, "
            f"dan segmen paling rawan batal adalah <b>{top_seg.market_segment_type} ({pct(top_seg.rate, 0)})</b>.")


# ============================================================================
# Segmen tamu
# ============================================================================
def page_segmen():
    ticker()
    header("CUSTOMER SEGMENTATION · K-MEANS K = 4", '<span class="kilau">Empat persona</span> <span class="serif">tamu hotel.</span>',
           "Persona dibentuk dari lead time, harga kamar, lama menginap, jumlah tamu, dan special request. "
           "Status pembatalan tidak dipakai saat membentuk cluster, lalu dianalisis setelahnya.",
           [("K-MEANS · K = 4", "au"), (f"SILHOUETTE {META['cluster_metrics']['silhouette']:.2f}".replace(".", ","), ""),
            ("CHI-SQUARE p < 0,001", "ok")])
    D, _ = filter_data()
    prof = D.groupby("persona").agg(
        n=("is_canceled", "size"), cancel_rate=("is_canceled", "mean"), revenue=("est_revenue", "sum"),
        lead_time=("lead_time", "mean"), price=("avg_price_per_room", "mean"), nights=("total_nights", "mean"),
        guests=("total_guests", "mean"), special_req=("no_of_special_requests", "mean"),
        children=("no_of_children", "mean"), repeated=("repeated_guest", "mean"),
        online=("market_segment_type", lambda s: (s == "Online").mean()))
    prof["share"] = prof.n / prof.n.sum()
    prof["rev_share"] = prof.revenue / prof.revenue.sum()
    prof["lost"] = D[D.is_canceled == 1].groupby("persona").est_revenue.sum().reindex(prof.index).fillna(0)
    prof = prof.sort_values("cancel_rate")

    cards = []
    for name, r in prof.iterrows():
        p = PERSONA[name]
        cards.append(
            f'<div class="k" style="--c:{p["warna"]}"><div class="k-tier"><span>{p["tier"]}</span><div class="k-key"></div></div>'
            f'<h4><i></i>{name}</h4><div class="p">{pct(r.cancel_rate)}<small>batal</small></div>'
            f'<div class="j">{ribuan(r.n)} reservasi ({pct(r.share)}). {PERSONA_INFO[name]["desc"]}</div>'
            f'<dl><dt>Lead time (rata-rata)</dt><dd>{r.lead_time:.0f} hari</dd><dt>Harga/malam</dt><dd>€{r.price:.0f}</dd>'
            f'<dt>Porsi pendapatan</dt><dd>{pct(r.rev_share)}</dd><dt>Pendapatan hilang</dt><dd>{fmt_k(r.lost)}</dd></dl>'
            f'<div class="s"><b style="color:{GOLD_HI}">Strategi CRM:</b> {PERSONA_INFO[name]["strategy"]}</div></div>')
    st.markdown(f'<div class="grid4">{"".join(cards)}</div>', unsafe_allow_html=True)

    bagian("Profil", "Sidik jari tiap persona")
    left, right = st.columns([1.05, 1])
    with left:
        radar = {"lead_time": "Lead time", "price": "Harga", "nights": "Lama menginap", "guests": "Jumlah tamu",
                 "special_req": "Special request", "online": "Porsi online"}
        norm = prof[list(radar)].copy()
        norm = (norm - norm.min()) / (norm.max() - norm.min()).replace(0, 1)
        theta = list(radar.values()) + [list(radar.values())[0]]
        fig = go.Figure()
        for name, r in norm.iterrows():
            fig.add_trace(go.Scatterpolar(r=list(r.values) + [r.values[0]], theta=theta, name=name, fill="toself",
                                          opacity=.5, line=dict(color=PERSONA_COLORS[name], width=2)))
        fig.update_layout(title="Profil persona (dinormalisasi 0–1)", legend=dict(orientation="h", y=-0.12),
                          polar=dict(radialaxis=dict(visible=True, range=[0, 1], showticklabels=False)))
        chart(fig, 470)
    with right:
        samp = D.sample(min(4000, len(D)), random_state=1)
        fig = px.scatter(samp, x="lead_time", y="avg_price_per_room", color="persona", opacity=.55,
                         color_discrete_map=PERSONA_COLORS, title="Lead time vs harga (sampel 4.000)",
                         labels={"lead_time": "Lead time (hari)", "avg_price_per_room": "Harga/malam (€)", "persona": ""})
        fig.update_traces(marker=dict(size=5, line=dict(width=0)))
        fig.update_layout(legend=dict(orientation="h", y=-0.18))
        chart(fig, 470)

    left, right = st.columns(2)
    with left:
        ct = pd.crosstab(D.persona, D.market_segment_type, normalize="index")
        fig = px.imshow(ct, text_auto=".0%", color_continuous_scale=SCALE_GOLD, aspect="auto",
                        title="Komposisi market segment per persona")
        fig.update_traces(xgap=2, ygap=2)
        fig.update_layout(xaxis_title="", yaxis_title="", coloraxis_showscale=False)
        chart(fig, 370)
    with right:
        long = prof.reset_index()[["persona", "share", "rev_share", "cancel_rate"]].melt(id_vars="persona")
        long["variable"] = long.variable.map({"share": "Porsi reservasi", "rev_share": "Porsi pendapatan", "cancel_rate": "Cancel rate"})
        fig = px.bar(long, x="value", y="persona", color="variable", barmode="group", orientation="h",
                     text=long.value.map(lambda v: pct(v, 0)), title="Ukuran, nilai, dan risiko",
                     color_discrete_sequence=[SKY, GOLD, CORAL])
        fig.update_layout(xaxis_tickformat=".0%", xaxis_title="", yaxis_title="", legend=dict(orientation="h", y=-0.18))
        chart(fig, 370)

    worst = prof.index[-1]
    insight(f"Persona <b>{worst}</b> paling rawan batal ({pct(prof.loc[worst, 'cancel_rate'])}) sekaligus menyumbang "
            f"<b>{pct(prof.loc[worst, 'rev_share'])}</b> potensi pendapatan, sehingga kebijakan deposit dan konfirmasi berkala "
            f"paling berdampak di sini. Sebaliknya <b>{prof.index[0]}</b> hanya {pct(prof.iloc[0].cancel_rate)} yang batal.")
    with st.expander("📑 Tabel profil lengkap per persona"):
        show = prof.rename(columns={"n": "Reservasi", "cancel_rate": "Cancel rate", "revenue": "Potensi pendapatan (€)",
                                    "lead_time": "Lead time", "price": "Harga (€)", "nights": "Malam", "guests": "Tamu",
                                    "special_req": "Special req", "children": "Anak", "repeated": "Tamu berulang",
                                    "online": "Online", "share": "Porsi reservasi", "rev_share": "Porsi pendapatan",
                                    "lost": "Pendapatan hilang (€)"})
        st.dataframe(show.style.format({
            "Reservasi": "{:,.0f}", "Cancel rate": "{:.1%}", "Potensi pendapatan (€)": "{:,.0f}", "Lead time": "{:.1f}",
            "Harga (€)": "{:.1f}", "Malam": "{:.2f}", "Tamu": "{:.2f}", "Special req": "{:.2f}", "Anak": "{:.2f}",
            "Tamu berulang": "{:.1%}", "Online": "{:.0%}", "Porsi reservasi": "{:.1%}", "Porsi pendapatan": "{:.1%}",
            "Pendapatan hilang (€)": "{:,.0f}"}))


# ============================================================================
# Insights
# ============================================================================
def rate_bar(d, col, title, order=None, label_map=None):
    r = d.groupby(col).agg(rate=("is_canceled", "mean"), n=("is_canceled", "size")).reset_index()
    r[col] = r[col].astype(str)
    if label_map:
        r[col] = r[col].map(lambda v: label_map.get(v, v))
    if order:
        r[col] = pd.Categorical(r[col], [o for o in order if o in set(r[col])], ordered=True)
        r = r.sort_values(col)
    fig = px.bar(r, x=col, y="rate", text=[f"{pct(a, 0)}<br>n={ribuan(b)}" for a, b in zip(r.rate, r.n)], title=title,
                 color="rate", color_continuous_scale=SCALE_HEAT, range_color=[0, max(r.rate.max(), .01)])
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    fig.update_xaxes(type="category")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Cancel rate", xaxis_title="", coloraxis_showscale=False,
                      yaxis_range=[0, max(r.rate.max() * 1.3, .05)])
    return fig


def page_insights():
    ticker()
    lt0 = DATA.groupby("lead_time_group").is_canceled.mean()
    header("CANCELLATION INSIGHTS", '<span class="kilau">Mengapa tamu</span> <span class="serif">membatalkan?</span>',
           "Faktor-faktor yang membedakan reservasi batal dan tidak batal, dari lead time hingga special request.",
           [(f"≤7 HARI · {pct(lt0.get('0-7 hari', 0), 0)} BATAL", "ok"), (f">180 HARI · {pct(lt0.get('>180 hari', 0), 0)} BATAL", "no")])
    D, _ = filter_data()
    lt = D.groupby("lead_time_group").is_canceled.mean()
    c1, c2 = st.columns(2)
    with c1:
        chart(rate_bar(D, "lead_time_group", "Cancel rate per kelompok lead time", order=LEAD_ORDER), 390)
    with c2:
        sr = D.assign(sr=D.no_of_special_requests.clip(upper=3).astype(str).replace({"3": "3+"}))
        chart(rate_bar(sr, "sr", "Cancel rate per jumlah special request", order=["0", "1", "2", "3+"]), 390)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(D, x="lead_time", color="status", nbins=60, barmode="overlay", opacity=.65,
                           histnorm="probability density", color_discrete_map=STATUS_COLORS,
                           title="Distribusi lead time: batal vs tidak batal")
        fig.update_layout(xaxis_title="Lead time (hari)", yaxis_title="Kepadatan", legend=dict(orientation="h", y=-0.2))
        chart(fig, 390)
    with c2:
        fig = px.violin(D[D.avg_price_per_room > 0], x="status", y="avg_price_per_room", color="status", box=True,
                        color_discrete_map=STATUS_COLORS, title="Sebaran harga kamar per status")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Harga/malam (€)", yaxis_range=[0, 320])
        chart(fig, 390)

    bagian("Eksplorasi", "Pilih faktor lain")
    options = {
        "Bulan kedatangan": ("arrival_month", [str(i) for i in range(1, 13)], dict(zip(map(str, range(1, 13)), MONTHS))),
        "Market segment": ("market_segment_type", None, None), "Paket makan": ("type_of_meal_plan", None, None),
        "Tipe kamar": ("room_type_reserved", None, None),
        "Total malam (7+)": ("nights_cap", [str(i) for i in range(1, 7)] + ["7+"], None),
        "Total tamu": ("total_guests", None, None),
        "Tamu berulang": ("repeated_guest", None, {"0": "Tamu baru", "1": "Tamu berulang"}),
        "Butuh parkir": ("required_car_parking_space", None, {"0": "Tidak", "1": "Ya"}),
        "Hari kedatangan": ("arrival_weekday", None, dict(zip(map(str, range(7)), ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]))),
    }
    choice = st.pills("Faktor", list(options), default="Bulan kedatangan", key="factor",
                      label_visibility="collapsed") or "Bulan kedatangan"
    col, order, lmap = options[choice]
    dd = D.assign(nights_cap=D.total_nights.clip(upper=7).astype(str).replace({"7": "7+"}))
    if order and lmap:
        order = [lmap.get(o, o) for o in order]
    chart(rate_bar(dd, col, f"Cancel rate per {choice.lower()}", order=order, label_map=lmap), 390)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        hm = D.pivot_table(index="lead_time_group", columns="arrival_month", values="is_canceled", aggfunc="mean")
        hm = hm.reindex([o for o in LEAD_ORDER if o in hm.index])
        hm.columns = [MONTHS[c - 1] for c in hm.columns]
        fig = px.imshow(hm, text_auto=".0%", color_continuous_scale=SCALE_HEAT, aspect="auto",
                        title="Cancel rate: lead time × bulan kedatangan")
        fig.update_traces(xgap=2, ygap=2)
        fig.update_layout(xaxis_title="", yaxis_title="", coloraxis_showscale=False)
        chart(fig, 390)
    with c2:
        imp = pd.Series(META["permutation_importance"]).sort_values()
        imp = imp[imp > .001]
        fig = px.bar(x=imp.values, y=[FEATURE_LABELS.get(i, i) for i in imp.index], orientation="h",
                     title=f"Faktor terpenting ({META['best_model']})", color=imp.values,
                     color_continuous_scale=[[0, "#3A3324"], [1, GOLD_HI]])
        fig.update_layout(xaxis_title="Penurunan F1 jika fitur diacak", yaxis_title="", coloraxis_showscale=False)
        chart(fig, 390)
    insight(f"Cancel rate naik dari <b>{pct(lt.get('0-7 hari', np.nan), 0)}</b> untuk reservasi ≤7 hari menjadi "
            f"<b>{pct(lt.get('>180 hari', np.nan), 0)}</b> untuk reservasi >180 hari. Tamu yang mengajukan special request jauh "
            "lebih jarang membatalkan dan tamu berulang hampir tidak pernah batal, sehingga <b>program loyalitas</b> dan "
            "<b>ajakan mengisi preferensi kamar</b> adalah strategi yang menjanjikan.")


# ============================================================================
# Risk checker
# ============================================================================
def gauge(p, tier):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 50, "color": "#FFF7E4"}},
        title={"text": f"Risiko pembatalan · <b>{tier}</b>", "font": {"size": 15}},
        gauge={"axis": {"range": [0, 100], "tickcolor": "#5F6470"}, "bar": {"color": GOLD_HI, "thickness": .18},
               "bgcolor": "rgba(255,255,255,.03)", "borderwidth": 0,
               "steps": [{"range": [0, RISK_BINS[1] * 100], "color": "rgba(58,210,184,.45)"},
                         {"range": [RISK_BINS[1] * 100, RISK_BINS[2] * 100], "color": "rgba(212,175,106,.5)"},
                         {"range": [RISK_BINS[2] * 100, 100], "color": "rgba(232,115,108,.55)"}]}))
    fig.update_layout(margin=dict(t=60, b=10, l=30, r=30))
    return fig


def page_risk():
    ticker()
    header("BOOKING RISK CHECKER", '<span class="kilau">Cek risiko</span> <span class="serif">satu reservasi.</span>',
           "Masukkan detail reservasi untuk melihat peluang batal, persona tamu, alasan di balik skor, dan tindakan CRM yang disarankan.",
           [("RENDAH < 35%", "ok"), ("SEDANG 35–65%", "au"), ("TINGGI ≥ 65%", "no")])
    with st.form("booking"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("##### 👤 Tamu")
            adults = st.number_input("Jumlah dewasa", 1, 4, 2)
            children = st.number_input("Jumlah anak", 0, 5, 0)
            repeated = st.selectbox("Tamu berulang?", ["Tidak", "Ya"]) == "Ya"
            prev_ok = st.number_input("Riwayat menginap (tidak batal)", 0, 60, 0)
            prev_cancel = st.number_input("Riwayat pembatalan", 0, 15, 0)
        with c2:
            st.markdown("##### 🛏️ Menginap")
            arrival = st.date_input("Tanggal kedatangan", value=pd.Timestamp("2018-08-15"))
            weekend = st.number_input("Malam akhir pekan", 0, 7, 1)
            week = st.number_input("Malam hari kerja", 0, 17, 2)
            lead = st.slider("Lead time (hari sebelum kedatangan)", 0, 450, 90)
            special = st.number_input("Jumlah special request", 0, 5, 0)
        with c3:
            st.markdown("##### 🧾 Pemesanan")
            segment = st.selectbox("Market segment", ["Online", "Offline", "Corporate", "Aviation", "Complementary"])
            room = st.selectbox("Tipe kamar", [f"Room_Type {i}" for i in range(1, 8)])
            meal = st.selectbox("Paket makan", ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"])
            price = st.number_input("Harga kamar per malam (€)", 0.0, 600.0, 110.0, step=5.0)
            parking = st.selectbox("Butuh parkir?", ["Tidak", "Ya"]) == "Ya"
        submitted = st.form_submit_button("🔑 Hitung risiko", type="primary")

    if not submitted:
        insight("Isi form lalu tekan <b>Hitung risiko</b>. Kartu kunci kamar, skor risiko, dan rekomendasi akan muncul di sini.")
        return
    if weekend + week == 0:
        st.error("Total malam tidak boleh 0.")
        return
    raw = pd.DataFrame([{
        "no_of_adults": adults, "no_of_children": children, "no_of_weekend_nights": weekend, "no_of_week_nights": week,
        "type_of_meal_plan": meal, "required_car_parking_space": int(parking), "room_type_reserved": room,
        "lead_time": lead, "arrival_year": arrival.year, "arrival_month": arrival.month, "arrival_date": arrival.day,
        "market_segment_type": segment, "repeated_guest": int(repeated), "no_of_previous_cancellations": prev_cancel,
        "no_of_previous_bookings_not_canceled": prev_ok, "avg_price_per_room": price, "no_of_special_requests": special}])
    row = add_features(raw)
    p = float(predict_proba(row)[0])
    tier = risk_tier([p])[0]
    persona = assign_persona(row).iloc[0]
    revenue = float(row.est_revenue.iloc[0])
    pc = PERSONA[persona]["warna"]
    rc = RISK_COLORS[tier]

    bagian("Hasil prediksi", "Kartu kunci reservasi")
    c1, c2, c3 = st.columns([1.05, 1, 1.05])
    with c1:
        st.markdown(
            f'<div class="keycard" style="border-color:{pc}"><div class="kc-top"><span>{PERSONA[persona]["tier"]}</span>'
            f'<span>◉ RFID</span></div><div class="kc-mid"><div class="kc-chip"></div><div class="kc-room">'
            f'{room.replace("Room_Type ", "TYPE ")} · {arrival:%d.%m}</div></div>'
            f'<div style="font-size:.95rem;font-weight:800;color:{pc}">{persona}</div>'
            f'<div class="kc-strip"><div style="width:{p*100:.0f}%;background:linear-gradient(90deg,{GOLD_LO},{rc})"></div></div>'
            f'<div class="kc-bot"><span>RISIKO <b>{tier.upper()} · {pct(p, 0)}</b></span>'
            f'<span>{weekend + week} MALAM · <b>{fmt_eur(revenue)}</b></span></div></div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("Nilai reservasi", fmt_eur(revenue))
        b.metric("Berisiko", fmt_eur(revenue * p), help="Nilai reservasi × probabilitas batal")
    with c2:
        chart(gauge(p, tier), 330)
    with c3:
        items = "".join(f"<li>{a}</li>" for a in ACTIONS[tier])
        insight(f'<div class="kicker">Risiko {tier}</div><h4 style="margin:6px 0;padding:0;color:#F3F5F8">Tindakan yang disarankan</h4>'
                f'<ul style="margin:0 0 8px 18px">{items}</ul><b>Strategi persona:</b> {PERSONA_INFO[persona]["strategy"]}')

    bagian(f"Penjelasan · peluang batal {pct(p, 0)} vs rata-rata {pct(DATA.is_canceled.mean(), 0)}", "Mengapa model memberi skor ini?")
    ex = explain_single(row[FEATURES])
    if ex.empty:
        insight("Tidak ada faktor yang menonjol; reservasi ini mirip dengan reservasi tipikal.")
        return
    ex["Arah"] = np.where(ex.Kontribusi > 0, "Menaikkan risiko", "Menurunkan risiko")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        fig = px.bar(ex.iloc[::-1], x="Kontribusi", y="Faktor", orientation="h", color="Arah",
                     color_discrete_map={"Menaikkan risiko": CORAL, "Menurunkan risiko": TEAL},
                     text=ex.iloc[::-1].Kontribusi.map(lambda v: f"{v:+.0%}"))
        fig.update_layout(xaxis_tickformat="+.0%", yaxis_title="", title="Kontribusi faktor",
                          xaxis_title="Kontribusi terhadap peluang batal", legend=dict(orientation="h", y=-0.25))
        chart(fig, 340)
    with c2:
        st.dataframe(ex[["Faktor", "Nilai booking", "Kontribusi"]].assign(
            Kontribusi=lambda x: x.Kontribusi.map(lambda v: f"{v:+.1%}")).astype(str), hide_index=True)
        st.caption("Positif (merah): nilai faktor ini membuat peluang batal lebih tinggi dibanding jika faktor itu bernilai "
                   "seperti reservasi lain pada umumnya (faktor lain tetap). Negatif (hijau): sebaliknya. Satuan: poin persentase.")


# ============================================================================
# Batch scoring
# ============================================================================
def to_excel(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name, index=False)
    return buf.getvalue()


def page_batch():
    ticker()
    header("BATCH SCORING · ACTION LIST", '<span class="kilau">Prioritaskan</span> <span class="serif">tindak lanjut.</span>',
           "Unggah daftar reservasi mendatang (CSV). Setiap reservasi diberi skor risiko, persona, dan tindakan, "
           "lalu diurutkan berdasarkan pendapatan yang berisiko.",
           [("UPLOAD CSV", ""), ("SKOR & PERSONA OTOMATIS", "au"), ("UNDUH EXCEL", "ok")])
    sample = load_sample()
    c1, c2 = st.columns([2, 1], vertical_alignment="center")
    with c1:
        up = st.file_uploader("Unggah CSV reservasi", type=["csv"])
    with c2:
        st.download_button("⬇ Unduh template / contoh CSV", sample.to_csv(index=False).encode(),
                           "sample_upcoming_bookings.csv", "text/csv", width="stretch")
        use_sample = st.toggle("Pakai data contoh (300 reservasi)", value=up is None)
    if up is not None and not use_sample:
        try:
            src = pd.read_csv(up)
        except Exception as e:
            st.error(f"File tidak dapat dibaca: {e}")
            return
    elif use_sample:
        src = sample.copy()
    else:
        insight("Unggah file CSV atau aktifkan <b>data contoh</b>.")
        return
    missing = [c for c in RAW_COLUMNS if c not in src.columns]
    if missing:
        st.error("Kolom berikut tidak ada di file: " + ", ".join(missing))
        return

    d = add_features(src)
    d["Catatan"] = validate(d)
    bad = d[d.Catatan != ""]
    d = d[d.Catatan == ""].copy()
    if not bad.empty:
        st.warning(f"{len(bad)} baris dilewati karena data tidak valid (lihat bagian bawah).")
    if d.empty:
        st.error("Tidak ada baris valid untuk diproses.")
        return
    d["cancel_proba"] = predict_proba(d)
    d["risk"] = risk_tier(d.cancel_proba)
    d["persona"] = assign_persona(d)
    d["revenue_at_risk"] = d.est_revenue * d.cancel_proba
    d["action"] = d.risk.map(lambda t: ACTIONS[t][0])
    if "Booking_ID" not in d.columns:
        d["Booking_ID"] = [f"ROW{i+1:05d}" for i in range(len(d))]

    high = d.risk == "Tinggi"
    c = st.columns(5)
    c[0].metric("Reservasi diproses", ribuan(len(d)))
    c[1].metric("Risiko tinggi", ribuan(high.sum()), pct(high.mean(), 0) + " dari total", delta_color="off", delta_arrow="off")
    c[2].metric("Perkiraan batal", f"{d.cancel_proba.sum():.0f}", help="Jumlah probabilitas batal")
    c[3].metric("Total nilai", fmt_k(d.est_revenue.sum()))
    c[4].metric("Pendapatan berisiko", fmt_k(d.revenue_at_risk.sum()),
                pct(d.revenue_at_risk.sum() / d.est_revenue.sum(), 0) + " dari nilai", delta_color="off", delta_arrow="off")

    c1, c2, c3 = st.columns(3)
    with c1:
        rc = d.risk.value_counts().reindex(RISK_LABELS).fillna(0)
        fig = go.Figure(go.Pie(labels=rc.index, values=rc.values, hole=.64, sort=False, textinfo="percent", textposition="inside",
                               marker=dict(colors=[RISK_COLORS[k] for k in rc.index], line=dict(color=BG, width=2))))
        fig.update_layout(title="Sebaran tingkat risiko", uniformtext_minsize=11, uniformtext_mode="hide",
                          annotations=[dict(text=f"<b>{ribuan(len(d))}</b><br>reservasi", showarrow=False, font=dict(size=15))])
        chart(fig, 340)
    with c2:
        pr = d.groupby("persona").revenue_at_risk.sum().sort_values().reset_index()
        fig = px.bar(pr, x="revenue_at_risk", y="persona", orientation="h", color="persona",
                     color_discrete_map=PERSONA_COLORS, title="Pendapatan berisiko per persona (€)")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        chart(fig, 340)
    with c3:
        fig = px.histogram(d, x="cancel_proba", color="risk", color_discrete_map=RISK_COLORS,
                           title="Distribusi probabilitas batal", category_orders={"risk": RISK_LABELS})
        fig.update_traces(xbins=dict(start=0, end=1, size=.05), marker_line_width=0)
        fig.update_layout(xaxis_title="Probabilitas", yaxis_title="Jumlah", xaxis_tickformat=".0%")
        chart(fig, 340)

    bagian("Action list", "Daftar tindak lanjut tim CRM")
    f1, f2, f3 = st.columns(3)
    tiers = f1.multiselect("Tingkat risiko", RISK_LABELS, default=["Tinggi", "Sedang"])
    personas = f2.multiselect("Persona", sorted(d.persona.unique()), default=sorted(d.persona.unique()))
    sort_by = f3.selectbox("Urutkan berdasarkan", ["Pendapatan berisiko", "Probabilitas batal", "Tanggal kedatangan"])
    sort_col = {"Pendapatan berisiko": "revenue_at_risk", "Probabilitas batal": "cancel_proba", "Tanggal kedatangan": "arrival_dt"}[sort_by]
    view = d[d.risk.isin(tiers) & d.persona.isin(personas)].sort_values(sort_col, ascending=sort_col == "arrival_dt")
    table = pd.DataFrame({
        "Booking_ID": view.Booking_ID, "Kedatangan": view.arrival_dt.dt.date, "Lead time": view.lead_time,
        "Segment": view.market_segment_type, "Malam": view.total_nights, "Nilai (€)": view.est_revenue.round(0),
        "Prob. batal": view.cancel_proba, "Risiko": view.risk, "Persona": view.persona,
        "Pendapatan berisiko (€)": view.revenue_at_risk.round(0), "Tindakan utama": view.action})
    if "booking_status" in view.columns:
        table["Status aktual"] = view.booking_status
    st.dataframe(table, hide_index=True, height=380, column_config={
        "Prob. batal": st.column_config.ProgressColumn("Prob. batal", format="percent", min_value=0, max_value=1),
        "Nilai (€)": st.column_config.NumberColumn(format="€%d"),
        "Pendapatan berisiko (€)": st.column_config.NumberColumn(format="€%d")})

    bagian("Overbooking", "Rekomendasi kamar overbooking per bulan")
    safety = st.slider("Faktor keamanan (porsi perkiraan pembatalan yang boleh di-overbook)", .3, 1.0, .6, .05,
                       help="Semakin kecil, semakin konservatif (risiko tamu tidak mendapat kamar lebih kecil).")
    ob = d.groupby(d.arrival_dt.dt.to_period("M").astype(str)).agg(
        reservasi=("cancel_proba", "size"), perkiraan_batal=("cancel_proba", "sum"),
        pendapatan_berisiko=("revenue_at_risk", "sum")).reset_index().rename(columns={"arrival_dt": "Bulan"})
    ob["saran_overbooking"] = np.floor(ob.perkiraan_batal * safety).astype(int)
    fig = go.Figure()
    fig.add_bar(x=ob.Bulan, y=ob.perkiraan_batal, name="Perkiraan batal", marker_color=CORAL, opacity=.55)
    fig.add_bar(x=ob.Bulan, y=ob.saran_overbooking, name="Saran kamar overbooking", marker_color=GOLD)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.25), margin=dict(t=25))
    chart(fig, 340)
    st.caption("Saran overbooking = ⌊perkiraan jumlah batal × faktor keamanan⌋, dihitung dari jumlah probabilitas batal "
               "tiap reservasi pada bulan tersebut.")

    export = d.drop(columns=["arrival_dt", "Catatan"]).copy()
    export["actions_detail"] = export.risk.map(lambda t: " | ".join(ACTIONS[t]))
    xls = to_excel({"action_list": export.sort_values("revenue_at_risk", ascending=False), "overbooking": ob,
                    "invalid_rows": bad.drop(columns=["arrival_dt"]) if not bad.empty else pd.DataFrame({"Catatan": []})})
    st.download_button("⬇ Unduh hasil scoring (Excel)", xls, "hotel_crm_action_list.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
    if "booking_status" in d.columns:
        acc = ((d.cancel_proba >= .5).astype(int) == (d.booking_status == "Canceled").astype(int)).mean()
        st.caption(f"File berisi kolom status aktual: akurasi prediksi pada file ini = {pct(acc)}.")
    if not bad.empty:
        with st.expander(f"Baris tidak valid ({len(bad)})"):
            st.dataframe(bad[[c for c in ["Booking_ID"] + RAW_COLUMNS[:12] if c in bad.columns] + ["Catatan"]], hide_index=True)


# ============================================================================
# Model
# ============================================================================
def page_model():
    ticker()
    res = pd.DataFrame(META["test_results"]).set_index("Model")
    best = META["best_model"]
    header("MODEL PERFORMANCE", '<span class="kilau">Seberapa andal</span> <span class="serif">modelnya?</span>',
           f"Data bersih {ribuan(META['n_clean'])} reservasi (dari {ribuan(META['n_raw'])}); split stratified 80:20 → latih "
           f"{ribuan(META['n_train'])}, uji {ribuan(META['n_test'])}. Tiga model klasifikasi dibandingkan, ditambah K-Means.",
           [(f"🏆 {best.upper()}", "au"), (f"F1 {res.loc[best, 'F1-score']:.3f}", "ok"), (f"ROC-AUC {res.loc[best, 'ROC-AUC']:.3f}", "ok")])
    tab1, tab2, tab3 = st.tabs(["Klasifikasi", "Clustering", "Feature selection"])
    with tab1:
        c = st.columns(5)
        for col, m in zip(c, ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]):
            col.metric(m, f"{res.loc[best, m]:.3f}", best, delta_color="off", delta_arrow="off")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            long = res.reset_index().melt(id_vars="Model", var_name="Metrik", value_name="Nilai")
            fig = px.bar(long, x="Metrik", y="Nilai", color="Model", barmode="group", text_auto=".3f",
                         title="Perbandingan model pada data uji", color_discrete_sequence=[SKY, GOLD, TEAL])
            fig.update_layout(yaxis_range=[.5, 1], legend=dict(orientation="h", y=-0.2), yaxis_title="")
            chart(fig, 410)
        with c2:
            fig = go.Figure()
            for (name, r), color in zip(META["roc_curves"].items(), [SKY, GOLD, TEAL]):
                fig.add_scatter(x=r["fpr"], y=r["tpr"], mode="lines", line=dict(color=color, width=3 if name == best else 2),
                                name=f"{name} (AUC {res.loc[name, 'ROC-AUC']:.3f})")
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#5F6470"), showlegend=False)
            fig.update_layout(title="Kurva ROC", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                              legend=dict(orientation="h", y=-0.2))
            chart(fig, 410)
        c1, c2 = st.columns([1, 1.2])
        with c1:
            sel = st.selectbox("Confusion matrix untuk model", list(META["confusion_matrices"]),
                               index=list(META["confusion_matrices"]).index(best))
            cm = np.array(META["confusion_matrices"][sel])
            fig = px.imshow(cm, text_auto=",", color_continuous_scale=SCALE_GOLD,
                            x=["Pred: Not_Canceled", "Pred: Canceled"], y=["Aktual: Not_Canceled", "Aktual: Canceled"])
            fig.update_traces(xgap=3, ygap=3)
            fig.update_layout(coloraxis_showscale=False, margin=dict(t=15))
            chart(fig, 330)
        with c2:
            st.markdown("**Validasi silang 5-fold (data latih, parameter awal)**")
            st.dataframe(pd.DataFrame(META["cv_results"]).set_index("Model").style.format("{:.4f}"))
            if "rf_size_comparison" in META:
                st.markdown("**Optimasi ukuran Random Forest untuk deployment (CV 5-fold)**")
                st.dataframe(pd.DataFrame(META["rf_size_comparison"]).set_index("Model")
                             .style.format({"F1 CV": "{:.4f}", "ROC-AUC CV": "{:.4f}", "Ukuran file (MB)": "{:.1f}"}))
            st.markdown("**Kalibrasi tingkat risiko pada data uji**")
            rt = pd.DataFrame(META["risk_table"])
            rt.columns = ["Risiko", "Jumlah", "Cancel aktual", "Porsi"]
            st.dataframe(rt.style.format({"Cancel aktual": "{:.1%}", "Porsi": "{:.1%}"}), hide_index=True)
        c1, c2 = st.columns([1.3, 1])
        with c1:
            coef = pd.Series(META["lr_coefficients"])
            coef = coef.reindex(coef.abs().sort_values(ascending=False).index)[:12].sort_values()
            fig = px.bar(x=coef.values, y=coef.index, orientation="h",
                         color=np.where(coef.values > 0, "Menaikkan peluang batal", "Menurunkan peluang batal"),
                         color_discrete_map={"Menaikkan peluang batal": CORAL, "Menurunkan peluang batal": TEAL},
                         title="Koefisien Logistic Regression (fitur terstandardisasi)")
            fig.update_layout(xaxis_title="Koefisien", yaxis_title="", legend=dict(orientation="h", y=-0.15))
            chart(fig, 430)
        with c2:
            st.markdown("**Hyperparameter terbaik (RandomizedSearchCV)**")
            for k, v in META["best_params"].items():
                st.markdown(f"<span class='kicker'>{k}</span>", unsafe_allow_html=True)
                st.json(v, expanded=True)
    with tab2:
        cm_ = META["cluster_metrics"]
        c = st.columns(3)
        c[0].metric("Silhouette score", f"{cm_['silhouette']:.3f}", "semakin tinggi semakin baik", delta_color="off", delta_arrow="off")
        c[1].metric("Davies-Bouldin", f"{cm_['davies_bouldin']:.3f}", "semakin rendah semakin baik", delta_color="off", delta_arrow="off")
        c[2].metric("Calinski-Harabasz", ribuan(cm_["calinski_harabasz"]), "semakin tinggi semakin baik", delta_color="off", delta_arrow="off")
        ks = pd.DataFrame(META["cluster_k_search"])
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Elbow method (inertia)", "Silhouette score"))
        fig.add_scatter(x=ks.k, y=ks.inertia, mode="lines+markers", row=1, col=1, showlegend=False,
                        line=dict(color=TEAL, width=3), marker=dict(size=9))
        fig.add_scatter(x=ks.k, y=ks.silhouette, mode="lines+markers", row=1, col=2, showlegend=False,
                        line=dict(color=GOLD, width=3), marker=dict(size=9))
        for c_ in (1, 2):
            fig.add_vline(x=4, line_dash="dash", line_color="#8F96A3", row=1, col=c_)
        fig.update_annotations(font_color="#F3F5F8")
        chart(fig, 360)
        insight("Fitur clustering: lead time (log), harga kamar, total malam (log), total tamu, dan jumlah special request, "
                "distandardisasi. <b>k = 4</b> dipilih dari elbow dan kemudahan interpretasi bisnis.")
        b = cluster_bundle
        cent = pd.DataFrame(b["kmeans"].cluster_centers_, columns=b["features"]).rename(index=b["names"])
        fig = px.imshow(cent, text_auto=".2f", color_continuous_scale=DIVERGING, zmin=-2, zmax=2, aspect="auto",
                        title="Centroid persona (z-score · merah di atas rata-rata, biru di bawah)")
        fig.update_traces(xgap=2, ygap=2)
        chart(fig, 330)
    with tab3:
        mi = pd.Series(META["mutual_information"]).sort_values()
        kept = set(META["features"])
        fig = px.bar(x=mi.values, y=mi.index, orientation="h", color=["Dipakai" if i in kept else "Dibuang" for i in mi.index],
                     color_discrete_map={"Dipakai": GOLD, "Dibuang": "#3A3F4A"},
                     title="Mutual Information tiap fitur terhadap status pembatalan")
        fig.update_layout(xaxis_title="Mutual Information", yaxis_title="")
        chart(fig, 560)
        insight(f"<b>Fitur yang dipakai model ({len(META['features'])}):</b> " + ", ".join(META["features"])
                + "<br><b>Fitur yang dibuang:</b> " + ", ".join(META["dropped_features"]))


# ============================================================================
# Navigasi atas
# ============================================================================
HALAMAN = [
    st.Page(page_beranda, title="Beranda", icon="🏨", default=True),
    st.Page(page_segmen, title="Segmen Tamu", icon="👥", url_path="segmen"),
    st.Page(page_insights, title="Insights", icon="🔍", url_path="insights"),
    st.Page(page_risk, title="Risk Checker", icon="🎯", url_path="risk"),
    st.Page(page_batch, title="Batch Scoring", icon="📋", url_path="batch"),
    st.Page(page_model, title="Model", icon="🧪", url_path="model"),
]
st.navigation(HALAMAN, position="top").run()
st.markdown(f'<div style="text-align:center;color:#5F6470;font-size:.74rem;margin-top:44px;letter-spacing:.1em">'
            f'🏨 HOTEL CRM · FINAL PROJECT DATA MINING DAN VISUALISASI 2026 · {META["best_model"].upper()} + K-MEANS (K = 4) · '
            f'DATA: HOTEL RESERVATIONS (KAGGLE)</div>', unsafe_allow_html=True)
