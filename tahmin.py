#!/usr/bin/env python3
"""
Günlük çalışan tahmin motoru.
1) football-data.co.uk'tan lig verilerini indirir ve data/ klasöründe biriktirir
2) Yarı bazlı Poisson modelini kurar
3) Yaklaşan maçlar için 4 pazarın olasılığını hesaplar
4) docs/index.html ve docs/tahminler.csv dosyalarını yazar
"""
import datetime as dt
import difflib
import io
import itertools
import json
import os
import re
import statistics
import time
import unicodedata
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.stats import poisson

# ---------------- AYARLAR ----------------
LIGLER = ["T1", "E0", "D1", "SP1", "I1", "F1"]  # T1=Süper Lig, E0=Premier Lig, D1=Bundesliga, SP1=La Liga, I1=Serie A, F1=Ligue 1
SEZON_SAYISI = 4        # model kaç sezonla kurulsun (3 tam yılı kapsamak için 4)
KARSI_SEZON = 5         # takımların kendi aralarındaki maçlar kaç sezon geriye gitsin
EK_LIGLER = ["B1", "P1", "SC0", "N1", "E1", "I2", "D2", "SP2", "F2", "G1",
             "E2", "E3", "EC", "SC1", "SC2", "SC3"]  # yalnızca takım geçmişi ve 3,5 Üst kuponu için
GECMIS_GUN = 365 * 3    # oran analizi kaç günlük maçı kapsasın (3 yıl)
MAXG = 9                # bir yarıda hesaplanacak en yüksek gol
SHRINK = 8              # az maç oynayan takımları lig ortalamasına çekme gücü
# -----------------------------------------

BASE = "https://www.football-data.co.uk/mmz4281/{sezon}/{lig}.csv"
FIXTURES = "https://www.football-data.co.uk/fixtures.csv"
DATA = Path("data")
DOCS = Path("docs")
DATA.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)


def sezon_kodlari(bugun=None, adet=None):
    bugun = bugun or dt.date.today()
    bas = bugun.year if bugun.month >= 7 else bugun.year - 1
    return [f"{(b) % 100:02d}{(b + 1) % 100:02d}" for b in range(bas, bas - (adet or SEZON_SAYISI), -1)]


def indir(url, hedef):
    """İndirir ve data/ içine yazar. Başarısız olursa eski kopya kalır."""
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        if len(r.content) < 200:
            raise ValueError("boş dosya")
        if b"HomeTeam" not in r.content.split(b"\n", 1)[0]:
            raise ValueError("CSV değil, hata sayfası olabilir")
        hedef.write_bytes(r.content)
        print(f"indirildi: {hedef.name}")
        return True
    except Exception as e:
        print(f"indirilemedi: {hedef.name} ({e})" + (" - eski kopya kullanılacak" if hedef.exists() else ""))
        return False


def csv_oku(yol):
    try:
        return pd.read_csv(yol, encoding="utf-8-sig", on_bad_lines="skip")
    except UnicodeDecodeError:
        return pd.read_csv(yol, encoding="latin-1", on_bad_lines="skip")


def gecmis_yukle():
    """Ana ligler ve ek liglerin son KARSI_SEZON sezonu. Bitmiş eski sezonlar bir kez indirilir."""
    parcalar = []
    kodlar = sezon_kodlari(adet=max(SEZON_SAYISI, KARSI_SEZON))
    for lig in LIGLER + [x for x in EK_LIGLER if x not in LIGLER]:
        for i, s in enumerate(kodlar):
            yol = DATA / f"{lig}_{s}.csv"
            if i < 2 or not yol.exists():
                indir(BASE.format(sezon=s, lig=lig), yol)
            if yol.exists():
                d = csv_oku(yol)
                if "HomeTeam" not in d or "FTHG" not in d or "HTHG" not in d:
                    print(f"bozuk dosya atlandı: {yol.name}")
                    continue
                d = d.assign(Lig=lig, Sezon=s)
                parcalar.append(d)
    if not any(p["Lig"].iloc[0] in LIGLER for p in parcalar if len(p)):
        raise SystemExit("Hiç veri yok.")
    d = pd.concat(parcalar, ignore_index=True)
    d = d.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "HTHG", "HTAG"])
    d["H2"] = d["FTHG"] - d["HTHG"]
    d["A2"] = d["FTAG"] - d["HTAG"]
    return d.copy()


def guc_hesapla(d):
    ort = {"h1": d["HTHG"].mean(), "a1": d["HTAG"].mean(), "h2": d["H2"].mean(), "a2": d["A2"].mean()}

    def oran(top, n, ref):
        return (top + SHRINK * ref) / (n + SHRINK) / ref if ref > 0 else 1.0

    guc = {}
    for t in sorted(set(d["HomeTeam"]) | set(d["AwayTeam"])):
        ev, dep = d[d["HomeTeam"] == t], d[d["AwayTeam"] == t]
        ne, nd = len(ev), len(dep)
        guc[t] = {
            "eA1": oran(ev["HTHG"].sum(), ne, ort["h1"]), "eD1": oran(ev["HTAG"].sum(), ne, ort["a1"]),
            "eA2": oran(ev["H2"].sum(), ne, ort["h2"]), "eD2": oran(ev["A2"].sum(), ne, ort["a2"]),
            "dA1": oran(dep["HTAG"].sum(), nd, ort["a1"]), "dD1": oran(dep["HTHG"].sum(), nd, ort["h1"]),
            "dA2": oran(dep["A2"].sum(), nd, ort["a2"]), "dD2": oran(dep["H2"].sum(), nd, ort["h2"]),
        }
    return ort, guc


def matris(lh, la):
    g = np.arange(MAXG + 1)
    return np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))


def hist_lambda(ev, dep, ort, guc):
    e, d = guc[ev], guc[dep]
    return {"h1": ort["h1"] * e["eA1"] * d["dD1"], "a1": ort["a1"] * d["dA1"] * e["eD1"],
            "h2": ort["h2"] * e["eA2"] * d["dD2"], "a2": ort["a2"] * d["dA2"] * e["eD2"]}


def olasiliklar(ev, dep, ort, guc):
    return olasilik_l(hist_lambda(ev, dep, ort, guc))


def olasilik_l(l):
    m1 = matris(l["h1"], l["a1"])
    m2 = matris(l["h2"], l["a2"])
    g = np.arange(MAXG + 1)
    H, A = np.meshgrid(g, g, indexing="ij")
    kg = m1[1:, 1:].sum() * m2[1:, 1:].sum()
    p12 = p21 = p6 = p35 = 0.0
    for h1 in g:
        for a1 in g:
            p = m1[h1, a1]
            if p < 1e-9:
                continue
            w = p * m2
            fh, fa = h1 + H, a1 + A
            if h1 > a1:
                p12 += w[fh < fa].sum()
            elif h1 < a1:
                p21 += w[fh > fa].sum()
            p6 += w[(fh + fa) >= 6].sum()
            p35 += w[(fh + fa) >= 4].sum()
    return {"KG": kg, "P12": p12, "P21": p21, "U6": p6, "U35": p35}


PAZAR = [("KG", "İki yarıda da KG var"), ("P12", "İY Ev / MS Deplasman"),
         ("P21", "İY Deplasman / MS Ev"), ("U6", "Toplam 6+ gol")]
GECMIS = DATA / "gecmis_tahminler.csv"
TEST_GUN = 60  # geriye dönük testte son kaç gün test edilsin


def sonuclar(d):
    """Maçlara gerçekleşen sonuç sütunları (y_*) ve ISO tarih (Gun) ekler."""
    d = d.copy()
    dt_ = pd.to_datetime(d["Date"], dayfirst=True, format="mixed", errors="coerce")
    d["Gun"] = dt_.dt.strftime("%Y-%m-%d")
    d["Tarih_dt"] = dt_
    d["y_KG"] = ((d.HTHG > 0) & (d.HTAG > 0) & (d.H2 > 0) & (d.A2 > 0)).astype(int)
    d["y_P12"] = ((d.HTHG > d.HTAG) & (d.FTHG < d.FTAG)).astype(int)
    d["y_P21"] = ((d.HTHG < d.HTAG) & (d.FTHG > d.FTAG)).astype(int)
    d["y_U6"] = ((d.FTHG + d.FTAG) >= 6).astype(int)
    return d


def ozet(df):
    """Her pazar için tahmin ile gerçekleşenin karşılaştırması."""
    out = []
    if df is None or df.empty:
        return out
    for k, ad in PAZAR:
        p, y, n = df[k], df["y_" + k], len(df)
        ust = df.nlargest(max(1, n // 10), k)
        out.append({
            "pazar": ad, "n": int(n),
            "tahmin": round(float(p.mean()) * 100, 2),
            "gercek": round(float(y.mean()) * 100, 2),
            "brier": round(float(((p - y) ** 2).mean()), 4),
            "taban": round(float(((y.mean() - y) ** 2).mean()), 4),
            "ust10": round(float(ust["y_" + k].mean()) * 100, 2),
            "ust10_n": int(len(ust)),
        })
    return out


def geriye_test(d):
    """Son TEST_GUN günü, o günden önceki verilerle kurulan modelle test eder."""
    s = sonuclar(d).dropna(subset=["Tarih_dt"])
    kesim = s["Tarih_dt"].max() - pd.Timedelta(days=TEST_GUN)
    egit, test = s[s["Tarih_dt"] <= kesim], s[s["Tarih_dt"] > kesim]
    if len(egit) < 300 or len(test) < 30:
        return []
    ort, guc = guc_hesapla(egit)
    test = test[test["HomeTeam"].isin(guc) & test["AwayTeam"].isin(guc)]
    satir = []
    for _, r in test.iterrows():
        p = olasiliklar(r["HomeTeam"], r["AwayTeam"], ort, guc)
        satir.append({**p, **{c: r[c] for c in ["y_KG", "y_P12", "y_P21", "y_U6"]}})
    return ozet(pd.DataFrame(satir))


def takip(satirlar, d):
    """Üretilen tahminleri kaydeder, maçlar oynandıkça gerçek sonuçla karşılaştırır."""
    kolon = ["Gun", "Lig", "Ev", "Dep", "KG", "P12", "P21", "U6", "Kayit"]
    eski = pd.read_csv(GECMIS) if GECMIS.exists() else pd.DataFrame(columns=kolon)
    if satirlar:
        yeni = pd.DataFrame(satirlar)
        yeni["Gun"] = pd.to_datetime(yeni["Tarih"], dayfirst=True, format="mixed",
                                     errors="coerce").dt.strftime("%Y-%m-%d")
        yeni["Kayit"] = dt.date.today().isoformat()
        yeni = yeni.dropna(subset=["Gun"])[kolon]
        eski = pd.concat([eski, yeni], ignore_index=True)
    # aynı maç için ilk kaydedilen tahmin korunur (sonucu bilmeden yapılmış olur)
    eski = eski.drop_duplicates(["Gun", "Ev", "Dep"], keep="first")
    for c in ["KG", "P12", "P21", "U6"]:
        eski[c] = pd.to_numeric(eski[c], errors="coerce")
    eski = eski.dropna(subset=["KG", "P12", "P21", "U6"])
    eski.to_csv(GECMIS, index=False)
    s = sonuclar(d)[["Gun", "HomeTeam", "AwayTeam", "y_KG", "y_P12", "y_P21", "y_U6"]]
    m = eski.merge(s, left_on=["Gun", "Ev", "Dep"], right_on=["Gun", "HomeTeam", "AwayTeam"])
    return ozet(m), int(len(eski)), int(len(m))


# ---------- KİTAPÇI ORAN KARŞILAŞTIRMA (yurt dışı) ----------
FARK_ESIK = 0.08     # en yüksek oran, ortancadan %8 yüksekse "bariz fark"
DEGER_ESIK = 1.04    # en yüksek oran x adil olasılık bu değerin üstündeyse işaretle
MIN_KITAP = 3        # karşılaştırma için en az kaç kitapçı oranı gerekli
LIG_SPOR = {         # The Odds API spor kodları (isteğe bağlı ek kaynak)
    "T1": "soccer_turkey_super_league", "E0": "soccer_epl", "D1": "soccer_germany_bundesliga",
    "SP1": "soccer_spain_la_liga", "I1": "soccer_italy_serie_a", "F1": "soccer_france_ligue_one",
}
ISIM = {"B365": "Bet365", "BW": "Bet&Win", "IW": "Interwetten", "PS": "Pinnacle", "P": "Pinnacle",
        "WH": "William Hill", "VC": "VC Bet", "LB": "Ladbrokes", "GB": "Gamebookers",
        "SB": "Sportingbet", "SO": "Sporting Odds", "SJ": "Stan James", "BS": "Blue Square",
        "BF": "Betfair", "BFE": "Betfair Exchange", "BMGM": "BetMGM", "CL": "Coral",
        "BV": "BetVictor", "1XB": "1xBet", "SY": "Stanleybet", "BFD": "Betfred"}
AGREGA = {"Max", "Avg", "BbMx", "BbAv", "MaxC", "AvgC"}
SEC_1X2 = {"MS 1": "H", "MS X": "D", "MS 2": "A"}
SEC_OU = {"Üst 2.5": ">2.5", "Alt 2.5": "<2.5"}
GRUP = {"MS": list(SEC_1X2), "OU": list(SEC_OU)}
_TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def gun_str(x):
    """Tarihi sıralama için YYYY-MM-DD biçimine çevirir (yoksa boş)."""
    t = str(x).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", t):
        return t[:10]
    v = pd.to_datetime(t, dayfirst=True, format="mixed", errors="coerce")
    return "" if pd.isna(v) else v.strftime("%Y-%m-%d")


def norm(x):
    return "".join(c for c in str(x).translate(_TR).lower() if c.isalnum())


def benzer(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if min(len(a), len(b)) >= 4 and (a in b or b in a):
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def sayi(r, c):
    try:
        v = pd.to_numeric(str(r.get(c)).replace(",", "."), errors="coerce")
    except Exception:
        return None
    return None if pd.isna(v) or v <= 1 else float(v)


def baslama(tarih, saat):
    """football-data saatleri İngiltere saatidir; UTC'ye çevirir. Saat yoksa boş döner."""
    try:
        g, (sa, dk) = gun_str(tarih), str(saat).split(":")[:2]
        t = dt.datetime.fromisoformat(g).replace(hour=int(sa), minute=int(dk), tzinfo=ZoneInfo("Europe/London"))
        return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return ""


def fd_mac(r):
    """football-data fikstür satırından, dosyada bulunan TÜM kitapçıların oranlarını çıkarır."""
    cols = set(r.index)
    kit, piyasa = {}, {"Max": {}, "Avg": {}}
    for c in cols:
        if len(c) > 1 and c[-1] in "HDA":
            p = c[:-1]
            if p in AGREGA or not all((p + x) in cols for x in "HDA"):
                continue
            if p.endswith("C") and (p[:-1] + "H") in cols:   # kapanış oranlarını atla
                continue
            vals = {sn: sayi(r, p + suf) for sn, suf in SEC_1X2.items()}
            if None not in vals.values():
                kit.setdefault(ISIM.get(p, p), {}).update(vals)
        if c.endswith(">2.5") and (c[:-4] + "<2.5") in cols:
            p = c[:-4]
            if p in AGREGA or (p.endswith("C") and (p[:-1] + ">2.5") in cols):
                continue
            u, a = sayi(r, p + ">2.5"), sayi(r, p + "<2.5")
            if u and a:
                kit.setdefault(ISIM.get(p, p), {}).update({"Üst 2.5": u, "Alt 2.5": a})
    for ad in ("Max", "Avg"):
        for sn, suf in {**SEC_1X2, **SEC_OU}.items():
            v = sayi(r, ad + suf)
            if v:
                piyasa[ad][sn] = v
    gun = pd.to_datetime(r.get("Date"), dayfirst=True, format="mixed", errors="coerce")
    return {"Gun": None if pd.isna(gun) else gun.strftime("%Y-%m-%d"), "Tarih": str(r.get("Date", "")),
            "Lig": r.get("Div", ""), "Ev": r["HomeTeam"], "Dep": r["AwayTeam"], "kitap": kit, "piyasa": piyasa,
            "Bas": baslama(r.get("Date", ""), r.get("Time", ""))}


API = "https://api.the-odds-api.com/v4"
API_CACHE = DATA / "api_cache.json"
API_TTL_SAAT = 20      # API verisi bu süreden eskiyse yenilenir (ücretsiz kredi korunur)
API_MIN_KREDI = 30     # kalan kredi bunun altına düşerse API çağrılmaz
_TR_SAAT = dt.timedelta(hours=3)


def _kalan(r, eski):
    try:
        return int(float(r.headers.get("x-requests-remaining")))
    except Exception:
        return eski


def _futbol_cek(anahtar):
    out, hata, kalan = [], 0, None
    for lig in LIGLER:
        spor = LIG_SPOR.get(lig)
        if not spor:
            continue
        try:
            r = requests.get(f"{API}/sports/{spor}/odds/",
                             params={"apiKey": anahtar, "regions": "eu", "markets": "h2h,totals",
                                     "oddsFormat": "decimal"}, timeout=30)
            r.raise_for_status()
            kalan = _kalan(r, kalan)
            for ev in r.json():
                ev_, dep_ = ev["home_team"], ev["away_team"]
                kit = {}
                for b in ev.get("bookmakers", []):
                    d = {}
                    for mk in b.get("markets", []):
                        for oc in mk.get("outcomes", []):
                            if mk["key"] == "h2h":
                                if oc["name"] == ev_:
                                    d["MS 1"] = oc["price"]
                                elif oc["name"] == dep_:
                                    d["MS 2"] = oc["price"]
                                elif oc["name"] == "Draw":
                                    d["MS X"] = oc["price"]
                            elif mk["key"] == "totals" and oc.get("point") == 2.5:
                                d["Üst 2.5" if oc["name"] == "Over" else "Alt 2.5"] = oc["price"]
                    if d:
                        kit[b["title"]] = d
                out.append({"Gun": ev["commence_time"][:10], "Tarih": ev["commence_time"][:10],
                            "Lig": lig, "Ev": ev_, "Dep": dep_, "kitap": kit, "piyasa": {"Max": {}, "Avg": {}},
                            "Bas": ev["commence_time"]})
        except Exception as e:
            hata += 1
            kod = getattr(getattr(e, "response", None), "status_code", "")
            print(f"The Odds API futbol hatası ({lig}): {type(e).__name__} {kod}")   # e yazılmaz, adresinde anahtar var
    return out, hata, kalan


def _kredi_sor(anahtar):
    """Kalan krediyi, kredi harcamayan /sports adresinden öğrenir. Öğrenilemezse None."""
    try:
        r = requests.get(f"{API}/sports/", params={"apiKey": anahtar}, timeout=30)
        r.raise_for_status()
        return _kalan(r, None)
    except Exception as e:
        print(f"The Odds API kredi sorgusu başarısız: {type(e).__name__}")   # adres yazılmaz, içinde anahtar var
        return None


def api_veri():
    """İsteğe bağlı: The Odds API'den ek futbol kitapçıları. Önbellekli, krediyi korur."""
    anahtar = os.environ.get("ODDS_API_KEY", "").strip()
    if not anahtar:
        return [], "kapalı (ODDS_API_KEY tanımlı değil)"
    eski = None
    if API_CACHE.exists():
        try:
            eski = json.loads(API_CACHE.read_text(encoding="utf-8"))
        except Exception:
            eski = None
    if eski:
        yas = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(eski["zaman"])).total_seconds() / 3600
        if yas < API_TTL_SAAT:
            return eski["futbol"], f"açık (önbellekten, {yas:.0f} saat önceki veri)"
        if eski.get("kalan") is not None and eski["kalan"] < API_MIN_KREDI:
            simdi = _kredi_sor(anahtar)   # kredi ay başında yenilenmiş olabilir
            if simdi is None or simdi < API_MIN_KREDI:
                k = eski["kalan"] if simdi is None else simdi
                return eski["futbol"], f"kredi azaldığı için önbellekten (kalan {k})"
    fut, hata, kalan = _futbol_cek(anahtar)
    if not fut and eski:
        return eski["futbol"], "çekilemedi, önbellekten"
    API_CACHE.write_text(json.dumps({"zaman": dt.datetime.now(dt.timezone.utc).isoformat(), "kalan": kalan,
                                     "futbol": fut}, ensure_ascii=False), encoding="utf-8")
    return fut, f"açık (futbol {len(fut)} maç, kalan kredi {kalan}" + (f", {hata} hata" if hata else "") + ")"


# ---------- EK ORAN KAYNAKLARI ----------
# Anahtarlar GitHub'da Settings > Secrets > Actions altında, buradaki adlarla saklanır. Koda yazılmaz.
KAYNAK_DENEME = DATA / "kaynak_deneme.json"
KAYNAKLAR = [
    # ad, gizli anahtar adı, ne işe yarar, anahtar nasıl gönderilir, denenecek adresler
    ("The Odds API", "ODDS_API_KEY", "MS ve 2,5 Alt/Üst", None, []),
    ("Bzzoiro", "BZZOIRO_KEY", "3,5 Üst, KG ve 60'tan fazla lig", "Token", [
        ("ligler", "https://sports.bzzoiro.com/api/v2/leagues/", {}),
        ("maclar", "https://sports.bzzoiro.com/api/v2/events/", {"date_from": "{bugun}", "date_to": "{yarin}"}),
        ("oranlar", "https://sports.bzzoiro.com/api/v2/odds/", {"market": "over_under_35"})]),
    ("OddsPapi", "ODDSPAPI_KEY", "Özel bahisler (İY/MS ve 6+ gol denenecek)", "apiKey", [
        ("ligler", "https://api.oddspapi.io/v4/tournaments", {"sportId": 10}),
        ("bahisler", "https://api.oddspapi.io/v4/markets", {"sportId": 10}),
        ("oranlar", "https://api.oddspapi.io/v4/odds-by-tournaments", {"tournamentIds": "17", "bookmaker": "bet365"})]),
    ("dino.markets", "DINO_KEY", "Süper Lig ve alt liglerde MS, Alt/Üst", "Bearer", [
        ("ligler", "https://api.dino.markets/v2/leagues", {}),
        ("oranlar", "https://api.dino.markets/v2/odds",
         {"league": "epl", "markets": "moneyline_3way,total", "alternates": "true", "limit": 2})]),
]


def _kirp(x, d=0):
    """Yanıtın yapısını göstermeye yetecek kadarını bırakır."""
    if isinstance(x, dict):
        o = {str(k): _kirp(v, d + 1) for k, v in list(x.items())[:40]}
        if len(x) > 40:
            o["_tum_anahtarlar"] = [str(k) for k in x][:1500]
        return o
    if isinstance(x, list):
        return [_kirp(v, d + 1) for v in x[:3]] + ([f"_toplam {len(x)}"] if len(x) > 3 else [])
    return x[:200] if isinstance(x, str) else x


def _katalog(x):
    """Lig ve bahis adları listesini yalnızca düz alanlarıyla saklar."""
    if isinstance(x, dict):
        x = next((v for v in x.values() if isinstance(v, list)), [x])
    return [{k: v for k, v in y.items() if isinstance(v, (str, int, float)) and v not in ("", 0)} for y in x
            if isinstance(y, dict)][:1500]


def kaynak_dene():
    """Anahtarı tanımlı her yeni kaynağı bir kez dener, yanıtın yapısını kaydeder. Başarılı kaynak yeniden denenmez,
    böylece ücretsiz sorgu hakkı harcanmaz. Anahtar hiçbir zaman dosyaya veya kayda yazılmaz."""
    try:
        eski = json.loads(KAYNAK_DENEME.read_text(encoding="utf-8")) if KAYNAK_DENEME.exists() else {}
    except Exception:
        eski = {}
    bugun, durum = bugun_tr(), []
    tarih = {"bugun": bugun.isoformat(), "yarin": (bugun + dt.timedelta(days=1)).isoformat()}
    for ad, gizli, ne, tip, adresler in KAYNAKLAR:
        anahtar = os.environ.get(gizli, "").strip()
        s = {"ad": ad, "gizli": gizli, "ne": ne}
        if not anahtar:
            durum.append({**s, "durum": "yok"})
            continue
        if not adresler:
            durum.append({**s, "durum": "calisiyor"})
            continue
        k = eski.setdefault(ad, {})
        for isim, url, par in adresler:
            if k.get(isim, {}).get("kod") == 200:
                continue
            par = {a: (b.format(**tarih) if isinstance(b, str) else b) for a, b in par.items()}
            bas = {} if tip == "apiKey" else {"Authorization": f"{tip} {anahtar}"}
            if tip == "apiKey":
                par["apiKey"] = anahtar
            try:
                r = requests.get(url, params=par, headers=bas, timeout=60)
                v = {"kod": r.status_code, "zaman": tarih["bugun"]}
                try:
                    j = r.json()
                    v["yanit"] = _katalog(j) if r.status_code == 200 and isim in ("ligler", "bahisler") else _kirp(j)
                except Exception:
                    v["yanit"] = "JSON değil"
            except Exception as e:
                v = {"kod": 0, "zaman": tarih["bugun"], "yanit": type(e).__name__}
            k[isim] = json.loads(json.dumps(v, ensure_ascii=False).replace(anahtar, "***"))
            print(f"kaynak denemesi: {ad} / {isim}: {v['kod']}")
            time.sleep(2)
        durum.append({**s, "durum": "calisiyor" if k["oranlar"]["kod"] == 200 else "hata", "kod": k["oranlar"]["kod"]})
    KAYNAK_DENEME.write_text(json.dumps(eski, ensure_ascii=False), encoding="utf-8")
    return durum


BZ = "https://sports.bzzoiro.com/api/v2"
BZ_CACHE = DATA / "bzzoiro.json"
BZ_MIN_SITE = 5       # 3,5 Üst ortalaması en az kaç siteden gelsin
BZ_LIG = [            # Bzzoiro lig adı -> veri dosyasındaki lig kodu (ülke, ad kalıbı, kod)
    ("england", r"premier league", "E0"), ("england", r"championship", "E1"), ("england", r"league one", "E2"),
    ("england", r"league two", "E3"), ("england", r"national league", "EC"), ("spain", r"la ?liga( ea sports)?", "SP1"),
    ("spain", r"(la ?liga 2|la ?liga hypermotion|segunda.*)", "SP2"), ("germany", r"bundesliga", "D1"),
    ("germany", r"2\. ?bundesliga", "D2"), ("italy", r"serie a", "I1"), ("italy", r"serie b", "I2"),
    ("france", r"ligue 1", "F1"), ("france", r"ligue 2", "F2"), ("netherlands", r"eredivisie", "N1"),
    ("belgium", r"pro league", "B1"), ("portugal", r"(liga portugal|primeira liga)( betclic)?", "P1"),
    ("t[uü]rk.*", r".*s[uü]per lig.*", "T1"), ("greece", r"(greek )?super league( 1)?", "G1"),
    ("scotland", r"(scottish )?premiership", "SC0"), ("scotland", r"(scottish )?championship", "SC1"), ("scotland", r"(scottish )?league one", "SC2"),
    ("scotland", r"(scottish )?league two", "SC3")]


def _bz_sayfalar(yol, par, anahtar, en_cok=60):
    out, url = [], f"{BZ}/{yol}/"
    for _ in range(en_cok):
        r = requests.get(url, params=par, headers={"Authorization": f"Token {anahtar}"}, timeout=60)
        if r.status_code == 400 and par and par.get("limit", 0) > 50:    # sayfa boyu sınırı aşılmışsa küçült
            par = {**par, "limit": 50}
            continue
        r.raise_for_status()
        j = r.json()
        out += j.get("results", [])
        url, par = j.get("next"), None
        if not url or not url.startswith(BZ):
            break
        time.sleep(0.2)
    return out


def bzzoiro_veri(takimlar):
    """Önümüzdeki 7 günün maçları için, sitelerin ortalama 3,5 Üst / Alt oranı. Ulaşılamazsa son kayıt kullanılır."""
    anahtar = os.environ.get("BZZOIRO_KEY", "").strip()
    if not anahtar:
        return []
    try:
        ligler = {}
        for x in _bz_sayfalar("leagues", {"limit": 200}, anahtar):
            ulke, ad = str(x.get("country") or "").lower(), str(x.get("name") or "")
            kod = next((k for u, a, k in BZ_LIG if re.fullmatch(u, ulke) and re.fullmatch(a, ad.lower())), None)
            ligler[x["id"]] = kod or f"{x.get('country') or ''} {ad}".strip()
        b = bugun_tr()
        mac = {x["id"]: x for x in _bz_sayfalar("events", {"date_from": b.isoformat(), "limit": 200,
                                                         "date_to": (b + dt.timedelta(days=7)).isoformat()}, anahtar)
               if x.get("status") == "notstarted"}
        oran = {}
        for x in _bz_sayfalar("odds", {"market": "over_under_35", "limit": 200}, anahtar):
            if x.get("event_id") in mac and x.get("line") == 3.5 and (x.get("bookmaker_count") or 0) >= BZ_MIN_SITE:
                oran.setdefault(x["event_id"], {})[x["outcome"]] = (float(x["decimal_odds"]), x["bookmaker_count"])
        out = []
        for i, o in oran.items():
            if not {"over", "under"} <= set(o) or min(o["over"][0], o["under"][0]) <= 1:
                continue
            m, u, a = mac[i], o["over"][0], o["under"][0]
            t = dt.datetime.fromisoformat(m["event_date"]).astimezone(dt.timezone.utc)
            out.append({"Gun": (t + _TR_SAAT).date().isoformat(), "Bas": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "Lig": ligler.get(m["league_id"], ""), "EvO": m["home_team"], "DepO": m["away_team"],
                        "O35": round(u, 2), "U35": round(1 / u / (1 / u + 1 / a) * 100, 2), "Site": o["over"][1]})
        BZ_CACHE.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"Bzzoiro: {len(mac)} maç, {len(out)} maçta gerçek 3,5 Üst oranı")
    except Exception as e:
        print(f"Bzzoiro okunamadı ({type(e).__name__}), son kayıt kullanılacak")
        try:
            out = json.loads(BZ_CACHE.read_text(encoding="utf-8"))
        except Exception:
            return []
    for x in out:
        t = takimlar.get(x["Lig"], set())
        x["Ev"], x["Dep"] = takim_esle(x["EvO"], t, 0.7, False), takim_esle(x["DepO"], t, 0.7, False)
        if x["Ev"] == x["Dep"]:
            x["Ev"], x["Dep"] = x["EvO"], x["DepO"]
    return out


DINO_CACHE = DATA / "dino.json"
DINO_TTL_SAAT = 20    # günde bir çekilir; ücretsiz hak ayda 2.500 kredi, her maç 1 kredi
DINO_GUN = 3          # kaç gün sonrasına kadar
DINO_LIG = {"T1": "turkey_super_league", "TFF1": "turkey_1_lig", "B1": "belgium_first_div", "P1": "portugal_primeira_liga",
            "N1": "netherlands_eredivisie", "SC0": "spl", "E1": "efl_champ", "I2": "italy_serie_b",
            "SP2": "spain_segunda_division", "D2": "germany_bundesliga2", "F2": "france_ligue_two",
            "G1": "greece_super_league"}


def dino_veri(takimlar):
    """Süper Lig ve ek ligler için tek tek sitelerin MS ve 2,5 Alt/Üst oranları (The Odds API biçiminde)."""
    anahtar = os.environ.get("DINO_KEY", "").strip()
    if not anahtar:
        return []
    simdi = dt.datetime.now(dt.timezone.utc)
    try:
        eski = json.loads(DINO_CACHE.read_text(encoding="utf-8"))
    except Exception:
        eski = {"zaman": "2000-01-01T00:00:00+00:00", "mac": []}
    if (simdi - dt.datetime.fromisoformat(eski["zaman"])).total_seconds() / 3600 >= DINO_TTL_SAAT:
        out, iyi = [], 0
        for lig, ad in DINO_LIG.items():
            try:
                r = requests.get("https://api.dino.markets/v2/odds", headers={"Authorization": f"Bearer {anahtar}"}, timeout=60,
                                 params={"league": ad, "markets": "moneyline_3way,total", "limit": 25,
                                         "start_before": (simdi + dt.timedelta(days=DINO_GUN)).strftime("%Y-%m-%dT%H:%M:%SZ")})
                r.raise_for_status()
                iyi += 1
                for e in r.json().get("events", []):
                    if e.get("live") or e.get("status") != "scheduled":
                        continue
                    kit, gorulen = {}, set()
                    for b in e.get("books", []):
                        o = {}
                        for mk in b.get("markets", []):
                            if mk.get("period") != "game" or mk.get("paused"):
                                continue
                            f = {x["side"]: float(x["price"]) for x in mk.get("outcomes", []) if x.get("price") and x.get("side")}
                            if mk["key"] == "moneyline_3way" and {"home", "draw", "away"} <= set(f):
                                o.update({"MS 1": f["home"], "MS X": f["draw"], "MS 2": f["away"]})
                            elif mk["key"] == "total" and mk.get("line") == "2.5" and {"over", "under"} <= set(f):
                                o.update({"Üst 2.5": f["over"], "Alt 2.5": f["under"]})
                        iz = (o.get("MS 1"), o.get("MS X"), o.get("MS 2"))
                        if None in iz or iz in gorulen:     # aynı oranı kopyalayan kardeş siteler bir kez sayılır
                            continue
                        gorulen.add(iz)
                        kit[b.get("name") or b["key"]] = o
                    if kit:
                        t = dt.datetime.fromisoformat(e["start_time"].replace("Z", "+00:00"))
                        out.append({"Gun": (t + _TR_SAAT).date().isoformat(), "Tarih": (t + _TR_SAAT).date().isoformat(), "Lig": lig,
                                    "Ev": e["home"]["name"], "Dep": e["away"]["name"], "kitap": kit,
                                    "piyasa": {"Max": {}, "Avg": {}}, "Bas": t.strftime("%Y-%m-%dT%H:%M:%SZ")})
            except Exception as h:
                print(f"dino.markets hatası ({lig}): {type(h).__name__} {getattr(getattr(h, 'response', None), 'status_code', '')}")
            time.sleep(0.7)
        print(f"dino.markets: {len(out)} maç, {iyi}/{len(DINO_LIG)} lig")
        if iyi:
            eski = {"zaman": simdi.isoformat(), "mac": out}
            DINO_CACHE.write_text(json.dumps(eski, ensure_ascii=False), encoding="utf-8")
    for x in eski["mac"]:
        t = takimlar.get(x["Lig"], set())
        x["Ev"], x["Dep"] = takim_esle(x["Ev"], t, 0.65, False), takim_esle(x["Dep"], t, 0.65, False)
    return [x for x in eski["mac"] if x["Ev"] != x["Dep"]]


def u35_gercek(ozel, bz):
    """Modelin 3,5 Üst tahmininin yerine, varsa sitelerin gerçek oranını koyar; listede olmayan maçları ekler."""
    var = {}
    for x in ozel:
        var.setdefault((x["Ev"], x["Dep"]), []).append(x)
    for y in bz:
        x = next((x for x in var.get((y["Ev"], y["Dep"]), []) if gun_fark(x["Gun"], y["Gun"]) <= 1), None)
        if x is None:
            ozel.append({k: y[k] for k in ("Gun", "Lig", "Ev", "Dep", "Bas", "U35", "O35", "Site")})
        else:
            x.update({"U35": y["U35"], "O35": y["O35"], "Site": y["Site"], "Bas": x.get("Bas") or y["Bas"]})
    return ozel


def gun_fark(a, b):
    try:
        return abs((pd.Timestamp(a) - pd.Timestamp(b)).days)
    except Exception:
        return 99


def birlestir(fd, api):
    """API'deki maçları takım adı benzerliğiyle football-data maçlarına ekler."""
    for e in api:
        en, skor = None, 0.0
        for m in fd:
            if gun_fark(m["Gun"], e["Gun"]) > 1:
                continue
            sk = min(benzer(m["Ev"], e["Ev"]), benzer(m["Dep"], e["Dep"]))
            if sk > skor:
                en, skor = m, sk
        if en is not None and skor >= 0.72:
            for k, o in e["kitap"].items():
                en["kitap"].setdefault(k, o)   # aynı kitapçı iki kez sayılmaz
        else:
            fd.append(e)
    return fd


def ref_hesapla(tam, secs):
    """Adil (marjsız) olasılık: Pinnacle varsa o, yoksa kitapçıların ortancası."""
    def adil(o):
        t = sum(1 / o[x] for x in secs)
        return {x: (1 / o[x]) / t for x in secs}

    if "Pinnacle" in tam:
        return adil(tam["Pinnacle"]), "Pinnacle"
    per = [adil(o) for o in tam.values()]
    med = {x: statistics.median(p[x] for p in per) for x in secs}
    t = sum(med.values())
    return {x: v / t for x, v in med.items()}, "Piyasa ortancası"


def karsilastir(m):
    sonuc = []
    for grup, secs in GRUP.items():
        tam = {k: o for k, o in m["kitap"].items() if all(s in o for s in secs)}
        if len(tam) < MIN_KITAP:
            continue

        ref, refad = ref_hesapla(tam, secs)
        for s in secs:
            vals = {k: o[s] for k, o in tam.items()}
            ky, kd = max(vals, key=vals.get), min(vals, key=vals.get)
            orta = statistics.median(vals.values())
            sonuc.append({
                "Tarih": m["Tarih"], "Lig": m["Lig"], "Ev": m["Ev"], "Dep": m["Dep"], "Secenek": s,
                "EnYuksek": vals[ky], "EnYuksekKitap": ky, "Ortanca": round(orta, 3),
                "EnDusuk": vals[kd], "EnDusukKitap": kd, "KitapSayisi": len(vals),
                "Fark": round(vals[ky] / orta - 1, 3), "Deger": round(vals[ky] * ref[s], 3),
                "Referans": refad, "AdilYuzde": round(ref[s] * 100, 1),
                "PiyasaMax": m["piyasa"]["Max"].get(s), "PiyasaOrt": m["piyasa"]["Avg"].get(s),
                "RefOran": round(tam["Pinnacle"][s], 3) if "Pinnacle" in tam else round(orta, 3),
            })
    return sonuc




SKOR_ESIK = 12      # favorinin 4-1 skoru için adil oran bu değerin altındaysa listele
KG_FARK = 0.1       # "İY KG var" ile "İY KG yok + 2Y KG var" adil oranları arasındaki en büyük fark
LIFT_ESIK = 1.25   # piyasaya göre olasılık, son 3 yıl taban sıklığının en az 1.25 katıysa listele
PAZAR_AD = {"KG": "İki yarıda da KG", "P12": "İY Ev / MS Deplasman",
            "P21": "İY Deplasman / MS Ev", "U6": "Toplam 6+ gol"}


def ft_olasilik(lh, la, n=12):
    g = np.arange(n + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    return (np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum(), m[np.add.outer(g, g) >= 3].sum())


def piyasa_lambda(adil, ilk):
    """Piyasanın (1-X-2 ve varsa alt/üst 2.5) adil olasılıklarını veren maç sonu gol beklentileri."""
    ms, ou = adil["MS"], adil.get("OU")

    def kayip(x):
        lh, la = np.exp(x)
        p1, px, p2, po = ft_olasilik(lh, la)
        k = (p1 - ms["MS 1"]) ** 2 + (px - ms["MS X"]) ** 2 + (p2 - ms["MS 2"]) ** 2
        if ou:
            k += (po - ou["Üst 2.5"]) ** 2
        return k + 1e-4 * (np.log(lh / ilk[0]) ** 2 + np.log(la / ilk[1]) ** 2)

    r = minimize(kayip, np.log(ilk), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-10})
    return np.exp(r.x)


def kupon_sec(tum, n):
    """Her maçtan en güçlü tek pazarı seçip, en güçlü n maçlık kupon listesi kurar."""
    en = {}
    for x in tum:
        skor = x["Kat"] if x["Kat"] is not None else x["P"]
        k = (x["Tarih"], x["Ev"], x["Dep"])
        if k not in en or skor > en[k][0]:
            en[k] = (skor, x)
    secim = [x for _, x in sorted(en.values(), key=lambda t: t[0], reverse=True)[:n]]
    secim.sort(key=lambda x: (gun_str(x["Tarih"]), x["Ev"]))
    prod = 1.0
    for x in secim:
        prod *= x["P"] / 100
    return {"n": n, "maclar": [{"Ev": x["Ev"], "Dep": x["Dep"], "Tarih": x["Tarih"], "Lig": x["Lig"],
                               "Pazar": x["Pazar"], "P": x["P"],
                               "Zayif": x["Kat"] is not None and x["Kat"] < LIFT_ESIK} for x in secim],
            "Bir": round(1 / prod) if secim and prod > 0 else None}


def adaylar(maclar, ort, guc, gecmis):
    """Geçmiş veriden öğrenilen model, güncel kitapçı oranlarına göre ayarlanır.
    Her maç ve dört pazar için bir aday satırı döner."""
    taban = {}
    if gecmis:
        for x in gecmis["lig"]:
            taban[x["Lig"]] = x
    out, ozel = [], []
    for m in maclar:
        tam = {}
        for grup, secs in GRUP.items():
            t = {k: o for k, o in m["kitap"].items() if all(sn in o for sn in secs)}
            if len(t) >= MIN_KITAP:
                tam[grup] = ref_hesapla(t, secs)[0]
        if "MS" not in tam:
            continue
        hist = None
        if m["Ev"] in guc and m["Dep"] in guc:
            hl = hist_lambda(m["Ev"], m["Dep"], ort, guc)
            hist = olasilik_l(hl)
            ilk = (hl["h1"] + hl["h2"], hl["a1"] + hl["a2"])
            sh, sa = hl["h1"] / (hl["h1"] + hl["h2"]), hl["a1"] / (hl["a1"] + hl["a2"])
        else:
            ilk = (1.4, 1.1)
            sh, sa = ort["h1"] / (ort["h1"] + ort["h2"]), ort["a1"] / (ort["a1"] + ort["a2"])
        lh, la = piyasa_lambda(tam, ilk)
        yl = {"h1": lh * sh, "h2": lh * (1 - sh), "a1": la * sa, "a2": la * (1 - sa)}
        p = olasilik_l(yl)
        # favori takımın 4-1 skoru ve yarı bazlı KG karşılaştırması
        fav_ev = tam["MS"]["MS 1"] >= tam["MS"]["MS 2"]
        g = np.arange(13)
        pm = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        ps = float(pm[4, 1] if fav_ev else pm[1, 4])
        kg1 = float((1 - np.exp(-yl["h1"])) * (1 - np.exp(-yl["a1"])))
        kg2 = float((1 - np.exp(-yl["h2"])) * (1 - np.exp(-yl["a2"])))
        k2 = (1 - kg1) * kg2
        if ps > 0 and kg1 > 0 and k2 > 0:
            ozel.append({"Tarih": m["Tarih"], "Gun": gun_str(m["Tarih"]), "Lig": m["Lig"], "Ev": m["Ev"],
                         "Dep": m["Dep"], "FavAd": m["Ev"] if fav_ev else m["Dep"],
                         "Skor": "4-1" if fav_ev else "1-4", "SkorAdil": round(1 / ps, 1),
                         "Kg1Adil": round(1 / kg1, 2), "Kg1Yok2Adil": round(1 / k2, 2),
                         "KgFark": round(abs(1 / kg1 - 1 / k2), 3),
                         "U35": round(float(p["U35"]) * 100, 2), "Bas": m.get("Bas", "")})
        tb = taban.get(m["Lig"]) or taban.get("Tümü")
        for k, ad in PAZAR_AD.items():
            if p[k] <= 0:
                continue
            tbv = tb[k] if tb else None
            out.append({"Tarih": m["Tarih"], "Gun": gun_str(m["Tarih"]), "Lig": m["Lig"], "Ev": m["Ev"],
                        "Dep": m["Dep"], "Pazar": ad,
                        "P": round(float(p[k]) * 100, 2), "Adil": round(1 / float(p[k]), 2),
                        "PHist": None if hist is None else round(float(hist[k]) * 100, 2),
                        "Taban": tbv, "Kat": round(float(p[k]) * 100 / tbv, 2) if tbv else None,
                        "Beklenti": f"{lh:.2f}-{la:.2f}"})
    return out, ozel


def pencere_tahmin(aday):
    """Bir dönemin adaylarından: pazar başına en iyi 8 maç ve 6/7 maçlık kupon listeleri."""
    tum = list(aday)
    out = list(aday)
    if any(x["Kat"] is not None for x in out):
        out = [x for x in out if x["Kat"] is not None and x["Kat"] >= LIFT_ESIK]
        out.sort(key=lambda x: x["Kat"], reverse=True)
    else:
        out.sort(key=lambda x: x["P"], reverse=True)
    son = []
    for ad in PAZAR_AD.values():
        sec = sorted([x for x in out if x["Pazar"] == ad][:8], key=lambda x: (gun_str(x["Tarih"]), x["Ev"]))
        for x in sec:
            x["Guc"] = "Güçlü" if (x["Kat"] or 0) >= 1.6 else "Orta"
            son.append(x)
    return son, {"k6": kupon_sec(tum, 6), "k7": kupon_sec(tum, 7)}


OG = DATA / "oran_gecmisi.csv"
HAREKET_ESIK = 0.05   # referans oran ilk kayda göre %5 veya fazla değiştiyse listele


UYARI_GUN = 3        # kaç gün içindeki değişime bakılsın
UYARI_PUAN = 0.05    # kazanma ihtimali bu kadar (5 puan) kayarsa maç olağandışı sayılır


def olagandisi(bugun=None):
    """Son UYARI_GUN günde 1-X-2 ihtimali UYARI_PUAN ve üzeri kayan, oynanmamış maçlar.
    Çoğu zaman sakatlık, kadro veya hava haberidir; şike kanıtı DEĞİLDİR. Bu maçlar kuponlara alınmaz."""
    if not OG.exists():
        return {}
    bugun, sec, out = bugun or bugun_tr(), list(SEC_1X2), {}
    h = pd.read_csv(OG)
    h = h[h["Secenek"].isin(sec)]
    if h.empty:
        return {}
    t = h.pivot_table(index=["Gun", "Ev", "Dep", "Kayit"], columns="Secenek", values="Oran", aggfunc="last")
    if not set(sec) <= set(t.columns):
        return {}
    t = 1 / t[sec].dropna()
    t = t.div(t.sum(axis=1), axis=0).reset_index()
    for (g, ev, dep), x in t.groupby(["Gun", "Ev", "Dep"]):
        g = gun_str(g)
        if g < bugun.isoformat():
            continue
        x = x.sort_values("Kayit")
        son = x.iloc[-1]
        sinir = (pd.Timestamp(son["Kayit"]) - pd.Timedelta(days=UYARI_GUN)).strftime("%Y-%m-%d")
        if gun_fark(son["Kayit"], bugun) > UYARI_GUN:
            continue
        en = None
        for _, e in x[(x["Kayit"] >= sinir) & (x["Kayit"] < son["Kayit"])].iterrows():
            for k in sec:
                f = float(son[k] - e[k])
                if en is None or abs(f) > abs(en[3]):
                    en = [k, round(float(e[k]) * 100, 1), round(float(son[k]) * 100, 1), f]
        if en and abs(en[3]) >= UYARI_PUAN:
            out[f"{g}|{ev}|{dep}"] = en[:3]
    return out


OYNA_PUAN = 0.05     # bir takımın kazanma ihtimali ilk kayda göre en az 5 puan arttıysa "oynanabilir"


def oynanabilir(adil, bugun=None):
    """Oranı belirgin düşen (kazanma ihtimali artan) takımlar; yalnızca oynanmamış ve oranı güncel maçlar.
    34.551 maçlık denemede bu takımlar yeni oranın gösterdiğinden de sık kazandı (beklenen %51,5, gerçek %54,9)."""
    if not OG.exists():
        return []
    bugun, sec, out = bugun or bugun_tr(), list(SEC_1X2), []
    mac = {(z["Gun"], z["Ev"], z["Dep"]): z for z in adil if not basladi(z.get("Bas"))}
    h = pd.read_csv(OG)
    t = h[h["Secenek"].isin(sec)].pivot_table(index=["Gun", "Ev", "Dep", "Kayit"], columns="Secenek", values="Oran", aggfunc="last")
    if t.empty or not set(sec) <= set(t.columns):
        return []
    t = 1 / t[sec].dropna()
    t = t.div(t.sum(axis=1), axis=0).reset_index()
    for (g, ev, dep), x in t.groupby(["Gun", "Ev", "Dep"]):
        z = mac.get((gun_str(g), ev, dep))
        if not z:
            continue
        x = x.sort_values("Kayit")
        ilk, son = x.iloc[0], x.iloc[-1]
        if gun_fark(son["Kayit"], bugun) > 3:
            continue
        for s, kod in (("MS 1", "MS1"), ("MS 2", "MS2")):
            if son[s] - ilk[s] >= OYNA_PUAN and son[s] >= 0.30:   # %30 altında işaret çalışmıyor
                out.append({**{k: z.get(k, "") for k in ("Gun", "Lig", "Ev", "Dep", "Bas")}, "Pazar": kod, "Ilk": round(float(ilk[s]) * 100, 1),
                            "P": round(float(son[s]) * 100, 2), "Oran": round(0.94 / float(son[s]), 2), "IlkGun": ilk["Kayit"]})
    return sorted(out, key=lambda q: (q["Gun"], q["Bas"] or "z"))


def hareket(tum, bugun=None):
    """Her gün oranları kaydeder; ilk kayda göre en çok düşen/yükselen seçenekleri bulur.
    Oranın düşmesi o seçeneğe para geldiğinin (veya haber gelmesinin) göstergesidir.
    Gerçek bahis tutarı/hacmi bilgisi DEĞİLDİR."""
    bugun = (bugun or dt.date.today()).isoformat()
    kol = ["Kayit", "Gun", "Ev", "Dep", "Secenek", "Oran"]
    eski = pd.read_csv(OG) if OG.exists() else pd.DataFrame(columns=kol)
    yeni = pd.DataFrame([{"Kayit": bugun, "Gun": x["Tarih"], "Ev": x["Ev"], "Dep": x["Dep"],
                          "Secenek": x["Secenek"], "Oran": x["RefOran"]} for x in tum], columns=kol)
    eski = yeni if eski.empty else (eski if yeni.empty else pd.concat([eski, yeni], ignore_index=True))
    eski[["Ev", "Dep"]] = eski[["Ev", "Dep"]].replace(AD_DEGISEN)   # eski kayıtlar yeni takım adına taşınır
    eski["Oran"] = pd.to_numeric(eski["Oran"], errors="coerce")
    eski = eski.dropna(subset=["Oran"]).drop_duplicates(["Kayit", "Gun", "Ev", "Dep", "Secenek"], keep="last")
    sinir = (pd.Timestamp(bugun) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    eski = eski[eski["Kayit"] >= sinir]
    eski.to_csv(OG, index=False)
    out = []
    for (g, ev, dep, sec), grp in eski.groupby(["Gun", "Ev", "Dep", "Secenek"]):
        grp = grp.sort_values("Kayit")
        if grp["Kayit"].nunique() < 2 or grp.iloc[-1]["Kayit"] != bugun:
            continue
        ilk, son = grp.iloc[0], grp.iloc[-1]
        d = son["Oran"] / ilk["Oran"] - 1
        if abs(d) >= HAREKET_ESIK:
            out.append({"Tarih": g, "Ev": ev, "Dep": dep, "Secenek": sec,
                        "Ilk": round(float(ilk["Oran"]), 3), "IlkGun": ilk["Kayit"],
                        "Son": round(float(son["Oran"]), 3), "Degisim": round(float(d), 3)})
    out.sort(key=lambda x: abs(x["Degisim"]), reverse=True)
    return sorted(out[:100], key=lambda x: (gun_str(x["Tarih"]), x["Ev"], x["Secenek"]))


ARSIV = DATA / "arsiv.json"


def pencere(gun_iso):
    """Sabit dönemler: Salı-Çarşamba-Perşembe ve Cuma-Cumartesi-Pazar-Pazartesi."""
    d = dt.date.fromisoformat(gun_iso)
    w = d.weekday()  # Pazartesi=0 ... Pazar=6
    if 1 <= w <= 3:
        bas = d - dt.timedelta(days=w - 1)
        return bas.isoformat(), (bas + dt.timedelta(days=2)).isoformat(), "Salı-Çarşamba-Perşembe"
    bas = d - dt.timedelta(days=(w - 4) % 7)
    return bas.isoformat(), (bas + dt.timedelta(days=3)).isoformat(), "Cuma-Cumartesi-Pazar-Pazartesi"


def bugun_tr():
    """Türkiye saatiyle bugünün tarihi."""
    return (dt.datetime.now(dt.timezone.utc) + _TR_SAAT).date()


def arsiv_guncelle(paket, bugun=None):
    """Maç başına son analizi saklar. Günü geçen maçlar listelerden silinir; bugünün maçları gün bitene kadar kalır."""
    bugun = bugun or bugun_tr()
    try:
        eski = json.loads(ARSIV.read_text(encoding="utf-8")) if ARSIV.exists() else {}
    except Exception:
        eski = {}
    # fikstür gelince takım adı değişebilir (Coventry City -> Coventry): aynı maçın eski adlı kaydı silinir
    yeni = [k.split("|") for k in paket]
    def yeni_ad(k):
        g, ev, dep = k.split("|")
        return f"{g}|{AD_DEGISEN.get(ev, ev)}|{AD_DEGISEN.get(dep, dep)}"

    eski = {k: v for k, v in eski.items() if k in paket or yeni_ad(k) == k and not any(
        gun_fark(k.split("|")[0], g) <= 1 and min(benzer(k.split("|")[1], ev), benzer(k.split("|")[2], dep)) >= 0.72
        for g, ev, dep in yeni)}
    eski.update(paket)
    sinir = bugun.isoformat()
    eski = {k: v for k, v in eski.items() if v.get("gun", "") >= sinir}
    ARSIV.write_text(json.dumps(eski, ensure_ascii=False), encoding="utf-8")
    return eski


MARJ = {"U35": 1.18, "KG": 1.25, "P12": 1.3, "P21": 1.3, "U6": 1.25}   # iddaa oranı tahmini için bahis payı
KARNE = DATA / "karne.json"
KARNE_TUR = {"o1": "Ters oranlar, tek tek", "s3": "İstatistik kuponu", "h4": "Yüksek oranlılar, tek tek", "t1": "Tavsiyeler, tek tek", "t2": "2 maçlık tavsiye kuponu", "t3": "3 maçlık tavsiye kuponu", "k2": "2 maçlık 3,5 Üst", "k20": "20 oranlı 3,5 Üst", "k6": "6 maçlık liste", "k7": "7 maçlık liste"}


def basladi(bas):
    return bool(bas) and bas <= dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tahmini_oran(p, kod):
    """p yüzde. Oran bilinmediği için adil orandan bahis payı düşülerek tahmin edilir."""
    return round(max(1.05, 100 / p / MARJ[kod]), 2)


def oran35(x):
    """Sitelerin gerçek ortalama oranı; yoksa tahmin."""
    return x.get("O35") or tahmini_oran(x["U35"], "U35")


def kupon35(liste, alt, ust, adet=None):
    """Toplam tahmini oranı alt-ust arasında kalan, en zayıf maçı en güçlü olan 3,5 Üst kuponu."""
    a, en, sec = [x for x in liste if x["U35"] >= 20][:12], None, []
    for n in ([adet] if adet else range(1, 9)):
        for v in itertools.combinations(a, n):
            o = p = 1.0
            for x in v:
                o *= oran35(x)
                p *= x["U35"] / 100
            puan = (min(x["U35"] for x in v), p)
            if alt <= o <= ust and (en is None or puan > en):
                en, sec = puan, list(v)
    if not sec:
        sec = a[:adet or 8] if len(a) >= (adet or 1) else []
    return [{"Gun": x["Gun"], "Lig": x["Lig"], "Ev": x["Ev"], "Dep": x["Dep"], "Bas": x["Bas"], "Pazar": "U35",
             "P": x["U35"], "Oran": oran35(x), "Site": x.get("Site") or 0} for x in sec]


def karne_guncelle(kuponlar, tum, bugun=None):
    """İlk maçı bugün olan kuponu, maçları başlamadan kaydeder ve sonuçlar geldikçe işaretler.
    Maçı başlayan kupon bir daha değiştirilmez."""
    g = (bugun or bugun_tr()).isoformat()
    try:
        k = json.loads(KARNE.read_text(encoding="utf-8")) if KARNE.exists() else {}
    except Exception:
        KARNE.rename(KARNE.with_suffix(".bozuk"))
        k = {}
    for tur, ayak in kuponlar:
        if not ayak or min(x["Gun"] for x in ayak) != g or any(basladi(x["Bas"]) for x in ayak):
            continue
        eski = k.get(f"{g}|{tur}")
        if eski and (eski["durum"] or any(basladi(x["Bas"]) for x in eski["ayak"])):
            continue
        k[f"{g}|{tur}"] = {"gun": g, "tur": tur, "durum": "", "ayak": [{**x, "s": ""} for x in ayak]}
    acik = [v for v in k.values() if not v["durum"]]
    if acik and tum is not None:
        s = sonuclar(tum)
        s = s[s["Gun"] >= min(x["Gun"] for v in acik for x in v["ayak"])]
        s["y_U35"] = ((s.FTHG + s.FTAG) >= 4).astype(int)
        s["y_U25"], s["y_MS1"], s["y_MS2"] = (x.astype(int) for x in ((s.FTHG + s.FTAG) >= 3, s.FTHG > s.FTAG, s.FTHG < s.FTAG))
        s["y_KV"], s["y_P11"] = (x.astype(int) for x in ((s.FTHG > 0) & (s.FTAG > 0), (s.HTHG > s.HTAG) & (s.FTHG > s.FTAG)))
        son = {}
        for r in s.to_dict("records"):
            son.setdefault((r["HomeTeam"], r["AwayTeam"]), []).append(r)
        for v in acik:
            for x in v["ayak"]:
                m = next((r for r in son.get((x["Ev"], x["Dep"]), []) if gun_fark(r["Gun"], x["Gun"]) <= 3), None)
                if m:
                    x["s"], x["skor"] = ("w" if m["y_" + x["Pazar"]] else "l"), f"{int(m['FTHG'])}-{int(m['FTAG'])}"
                elif not x["s"] and gun_fark(x["Gun"], g) > 14:
                    x["s"] = "v"    # iki haftadır sonucu yok: ertelenmiş sayılır, oranı 1
            d = [x["s"] for x in v["ayak"]]
            if v["tur"] in ("t1", "h4", "o1"):      # tek tek oynanan seçimler kupon değildir
                v["durum"] = "" if "" in d else "b"
                continue
            v["durum"] = "l" if "l" in d else ("" if "" in d else "v" if set(d) == {"v"} else "w")
    KARNE.write_text(json.dumps(k, ensure_ascii=False), encoding="utf-8")
    return sorted(k.values(), key=lambda v: (v["gun"], v["tur"]), reverse=True)


DOGRULUK = DATA / "dogruluk.json"
BANT35 = [0, 20, 30, 40, 50, 101]


def _bantla35(ciftler):
    """[(tahmin yüzdesi, oldu mu)] -> her aralık için [alt, üst, maç, ortalama tahmin, gerçekleşen]"""
    out = []
    for a, b in zip(BANT35, BANT35[1:]):
        g = [(p, y) for p, y in ciftler if a <= p < b]
        if g:
            out.append([a, b, len(g), round(sum(p for p, _ in g) / len(g), 1), round(100 * sum(y for _, y in g) / len(g), 1)])
    return out


def gecmis_deneme(tum):
    """Son iki sezonun maç öncesi ortalama oranlarından 3,5 Üst ihtimali hesaplanıp gerçek sonuçla karşılaştırılır."""
    kol = ["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"]
    if not set(kol) <= set(tum.columns):
        return []
    s = tum[tum["Sezon"].isin(sezon_kodlari(adet=2))]
    o = s[kol].apply(pd.to_numeric, errors="coerce")
    iyi = (o > 1).all(axis=1)
    o, gol = 1 / o[iyi].to_numpy(float), (s["FTHG"] + s["FTAG"])[iyi].to_numpy(float)
    if not len(o):
        return []
    ms, ou = o[:, :3] / o[:, :3].sum(1, keepdims=True), o[:, 3] / o[:, 3:].sum(1)
    hedef = np.column_stack([ms, ou])
    x, g = np.arange(0.2, 4.6, 0.04), np.arange(13)
    f = np.array([poisson.pmf(g, v) for v in x])
    m = np.einsum("ai,bj->abij", f, f).reshape(-1, 13, 13)
    top = np.add.outer(g, g)
    izgara = np.column_stack([np.tril(np.ones((13, 13)), -1).ravel(), np.eye(13).ravel(), np.triu(np.ones((13, 13)), 1).ravel(),
                              (top >= 3).ravel(), (top >= 4).ravel()])
    izgara = m.reshape(len(m), -1) @ izgara
    kare, p = (izgara[:, :4] ** 2).sum(1), []
    for i in range(0, len(hedef), 500):
        p += list(izgara[(kare - 2 * hedef[i:i + 500] @ izgara[:, :4].T).argmin(1), 4] * 100)
    return _bantla35(list(zip(p, gol >= 4)))


def dogruluk_guncelle(ozel, model, tum, bugun=None):
    """Sonucu izlenebilen her maçın tahminini maç başlamadan kaydeder, sonuç gelince karşılaştırır."""
    g = (bugun or bugun_tr()).isoformat()
    try:
        k = json.loads(DOGRULUK.read_text(encoding="utf-8")) if DOGRULUK.exists() else {}
    except Exception:
        DOGRULUK.rename(DOGRULUK.with_suffix(".bozuk"))
        k = {}
    ligler, yeni, saat = set(tum["Lig"]), {}, {}
    for x in model:
        yeni[(x["Gun"], x["Lig"], x["Ev"], x["Dep"])] = {c: round(x[c] * 100, 1) for c in GKOD if x.get(c)}
    for x in ozel:
        a = (x["Gun"], x["Lig"], x["Ev"], x["Dep"])
        yeni.setdefault(a, {})["U35"] = round(x["U35"], 1)
        saat[a] = x.get("Bas") or ""
    for a, t in yeni.items():
        if a[1] in ligler and a[0] and gun_fark(a[0], g) <= 3 and a[0] >= g and not basladi(saat.get(a)):
            ad = "|".join(a)
            if ad in k and a[0] == g and not saat.get(a):   # saati bilinmeyen maç başlamış olabilir: ilk kayıt kalır
                continue
            k[ad] = {"t": t}
    acik = [a for a, v in k.items() if "s" not in v]
    if acik:
        s = sonuclar(tum)
        s = s[s["Gun"] >= (dt.date.fromisoformat(min(a[:10] for a in acik)) - dt.timedelta(days=3)).isoformat()]
        s["y_U35"] = ((s.FTHG + s.FTAG) >= 4).astype(int)
        son = {}
        for r in s.to_dict("records"):
            son.setdefault((r["Lig"], r["HomeTeam"], r["AwayTeam"]), []).append(r)
        for a in acik:
            gun, *mac = a.split("|")
            m = next((r for r in son.get(tuple(mac), []) if gun_fark(r["Gun"], gun) <= 3), None)
            if m:
                k[a]["s"] = {c: int(m["y_" + c]) for c in k[a]["t"]}
            elif gun < g and gun_fark(gun, g) > 21:
                del k[a]
    DOGRULUK.write_text(json.dumps(k, ensure_ascii=False), encoding="utf-8")
    bit = [v for v in k.values() if "s" in v]
    tur = []
    for c in GKOD:
        l = [(v["t"][c], v["s"][c]) for v in bit if c in v["t"]]
        if l:
            tur.append([c, len(l), round(sum(p for p, _ in l) / len(l), 1), round(100 * sum(y for _, y in l) / len(l), 1)])
    return {"canli": _bantla35([(v["t"]["U35"], v["s"]["U35"]) for v in bit if "U35" in v["t"]]), "tur": tur,
            "bekleyen": len(k) - len(bit), "gecmis": gecmis_deneme(tum)}


TAV_P = 0.60          # tavsiye için en düşük tutma ihtimali
TAV_ORAN = 1.25       # bundan düşük oran tavsiye edilmez
TAV_KOL = {"MS1": "AvgH", "MS2": "AvgA", "U25": "Avg>2.5"}


def tavsiye(maclar, uyari=()):
    """Dönem başına, tutma ihtimali yüksek ve oranı çok düşük olmayan seçimler. Her maçtan en güçlü tek seçim."""
    out = {}
    for m in maclar:
        g = gun_str(m["Tarih"])
        if not g or g < bugun_tr().isoformat() or basladi(m.get("Bas")) or f"{g}|{m['Ev']}|{m['Dep']}" in uyari:
            continue
        en = None
        for grup, sec in (("MS", {"MS1": "MS 1", "MS2": "MS 2"}), ("OU", {"U25": "Üst 2.5"})):
            tam = {k: o for k, o in m["kitap"].items() if all(x in o for x in GRUP[grup])}
            if len(tam) < MIN_KITAP:
                continue
            adil = ref_hesapla(tam, GRUP[grup])[0]
            for kod, sn in sec.items():
                ort = sum(o[sn] for o in tam.values()) / len(tam)
                if adil[sn] >= TAV_P and ort >= TAV_ORAN and (en is None or adil[sn] > en["P"] / 100):
                    en = {"Gun": g, "Lig": m["Lig"], "Ev": m["Ev"], "Dep": m["Dep"], "Bas": m.get("Bas", ""), "Pazar": kod,
                          "P": round(adil[sn] * 100, 2), "Oran": round(ort, 2), "Site": len(tam)}
        if en:
            out.setdefault(pencere(g)[0], {})[(en["Ev"], en["Dep"])] = en
    return {b: sorted(l.values(), key=lambda x: x["P"], reverse=True)[:10] for b, l in out.items()}


def adil_liste(maclar, hepsi):
    """iddaa bülteniyle karşılaştırmak için, önümüzdeki 8 günün maçlarında sitelerin payı düşülmüş ihtimaller (yüzde)."""
    bas, son, out = bugun_tr().isoformat(), (bugun_tr() + dt.timedelta(days=8)).isoformat(), {}
    for m in maclar:
        g = gun_str(m["Tarih"])
        if not g or not bas <= g <= son or basladi(m.get("Bas")):
            continue
        a = {}
        for grup, ad in (("MS", {"MS 1": "MS1", "MS X": "MSX", "MS 2": "MS2"}), ("OU", {"Üst 2.5": "U25", "Alt 2.5": "A25"})):
            tam = {k: o for k, o in m["kitap"].items() if all(x in o for x in GRUP[grup])}
            if len(tam) >= MIN_KITAP:
                a.update({ad[k]: round(v * 100, 1) for k, v in ref_hesapla(tam, GRUP[grup])[0].items()})
        if a:
            out[(g, m["Ev"], m["Dep"])] = {"Gun": g, "Lig": m["Lig"], "Ev": m["Ev"], "Dep": m["Dep"], "Bas": m.get("Bas", ""), "a": a}
    for x in hepsi:
        if x.get("O35") and bas <= x["Gun"] <= son and not basladi(x.get("Bas")):
            y = out.setdefault((x["Gun"], x["Ev"], x["Dep"]),
                               {**{k: x.get(k, "") for k in ("Gun", "Lig", "Ev", "Dep", "Bas")}, "a": {}})
            y["Bas"] = y["Bas"] or x.get("Bas", "")
            y["a"].update({"U35": round(x["U35"], 1), "A35": round(100 - x["U35"], 1)})
    return list(out.values())


# Beş sezonun 34 bin maçında, sitelerin MS ve 2,5 Alt/Üst oranından hesaplanan ihtimalin gerçekleşmeye göre düzeltmesi
YUK_KAT = {"KV": 1.0, "P11": 1.0, "U25": 1.0, "KG": 1.0, "U6": 1.0, "P12": 1.15, "P21": 1.25}


def yuksek_oranli(adil, ligler, uyari=()):
    """Dönem başına 4 ayrı maçtan yüksek oranlı seçim: 1 adet 6+ gol, 1 adet 2/1 veya 1/2, 2 adet iki yarıda da KG.
    İkinci çıktı: aynı türden hareketli maçlarda daha sık gelen sonuçlar (KG var, 2,5 Üst, 1/1), başka 3 maçtan."""
    aday = [z for z in adil if {"MS1", "MSX", "MS2", "U25"} <= set(z["a"]) and z["Lig"] in ligler
            and f"{z['Gun']}|{z['Ev']}|{z['Dep']}" not in uyari]
    if not aday:
        return {}, {}
    x, g = np.arange(0.2, 4.6, 0.05), np.arange(11)
    f = np.array([poisson.pmf(g, v) for v in x])
    m = np.einsum("ai,bj->abij", f, f).reshape(-1, 121)
    h, a = np.indices((11, 11))
    izgara = m @ np.column_stack([q.ravel() for q in (h > a, h == a, h < a, h + a > 2)]).astype(float)
    fark = np.arange(-10, 11)

    def farklar(lh, la):
        p, q, d = poisson.pmf(g, lh), poisson.pmf(g, la), np.zeros(21)
        for i in range(11):
            for j in range(11):
                d[i - j + 10] += p[i] * q[j]
        return d
    don = {}
    for z in aday:
        hedef = np.array([z["a"][k] / 100 for k in ("MS1", "MSX", "MS2", "U25")])
        i = int(((izgara - hedef) ** 2).sum(1).argmin())
        lh, la = x[i // len(x)], x[i % len(x)]
        o = np.outer(farklar(lh * .45, la * .45), farklar(lh * .55, la * .55))
        ilk, son = fark[:, None], fark[:, None] + fark[None, :]
        v = [1 - np.exp(-q) for q in (lh * .45, la * .45, lh * .55, la * .55)]
        p = {"KG": float(np.prod(v)), "U6": float(1 - poisson.cdf(5, lh + la)),
             "KV": float((1 - np.exp(-lh)) * (1 - np.exp(-la))), "U25": z["a"]["U25"] / 100, "P11": float(o[(ilk > 0) & (son > 0)].sum()),
             "P12": float(o[(ilk > 0) & (son < 0)].sum()), "P21": float(o[(ilk < 0) & (son > 0)].sum())}
        don.setdefault(pencere(z["Gun"])[0], []).append((z, {k: v * YUK_KAT[k] for k, v in p.items()}))
    out, sik = {}, {}

    def sec(l, turler, dolu, pay):
        liste = []
        for t in turler:
            en = max(((p[k], k, z) for z, p in l for k in t if (z["Ev"], z["Dep"]) not in dolu
                      and (k != "P11" or p["U25"] >= 0.5)), key=lambda q: q[0], default=None)
            if en:
                dolu.add((en[2]["Ev"], en[2]["Dep"]))
                liste.append({**{k: en[2][k] for k in ("Gun", "Lig", "Ev", "Dep", "Bas")}, "Pazar": en[1],
                              "P": round(en[0] * 100, 2), "Oran": round(pay / en[0], 2)})
        return sorted(liste, key=lambda q: -q["P"]) if len(liste) == len(turler) else []
    for b, l in don.items():
        dolu = set()
        for hedef, turler, pay in ((out, (("U6",), ("P21", "P12"), ("KG",), ("KG",)), 0.8), (sik, (("KV",), ("U25",), ("P11",)), 0.93)):
            liste = sec(l, turler, dolu, pay)
            if liste:
                hedef[b] = liste
    return out, sik


def siklik(tum):
    """Yüksek oranlı bahislerin eldeki bütün maçlarda gerçekleşme yüzdesi: [ad, maç, yüzde]"""
    s = tum.dropna(subset=["FTHG", "FTAG", "HTHG", "HTAG"])
    if s.empty:
        return []
    i, f = s.HTHG - s.HTAG, s.FTHG - s.FTAG
    ol = [("İki yarıda da karşılıklı gol", (s.HTHG > 0) & (s.HTAG > 0) & (s.FTHG > s.HTHG) & (s.FTAG > s.HTAG)),
          ("6 ve üzeri gol", s.FTHG + s.FTAG >= 6), ("İlk yarı ev, maç berabere (1/X)", (i > 0) & (f == 0)),
          ("İlk yarı deplasman, maç berabere (2/X)", (i < 0) & (f == 0)),
          ("İlk yarı deplasman, maç ev (2/1)", (i < 0) & (f > 0)), ("İlk yarı ev, maç deplasman (1/2)", (i > 0) & (f < 0))]
    return [[ad, int(len(s)), round(float(v.mean()) * 100, 2)] for ad, v in ol]


def tavsiye_deneme(tum):
    """Aynı kuralın son iki sezondaki sonucu: tek tek seçimler, dönemin en güçlü 3'lü kuponu ve uzun oranlar."""
    kol = ["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"]
    if not set(kol) <= set(tum.columns):
        return {}
    s = sonuclar(tum[tum["Sezon"].isin(sezon_kodlari(adet=2))])
    s[kol] = s[kol].apply(pd.to_numeric, errors="coerce")
    s = s[(s[kol] > 1).all(axis=1)].dropna(subset=["Gun"])
    if s.empty:
        return {}
    t1, t2 = 1 / s.AvgH + 1 / s.AvgD + 1 / s.AvgA, 1 / s["Avg>2.5"] + 1 / s["Avg<2.5"]
    ys = {"MS1": s.FTHG > s.FTAG, "MS2": s.FTHG < s.FTAG, "U25": s.FTHG + s.FTAG > 2}
    ap = {k: 1 / s[c] / (t2 if k == "U25" else t1) for k, c in TAV_KOL.items()}
    h = pd.concat([pd.DataFrame({"mac": s.index, "Gun": s["Gun"], "p": ap[k], "o": s[c], "y": ys[k].astype(int)}) for k, c in TAV_KOL.items()])

    def olc(o, y):
        return [int(len(o)), round(float(y.mean()) * 100, 1), round(float(o.mean()), 2), round(float((o * y).mean()) * 100, 1)]
    uzak = h[h["p"] < 0.30]
    h = h[(h["p"] >= TAV_P) & (h["o"] >= TAV_ORAN)].sort_values("p", ascending=False).drop_duplicates("mac")
    if h.empty:
        return {}
    out = {"tek": olc(h["o"], h["y"]), "uzak": olc(uzak["o"], uzak["y"])}
    don = h["Gun"].map(lambda x: pencere(x)[0])
    for ad, adet in (("iki", 2), ("kupon", 3)):
        kup = [(g["o"].head(adet).prod(), g["y"].head(adet).prod()) for _, g in h.groupby(don) if len(g) >= adet]
        if kup:
            k = pd.DataFrame(kup, columns=["o", "y"])
            out[ad] = olc(k["o"], k["y"])
    return out


def u35_listesi(ozel, uyari=()):
    """3,5 Üst kuponu için dönem başına, ihtimali en yüksek 20 maç."""
    out = {}
    for x in ozel:
        if x["Gun"] >= bugun_tr().isoformat() and f"{x['Gun']}|{x['Ev']}|{x['Dep']}" not in uyari \
                and not basladi(x.get("Bas")):
            out.setdefault(pencere(x["Gun"])[0], []).append({k: x.get(k, "") for k in ("Gun", "Lig", "Ev", "Dep", "U35", "Bas", "O35", "Site")})
    return {b: sorted(l, key=lambda x: x["U35"], reverse=True)[:30] for b, l in out.items()}


ESAD = {"paris saint germain": "Paris SG", "inter milan": "Inter", "ac milan": "Milan", "as roma": "Roma",
        "atletico madrid": "Ath Madrid", "athletic bilbao": "Ath Bilbao", "real sociedad": "Sociedad",
        "espanyol": "Espanol", "celta vigo": "Celta", "rayo vallecano": "Vallecano", "real betis": "Betis",
        "real oviedo": "Oviedo", "manchester united": "Man United", "manchester city": "Man City",
        "nottingham forest": "Nott'm Forest", "wolverhampton wanderers": "Wolves", "borussia dortmund": "Dortmund",
        "borussia monchengladbach": "M'gladbach", "bayer leverkusen": "Leverkusen",
        "eintracht frankfurt": "Ein Frankfurt", "fsv mainz 05": "Mainz", "1. fc koln": "FC Koln",
        "1. fc cologne": "FC Koln", "istanbul basaksehir": "Buyuksehyr", "basaksehir": "Buyuksehyr",
        "goztepe": "Goztep", "as saint etienne": "St Etienne", "hellas verona": "Verona", "ca osasuna": "Osasuna",
        "deportivo la coruna": "La Coruna", "real racing club de santander": "Santander", "hamburger sv": "Hamburg", "sporting cp": "Sp Lisbon", "sporting": "Sp Lisbon", "sc braga": "Sp Braga",
        "sporting braga": "Sp Braga", "vitoria sc": "Guimaraes", "vitoria guimaraes": "Guimaraes",
        "psv": "PSV Eindhoven", "union saint-gilloise": "St. Gilloise", "royale union saint-gilloise": "St. Gilloise",
        "sint-truidense": "St Truiden", "standard liege": "Standard", "olympiacos": "Olympiakos",
        "olympiacos fc": "Olympiakos", "queens park rangers": "QPR", "sheffield wednesday": "Sheffield Weds",
        "west bromwich albion": "West Brom", "wolverhampton": "Wolves", "psg": "Paris SG",
        "heart of midlothian": "Hearts",
        "athletic club": "Ath Bilbao", "real racing club": "Santander", "racing santander": "Santander"}
AD_DEGISEN = {}   # The Odds API adı -> veri dosyasındaki ad (Manchester City -> Man City)


def takim_esle(ad, takimlar, esik=0.6, kaydet=True):
    """The Odds API'deki takım adını veri dosyalarındaki ada çevirir; bulamazsa aynen bırakır."""
    if ad in takimlar:
        return ad
    a = "".join(c for c in unicodedata.normalize("NFKD", ad.replace("ı", "i")) if not unicodedata.combining(c)).lower()
    yeni = ESAD.get(a) or ESAD.get(a.replace("-", " ")) or ESAD.get(re.sub(r"(^(fc|ac|as|cd|sc|afc) | (fc|afc|cf|sc)$)", "", a))
    if yeni not in takimlar:
        yeni, en = None, esik
        for t in sorted(takimlar):
            x, y = norm(a), norm(t)
            v = 0.9 + len(y) / 1000 if len(y) > 3 and y in x else difflib.SequenceMatcher(None, x, y).ratio()
            if v > en:
                yeni, en = t, v
    if yeni and kaydet:
        AD_DEGISEN[ad] = yeni
    return yeni or ad


GKOD = ["U35", "KG", "P12", "P21", "U6"]


def gecmis_bilgi(maclar, tum):
    """Her maç için: iki takımın son KARSI_SEZON sezondaki karşılaşmaları ve bu sezonki tüm maçlarında
    3,5 Üst, iki yarıda KG, 1/2, 2/1 ve 6+ golün kaç kez olduğu."""
    s = sonuclar(tum).dropna(subset=["Tarih_dt"]).sort_values("Tarih_dt", ascending=False)
    s["y_U35"] = ((s.FTHG + s.FTAG) >= 4).astype(int)
    s = s[s["Sezon"].isin(sezon_kodlari(adet=KARSI_SEZON))]
    simdi = s[s["Sezon"] == sezon_kodlari()[0]]
    gr = {k: g for k, g in s.groupby(s.apply(lambda r: tuple(sorted((r["HomeTeam"], r["AwayTeam"]))), axis=1))}
    sayac = {}

    def say(x):
        return [int(len(x))] + [int(x["y_" + k].sum()) for k in GKOD]

    def takim(t):
        if t not in sayac:
            sayac[t] = say(simdi[(simdi["HomeTeam"] == t) | (simdi["AwayTeam"] == t)])
        return sayac[t]

    bilinen, out = set(s["HomeTeam"]) | set(s["AwayTeam"]), {}
    for g, ev, dep in maclar:
        if ev not in bilinen or dep not in bilinen:
            continue
        k = gr.get(tuple(sorted((ev, dep))))
        kars = [] if k is None else [[r.Gun, r.HomeTeam, r.AwayTeam, int(r.FTHG), int(r.FTAG), int(r.HTHG), int(r.HTAG)]
                                     for r in k.head(12).itertuples()]
        out[f"{g}|{ev}|{dep}"] = {"a": [0] * 6 if k is None else say(k), "e": takim(ev), "d": takim(dep), "m": kars}
    return out


def oran_analizi(fd_list, ort, guc, gecmis, model_satirlar=(), diger=(), gecmis_tum=None):
    api, api_durum = api_veri()
    if gecmis_tum is not None:
        takimlar = {l: set(g["HomeTeam"]) for l, g in gecmis_tum.groupby("Lig")}
        for e in api:
            e["Ev"], e["Dep"] = (takim_esle(e[x], takimlar.get(e["Lig"], set())) for x in ("Ev", "Dep"))
    if gecmis_tum is not None:
        dino = dino_veri(takimlar)
        api = api + [x for x in dino if x["Lig"] in LIGLER]
        diger = birlestir(list(diger), [x for x in dino if x["Lig"] not in LIGLER])
    maclar = birlestir(fd_list, api)
    tum, uzun, kitaplar = [], [], set()
    for m in maclar:
        tum += karsilastir(m)
        for k, o in m["kitap"].items():
            kitaplar.add(k)
            for sn, v in o.items():
                uzun.append({"Tarih": m["Tarih"], "Lig": m["Lig"], "Ev": m["Ev"], "Dep": m["Dep"],
                             "Secenek": sn, "Kitapci": k, "Oran": v})
    pd.DataFrame(uzun).to_csv(DOCS / "oranlar.csv", index=False, encoding="utf-8-sig")
    isaretli = [x for x in tum if x["Fark"] >= FARK_ESIK or x["Deger"] >= DEGER_ESIK]
    aday, ozel = adaylar(maclar, ort, guc, gecmis)
    har = hareket(tum + [x for m in diger for x in karsilastir(m)])
    uyari = olagandisi()
    bz = [] if gecmis_tum is None else bzzoiro_veri(takimlar)
    hepsi = u35_gercek(ozel + adaylar(diger, ort, guc, gecmis)[1], bz)
    b0 = bugun_tr()
    gunluk = {(b0 + dt.timedelta(days=i)).isoformat(): [] for i in (0, 1)}   # "Bugün" sekmesi için
    for x in hepsi:
        if x["Gun"] in gunluk and not basladi(x.get("Bas")):
            gunluk[x["Gun"]].append({k: x.get(k, "") for k in ("Gun", "Lig", "Ev", "Dep", "U35", "Bas", "O35", "Site")})
    u35 = u35_listesi(hepsi, uyari)   # diğer ligler yalnızca bu kupona girer

    # "Tüm maçlar" listesi: oranı olan maçta orana göre ayarlanmış ihtimal, yoksa yalnızca geçmişe dayalı ihtimal
    kod = {ad: k for k, ad in PAZAR_AD.items()}
    satir = {(x["Gun"], x["Ev"], x["Dep"]): dict(x) for x in model_satirlar}
    for x in aday:
        y = satir.setdefault((x["Gun"], x["Ev"], x["Dep"]),
                             {"Tarih": x["Tarih"], "Gun": x["Gun"], "Lig": x["Lig"], "Ev": x["Ev"], "Dep": x["Dep"],
                              "KG": 0, "P12": 0, "P21": 0, "U6": 0})
        y[kod[x["Pazar"]]] = round(x["P"] / 100, 5)
    for x in ozel:
        y = satir.get((x["Gun"], x["Ev"], x["Dep"]))
        if y:
            y["U35"] = round(x["U35"] / 100, 5)
    model_satirlar = list(satir.values())

    paket = {}
    for m in maclar:
        g = gun_str(m["Tarih"])
        if g and g >= bugun_tr().isoformat():   # günü geçen maçlar alınmaz
            paket[f"{g}|{m['Ev']}|{m['Dep']}"] = {"gun": g, "satir": [], "aday": [], "hareket": [], "model": [], "ozel": []}
    for kaynak, alan in ((isaretli, "satir"), (aday, "aday"), (har, "hareket"), (list(model_satirlar), "model"), (ozel, "ozel")):
        for x in kaynak:
            g = gun_str(x["Tarih"])
            k = f"{g}|{x['Ev']}|{x['Dep']}"
            if k in paket:
                paket[k][alan].append(x)
    arsiv = arsiv_guncelle(paket)

    oneri = {}   # öneriler yalnızca EN SON güncellemedeki oranlardan gelir
    for v in paket.values():
        bas = pencere(v["gun"])[0]
        for x in v["satir"]:
            if x["Deger"] >= DEGER_ESIK:
                oneri.setdefault(bas, []).append(x)
    model = [x for v in arsiv.values() for x in v.get("model", [])]
    donemler = {}
    for v in arsiv.values():
        bas, bit, ad = pencere(v["gun"])
        w = donemler.setdefault(bas, {"bas": bas, "bit": bit, "ad": ad, "aday": [], "hareket": [], "ozel": []})
        for alan in ("aday", "hareket", "ozel"):
            w[alan] += v.get(alan, [])
    liste = []
    for bas in sorted(donemler):
        w = donemler[bas]
        sat = sorted(oneri.get(bas, []), key=lambda x: x["Deger"], reverse=True)[:30]
        sat.sort(key=lambda x: (gun_str(x["Tarih"]), x["Ev"], x["Secenek"]))
        hr = sorted(w["hareket"], key=lambda x: (gun_str(x["Tarih"]), x["Ev"], x["Secenek"]))[:60]
        tah, _ = pencere_tahmin(w["aday"])
        _, kup = pencere_tahmin([dict(x) for x in w["aday"] if f"{x['Gun']}|{x['Ev']}|{x['Dep']}" not in uyari])
        sirala = lambda l: sorted(l, key=lambda x: (x["Gun"], x["Ev"]))
        skor = sirala([x for x in w["ozel"] if x["SkorAdil"] < SKOR_ESIK])
        skor_ref = sorted(w["ozel"], key=lambda x: x["SkorAdil"])[:3]
        kg = sirala([x for x in w["ozel"] if x["KgFark"] <= KG_FARK])
        liste.append({"bas": bas, "bit": w["bit"], "ad": w["ad"], "oneri": sat, "hareket": hr, "skor": skor, "skor_ref": skor_ref, "kg": kg,
                      "tahmin": tah, "kupon": kup})
    model.sort(key=lambda x: (x.get("Gun", ""), x["Ev"]))
    anahtar = {(x["Gun"], x["Ev"], x["Dep"]) for x in model} | {(x["Gun"], x["Ev"], x["Dep"]) for l in u35.values() for x in l}
    for w in liste:
        anahtar |= {(x["Gun"], x["Ev"], x["Dep"]) for x in w["tahmin"]}
    k35 = {b: {"k2": kupon35(l, 4, 5.2, 2), "k20": kupon35(l, 19.4, 26)} for b, l in u35.items()}
    bas_saat = {(gun_str(m["Tarih"]), m["Ev"], m["Dep"]): m.get("Bas", "") for m in maclar}
    kodu, kuponlar, simdiki = {ad: k for k, ad in PAZAR_AD.items()}, [], pencere(bugun_tr().isoformat())[0]
    for tur, ayak in k35.get(simdiki, {}).items():
        kuponlar.append((tur, ayak))
    for w in liste:
        if w["bas"] == simdiki:
            for tur, n in (("k6", 6), ("k7", 7)):
                x = w["kupon"][tur]["maclar"]
                if len(x) == n:
                    kuponlar.append((tur, [{"Gun": gun_str(y["Tarih"]), "Lig": y["Lig"], "Ev": y["Ev"], "Dep": y["Dep"],
                                            "Bas": bas_saat.get((gun_str(y["Tarih"]), y["Ev"], y["Dep"]), ""),
                                            "Pazar": kodu[y["Pazar"]], "P": y["P"],
                                            "Oran": tahmini_oran(y["P"], kodu[y["Pazar"]])} for y in x]))
    tav = tavsiye(maclar + list(diger), uyari)
    adil = adil_liste(maclar + list(diger), hepsi)
    yuk, sik = ({}, {}) if gecmis_tum is None else yuksek_oranli(adil, set(gecmis_tum["Lig"]), uyari)
    if sik.get(simdiki):
        kuponlar.append(("s3", sik[simdiki]))
    oyna = oynanabilir(adil)
    kuponlar.append(("o1", [x for x in oyna if x["Gun"] == bugun_tr().isoformat()]))
    kuponlar.append(("h4", [x for x in yuk.get(simdiki, []) if x["Gun"] == bugun_tr().isoformat()]))
    kuponlar.append(("t1", [x for x in tav.get(simdiki, []) if x["Gun"] == bugun_tr().isoformat()]))
    if len(tav.get(simdiki, [])) >= 2:
        kuponlar.append(("t2", tav[simdiki][:2]))
    if len(tav.get(simdiki, [])) >= 3:
        kuponlar.append(("t3", tav[simdiki][:3]))
    karne = karne_guncelle(kuponlar, gecmis_tum)
    dogruluk = {} if gecmis_tum is None else dogruluk_guncelle(hepsi, model_satirlar, gecmis_tum)
    bilgi = {} if gecmis_tum is None else gecmis_bilgi(sorted(anahtar), gecmis_tum)
    return {"model": model, "u35": u35, "k35": k35, "karne": karne, "karne_tur": KARNE_TUR, "gunluk": gunluk, "adil": adil, "yuk": yuk, "sik": sik, "tav": tav, "siklik": [] if gecmis_tum is None else siklik(gecmis_tum), "tav_test": {} if gecmis_tum is None else tavsiye_deneme(gecmis_tum), "dogruluk": dogruluk, "kaynak": kaynak_dene(),
            "oyna": oyna, "uyari": uyari, "bilgi": bilgi, "sezon": "20{}/{}".format(sezon_kodlari()[0][:2], sezon_kodlari()[0][2:]),
            "pencere": liste, "mac": len(maclar), "kitaplar": sorted(kitaplar),
            "api": api_durum, "toplam_satir": len(tum)}


BANTLAR = [0, 0.15, 0.30, 0.45, 0.60, 1.01]


def bantla(ad, p, win, odds, maxodds=None):
    """Oranın ima ettiği olasılık bandına göre gerçekleşme ve kâr/zarar (ROI)."""
    out = []
    for i in range(len(BANTLAR) - 1):
        m = (p >= BANTLAR[i]) & (p < BANTLAR[i + 1])
        if m.sum() < 20:
            continue
        roi_max = None
        if maxodds is not None:
            mm = m & (maxodds > 1)
            if mm.sum() >= 20:
                roi_max = round(float((win[mm] * maxodds[mm] - 1).mean()) * 100, 1)
        out.append({"Secenek": ad, "Bant": f"%{int(BANTLAR[i] * 100)}-{min(int(BANTLAR[i + 1] * 100), 100)}",
                    "N": int(m.sum()), "Ima": round(float(p[m].mean()) * 100, 1),
                    "Gercek": round(float(win[m].mean()) * 100, 1),
                    "ROI": round(float((win[m] * odds[m] - 1).mean()) * 100, 1), "ROIMax": roi_max})
    return out


def gecmis_oran_analizi(d):
    """Son GECMIS_GUN günün maçlarında: kitapçı isabeti/marjı, oran bandı kalibrasyonu, gol dağılımı."""
    s = sonuclar(d).dropna(subset=["Tarih_dt"]).copy()
    s = s[s["Tarih_dt"] > s["Tarih_dt"].max() - pd.Timedelta(days=GECMIS_GUN)]
    if len(s) < 100:
        return None
    s["T"] = s["FTHG"] + s["FTAG"]
    y = np.sign(s["FTHG"] - s["FTAG"]).astype(int)
    cols = set(s.columns)
    kit = {}
    for c in cols:
        if len(c) > 1 and c[-1] == "H":
            p = c[:-1]
            if p in AGREGA or p == "Max" or not all((p + x) in cols for x in "HDA"):
                continue
            if p.endswith("C") and (p[:-1] + "H") in cols:
                continue
            kit[p] = ISIM.get(p, p)
    if all(("Avg" + x) in cols for x in "HDA"):
        kit["Avg"] = "Piyasa ortalaması"
    trio = {}
    for p in kit:
        o = s[[p + "H", p + "D", p + "A"]].apply(pd.to_numeric, errors="coerce")
        o = o[(o > 1).all(axis=1)]
        if len(o) >= 100:
            trio[p] = o
    ana = {p: o for p, o in trio.items() if trio and len(o) >= 0.7 * max(len(x) for x in trio.values())}
    ortak = None
    for o in ana.values():
        ortak = o.index if ortak is None else ortak.intersection(o.index)
    ortak_kullan = ortak is not None and len(ortak) >= 150
    kitap_tab = []
    for p, o in trio.items():
        ayri = not (ortak_kullan and p in ana)
        oo = o if ayri else o.loc[ortak]
        inv = 1 / oo.values
        top = inv.sum(axis=1)
        pr = inv / top[:, None]
        yy = y.loc[oo.index].values
        Y = np.stack([(yy == 1), (yy == 0), (yy == -1)], axis=1).astype(float)
        kitap_tab.append({
            "Kitapci": kit[p], "Mac": int(len(oo)), "Ayri": bool(ayri),
            "Marj": round(float(top.mean() - 1) * 100, 2),
            "Brier": round(float(((pr - Y) ** 2).sum(axis=1).mean()), 4),
            "LogLoss": round(float(-np.log(np.clip((pr * Y).sum(axis=1), 1e-9, 1)).mean()), 4)})
    kitap_tab.sort(key=lambda x: x["Brier"])

    kal = []
    ref = "Avg" if "Avg" in trio else ("B365" if "B365" in trio else next(iter(trio), None))
    if ref:
        o = trio[ref]
        inv = 1 / o.values
        pr = inv / inv.sum(axis=1)[:, None]
        yy = y.loc[o.index].values
        mx = None
        if all(("Max" + x) in cols for x in "HDA"):
            mx = s.loc[o.index, ["MaxH", "MaxD", "MaxA"]].apply(pd.to_numeric, errors="coerce").values
        for k, (ad, kod) in enumerate([("MS 1", 1), ("MS X", 0), ("MS 2", -1)]):
            kal += bantla(ad, pr[:, k], (yy == kod).astype(float), o.values[:, k], None if mx is None else mx[:, k])

    ou_ref, pr_over = None, pd.Series(np.nan, index=s.index)
    for pref in ("Avg", "B365", "P"):
        if (pref + ">2.5") in cols and (pref + "<2.5") in cols:
            ov = pd.to_numeric(s[pref + ">2.5"], errors="coerce")
            un = pd.to_numeric(s[pref + "<2.5"], errors="coerce")
            ok = (ov > 1) & (un > 1)
            if ok.sum() >= 100:
                ou_ref = pref
                pr_over = ((1 / ov) / ((1 / ov) + (1 / un))).where(ok)
                m = ok.values
                po = pr_over.values[m]
                over_win = (s["T"].values[m] >= 3).astype(float)
                mxo = pd.to_numeric(s["Max>2.5"], errors="coerce").values[m] if "Max>2.5" in cols else None
                mxu = pd.to_numeric(s["Max<2.5"], errors="coerce").values[m] if "Max<2.5" in cols else None
                kal += bantla("Üst 2.5", po, over_win, ov.values[m], mxo)
                kal += bantla("Alt 2.5", 1 - po, 1 - over_win, un.values[m], mxu)
                break

    T = s["T"]
    dagilim = {str(k): round(float((T == k).mean()) * 100, 2) for k in range(6)}
    dagilim["6+"] = round(float((T >= 6).mean()) * 100, 2)
    lig_tab = []
    for lig, g in list(s.groupby("Lig")) + [("Tümü", s)]:
        ima = pr_over.loc[g.index].mean()
        lig_tab.append({
            "Lig": lig, "Mac": int(len(g)), "OrtGol": round(float(g["T"].mean()), 2),
            "Ust25Gercek": round(float((g["T"] >= 3).mean()) * 100, 1),
            "Ust25Ima": None if pd.isna(ima) else round(float(ima) * 100, 1),
            "U6": round(float(g["y_U6"].mean()) * 100, 2), "KG": round(float(g["y_KG"].mean()) * 100, 2),
            "P12": round(float(g["y_P12"].mean()) * 100, 2), "P21": round(float(g["y_P21"].mean()) * 100, 2)})
    return {"mac": int(len(s)), "yil": round(GECMIS_GUN / 365), "kitap": kitap_tab, "ortak": bool(ortak_kullan), "ref": kit.get(ref, ref),
            "ou_ref": kit.get(ou_ref, ou_ref), "kal": kal, "dagilim": dagilim, "lig": lig_tab}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    try:
        tum_gecmis = gecmis_yukle()
        d = tum_gecmis[tum_gecmis["Lig"].isin(LIGLER) & tum_gecmis["Sezon"].isin(sezon_kodlari())].copy()
    except SystemExit:
        # veri hiç indirilemediyse bile sayfa klasörü boş kalmasın
        (DOCS / "index.html").write_text(
            "<!doctype html><meta charset=utf-8><p>Veri indirilemedi. Birkaç saat sonra tekrar denenecek.</p>",
            encoding="utf-8")
        print("Veri indirilemedi, geçici sayfa yazıldı.")
        return
    ort, guc = guc_hesapla(d)
    fx_ok = indir(FIXTURES, DATA / "fixtures.csv")
    tani = {"indirme": "başarılı" if fx_ok else "başarısız (eski kopya kullanıldı)", "toplam": 0, "lig_icinde": 0,
            "tarih_min": "", "tarih_max": "", "model": 0, "atlanan": []}
    satirlar, fx_rows, fd_list, diger = [], [], [], []
    fx = DATA / "fixtures.csv"
    if fx.exists():
        f = csv_oku(fx).dropna(subset=["HomeTeam", "AwayTeam"])
        tani["toplam"] = int(len(f))
        if "Div" in f:
            diger = [fd_mac(r) for _, r in f[~f["Div"].isin(LIGLER)].iterrows()]
            f = f[f["Div"].isin(LIGLER)]
        tani["lig_icinde"] = int(len(f))
        gunler = sorted(g for g in (gun_str(x) for x in f.get("Date", [])) if g)
        if gunler:
            tani["tarih_min"], tani["tarih_max"] = gunler[0], gunler[-1]
        tani["atlanan"] = sorted({t for t in list(f["HomeTeam"]) + list(f["AwayTeam"]) if t not in guc})[:10]
        fd_list = [fd_mac(r) for _, r in f.iterrows()]
        for _, r in f.iterrows():
            if r["HomeTeam"] in guc and r["AwayTeam"] in guc:
                p = olasiliklar(r["HomeTeam"], r["AwayTeam"], ort, guc)
                satirlar.append({"Tarih": str(r.get("Date", "")), "Gun": gun_str(r.get("Date", "")), "Lig": r.get("Div", ""),
                                 "Ev": r["HomeTeam"], "Dep": r["AwayTeam"],
                                 **{k: round(float(v), 5) for k, v in p.items()}})
                fx_rows.append((r, p))
    gecmis = gecmis_oran_analizi(d)
    oran = oran_analizi(fd_list, ort, guc, gecmis, satirlar, diger, tum_gecmis)
    tani["model"] = len(satirlar)
    pd.DataFrame(satirlar).to_csv(DOCS / "tahminler.csv", index=False, encoding="utf-8-sig")
    guncelleme = dt.datetime.now(dt.timezone.utc).strftime("%d.%m.%Y %H:%M UTC")
    html = SABLON.replace("__VERI__", json.dumps(oran["model"], ensure_ascii=False)) \
                 .replace("__ORAN__", json.dumps(oran, ensure_ascii=False)) \
                 .replace("__TANI__", json.dumps(tani, ensure_ascii=False)) \
                 .replace("__ZAMAN__", guncelleme).replace("__MAC__", str(len(d)))
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    print(f"{len(satirlar)} maç için tahmin yazıldı.")


SABLON = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Yarı bazlı maç tahminleri</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#1c0a11);--fg:light-dark(#240811,#fbeaee);--mut:light-dark(#6d4a54,#cda9b3);--bd:light-dark(#e6d3d8,#4c2632);--ac:light-dark(#7a1233,#8d2145);--hi:#ffd52e}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
header{background:var(--ac);color:#fff;padding:20px 0}main,header>div{max-width:900px;margin:0 auto;padding-inline:16px}main{padding-block:16px 48px}
h1{font-size:28px;line-height:1.15;margin:0 0 4px}h2{font-size:21px;margin:26px 0 4px}h3{font-size:16px;margin:20px 0 2px}p{margin:4px 0}.m{color:var(--mut);font-size:14px}header p{margin:0;font-size:14px;color:#ffdbe3}
.s{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}button{font:inherit;font-weight:600;color:inherit;background:none;border:1px solid var(--bd);border-radius:6px;padding:9px 13px;min-height:44px;cursor:pointer}.alt{background:light-dark(#f7ecef,#2b121b);border-radius:8px;padding:8px}.alt button{font-size:15px;padding:7px 11px;border-color:transparent}button.on{background:var(--ac);border-color:var(--ac);color:#fff}
.r{border-bottom:1px solid var(--bd);padding:10px 0;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:4px 14px;align-items:center}.r b{font-size:17px}.v{font-weight:600;text-align:right;font-variant-numeric:tabular-nums}
.p{grid-column:1/-1;display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px}.p span{border:1px solid var(--bd);border-radius:6px;padding:5px 6px;text-align:center;font-size:13px;line-height:1.3;color:var(--mut)}.p i{display:block;font-style:normal;font-weight:600;font-size:16px;color:var(--fg)}.p .g{background:var(--hi);border-color:var(--hi);color:#240811}.p .g i{color:#240811}
.h{grid-column:1/-1;font-size:14px;color:var(--mut)}.h b{font-size:14px;color:var(--fg)}details{grid-column:1/-1}summary{cursor:pointer;padding:6px 0;font-weight:600;font-size:15px}.tb{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:7px 5px;text-align:center;border-bottom:1px solid var(--bd)}th{font-weight:500;font-size:13px;color:var(--mut)}td:first-child,th:first-child{text-align:left}.s2{font-size:13px;color:var(--fg);font-weight:600}.u{display:inline-block;background:var(--hi);color:#240811;border-radius:4px;padding:1px 7px;font-size:13px;font-weight:600}.y{background:var(--hi);color:#240811;font-weight:600}
.io{grid-column:1/-1;display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;font-size:14px}.yb{display:inline-block;background:var(--ac);color:#fff;font-weight:600;border-radius:6px;padding:12px 18px;cursor:pointer}.yb input{position:absolute;opacity:0;width:1px;height:1px}.yb:focus-within{outline:2px solid var(--fg);outline-offset:2px}.ok2{font-weight:600;border:1px solid var(--mut);border-radius:4px;padding:1px 6px;font-size:13px}.io input{font:inherit;font-size:16px;width:84px;min-height:40px;padding:6px 8px;border:1px solid var(--mut);border-radius:6px;background:var(--bg);color:var(--fg)}:focus-visible{outline:2px solid var(--fg);outline-offset:2px}
ol,ul{padding-left:24px;margin:6px 0}li{padding:4px 0}a{color:inherit}
@media(max-width:480px){.p{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body>
<header><div><h1>Yarı bazlı maç tahminleri</h1><p>Son güncelleme: __ZAMAN__ · __MAC__ geçmiş maçtan hesaplandı</p></div></header>
<main><div class="s" id="d"></div><div class="s" id="t"></div><div class="s alt" id="a"></div><div id="i"></div>
<p class="m" style="margin-top:28px">Bunlar olasılık tahminidir, kazanç garantisi vermez. Sakatlık, kadro ve motivasyon hesaba katılmaz.</p></main>
<script>
const D=__VERI__,TANI=__TANI__,O=__ORAN__;
const K=[["U35","3,5 Üst"],["KG","İki yarıda KG"],["P12","İY 1 / MS 2"],["P21","İY 2 / MS 1"],["U6","6+ gol"]];
const PAZ=[["İki yarıda da KG","İki yarıda da karşılıklı gol"],["İY Ev / MS Deplasman","İlk yarı ev, maç sonu deplasman"],["İY Deplasman / MS Ev","İlk yarı deplasman, maç sonu ev"],["Toplam 6+ gol","6 ve üzeri gol"]];
const LIG={T1:"Süper Lig",TFF1:"TFF 1. Lig",E0:"Premier Lig",D1:"Bundesliga",SP1:"La Liga",I1:"Serie A",F1:"Ligue 1",E1:"Championship",E2:"League One",E3:"League Two",EC:"National League",SC0:"İskoçya Premiership",SC1:"İskoçya Championship",SC2:"İskoçya League One",SC3:"İskoçya League Two",D2:"Bundesliga 2",SP2:"La Liga 2",I2:"Serie B",F2:"Ligue 2",N1:"Hollanda Eredivisie",B1:"Belçika Pro Lig",P1:"Portekiz Premier Lig",G1:"Yunanistan Süper Lig"};
const $=x=>document.getElementById(x),e=x=>String(x??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const iso=d=>d.getFullYear()+"-"+String(d.getMonth()+1).padStart(2,"0")+"-"+String(d.getDate()).padStart(2,"0");
const n=(x,k)=>Number(x).toLocaleString("tr-TR",{minimumFractionDigits:k,maximumFractionDigits:k});
const gun=t=>{t=String(t||"");const m=t.split("/");return m.length==3?(m[2].length==2?"20"+m[2]:m[2])+"-"+m[1].padStart(2,"0")+"-"+m[0].padStart(2,"0"):t.slice(0,10)};
const uzun=g=>new Date(g+"T12:00:00").toLocaleDateString("tr-TR",{day:"numeric",month:"long",weekday:"long"}),kisa=g=>new Date(g+"T12:00:00").toLocaleDateString("tr-TR",{day:"numeric",month:"long"});
function pen(g){const d=new Date(g+"T12:00:00"),w=(d.getDay()+6)%7,s=w>=1&&w<=3,a=new Date(d);a.setDate(d.getDate()-(s?w-1:(w+3)%7));const b=new Date(a);b.setDate(a.getDate()+(s?2:3));const c=new Date(b);c.setDate(b.getDate()+1);return{bas:iso(a),bit:iso(b),son:iso(c)}}
const bugun=iso(new Date()),c1=pen(bugun),DN=[c1,pen(c1.son)],TB=[["bug","Bugün"],["tav","Tavsiyem"],["idd","iddaa bülteni"],["tum","Tüm maçlar"],["ora","Oranlar"],["ter","Ters oranlar"],["kar","Karne"],["kay","Kaynaklar"]],ALT=[["tum","Maç listesi"],["ust","3,5 Üst kuponu"],["one","Öne çıkanlar"],["kup","Kupon listeleri"],["sko","Skor ve KG"]];
let wi=0,tb="bug",sr="Gun";
const taze=l=>(l||[]).filter(x=>gun(x.Gun||x.Tarih)>=bugun);
const alt=x=>`<span class="m">${kisa(gun(x.Gun||x.Tarih))}${x.Bas?saat(x):""} · ${e(LIG[x.Lig]||x.Lig||"")}</span>`;
const uy=x=>(O.uyari||{})[gun(x.Gun||x.Tarih)+"|"+x.Ev+"|"+x.Dep]?`<br><span class="u">Oranı olağandışı değişti</span>`:"";
const sat=(x,v,k)=>`<div class="r"><div><b>${e(x.Ev)} – ${e(x.Dep)}</b><br>${alt(x)}${uy(x)}</div><div class="v">${v}</div>${k?gec(x,k):""}</div>`;
const GK=["U35","KG","P12","P21","U6"],bul=x=>(O.bilgi||{})[gun(x.Gun||x.Tarih)+"|"+x.Ev+"|"+x.Dep];
const NE={U35:"3,5 Üst (en az 4 gol)",KG:"iki yarıda da karşılıklı gol",P12:"ilk yarı ev, maç sonu deplasman (1/2)",P21:"ilk yarı deplasman, maç sonu ev (2/1)",U6:"6 ve üzeri gol"};
function gec(x,k){const b=bul(x),i=GK.indexOf(k)+1,kac=c=>`${c[0]} maçta ${c[i]} kez`;if(!b)return '<div class="h">Takım geçmişi bu lig için yok.</div>';
 return `<div class="h"><b>Kaç kez ${NE[k]} oldu?</b><br>Aralarında, son 5 sezon: ${b.a[0]?`<b>${kac(b.a)}</b>`:"maç yok"}<br>${e(x.Ev)}, bu sezon: <b>${kac(b.e)}</b><br>${e(x.Dep)}, bu sezon: <b>${kac(b.d)}</b></div>`}
const oldu=(m,k)=>{const[,,,h,a,i,j]=m;return k=="U35"?h+a>3:k=="U6"?h+a>5:k=="KG"?i>0&&j>0&&h>i&&a>j:k=="P12"?i>j&&h<a:i<j&&h>a};
function detay(x){const b=bul(x);if(!b)return "";const sr=(ad,c)=>`<tr><td>${ad}</td>${K.map(([k])=>{const v=c[GK.indexOf(k)+1];return `<td class="${v?"y":""}">${c[0]?v+" / "+c[0]:"–"}</td>`}).join("")}</tr>`;
 return `<details><summary>Takımların geçmişi</summary><div class="tb"><table><tr><th>Kaç maçta oldu?</th>${K.map(z=>`<th>${z[1]}</th>`).join("")}</tr><tr><td>Orana göre ihtimal</td>${K.map(([k])=>`<td>%${n((x[k]||0)*100,1)}</td>`).join("")}</tr>${sr("Aralarında, son 5 sezon",b.a)}${sr(e(x.Ev)+", "+e(O.sezon),b.e)}${sr(e(x.Dep)+", "+e(O.sezon),b.d)}</table></div>${b.m.length?`<ol>${b.m.map(m=>{const t=K.filter(([k])=>oldu(m,k)).map(z=>z[1]);return `<li>${m[0].split("-").reverse().join(".")} ${e(m[1])} <b>${m[3]}-${m[4]}</b> ${e(m[2])} <span class="m">(ilk yarı ${m[5]}-${m[6]})${t.length?" · "+t.join(", "):""}</span></li>`}).join("")}</ol>`:yok("Son 5 sezonda aralarında lig maçı yok.")}</details>`}

const yok=t=>`<p class="m">${t}</p>`;
const tor=x=>x.O35||Math.max(1.05,100/x.U35/1.18),saat=x=>x.Bas?" · "+new Date(x.Bas).toLocaleTimeString("tr-TR",{hour:"2-digit",minute:"2-digit"}):"";
const ust1=(x,p,o)=>sat(x,`%${n(p,0)}<br><span class="m">${x.Site?x.Site+" site ortalaması":"tahmini oran"} ${n(o,2)}</span><br><span class="s2">en az ${n(100/p,2)} ise oyna</span>`,"U35").replace(/<.div>$/,ioran(x,p)+"</div>");
let IO={},KT=[];try{IO=JSON.parse(localStorage.getItem("iddaa")||"{}")||{}}catch(h){}
for(const k in IO)if(k.slice(0,10)<bugun)delete IO[k];
const ik=x=>gun(x.Gun)+"|"+x.Ev+"|"+x.Dep+(x.Pazar&&x.Pazar!="U35"?"|"+x.Pazar:""),BO={},io=k=>{const v=parseFloat(String(IO[k]||BO[k]||"").replace(",","."));return v>1?v:0};
const ioran=(x,p)=>{const b=bbul(x),o=b&&b.o[x.Pazar||"U35"];if(o)BO[ik(x)]=n(o,2);return `<div class="io"><label>iddaa oranı <input data-i="${e(ik(x))}" data-p="${p}" inputmode="decimal" autocomplete="off" maxlength="6" placeholder="örn. ${n(100/p,2)}" value="${e(IO[ik(x)]||BO[ik(x)]||"")}"></label><span role="status"></span>${mbs(b)}</div>`};
const mbs=b=>b?`<span class="m">${b.m>1?`MBS ${b.m}: tek oynanmaz, kuponda en az ${b.m} maç olmalı`:"MBS 1: tek oynanabilir"}</span>`:"";
let BL={mac:[]};try{BL=JSON.parse(localStorage.getItem("bulten")||"null")||BL}catch(h){}
const BLIG={"İNP":"E0","İNCH":"E1","İN1":"E2","İN2":"E3","İNUL":"EC","BELÇ":"B1","PORP":"P1","İSKOP":"SC0","İSKCH":"SC1","İSKO1":"SC2","İSKO2":"SC3","İTSB":"I2"};
const BAD={buyuksehyr:"basaksehir","nottm forest":"nottingham forest","sp lisbon":"sporting","sp braga":"braga","ath madrid":"atletico madrid","ath bilbao":"athletic bilbao","ein frankfurt":"eintracht frankfurt",mgladbach:"monchengladbach",qpr:"queens park rangers",wolves:"wolverhampton","paris sg":"paris saint germain",vallecano:"rayo vallecano",verona:"hellas verona","man united":"manchester united","man city":"manchester city","sheffield weds":"sheffield wednesday",sociedad:"real sociedad",goztep:"goztepe",peterboro:"peterborough"};
const GEN=["united","city","town","county","rovers","athletic","real","sporting","club","albion"];
const sade=t=>{t=String(t).replace(/İ/g,"i").replace(/I/g,"i").toLowerCase().normalize("NFD").replace(/[^a-z0-9 .&-]/g,"").replace(/ı/g,"i").replace(/[.&-]/g," ").split(" ").filter(w=>w&&!["fc","sc","afc","cf","ac","as","us","kv","krc","kaa","rsc","sv","cd","ss","lr","sk"].includes(w)).join(" ");return BAD[t]||t};
function benz(a,b){a=sade(a);b=sade(b);if(!a||!b)return 0;if(a==b)return 1;const g=t=>{t=t.replace(/ /g,"");const l=[];for(let i=0;i<t.length-1;i++)l.push(t.slice(i,i+2));return l},x=g(a),y=g(b);let c=0;const z=[...y];x.forEach(q=>{const i=z.indexOf(q);if(i>=0){c++;z.splice(i,1)}});
 const d=2*c/(x.length+y.length||1),k=a.split(" ").some(w=>w.length>3&&!GEN.includes(w)&&b.split(" ").includes(w));return Math.max(d,k?.9:0)}
let BM={};
function bbul(x){if(!BL.mac.length)return null;const g=gun(x.Gun||x.Tarih),k=g+"|"+x.Ev+"|"+x.Dep;if(k in BM)return BM[k];
 const t=x.Bas?new Date(x.Bas):null,sa=t?t.toLocaleTimeString("tr-TR",{hour:"2-digit",minute:"2-digit",timeZone:"Europe/Istanbul"}):"";let en=null,ep=0;
 for(const m of BL.mac){if(m.g!=g||sa&&m.s!=sa)continue;const l=BLIG[m.l];if(l&&l!=x.Lig)continue;const p=(benz(x.Ev,m.e)+benz(x.Dep,m.d))/2;if(p>ep){ep=p;en=m}}
 return BM[k]=ep>=(sa?.5:.65)?en:null}
const SUT={181:"MS1",199:"MSX",216:"MS2",446:"A25",464:"U25",482:"A35",500:"U35",537:"KV",626:"U6",733:"P11",767:"P12",831:"P21"},AYL=["OCAK","ŞUBAT","MART","NİSAN","MAYIS","HAZİRAN","TEMMUZ","AĞUSTOS","EYLÜL","EKİM","KASIM","ARALIK"];
const PJS="https://cdn.jsdelivr.net/npm/pdfjs-dist@3.11.174/legacy/build/";
function pdfjs(){return window.pdfjsLib?Promise.resolve():new Promise((ok,no)=>{const q=document.createElement("script");q.src=PJS+"pdf.min.js";q.integrity="sha384-OemFRmhjDZwhIKuUld0HJozkF2YErsgDaCL41trxGQZt4/WgnopJQqQl2DvDZ07Z";q.crossOrigin="anonymous";q.onload=()=>{pdfjsLib.GlobalWorkerOptions.workerSrc=PJS+"pdf.worker.min.js";ok()};q.onerror=()=>no(new Error("PDF okuyucu indirilemedi. İnternet bağlantını kontrol et."));document.head.append(q)})}
async function boku(f){await pdfjs();const d=await pdfjsLib.getDocument({data:new Uint8Array(await f.arrayBuffer()),isEvalSupported:false,verbosity:0}).promise,mac=[];let gn="",ref=new Date(),kot=0;
 try{const c=(await d.getMetadata()).info.CreationDate||"";if(/^D:20[0-9]{6}/.test(c))ref=new Date(c.slice(2,6)+"-"+c.slice(6,8)+"-"+c.slice(8,10)+"T12:00:00")}catch(h){}
 const bas=ref;for(let i=1;i<=d.numPages;i++){const pg=await d.getPage(i),W=pg.getViewport({scale:1}).width,it=(await pg.getTextContent()).items.filter(z=>z.str.trim()).map(z=>({x:(z.transform[4]+z.width/2)/W*878.74,y:z.transform[5],t:z.str.trim()})).sort((a,b)=>b.y-a.y);
  const R=[];for(const z of it){const u=R[R.length-1];if(u&&u.y-z.y<4)u.h.push(z);else R.push({y:z.y,h:[z]})}
  for(const{h}of R){h.sort((a,b)=>a.x-b.x);const w=h.map(z=>z.t).join(" ").split(" "),ay=AYL.indexOf(w[1]);
   if(w.length==3&&ay>=0&&/^[0-9]+$/.test(w[0])){let v=new Date(bas.getFullYear(),ay,+w[0],12);if(v-bas<-6e9)v=new Date(bas.getFullYear()+1,ay,+w[0],12);gn=iso(v);continue}
   const al=(a,b)=>h.filter(z=>z.x>=a&&z.x<b).map(z=>z.t).join(" ");if(al(0,14)!="F"||!gn)continue;const s=al(26,41),ev=al(66,113),dp=al(113,160);if(!/^[0-9]{2}:[0-9]{2}$/.test(s)||!ev||!dp||(ev+dp).includes("(K)"))continue;
   const o={};for(const z of h){const v=/^[0-9]+,[0-9]{2}$/.test(z.t)?parseFloat(z.t.replace(",",".")):0;if(v<=1)continue;for(const c in SUT)if(Math.abs(z.x-c)<6)o[SUT[c]]=v}
   const pay=l=>l.every(c=>o[c])?l.reduce((q,c)=>q+1/o[c],0):0;let bz=0;for(const l of[["MS1","MSX","MS2"],["A25","U25"],["A35","U35"]]){const v=pay(l);if(v&&(v<1||v>1.45)){l.forEach(c=>delete o[c]);bz=1}}
   kot+=bz;if(!Object.keys(o).length)continue;let g=gn;if(s<"06:00"){const v=new Date(gn+"T12:00:00");v.setDate(v.getDate()+1);g=iso(v)}
   mac.push({g,s,l:al(14,26),m:+al(46,55)||1,e:ev,d:dp,o})}}
 if(mac.length<5||kot>mac.length*.2)throw new Error("Bu dosya beklenen iddaa bülteni biçiminde değil.");return mac}
let BMSG="";
document.onchange=async ev=>{const q=ev.target;if(q.id!="bf"||!q.files[0])return;BMSG="Bülten okunuyor…";ciz();try{const mac=await boku(q.files[0]);BL={ad:q.files[0].name,mac};BM={};for(const k in BO)delete BO[k];BMSG="";try{localStorage.setItem("bulten",JSON.stringify(BL))}catch(h){BMSG="Bülten okundu ama bu cihaza kaydedilemedi; sayfa kapanınca silinir."}}catch(h){BMSG="Okunamadı: "+(h&&/InvalidPDF|Password|Missing/.test(h.name)?"bu dosya açılabilir bir PDF değil.":h&&h.message||"dosya açılamadı.")}ciz()};
const PA={MS1:x=>`Maç sonu 1 (${x.Ev})`,MSX:()=>"Beraberlik",MS2:x=>`Maç sonu 2 (${x.Dep})`,U25:()=>"2,5 Üst",A25:()=>"2,5 Alt",U35:()=>"3,5 Üst",A35:()=>"3,5 Alt"};
function idd(){const B=BL.mac,f=`<p><label class="yb"><input id="bf" type="file" accept="application/pdf,.pdf">${B.length?"Yeni bülten seç":"Bülten PDF'sini seç"}</label></p>`+(BMSG?`<p role="status"><b>${e(BMSG)}</b></p>`:"");
 if(!B.length)return `<p>iddaa'nın haftalık bülten PDF'sini seç, oranlar bütün kutulara kendiliğinden dolsun.</p>${f}<p class="m">Dosya yalnızca bu cihazda okunur ve saklanır, hiçbir yere gönderilmez.</p>`;
 const G=B.map(m=>m.g).sort(),L=[];let es=0;for(const x of kalan(O.adil)){const b=bbul(x);if(!b)continue;es++;for(const k in x.a)if(b.o[k])L.push({x,b,k,p:x.a[k],r:x.a[k]*b.o[k]})}
 const or=L.length?L.reduce((a,z)=>a+z.r,0)/L.length:0,S=L.filter(z=>z.p>=40).sort((a,b)=>b.r-a.r),iyi=S.filter(z=>z.r>=100);
 return `<p>Yüklü bülten: <b>${kisa(G[0])} – ${kisa(G[G.length-1])}</b>, ${B.length} futbol maçı. Sitelerin oranıyla karşılaştırılabilen: <b>${es} maç</b>.</p>${f}`
 +(G[G.length-1]<bugun?yok("Bu bültenin süresi geçmiş, yenisini seç."):L.length?`<h2>iddaa'da en az kaybettiren seçimler</h2><p>${iyi.length?`<b>${iyi.length} seçimin</b> oranı sınırın üstünde görünüyor. Bülten basıldıktan sonra oran değişmiş olabilir, oynamadan önce güncel orana bak.`:"<b>Oranı sınırın üstünde olan seçim yok.</b> Hesaba göre hepsi uzun vadede kaybettirir; aşağıdakiler en az kaybettirenler."} Karşılaştırılan bütün iddaa oranlarının ortalaması, 100 TL'den <b>${n(or,0)} TL</b> geri döndürüyor.</p>`
 +S.slice(0,15).map(z=>`<div class="r"><div><b>${e(z.x.Ev)} – ${e(z.x.Dep)}</b><br>${alt(z.x)}<br><b>${e(PA[z.k](z.x))}</b></div><div class="v">iddaa ${n(z.b.o[z.k],2)}<br><span class="m">ihtimal %${n(z.p,0)}, sınır ${n(100/z.p,2)}</span><br>${z.r>=100?'<span class="u">Oynanır</span>':`<span class="s2">100 TL'den ${n(z.r,0)} TL döner</span>`}</div><div class="io">${mbs(z.b)}</div></div>`).join("")+'<p class="m">Yalnızca ihtimali en az %40 olan seçimler listelenir. İhtimaller yabancı sitelerin son güncellemedeki oranlarından, iddaa oranları seçtiğin bültenden gelir.</p>':yok("Bültendeki maçlarla karşılaştırılabilen oran yok."))}
const kt=l=>`<p data-k="${KT.push(l)-1}"></p>`;
function iyaz(){document.querySelectorAll("[data-oy]").forEach(q=>{const o=io(q.dataset.oy),k=o&&o<+q.dataset.s;q.textContent=k?"Oynama":"Oynanabilir";q.className=k?"ok2":"u"});document.querySelectorAll("[data-i]").forEach(q=>{const o=io(q.dataset.i),a=100/q.dataset.p;q.closest(".io").querySelector("[role=status]").innerHTML=!o?"":o>a*1.25?"Oran beklenenden çok yüksek, doğru seçeneğe baktığını kontrol et.":o>=a?'<span class="u">Oynanır</span> oran sınırın üstünde':`<b>Oran düşük, geç</b> (sınır ${n(a,2)})`});
 document.querySelectorAll("[data-k]").forEach(q=>{const l=KT[q.dataset.k],d=l.filter(x=>io(ik(x))).length;if(!d){q.innerHTML="";return}if(d<l.length){q.textContent=`iddaa toplamı için ${l.length-d} maçın oranı daha gerekli.`;return}
  if(l.some(x=>io(ik(x))>125/x.P)){q.textContent="Bir maçın oranı çok yüksek görünüyor. Kontrol etmeden toplam hesaplanmaz.";return}
  const o=l.reduce((k,x)=>k*io(ik(x)),1),p=l.reduce((k,x)=>k*x.P/100,1);q.innerHTML=`iddaa ile toplam oran <b>${n(o,2)}</b>, tutma ihtimali <b>%${n(p*100,1)}</b>. Hesaba göre yatırılan her 100 TL'nin uzun vadede ortalama <b>${n(o*p*100,0)} TL</b>'si geri döner. ${o*p>=1?"Oran yeterli, ama kuponun tutacağı anlamına gelmez.":"<b>Bu oranlarla uzun vadede kaybettirir.</b>"}`})}
document.oninput=ev=>{const q=ev.target;if(!q.dataset.i)return;if(q.value.trim())IO[q.dataset.i]=q.value.trim();else delete IO[q.dataset.i];document.querySelectorAll("[data-i]").forEach(z=>{if(z!=q&&z.dataset.i==q.dataset.i)z.value=q.value});try{localStorage.setItem("iddaa",JSON.stringify(IO))}catch(h){}iyaz()};
const PN={KV:"Karşılıklı gol var",P11:"İlk yarı 1, maç sonu 1 (1/1)",MS1:"Maç sonu 1",MS2:"Maç sonu 2",U25:"2,5 Üst"},sec=x=>x.Pazar=="MS1"?`Maç sonu 1 <span class="m">(${e(x.Ev)} kazanır)</span>`:x.Pazar=="MS2"?`Maç sonu 2 <span class="m">(${e(x.Dep)} kazanır)</span>`:`2,5 Üst <span class="m">(en az 3 gol)</span>`;
const tvr=x=>`<div class="r"><div><b>${e(x.Ev)} – ${e(x.Dep)}</b><br>${alt(x)}<br><b>${sec(x)}</b></div><div class="v">%${n(x.P,0)}<br><span class="m">${x.Site} site ortalaması ${n(x.Oran,2)}</span><br><span class="s2">en az ${n(100/x.P,2)} ise oyna</span></div>${ioran(x,x.P)}</div>`;
const YN={KG:"İki yarıda da karşılıklı gol",U6:"6 ve üzeri gol",P12:"İlk yarı 1, maç sonu 2 (1/2)",P21:"İlk yarı 2, maç sonu 1 (2/1)"};
function sik(c){const l=(O.sik||{})[c.bas]||[],bas="<h2>İstatistik kuponu</h2>";if(l.length<3)return "";if(basl(l))return bas+yok("Bu kuponun maçları başladı, sonucu Karne sekmesinde görünür.");
 const p=l.reduce((a,x)=>a*x.P/100,1),q=l.map(x=>x.P/100),iki=p+q[0]*q[1]*(1-q[2])+q[0]*q[2]*(1-q[1])+q[1]*q[2]*(1-q[0]);
 return bas+`<p>İki yarıda KG, 6+ gol, 1/2 ve 2/1 için uygun görünen hareketli maçlarda daha sık gelen sonuçlar: KG var, 2,5 Üst ve 1/1.</p>`+l.map(x=>`<div class="r"><div><b>${e(x.Ev)} – ${e(x.Dep)}</b><br>${alt(x)}<br><b>${PN[x.Pazar]}</b></div><div class="v">%${n(x.P,0)}<br><span class="s2">en az ${n(100/x.P,2)} ise oyna</span></div>${ioran(x,x.P)}</div>`).join("")
 +`<p>Üçü birlikte tutma ihtimali <b>%${n(p*100,0)}</b>, en az ikisi <b>%${n(iki*100,0)}</b>. Üçlü kuponda toplam oran <b>en az ${n(1/p,2)}</b> değilse uzun vadede kaybettirir.</p>`+kt(l)+`<p class="m">Son 5 sezonun 291 döneminde, bütün maçlar arasından seçince üçü birlikte %27, en az ikisi %71 tuttu. Burada aşağıdaki yüksek oranlıların maçları kullanılmadığı için ihtimal daha düşük olabilir.</p>`}
function yuk(c){const l=(O.yuk||{})[c.bas]||[],bas="<h2>Yüksek oranlı seçimler</h2>";if(l.length<4)return "";if(basl(l))return bas+yok("Bu dönemin yüksek oranlı seçimlerinin maçları başladı.");
 let d=[1];l.forEach(x=>{const q=x.P/100,t=Array(d.length+1).fill(0);d.forEach((v,j)=>{t[j]+=v*(1-q);t[j+1]+=v*q});d=t});
 return bas+`<p>Seyrek tutan, yüksek ödeyen 4 seçim, 4 ayrı maçtan. Oranı sınırın altında olanı oynama.</p>`+l.map(x=>`<div class="r"><div><b>${e(x.Ev)} – ${e(x.Dep)}</b><br>${alt(x)}<br><b>${YN[x.Pazar]}</b></div><div class="v">%${n(x.P,1)}<br><span class="s2">en az ${n(100/x.P,1)} ise oyna</span></div>${ioran(x,x.P)}</div>`).join("")
 +`<div class="tb"><table><tr><th>Nasıl oynarsan</th><th>En az gereken</th><th>Para alma ihtimali</th></tr><tr><td>4 seçimi tek tek</td><td>1 tutan</td><td><b>%${n(100*(1-d[0]),0)}</b></td></tr><tr><td>Sistem 2 (6 kolon)</td><td>2 tutan</td><td><b>%${n(100*(1-d[0]-d[1]),1)}</b></td></tr><tr><td>Sistem 3 (4 kolon)</td><td>3 tutan</td><td><b>%${n(100*(d[3]+d[4]),2)}</b></td></tr></table></div><p class="m">Tek oynayabilmek için maçın MBS'si 1 olmalı. Para almak kâr etmek demek değildir. Çoğu dönem dördü de tutmaz, bu yüzden küçük tutarla oynanır.</p>`}
const kalan=l=>(l||[]).filter(x=>x.Bas?new Date(x.Bas)>new Date():x.Gun>=bugun);
function tav(c){const h=(O.tav||{})[c.bas]||[],l=kalan(h),k=h.slice(0,3),T=O.tav_test||{},s=(ad,z)=>z?`<tr><td>${ad}</td><td>${n(z[0],0)}</td><td>%${n(z[1],0)}</td><td>${n(z[2],2)}</td><td>${n(z[3],0)} TL</td></tr>`:"";
 const kk=(k,ad,ac)=>{if(basl(k))return `<h2>${ad}</h2>`+yok("Bu kuponun maçları başladı, sonucu Karne sekmesinde görünür.");const o=k.reduce((a,x)=>a*x.Oran,1),p=k.reduce((a,x)=>a*x.P/100,1);return `<h2>${ad}</h2><p>${ac}</p><ol>${k.map(x=>`<li><b>${e(x.Ev)} – ${e(x.Dep)}</b>: ${sec(x)} <span class="m">${kisa(x.Gun)}${x.Bas?saat(x):""}</span></li>`).join("")}</ol><p>Yabancı sitelerde toplam oran <b>≈${n(o,2)}</b>. Tutma ihtimali <b>%${n(p*100,0)}</b>. iddaa'da toplam oran <b>en az ${n(1/p,2)}</b> değilse uzun vadede kaybettirir.</p>`+kt(k)};
 const q=(h.length>1?kk(h.slice(0,2),"2 maçlık tavsiye kuponu","Listenin en güçlü 2 seçimi. Kupon yapacaksan en kısa hali bu."):"")
 +`<h2>Kupon yaparken</h2><ul><li><b>En çok 2–3 maç koy.</b> Her maç hem tutma ihtimalini düşürür hem sitelerin payını bir kez daha ekler.</li><li><b>Sistem kuponunda gereken en az sayıya bak.</b> 8 maçlık “3, 5” sisteminde tek maçın tutması hiçbir şey ödemez, en az 3 maç gerekir.</li><li><b>Aynı maçı birkaç kupona yazma.</b> O maç yatınca hepsi birden zarar görür.</li></ul>`
 +((O.siklik||[]).length?`<h2>Yüksek oranlılar ne sıklıkla tutuyor?</h2><div class="tb"><table><tr><th>Bahis</th><th>100 maçta</th><th>Başa baş oran</th></tr>${O.siklik.map(z=>`<tr><td>${z[0]}</td><td><b>${n(z[2],1)}</b></td><td>${n(100/z[2],1)}</td></tr>`).join("")}</table></div><p class="m">Son 5 sezonun ${n(O.siklik[0][1],0)} maçı. Ortalama bir maçta oran “başa baş” değerin altındaysa uzun vadede kaybettirir. En gollü görünen maçlarda bu ihtimaller iki katına yaklaşabilir.</p>`:"")
+sik(c)+yuk(c)
 +(k.length==3?kk(k,"3 maçlık tavsiye kuponu","Listenin en güçlü 3 seçimi birlikte. Tek tek oynamaya göre daha risklidir, çünkü bir maç yatınca hepsi yatar ve sitelerin payı üst üste biner."):"");
 return `<p>Tutma ihtimali en az %60, oranı en az 1,25 olan seçimler: maç sonucu ve 2,5 Üst. Her maçtan yalnızca en güçlü seçim alınır, oranı olağandışı değişen maçlar alınmaz.</p><h2>Seçtiğim maçlar</h2>${bdur()}`+(l.map(tvr).join("")||yok("Bu dönem için şarta uyan maç kalmadı. Uygun maç yoksa zorlamıyorum."))+q
 +(T.tek?`<h2>Bu kural geçmişte ne yaptı?</h2><div class="tb"><table><tr><th>Son iki sezon</th><th>Seçim</th><th>Tutan</th><th>Ortalama oran</th><th>100 TL'den dönen</th></tr>${s("Tavsiyeler, tek tek",T.tek)}${s("2 maçlık tavsiye kuponu",T.iki)}${s("3 maçlık tavsiye kuponu",T.kupon)}${s("İhtimali %30 altı seçimler",T.uzak)}</table></div><p class="m">100 TL'nin altı zarar demektir. Yabancı sitelerin ortalama oranıyla hesaplandı, iddaa oranı daha düşükse sonuç daha kötü olur. Geçmiş sonuç gelecek için güvence değildir.</p>`:"")}
const basl=l=>l.some(x=>x.Bas?new Date(x.Bas)<=new Date():x.Gun<bugun);
function bug(){const w=(O.k35||{})[c1.bas]||{},T=O.karne_tur||{},G=((O.gunluk||{})[bugun]||[]).filter(x=>!x.Bas||new Date(x.Bas)>new Date()).sort((a,b)=>b.U35-a.U35),za=(a,b)=>(a.Bas||"z").localeCompare(b.Bas||"z"),kis=x=>sat(x,`3,5 Üst %${n(x.U35,0)}<br><span class="s2">en az ${n(100/x.U35,2)} ise oyna</span>`);
 const ku=["k2","k20"].map(t=>{const l=w[t]||[],r=(O.karne||[]).find(v=>v.gun==bugun&&v.tur==t);if(l.length&&!basl(l)&&l.some(x=>x.Gun==bugun))return kpn(t=="k2"?"2 maçlık kupon":"20 oranlı kupon","",l);
  return r?`<h2>${T[t]}</h2><p>Bugünün kuponu, maçları başladı.</p><ol>${r.ayak.map(x=>`<li>${e(x.Ev)} – ${e(x.Dep)} <span class="m">${kisa(x.Gun)}${saat(x)}${x.skor?" · "+x.skor:""}</span></li>`).join("")}</ol>`:""}).join("");
 const us=Object.entries(O.uyari||{}).filter(([k])=>k.slice(0,10)==bugun),h=O.pencere.flatMap(z=>z.hareket).filter(x=>gun(x.Tarih)==bugun).sort((a,b)=>Math.abs(b.Degisim)-Math.abs(a.Degisim)).slice(0,5);
 return `<h2 style="margin-top:12px">${uzun(bugun)}</h2>`+(ku||yok("Bugün başlayan kupon yok. Dönemin kuponu “Tüm maçlar” altındaki “3,5 Üst kuponu” başlığında."))
 +"<h2>Bugünün tavsiyeleri</h2>"+(kalan((O.tav||{})[c1.bas]).filter(x=>x.Gun==bugun).map(tvr).join("")||yok("Bugün için tavsiye şartına uyan maç yok."))
 +"<h2>Bugünün en gollü görünen maçları</h2>"+(G.slice(0,10).sort(za).map(kis).join("")||yok("Bugün için kalan maç yok."))+(G.length>10?`<details><summary>Diğer ${G.length-10} maç</summary>${G.slice(10).sort(za).map(kis).join("")}</details>`:"")
 +"<h2>Bugün oranı değişen maçlar</h2>"+(us.map(([k,v])=>{const q=k.split("|");return `<div class="r"><div><b>${e(q[1])} – ${e(q[2])}</b><br><span class="u">Oranı olağandışı değişti</span></div><div class="v">${e(v[0])}: %${n(v[1],0)} → %${n(v[2],0)}</div></div>`}).join("")+h.map(x=>sat(x,`${e(x.Secenek)}: ${n(x.Ilk,2)} → ${n(x.Son,2)}`)).join("")||yok("Bugünün maçlarında dikkat çeken değişim yok."))}
function dog(){const d=O.dogruluk||{},ba=b=>b[1]>100?`%${b[0]} ve üstü`:b[0]?`%${b[0]}–${b[1]}`:`%${b[1]} altı`,tb=(l,bs)=>`<div class="tb"><table><tr><th>${bs}</th><th>Maç</th><th>Tahmin ortalaması</th><th>Gerçekte olan</th></tr>${l.map(z=>`<tr><td>${z[0]}</td><td>${n(z[1],0)}</td><td>%${n(z[2],1)}</td><td><b>%${n(z[3],1)}</b></td></tr>`).join("")}</table></div>`,b=l=>l.map(z=>[ba(z),...z.slice(2)]),t=(d.canli||[]).reduce((k,z)=>k+z[2],0);
 return "<h2>Tahminler ne kadar doğru çıkıyor?</h2><p>Son iki sütun birbirine ne kadar yakınsa tahmin o kadar güvenilirdir.</p><h3>3,5 Üst, bu sitenin kayıtları</h3>"+(t?tb(b(d.canli),"Verilen ihtimal")+(t<200?yok(`Henüz ${t} maç var. 200 maçtan önce sonuç çıkarma.`):""):yok("Sonuçlanan maç yok. Kayıt başladı, maçlar bittikçe burası dolar."))+yok(`${d.bekleyen||0} maçın sonucu bekleniyor.`)
 +((d.tur||[]).length?"<h3>Bütün bahis türleri, bu sitenin kayıtları</h3>"+tb(d.tur.map(z=>[(K.find(q=>q[0]==z[0])||[0,z[0]])[1],...z.slice(1)]),"Bahis türü"):"")
 +((d.gecmis||[]).length?"<h3>3,5 Üst, son iki sezonla deneme</h3>"+tb(b(d.gecmis),"Verilen ihtimal")+yok("Eski maçların maç öncesi oranlarından, aynı yöntemle hesaplandı. Siteyi açmadan önceki maçlardır, gerçek kupon kaydı değildir."):"")}
function kpn(ad,ac,l){if(!l||!l.length)return `<h2>${ad}</h2>`+yok("Bu dönem için uygun maç yok.");
 if(basl(l))return `<h2>${ad}</h2>`+yok("Bu kuponun maçları başladı. Yeni kupon bir sonraki güncellemede gelir; sonucu Karne sekmesinde görünür.");
 const o=l.reduce((k,x)=>k*x.Oran,1),p=l.reduce((k,x)=>k*x.P/100,1);
 return `<h2>${ad}</h2><p>${ac}</p>`+l.map(x=>ust1(x,x.P,x.Oran)).join("")+`<p style="margin-top:12px">Toplam oran <b>≈${n(o,1)}</b>. Tutma ihtimali <b>%${n(p*100,1)}</b>, yani yaklaşık <b>${n(Math.max(1,Math.round(1/p)),0)} denemede 1</b>.</p>`+kt(l)}
function ust(c){const w=(O.k35||{})[c.bas]||{},l=taze((O.u35||{})[c.bas]).filter(x=>x.U35>=20),v=[...(w.k2||[]),...(w.k20||[])],y=l.filter(x=>!v.some(z=>z.Ev==x.Ev&&z.Dep==x.Dep)).slice(0,5);
 return `<p class="m">iddaa oranını kutulara yaz, sayfa sınırla karşılaştırıp kuponun gerçek toplamını hesaplar. “En az … ise oyna”: iddaa bundan düşük veriyorsa o seçim, hesaba göre uzun vadede kaybettirir. iddaa oranları çoğu zaman bu sınırın altında kalır. “Site ortalaması” yabancı kitapçıların gerçek 3,5 Üst oranıdır. Garanti kupon yoktur. Yazdıkların yalnızca bu cihazda saklanır.</p>`
 +kpn("2 maçlık kupon","Toplam oranı 4–5 civarında, daha sık tutması beklenen kupon.",w.k2)+kpn("20 oranlı kupon","En az 4 gol beklenen güçlü maçlardan, toplam oranı 20 civarında.",w.k20)+(y.length?"<h2>Yedek maçlar</h2>"+y.map(x=>ust1(x,x.U35,tor(x))).join(""):"")}
function kar(){const K0=O.karne||[],T=O.karne_tur||{},orn=v=>v.ayak.reduce((k,x)=>x.s=="v"?k:k*x.Oran,1),D={w:"Tuttu",l:"Yattı",v:"İptal",b:"Bitti","":"Bekliyor"};
 const oz=Object.keys(T).map(t=>{const l=["t1","h4","o1"].includes(t)?K0.filter(v=>v.tur==t).flatMap(v=>v.ayak.map(x=>({durum:x.s,ayak:[x]}))):K0.filter(v=>v.tur==t),b=l.filter(v=>v.durum=="w"||v.durum=="l"),w=b.filter(v=>v.durum=="w"),f=w.reduce((k,v)=>k+100*orn(v),0)-100*b.length;return `<tr><td>${T[t]}</td><td>${b.length}</td><td>${w.length}</td><td>${l.filter(v=>!v.durum).length}</td><td class="${f>0?"y":""}">${b.length?(f>0?"+":"")+n(f,0)+" TL":"–"}</td></tr>`}).join("");
 return `<p>Her kupon ilk maçının günü, maçlar başlamadan kaydedilir ve sonradan değiştirilmez. Kâr ve zarar, her kupona 100 TL yatırılmış gibi, yabancı sitelerin ortalama oranıyla (yoksa tahminle) hesaplanır; iddaa oranı genelde daha düşüktür.</p><div class="tb"><table><tr><th>Kupon</th><th>Sonuçlanan</th><th>Tutan</th><th>Bekleyen</th><th>Kâr / zarar</th></tr>${oz}</table></div>`+dog()+"<h2>Kayıtlı kuponlar</h2>"+(K0.length?K0.slice(0,60).map(v=>`<h3>${uzun(v.gun)}</h3><p><b>${T[v.tur]||v.tur}</b> ${["t1","h4","o1"].includes(v.tur)?"":`· oran ≈${n(orn(v),1)} `}· <span class="${v.durum=="w"?"u":"m"}">${D[v.durum]}</span></p><ol>${v.ayak.map(x=>`<li>${e(x.Ev)} – ${e(x.Dep)} <span class="m">${(K.find(z=>z[0]==x.Pazar)||[0,PN[x.Pazar]||""])[1]}${x.skor?", "+x.skor:""} · ${D[x.s]}</span></li>`).join("")}</ol>`).join(""):yok("Henüz kayıtlı kupon yok."))+'<p class="m">Sonuçlar kaynağa genelde pazar ve çarşamba geceleri eklenir, bu yüzden karne birkaç gün geriden gelebilir.</p>'}
const bson=()=>BL.mac.reduce((a,m)=>m.g>a?m.g:a,""),bvar=()=>BL.mac.length>0&&bson()>=bugun;
function bdur(){const m=BMSG?`<p role="status"><b>${e(BMSG)}</b></p>`:"";if(bvar())return m+`<p class="m">iddaa oranları yüklediğin bültenden alınıyor (${kisa(BL.mac.reduce((a,z)=>z.g<a?z.g:a,"9999"))} – ${kisa(bson())}).</p>`;
 return `<p>${BL.mac.length?"Yüklü bültenin süresi geçti.":"Bülten yüklü değil."} PDF'yi seç, iddaa oranları kendiliğinden gelsin.</p><p><label class="yb"><input id="bf" type="file" accept="application/pdf,.pdf">Bülten PDF'sini seç</label></p>${m}`}
const ido=x=>{const b=bbul(x);return io(ik(x))||(b&&b.o[x.Pazar||"U35"])||0};
function ter(){const l=kalan(O.oyna),dus=l.filter(x=>{const o=ido(x);return o&&o<100/x.P}),iyi=l.filter(x=>!dus.includes(x)).sort((a,b)=>(ido(b)?1:0)-(ido(a)?1:0)),hic=iyi.filter(x=>!ido(x)).length,
 sa=x=>`<div class="r"><div><b>${e(x.Ev)} – ${e(x.Dep)}</b><br>${alt(x)}<br><span class="u" data-oy="${e(ik(x))}" data-s="${100/x.P}">Oynanabilir</span> <b>${e(x.Pazar=="MS1"?x.Ev:x.Dep)} kazanır</b> <span class="m">(maç sonu ${x.Pazar=="MS1"?1:2})</span></div><div class="v">%${n(x.Ilk,0)} → %${n(x.P,0)}<br><span class="s2">en az ${n(100/x.P,2)} ise oyna</span></div>${ioran(x,x.P)}</div>`;
 return "<h2>Oynanabilir maçlar</h2><p>Bu maçlarda oran çok değişti: bahisler bir takıma kaydı.</p>"+bdur()+(iyi.map(sa).join("")||yok(l.length?"iddaa oranı yeterli olan maç yok, bu liste için oynama.":"Şu an oynanabilir maç yok. Oranı yeterince değişen maç çıkınca burada görünür."))
 +(hic&&bvar()?`<p class="m">${hic} maç yüklediğin bültende bulunamadı. Oranını kutuya elle yazabilirsin.</p>`:"")
 +(dus.length?`<details><summary>iddaa oranı düşük olduğu için elenen ${dus.length} maç</summary>${dus.map(sa).join("")}</details>`:"")
 +'<p class="m">Yüzdeler, takımın kazanma ihtimalinin ilk kayıttan bugüne nasıl değiştiğini gösterir. En az 5 puan artan maçlar listelenir. Son 5 sezonda böyle 2.427 takımın %55&#39;i kazandı. Kesin kazanç demek değildir; iddaa oranı yazılan sınırın altındaysa oynama.</p>'}
function kay(){const D={yok:"Anahtar eklenmedi",calisiyor:"Bağlı",hata:"Çalışmadı"},H={401:"anahtar yanlış",403:"yetki yok",404:"adres değişmiş",429:"sorgu hakkı doldu",0:"siteye ulaşılamadı"};
 return `<p>Oranların alındığı ve alınabileceği siteler. “Bağlı”, anahtarın çalıştığını gösterir. Yeni kaynak eklemek için anahtarı GitHub'da, aşağıdaki adla gizli anahtar olarak kaydet.</p>`+(O.kaynak||[]).map(k=>`<div class="r"><div><b>${e(k.ad)}</b><br><span class="m">${e(k.ne)}</span><br><span class="m">Anahtar adı: <code>${e(k.gizli)}</code></span></div><div class="v">${k.durum=="calisiyor"?'<span class="u">Bağlı</span>':D[k.durum]}${k.durum=="hata"?`<br><span class="m">${H[k.kod]||"kod "+k.kod}</span>`:""}</div></div>`).join("")+'<p class="m">Bunlar yabancı kitapçı oranlarıdır, iddaa oranı değildir. Anahtarını bu sayfaya veya koda yazma.</p>'}
const PK={"İki yarıda da KG":"KG","İY Ev / MS Deplasman":"P12","İY Deplasman / MS Ev":"P21","Toplam 6+ gol":"U6"};
const idk=(x,k)=>{const b=bbul(x),o=b&&b.o[k];return o?`<br><span class="m">iddaa ${n(o,2)}: ${o<x.Adil?"düşük":k=="U6"?"sınırın üstünde":"sınırın üstünde, ama bu türde hesap güvenilir değil"}, MBS ${b.m}</span>`:""};
function one(w){const l=taze(w.tahmin);return "<p>Her bahis türünde ihtimali normalden yüksek en güçlü 3 maç.</p>"+PAZ.map(([k,ad])=>{const s=l.filter(x=>x.Pazar==k).sort((a,b)=>b.P-a.P).slice(0,3);return `<h2>${ad}</h2>`+(s.length?s.map(x=>sat(x,`%${n(x.P,1)}<br><span class="s2">en az ${n(x.Adil,1)} ise oyna</span>${idk(x,PK[k])}`,PK[k])).join(""):yok("Öne çıkan maç yok."))}).join("")}
function tum(c){const L=D.filter(x=>x.Gun>=c.bas&&x.Gun<=c.bit&&x.Gun>=bugun).sort((a,b)=>sr=="Gun"?a.Gun.localeCompare(b.Gun)||a.Ev.localeCompare(b.Ev,"tr"):(b[sr]||0)-(a[sr]||0));if(!L.length)return yok("Bu dönem için henüz maç yok. Hafta sonu maçları genelde cuma, hafta içi maçları salı günü eklenir.");
 const en={};K.forEach(([k])=>en[k]=[...L].sort((a,b)=>(b[k]||0)-(a[k]||0))[Math.min(2,Math.floor((L.length-1)/4))][k]);let g="";
 return `<p class="m">Sarı kutular, o bahis türünde ihtimali en yüksek maçları gösterir.</p><div class="s">${[["Gun","Tarihe göre"],...K].map(([k,a])=>`<button data-s="${k}" class="${sr==k?"on":""}">${a}</button>`).join("")}</div>`+L.map(x=>{const h=sr=="Gun"&&x.Gun!=g?`<h2>${uzun(g=x.Gun)}</h2>`:"";return h+`<div class="r"><div><b>${e(x.Ev)} – ${e(x.Dep)}</b>${uy(x)}</div><span class="m">${sr=="Gun"?"":kisa(x.Gun)+" · "}${e(LIG[x.Lig]||x.Lig)}</span><div class="p">${K.map(([k,a])=>`<span class="${x[k]>=en[k]?"g":""}"><i>%${n((x[k]||0)*100,1)}</i>${a}</span>`).join("")}</div>${detay(x)}</div>`}).join("")}
function kup(w){return "<p>Her maçtan modelin en güçlü bulduğu tek bahis seçilir.</p>"+(w.kupon.k6.maclar.length==w.kupon.k7.maclar.length?["k6"]:["k6","k7"]).map(k=>{const l=w.kupon[k],m=l.maclar;return `<h2>${m.length} maçlık liste</h2>`+(m.length?`<ol>${m.map(x=>`<li><b>${e(x.Ev)} – ${e(x.Dep)}</b>: ${e((PAZ.find(p=>p[0]==x.Pazar)||[0,x.Pazar])[1])}${x.P?` <span class="m">%${n(x.P,1)}, en az ${n(100/x.P,1)} ise oyna</span>`:""}${x.Zayif?' <span class="m">(zayıf aday)</span>':""}</li>`).join("")}</ol><p>Hepsinin birlikte tutma ihtimali: <b>${n(l.Bir||0,0)} denemede 1</b></p>`:yok("Yeterli maç yok."))}).join("")}
function sko(w){const s=taze(w.skor),r=s.length?s:taze(w.skor_ref),k=taze(w.kg);return "<h2>Favori 4-1 kazanır</h2>"+(s.length?"":yok("Adil oranı 12'nin altında maç yok. En yakın olanlar:"))+(r.map(x=>sat(x,`${e(x.FavAd)} ${e(x.Skor)}<br><span class="m">adil oran ${n(x.SkorAdil,1)}</span>`)).join("")||yok("Maç yok."))+"<h2>Yarı KG oranları birbirine yakın</h2><p class='m'>İlk yarı KG var ile ilk yarı KG yok, ikinci yarı KG var arasındaki fark en çok 0,10.</p>"+(k.map(x=>sat(x,`${n(x.Kg1Adil,2)} / ${n(x.Kg1Yok2Adil,2)}`)).join("")||yok("Bu şartı sağlayan maç yok."))}
function ora(w){const a=taze(w.oneri).sort((x,y)=>y.Deger-x.Deger),h=taze(w.hareket).sort((x,y)=>Math.abs(y.Degisim)-Math.abs(x.Degisim)).slice(0,15);const us=Object.entries(O.uyari||{}).map(([k,v])=>{const q=k.split("|");return{Gun:q[0],Ev:q[1],Dep:q[2],v}}).filter(x=>x.Gun>=bugun).sort((a,b)=>a.Gun.localeCompare(b.Gun));
 return "<h2>Olağandışı oran hareketi</h2><p class='m'>Son 3 günde kazanma ihtimali 5 puandan fazla kayan maçlar. Çoğu zaman sakatlık, kadro veya hava haberidir; şike kanıtı değildir. Bu maçlar kuponlara alınmaz.</p>"+(us.map(x=>`<div class="r"><div><b>${e(x.Ev)} – ${e(x.Dep)}</b><br><span class="m">${kisa(x.Gun)}</span></div><div class="v">${e(x.v[0])}: %${n(x.v[1],0)} → %${n(x.v[2],0)}</div></div>`).join("")||yok("Şu an böyle bir maç yok."))+"<h2>Kitapçılar arasında öne çıkan oranlar</h2><p class='m'>Yabancı kitapçıların oranlarıdır, iddaa'da geçerli değildir.</p>"+(a.map(x=>sat(x,`${e(x.Secenek)}: ${n(x.EnYuksek,2)}<br><span class="m">${e(x.EnYuksekKitap)}, ortanca ${n(x.Ortanca,2)}</span>`)).join("")||yok("Belirgin fark yok."))+"<h2>En çok değişen oranlar</h2><p class='m'>Düşen oran, o seçeneğe para veya haber geldiğini düşündürür.</p>"+(h.map(x=>sat(x,`${e(x.Secenek)}: ${n(x.Ilk,2)} → ${n(x.Son,2)}<br><span class="m">${x.Degisim<0?"düştü":"çıktı"} %${n(Math.abs(x.Degisim)*100,0)}</span>`)).join("")||yok("Kayda değer değişim yok."))+`<p style="margin-top:14px"><a href="oranlar.csv">Tüm oranları indir (CSV)</a></p>`}
function ciz(){const al=ALT.some(q=>q[0]==tb),c=DN[wi],w=O.pencere.find(x=>x.bas==c.bas);
 $("d").innerHTML=DN.map((q,i)=>`<button data-d="${i}" class="${i==wi?"on":""}">${kisa(q.bas)} – ${kisa(q.bit)}</button>`).join("");
 $("t").innerHTML=TB.map(([k,a])=>`<button data-t="${k}" class="${k==(al?"tum":tb)?"on":""}">${a}</button>`).join("");
 $("a").style.display=al?"":"none";$("a").innerHTML=al?ALT.map(([k,a])=>`<button data-t="${k}" class="${k==tb?"on":""}">${a}</button>`).join(""):"";
 $("d").style.display=["bug","idd","ter","kar","kay"].includes(tb)?"none":"";KT=[];
 $("i").innerHTML=tb=="bug"?bug():tb=="idd"?idd():tb=="tav"?tav(c):tb=="ust"?ust(c):tb=="kar"?kar():tb=="kay"?kay():tb=="ter"?ter():tb=="tum"?tum(c):!w?yok("Bu dönem için kayıtlı maç yok."):({one,kup,sko,ora})[tb](w);iyaz()}
document.onclick=ev=>{const b=ev.target.closest("button");if(!b)return;if(b.dataset.d)wi=+b.dataset.d;if(b.dataset.t)tb=b.dataset.t;if(b.dataset.s)sr=b.dataset.s;ciz()};
ciz();
</script></body></html>"""

if __name__ == "__main__":
    main()
