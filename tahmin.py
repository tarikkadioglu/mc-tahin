#!/usr/bin/env python3
"""
Günlük çalışan tahmin motoru.
1) football-data.co.uk'tan lig verilerini indirir ve data/ klasöründe biriktirir
2) Yarı bazlı Poisson modelini kurar
3) Yaklaşan maçlar için 4 pazarın olasılığını hesaplar
4) docs/index.html ve docs/tahminler.csv dosyalarını yazar
"""
import datetime as dt
import collections
import difflib
import io
import json
import os
import re
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.stats import poisson

# ---------------- AYARLAR ----------------
LIGLER = ["T1", "E0", "D1", "SP1", "I1", "F1"]  # T1=Süper Lig, E0=Premier Lig, D1=Bundesliga, SP1=La Liga, I1=Serie A, F1=Ligue 1
SEZON_SAYISI = 4        # kaç sezonluk veri indirilsin (3 tam yılı kapsamak için 4)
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


def sezon_kodlari(bugun=None):
    bugun = bugun or dt.date.today()
    bas = bugun.year if bugun.month >= 7 else bugun.year - 1
    return [f"{(b) % 100:02d}{(b + 1) % 100:02d}" for b in range(bas, bas - SEZON_SAYISI, -1)]


def indir(url, hedef):
    """İndirir ve data/ içine yazar. Başarısız olursa eski kopya kalır."""
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        if len(r.content) < 200:
            raise ValueError("boş dosya")
        hedef.write_bytes(r.content)
        print(f"indirildi: {hedef.name}")
    except Exception as e:
        print(f"indirilemedi: {hedef.name} ({e})" + (" - eski kopya kullanılacak" if hedef.exists() else ""))


def csv_oku(yol):
    try:
        return pd.read_csv(yol, encoding="utf-8-sig", on_bad_lines="skip")
    except UnicodeDecodeError:
        return pd.read_csv(yol, encoding="latin-1", on_bad_lines="skip")


def gecmis_yukle():
    parcalar = []
    for lig in LIGLER:
        for s in sezon_kodlari():
            yol = DATA / f"{lig}_{s}.csv"
            indir(BASE.format(sezon=s, lig=lig), yol)
            if yol.exists():
                d = csv_oku(yol)
                d["Lig"] = lig
                parcalar.append(d)
    if not parcalar:
        raise SystemExit("Hiç veri yok.")
    d = pd.concat(parcalar, ignore_index=True)
    d = d.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "HTHG", "HTAG"])
    d["H2"] = d["FTHG"] - d["HTHG"]
    d["A2"] = d["FTAG"] - d["HTAG"]
    return d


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
    p12 = p21 = p6 = 0.0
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
    return {"KG": kg, "P12": p12, "P21": p21, "U6": p6}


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
            "Lig": r.get("Div", ""), "Ev": r["HomeTeam"], "Dep": r["AwayTeam"], "kitap": kit, "piyasa": piyasa}


API = "https://api.the-odds-api.com/v4"
API_CACHE = DATA / "api_cache.json"
API_TTL_SAAT = 20      # API verisi bu süreden eskiyse yenilenir (ücretsiz kredi korunur)
API_MIN_KREDI = 30     # kalan kredi bunun altına düşerse API çağrılmaz
BASKET_MAX_LIG = 4     # en fazla kaç basketbol ligi çekilsin (EuroLeague ve NBA öncelikli)
BASKET_DEGER = 1.03    # basketbolda öneri için: en yüksek oran x adil olasılık en az bu kadar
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
                            "Lig": lig, "Ev": ev_, "Dep": dep_, "kitap": kit, "piyasa": {"Max": {}, "Avg": {}}})
        except Exception as e:
            hata += 1
            print(f"The Odds API futbol hatası ({lig}): {e}")
    return out, hata, kalan


def _basket_cek(anahtar):
    """Aktif basketbol liglerinin maç toplamı (alt/üst) oranları. Liste isteği kredi harcamaz."""
    out, hata, kalan = [], 0, None
    try:
        r = requests.get(f"{API}/sports/", params={"apiKey": anahtar}, timeout=30)
        r.raise_for_status()
        sporlar = [x for x in r.json() if x.get("group") == "Basketball" and x.get("active")]
    except Exception as e:
        print(f"The Odds API basketbol listesi hatası: {e}")
        return out, 1, kalan
    sporlar.sort(key=lambda x: 0 if ("euroleague" in x["key"] or "nba" in x["key"]) else 1)
    for sp in sporlar[:BASKET_MAX_LIG]:
        try:
            r = requests.get(f"{API}/sports/{sp['key']}/odds/",
                             params={"apiKey": anahtar, "regions": "eu", "markets": "totals",
                                     "oddsFormat": "decimal"}, timeout=30)
            r.raise_for_status()
            kalan = _kalan(r, kalan)
            for ev in r.json():
                kit = {}
                for b in ev.get("bookmakers", []):
                    for mk in b.get("markets", []):
                        if mk["key"] != "totals":
                            continue
                        o = {x["name"]: x for x in mk.get("outcomes", [])}
                        if "Over" in o and "Under" in o and o["Over"].get("point") is not None:
                            kit[b["title"]] = {"line": float(o["Over"]["point"]),
                                               "over": o["Over"]["price"], "under": o["Under"]["price"]}
                if kit:
                    tr = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00")) + _TR_SAAT
                    out.append({"Sport": sp["title"], "Ev": ev["home_team"], "Dep": ev["away_team"],
                                "Gun": tr.strftime("%Y-%m-%d"), "Tarih": tr.strftime("%d/%m/%Y %H:%M"),
                                "kitap": kit})
        except Exception as e:
            hata += 1
            print(f"The Odds API basketbol hatası ({sp['key']}): {e}")
    return out, hata, kalan


def api_veri():
    """İsteğe bağlı: The Odds API'den ek futbol kitapçıları ve basketbol. Önbellekli, krediyi korur."""
    anahtar = os.environ.get("ODDS_API_KEY", "").strip()
    if not anahtar:
        return [], [], "kapalı (ODDS_API_KEY tanımlı değil)"
    eski = None
    if API_CACHE.exists():
        try:
            eski = json.loads(API_CACHE.read_text(encoding="utf-8"))
        except Exception:
            eski = None
    if eski:
        yas = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(eski["zaman"])).total_seconds() / 3600
        if yas < API_TTL_SAAT:
            return eski["futbol"], eski["basket"], f"açık (önbellekten, {yas:.0f} saat önceki veri)"
        if eski.get("kalan") is not None and eski["kalan"] < API_MIN_KREDI:
            return eski["futbol"], eski["basket"], f"kredi azaldığı için önbellekten (kalan {eski['kalan']})"
    fut, h1, k1 = _futbol_cek(anahtar)
    bas, h2, k2 = _basket_cek(anahtar)
    kalan = k2 if k2 is not None else k1
    if not fut and not bas and eski:
        return eski["futbol"], eski["basket"], "çekilemedi, önbellekten"
    API_CACHE.write_text(json.dumps({"zaman": dt.datetime.now(dt.timezone.utc).isoformat(), "kalan": kalan,
                                     "futbol": fut, "basket": bas}, ensure_ascii=False), encoding="utf-8")
    hata = h1 + h2
    return fut, bas, (f"açık (futbol {len(fut)} maç, basketbol {len(bas)} maç, kalan kredi {kalan}"
                      + (f", {hata} hata" if hata else "") + ")")


def basket_analiz(m):
    """Bir basketbol maçında kitapçıların alt/üst oranlarını ortak çizgide karşılaştırır."""
    kit = m["kitap"]
    if len(kit) < MIN_KITAP:
        return None
    ana = collections.Counter(v["line"] for v in kit.values()).most_common(1)[0][0]
    ayni = {k: v for k, v in kit.items() if v["line"] == ana}
    if len(ayni) < MIN_KITAP:
        return None

    def adil(v):
        return (1 / v["over"]) / (1 / v["over"] + 1 / v["under"])

    if "Pinnacle" in ayni:
        po, ref = adil(ayni["Pinnacle"]), "Pinnacle"
    else:
        po, ref = statistics.median(adil(v) for v in ayni.values()), "Piyasa ortancası"
    ko, ku = max(ayni, key=lambda k: ayni[k]["over"]), max(ayni, key=lambda k: ayni[k]["under"])
    dg_o, dg_u = ayni[ko]["over"] * po, ayni[ku]["under"] * (1 - po)
    oneri = oneri_kitap = oneri_oran = None
    if max(dg_o, dg_u) >= BASKET_DEGER:
        if dg_o >= dg_u:
            oneri, oneri_kitap, oneri_oran = "Üst", ko, ayni[ko]["over"]
        else:
            oneri, oneri_kitap, oneri_oran = "Alt", ku, ayni[ku]["under"]
    lines = [v["line"] for v in kit.values()]
    return {"Sport": m["Sport"], "Ev": m["Ev"], "Dep": m["Dep"], "Gun": m["Gun"], "Tarih": m["Tarih"],
            "Cizgi": ana, "CizgiMin": min(lines), "CizgiMax": max(lines), "KitapSayisi": len(kit),
            "PUst": round(po * 100, 1), "Egilim": "Üst" if po >= 0.52 else ("Alt" if po <= 0.48 else "Dengeli"),
            "Oneri": oneri, "OneriKitap": oneri_kitap, "OneriOran": oneri_oran, "Referans": ref}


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
                               "Pazar": x["Pazar"],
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
                         "KgFark": round(abs(1 / kg1 - 1 / k2), 3)})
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


def arsiv_guncelle(paket, bugun=None):
    """Maç başına son analizi saklar. Oynanıp fikstürden çıkan maçlar, dönemin listesinde kalsın diye arşivde durur."""
    bugun = bugun or dt.date.today()
    try:
        eski = json.loads(ARSIV.read_text(encoding="utf-8")) if ARSIV.exists() else {}
    except Exception:
        eski = {}
    eski.update(paket)
    sinir = (bugun - dt.timedelta(days=10)).isoformat()
    eski = {k: v for k, v in eski.items() if v.get("gun", "") >= sinir}
    ARSIV.write_text(json.dumps(eski, ensure_ascii=False), encoding="utf-8")
    return eski


def oran_analizi(fd_list, ort, guc, gecmis, model_satirlar=()):
    api, basket_ev, api_durum = api_veri()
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
    har = hareket(tum)

    paket = {}
    for m in maclar:
        g = gun_str(m["Tarih"])
        if g:
            paket[f"{g}|{m['Ev']}|{m['Dep']}"] = {"gun": g, "satir": [], "aday": [], "hareket": [], "model": [], "ozel": []}
    for kaynak, alan in ((isaretli, "satir"), (aday, "aday"), (har, "hareket"), (list(model_satirlar), "model"), (ozel, "ozel")):
        for x in kaynak:
            g = gun_str(x["Tarih"])
            k = f"{g}|{x['Ev']}|{x['Dep']}"
            if k in paket:
                paket[k][alan].append(x)
    for ev in basket_ev:
        b = basket_analiz(ev)
        if b:
            paket[f"B|{b['Gun']}|{b['Ev']}|{b['Dep']}"] = {"gun": b["Gun"], "satir": [], "aday": [], "hareket": [],
                                                           "model": [], "ozel": [], "basket": [b]}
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
        w = donemler.setdefault(bas, {"bas": bas, "bit": bit, "ad": ad, "aday": [], "hareket": [], "ozel": [], "basket": []})
        for alan in ("aday", "hareket", "ozel", "basket"):
            w[alan] += v.get(alan, [])
    liste = []
    for bas in sorted(donemler):
        w = donemler[bas]
        sat = sorted(oneri.get(bas, []), key=lambda x: x["Deger"], reverse=True)[:30]
        sat.sort(key=lambda x: (gun_str(x["Tarih"]), x["Ev"], x["Secenek"]))
        hr = sorted(w["hareket"], key=lambda x: (gun_str(x["Tarih"]), x["Ev"], x["Secenek"]))[:60]
        tah, kup = pencere_tahmin(w["aday"])
        sirala = lambda l: sorted(l, key=lambda x: (x["Gun"], x["Ev"]))
        skor = sirala([x for x in w["ozel"] if x["SkorAdil"] < SKOR_ESIK])
        skor_ref = sorted(w["ozel"], key=lambda x: x["SkorAdil"])[:3]
        kg = sirala([x for x in w["ozel"] if x["KgFark"] <= KG_FARK])
        liste.append({"bas": bas, "bit": w["bit"], "ad": w["ad"], "oneri": sat, "hareket": hr, "skor": skor, "skor_ref": skor_ref, "kg": kg,
                      "basket": sorted(w["basket"], key=lambda x: (x["Gun"], x["Tarih"]))[:60],
                      "tahmin": tah, "kupon": kup})
    model.sort(key=lambda x: (x.get("Gun", ""), x["Ev"]))
    return {"model": model, "pencere": liste, "mac": len(maclar), "kitaplar": sorted(kitaplar),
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
        d = gecmis_yukle()
    except SystemExit:
        # veri hiç indirilemediyse bile sayfa klasörü boş kalmasın
        (DOCS / "index.html").write_text(
            "<!doctype html><meta charset=utf-8><p>Veri indirilemedi. Birkaç saat sonra tekrar denenecek.</p>",
            encoding="utf-8")
        print("Veri indirilemedi, geçici sayfa yazıldı.")
        return
    ort, guc = guc_hesapla(d)
    indir(FIXTURES, DATA / "fixtures.csv")
    satirlar, fx_rows, fd_list = [], [], []
    fx = DATA / "fixtures.csv"
    if fx.exists():
        f = csv_oku(fx).dropna(subset=["HomeTeam", "AwayTeam"])
        if "Div" in f:
            f = f[f["Div"].isin(LIGLER)]
        fd_list = [fd_mac(r) for _, r in f.iterrows()]
        for _, r in f.iterrows():
            if r["HomeTeam"] in guc and r["AwayTeam"] in guc:
                p = olasiliklar(r["HomeTeam"], r["AwayTeam"], ort, guc)
                satirlar.append({"Tarih": str(r.get("Date", "")), "Gun": gun_str(r.get("Date", "")), "Lig": r.get("Div", ""),
                                 "Ev": r["HomeTeam"], "Dep": r["AwayTeam"],
                                 **{k: round(float(v), 5) for k, v in p.items()}})
                fx_rows.append((r, p))
    gecmis = gecmis_oran_analizi(d)
    oran = oran_analizi(fd_list, ort, guc, gecmis, satirlar)
    pd.DataFrame(satirlar).to_csv(DOCS / "tahminler.csv", index=False, encoding="utf-8-sig")
    guncelleme = dt.datetime.now(dt.timezone.utc).strftime("%d.%m.%Y %H:%M UTC")
    html = SABLON.replace("__VERI__", json.dumps(oran["model"], ensure_ascii=False)) \
                 .replace("__ORAN__", json.dumps(oran, ensure_ascii=False)) \
                 .replace("__ZAMAN__", guncelleme).replace("__MAC__", str(len(d)))
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    print(f"{len(satirlar)} maç için tahmin yazıldı.")


SABLON = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Maç tahminleri</title>
<style>
:root{--bg:#f4f6f3;--fg:#17211c;--mut:#5d6b63;--bd:#d6ddd8;--ac:#17604a;--hi:#e3f1ea}
@media (prefers-color-scheme:dark){:root{--bg:#111815;--fg:#e8efea;--mut:#92a39a;--bd:#2c3a34;--ac:#52c79f;--hi:#1f3a30}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px}
h1{font:700 30px Georgia,serif;margin:0 0 6px}h2{font:700 20px Georgia,serif;margin:28px 0 8px}h3{font:600 16px system-ui,sans-serif;margin:16px 0 4px}h4{font:600 14px system-ui,sans-serif;margin:12px 0 2px}.m{color:var(--mut);font-size:14px}
button{font:inherit;color:inherit;background:none;border:1px solid var(--bd);border-radius:6px;padding:7px 12px;margin:0 6px 6px 0;cursor:pointer}
button.on{background:var(--hi);border-color:var(--ac)}
.w{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:640px;font-size:14px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--bd);white-space:nowrap}
</style></head><body><main>
<h1>Yarı bazlı maç tahminleri</h1>
<p class="m">Son güncelleme: __ZAMAN__ · modelde __MAC__ geçmiş maç var</p>
<div id="b"></div><div class="w"><table id="t"></table></div>
<div id="o"></div><p class="m">Bu sayfa olasılık tahmini üretir, kazanç garantisi vermez. Model sakatlık, kadro ve motivasyon bilmez. Bu pazarlar nadir olaylardır ve bahis şirketlerinin marjı yüksektir.</p>
</main><script>
const D=__VERI__,K=[["KG","İki yarıda da KG var"],["P12","İY Ev / MS Dep"],["P21","İY Dep / MS Ev"],["U6","Toplam 6+ gol"]];
const O=__ORAN__;
function ot(){
 const f=x=>x==null?"-":x, pc=x=>x==null?"-":(x*100).toFixed(1)+"%";
 const kp=(ad,l)=>"<h4>"+ad+"</h4>"+(l.maclar.length?"<ol>"+l.maclar.map(x=>`<li>${e(x.Ev)} - ${e(x.Dep)} <span class=m>(${e(x.Tarih)}, ${e(x.Lig)})</span>: <b>${e(x.Pazar)}</b>${x.Zayif?" <span class=m>· zayıf aday</span>":""}</li>`).join("")+"</ol><p class=m>"+(l.maclar.length<l.n?"Fikstürde yeterli maç olmadığı için "+l.maclar.length+" maçlık. ":"")+(l.maclar.some(x=>x.Zayif)?"“Zayıf aday”, olasılığı normal sıklığın belirgin üstünde olmayan, listeyi tamamlamak için eklenen maçtır. ":"")+"Hepsinin birlikte tutma ihtimali modele göre yaklaşık 1/"+(l.Bir?l.Bir.toLocaleString("tr-TR"):"-")+".</p>":"<p class=m>Bu dönemde yeterince uygun maç yok.</p>");
 function blok(w){
  let h="<h3>Oynaman tavsiye edilen seçenekler</h3><p class=m>En son güncellemeye (__ZAMAN__) göre, bir kitapçının oranı diğerlerine göre öne çıkan ve adil olasılığa göre değerli görünen seçenekler. Oranlar sürekli değişir, oynamadan önce sitedeki güncel oranı kontrol edin. Hiçbiri kesin kazanç değildir.</p>";
  h+=w.oneri.length?"<ol>"+w.oneri.map(x=>`<li><b>${e(x.Ev)} - ${e(x.Dep)}</b> <span class=m>(${e(x.Tarih)}, ${e(x.Lig)})</span>: <b>${e(x.Secenek)}</b> oyna, <b>${e(x.EnYuksekKitap)}</b> kitapçısında <b>${x.EnYuksek}</b> oranla. <span class=m>Diğer kitapçıların ortancası ${x.Ortanca}, ${x.KitapSayisi} kitapçı karşılaştırıldı.</span></li>`).join("")+"</ol>":"<p class=m>Bu güncellemede oran farkına göre önerilen seçenek yok.</p>";
  h+="<h3>Kupon listeleri</h3><p class=m>Her maçtan modelin en güçlü bulduğu tek pazar seçilir. 6 maçlık liste en güçlü 6 maçtır, 7 maçlık liste ona bir maç ekler.</p>"+kp("6 maçlık liste",w.kupon.k6)+kp("7 maçlık liste",w.kupon.k7);
  h+="<h3>Tahmin edilen maçlar</h3><p class=m>Kitapçı oranlarına ve geçmiş verilere göre bu dört pazarda normalden daha olası görünen maçlar. Bunlar kesin sonuç değil en olası adaylardır, bu pazarlar nadir olduğu için çoğu tutmaz.</p>";
  ["İki yarıda da KG","İY Ev / MS Deplasman","İY Deplasman / MS Ev","Toplam 6+ gol"].forEach(p=>{const l=w.tahmin.filter(x=>x.Pazar==p);
   h+="<p style='margin:10px 0 2px'><b>"+e(p)+"</b></p>"+(l.length?"<ul style='margin:0'>"+l.map(x=>`<li>${e(x.Ev)} - ${e(x.Dep)} <span class=m>(${e(x.Tarih)}, ${e(x.Lig)}) · ${e(x.Guc||"")}</span></li>`).join("")+"</ul>":"<p class=m>Bu pazar için uygun maç yok.</p>");});
  h+="<h3>Favori takımın 4-1 skoru (adil oran 12'nin altında)</h3><p class=m>Her maçta 1-X-2 oranlarına göre favori olan takımın 4-1 kazanma skoru (favori deplasmansa 1-4) için modelin hesapladığı adil oran. Kitapçıların kesin skor oranları ücretsiz kaynakta olmadığı için bu oran modelden gelir.</p>";
  const sk=x=>`<li><b>${e(x.Ev)} - ${e(x.Dep)}</b> <span class=m>(${e(x.Tarih)}, ${e(x.Lig)})</span>: favori ${e(x.FavAd)}, skor ${x.Skor}, adil oran ${x.SkorAdil}</li>`;
  h+=w.skor.length?"<ul>"+w.skor.map(sk).join("")+"</ul>":"<p class=m>Bu dönemde adil oranı 12'nin altında kalan maç yok."+(w.skor_ref.length?" En düşük adil oranlar:</p><ul>"+w.skor_ref.map(sk).join("")+"</ul>":"</p>");
  h+="<h3>İlk yarı KG var ile (İlk yarı KG yok + ikinci yarı KG var) arasında en çok 0.1 fark</h3><p class=m>Adil oranlar modelden hesaplanır. İlk yarı KG var oranı ile ilk yarı KG yok ve ikinci yarı KG var oranı birbirine bu kadar yakın olan maçlar.</p>";
  h+=w.kg.length?"<ul>"+w.kg.map(x=>`<li><b>${e(x.Ev)} - ${e(x.Dep)}</b> <span class=m>(${e(x.Tarih)}, ${e(x.Lig)})</span>: İY KG var ${x.Kg1Adil}, İY KG yok + 2Y KG var ${x.Kg1Yok2Adil} <span class=m>(fark ${x.KgFark})</span></li>`).join("")+"</ul>":"<p class=m>Bu dönemde bu şartı sağlayan maç yok.</p>";
  h+="<h3>Basketbol: maç toplamı alt/üst</h3><p class=m>Kitapçıların aynı çizgideki alt/üst oranları karşılaştırılır. “Eğilim”, marjsız adil olasılığa göre hangi tarafın biraz daha olası olduğudur (çoğu maçta dengeli çıkar). “Öneri” yalnızca bir kitapçının oranı belirgin yüksekse görünür. Çeyrek ve yarı alt/üst oranları ücretsiz kaynakta olmadığı için yoktur.</p>";
  h+=w.basket.length?"<ul>"+w.basket.map(x=>`<li><b>${e(x.Ev)} - ${e(x.Dep)}</b> <span class=m>(${e(x.Sport)}, ${e(x.Tarih)})</span>: çizgi ${x.Cizgi}, eğilim <b>${e(x.Egilim)}</b> (üst %${x.PUst})${x.Oneri?", öneri: <b>"+e(x.Oneri)+" "+x.Cizgi+"</b>, "+e(x.OneriKitap)+" kitapçısında "+x.OneriOran:""} <span class=m>(çizgiler ${x.CizgiMin}-${x.CizgiMax}, ${x.KitapSayisi} kitapçı)</span></li>`).join("")+"</ul>":"<p class=m>"+(O.api.startsWith("kapalı")?"Basketbol için depoda ODDS_API_KEY tanımlı olmalı.":"Bu dönemde basketbol maçı yok.")+"</p>";
  h+="<h3>Oran hareketi (para akışı göstergesi)</h3><p class=m>İlk kayıttan bu yana %5 ve fazla değişen seçenekler. Oran düştüyse o seçeneğe para veya haber geldiği düşünülür. Gerçek bahis tutarı değildir.</p>";
  h+=w.hareket.length?"<div class=w><table><tr><th>Tarih</th><th>Maç</th><th>Seçenek</th><th>İlk oran</th><th>Şimdiki</th><th>Değişim</th></tr>"+w.hareket.map(x=>`<tr><td>${e(x.Tarih)}</td><td>${e(x.Ev)} - ${e(x.Dep)}</td><td>${e(x.Secenek)}</td><td>${x.Ilk} <span class=m>(${e(x.IlkGun)})</span></td><td>${x.Son}</td><td>${x.Degisim<0?"▼ ":"▲ "}${pc(Math.abs(x.Degisim))}</td></tr>`).join("")+"</table></div>":"<p class=m>Henüz kayda değer hareket yok.</p>";
  return h;}
 let h="<h2>Oran listesi ve kupon listeleri</h2><p class=m>"+O.mac+" maçta "+O.kitaplar.length+" kitapçının oranı karşılaştırıldı ("+e(O.kitaplar.join(", "))+"). The Odds API: "+e(O.api)+". Tüm oranlar için <a href=oranlar.csv>oranlar.csv</a>. Listeler iki sabit döneme ayrılır: Salı-Çarşamba-Perşembe ve Cuma-Cumartesi-Pazar-Pazartesi. Hangi gün açarsanız açın, o günün dönemi gösterilir; diğer günlerin maçları karıştırılmaz.</p>";
 const c1=pen(iso(new Date())), d2=new Date(c1.bit+"T12:00:00");
 d2.setDate(d2.getDate()+1);
 const c2=pen(iso(d2));
 [[c1,"Bu dönem"],[c2,"Sonraki dönem"]].forEach(([c,et])=>{
  const w=O.pencere.find(x=>x.bas==c.bas);
  h+="<h2>"+et+": "+c.ad+" <span class=m>("+fm(c.bas)+" - "+fm(c.bit)+")</span></h2>"+(w?blok(w):"<p class=m>Bu dönem için kayıtlı maç yok.</p>");});
 document.getElementById("o").innerHTML=h;}
let s="T";
const B=[["T","Tarihe göre"]].concat(K);
const e=x=>String(x).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const iso=d=>d.getFullYear()+"-"+String(d.getMonth()+1).padStart(2,"0")+"-"+String(d.getDate()).padStart(2,"0");
const fm=g=>new Date(g+"T12:00:00").toLocaleDateString("tr-TR",{day:"numeric",month:"long"});
function pen(g){
 const d=new Date(g+"T12:00:00"), w=(d.getDay()+6)%7;
 let bas=new Date(d), bit, ad;
 if(w>=1&&w<=3){bas.setDate(d.getDate()-(w-1));bit=new Date(bas);bit.setDate(bas.getDate()+2);ad="Salı-Çarşamba-Perşembe";}
 else{bas.setDate(d.getDate()-((w-4+7)%7));bit=new Date(bas);bit.setDate(bas.getDate()+3);ad="Cuma-Cumartesi-Pazar-Pazartesi";}
 return {bas:iso(bas),bit:iso(bit),ad:ad};}
function donemler(){const c1=pen(iso(new Date())), d2=new Date(c1.bit+"T12:00:00");d2.setDate(d2.getDate()+1);return [c1,pen(iso(d2))];}
let ws=0;
function r(){
 const P=donemler(), c=P[ws];
 document.getElementById("b").innerHTML=P.map((q,i)=>`<button class="${i==ws?"on":""}" onclick="ws=${i};r()">${i?"Sonraki dönem":"Bu dönem"}: ${q.ad} (${fm(q.bas)} - ${fm(q.bit)})</button>`).join("")+"<br>"+B.map(([k,n])=>`<button class="${k==s?"on":""}" onclick="s='${k}';r()">${n}</button>`).join("");
 const L=D.filter(m=>(m.Gun||"")>=c.bas&&(m.Gun||"")<=c.bit);
 const x=L.slice().sort((a,b)=>s=="T"?(a.Gun||"").localeCompare(b.Gun||"")||a.Ev.localeCompare(b.Ev):b[s]-a[s]);
 document.getElementById("t").innerHTML=L.length?"<tr><th>Tarih</th><th>Lig</th><th>Ev</th><th>Deplasman</th>"+K.map(([k,n])=>`<th>${n}</th>`).join("")+"</tr>"+
 x.map(m=>`<tr><td>${e(m.Tarih)}</td><td>${e(m.Lig)}</td><td>${e(m.Ev)}</td><td>${e(m.Dep)}</td>`+K.map(([k])=>`<td>${(m[k]*100).toFixed(2)}% <span class="m">(${m[k]>0?(1/m[k]).toFixed(2):"-"})</span></td>`).join("")+"</tr>").join(""):"<tr><td>Bu dönem için kayıtlı maç yok. Kaynak fikstür dosyası henüz güncellenmemiş olabilir.</td></tr>";
}
r();ot();
</script></body></html>"""

if __name__ == "__main__":
    main()
