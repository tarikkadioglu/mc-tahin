#!/usr/bin/env python3
"""
Günlük çalışan tahmin motoru.
1) football-data.co.uk'tan lig verilerini indirir ve data/ klasöründe biriktirir
2) Yarı bazlı Poisson modelini kurar
3) Yaklaşan maçlar için 4 pazarın olasılığını hesaplar
4) docs/index.html ve docs/tahminler.csv dosyalarını yazar
"""
import datetime as dt
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson

# ---------------- AYARLAR ----------------
LIGLER = ["T1", "E0", "D1", "SP1", "I1", "F1"]  # T1=Süper Lig, E0=Premier Lig, D1=Bundesliga, SP1=La Liga, I1=Serie A, F1=Ligue 1
SEZON_SAYISI = 3        # kaç sezonluk geçmiş kullanılsın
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


def olasiliklar(ev, dep, ort, guc):
    e, d = guc[ev], guc[dep]
    m1 = matris(ort["h1"] * e["eA1"] * d["dD1"], ort["a1"] * d["dA1"] * e["eD1"])
    m2 = matris(ort["h2"] * e["eA2"] * d["dD2"], ort["a2"] * d["dA2"] * e["eD2"])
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
    satirlar = []
    fx = DATA / "fixtures.csv"
    if fx.exists():
        f = csv_oku(fx).dropna(subset=["HomeTeam", "AwayTeam"])
        if "Div" in f:
            f = f[f["Div"].isin(LIGLER)]
        for _, r in f.iterrows():
            if r["HomeTeam"] in guc and r["AwayTeam"] in guc:
                p = olasiliklar(r["HomeTeam"], r["AwayTeam"], ort, guc)
                satirlar.append({"Tarih": str(r.get("Date", "")), "Lig": r.get("Div", ""),
                                 "Ev": r["HomeTeam"], "Dep": r["AwayTeam"],
                                 **{k: round(float(v), 5) for k, v in p.items()}})
    canli, kayit, degerlendirilen = takip(satirlar, d)
    perf = {"canli": canli, "kayit": kayit, "degerlendirilen": degerlendirilen,
            "geri": geriye_test(d), "test_gun": TEST_GUN}
    pd.DataFrame(satirlar).to_csv(DOCS / "tahminler.csv", index=False, encoding="utf-8-sig")
    guncelleme = dt.datetime.now(dt.timezone.utc).strftime("%d.%m.%Y %H:%M UTC")
    html = SABLON.replace("__VERI__", json.dumps(satirlar, ensure_ascii=False)) \
                 .replace("__PERF__", json.dumps(perf, ensure_ascii=False)) \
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
h1{font:700 30px Georgia,serif;margin:0 0 6px}h2{font:700 20px Georgia,serif;margin:28px 0 8px}.m{color:var(--mut);font-size:14px}
button{font:inherit;color:inherit;background:none;border:1px solid var(--bd);border-radius:6px;padding:7px 12px;margin:0 6px 6px 0;cursor:pointer}
button.on{background:var(--hi);border-color:var(--ac)}
.w{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:640px;font-size:14px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--bd);white-space:nowrap}
</style></head><body><main>
<h1>Yarı bazlı maç tahminleri</h1>
<p class="m">Son güncelleme: __ZAMAN__ · modelde __MAC__ geçmiş maç var</p>
<div id="b"></div><div class="w"><table id="t"></table></div>
<h2>Model ne kadar tutuyor?</h2><div id="p"></div>
<p class="m">Bu sayfa olasılık tahmini üretir, kazanç garantisi vermez. Model sakatlık, kadro ve motivasyon bilmez. Bu pazarlar nadir olaylardır ve bahis şirketlerinin marjı yüksektir.</p>
</main><script>
const D=__VERI__,K=[["KG","İki yarıda da KG var"],["P12","İY Ev / MS Dep"],["P21","İY Dep / MS Ev"],["U6","Toplam 6+ gol"]];
const P=__PERF__;
function tb(a){return a.length?"<div class=w><table><tr><th>Pazar</th><th>Maç</th><th>Ort. tahmin</th><th>Gerçekleşen</th><th>Brier (model / taban)</th><th>En yüksek %10 dilim</th></tr>"+a.map(x=>`<tr><td>${x.pazar}</td><td>${x.n}</td><td>${x.tahmin}%</td><td>${x.gercek}%</td><td>${x.brier} / ${x.taban}</td><td>${x.ust10}% (${x.ust10_n} maç)</td></tr>`).join("")+"</table></div>":"<p class=m>Henüz yeterli veri yok.</p>"}
function pf(){document.getElementById("p").innerHTML=
 `<p class=m><b>Canlı takip:</b> sistemin sonucu bilmeden yaptığı tahminler. ${P.kayit} tahmin kaydedildi, ${P.degerlendirilen} tanesinin maçı oynandı.</p>`+tb(P.canli)+
 `<p class=m style="margin-top:14px"><b>Geriye dönük test:</b> son ${P.test_gun} gün, o günden önceki verilerle kurulan modelle test edildi.</p>`+tb(P.geri)+
 `<p class=m>Okuma: “Ort. tahmin” ile “Gerçekleşen” birbirine yakınsa model dengeli. Brier skoru (düşük iyi) tabandan düşükse model rastgele oran tahmininden daha iyi. Az maçlı sonuçlar güvenilir değildir.</p>`}
let s="KG";
const e=x=>String(x).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function r(){
 document.getElementById("b").innerHTML=K.map(([k,n])=>`<button class="${k==s?"on":""}" onclick="s='${k}';r()">${n}</button>`).join("");
 const x=D.slice().sort((a,b)=>b[s]-a[s]);
 document.getElementById("t").innerHTML="<tr><th>Tarih</th><th>Lig</th><th>Ev</th><th>Deplasman</th>"+K.map(([k,n])=>`<th>${n}</th>`).join("")+"</tr>"+
 x.map(m=>`<tr><td>${e(m.Tarih)}</td><td>${e(m.Lig)}</td><td>${e(m.Ev)}</td><td>${e(m.Dep)}</td>`+K.map(([k])=>`<td>${(m[k]*100).toFixed(2)}% <span class="m">(${m[k]>0?(1/m[k]).toFixed(2):"-"})</span></td>`).join("")+"</tr>").join("")
 ||"";
 if(!D.length)document.getElementById("t").innerHTML="<tr><td>Yaklaşan maç bulunamadı.</td></tr>";
}
r();pf();
</script></body></html>"""

if __name__ == "__main__":
    main()
