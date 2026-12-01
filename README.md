# Yarı bazlı maç tahmin (otomatik)

Her gün otomatik olarak veri indirir, modeli çalıştırır ve tahmin sayfasını yayınlar.

## Kurulum (bir kez, yaklaşık 10 dakika)

1. github.com'da ücretsiz hesap açın ve **New repository** ile yeni bir depo oluşturun (ad: `mac-tahmin`, **Public** seçin).
2. Depoda **uploading an existing file** bağlantısına tıklayın. Bu klasördeki dosyaları sürükleyip bırakın: `tahmin.py`, `requirements.txt`, `README.md`, `.gitignore`, `data` ve `docs` klasörleri.
3. `.github/workflows/guncelle.yml` dosyasını yüklemek için: depoda **Add file → Create new file** deyin, ad kutusuna `.github/workflows/guncelle.yml` yazın (eğik çizgiler klasör oluşturur), dosyanın içeriğini yapıştırıp **Commit changes** deyin.
4. **Settings → Pages → Build and deployment → Source** kısmını **GitHub Actions** yapın.
5. **Actions** sekmesine girin, "Günlük güncelleme" iş akışını seçip **Run workflow** düğmesine basın. 1-2 dakika sonra bitince sayfanız şu adreste yayında olur:
   `https://KULLANICI-ADINIZ.github.io/mac-tahmin/`

Bundan sonra her gün 09:00'da (Türkiye saati) kendiliğinden güncellenir. İsterseniz Run workflow ile elle de çalıştırabilirsiniz.

## Ayarlar (tahmin.py'nin en üstü)

- `LIGLER`: hangi ligler takip edilsin (T1 Süper Lig, E0 Premier Lig, D1 Bundesliga, SP1 La Liga, I1 Serie A, F1 Ligue 1)
- `SEZON_SAYISI`: kaç sezonluk geçmiş kullanılsın

## Notlar

- İndirilen ham veriler `data/` klasöründe birikir. Kaynak site geçici olarak kapalıysa eski kopya kullanılır.
- Fikstür dosyası genelde yalnızca önümüzdeki günlerin maçlarını içerir. Liglerin arası kapalıysa sayfada maç görünmez.
- Model olasılık tahmini üretir, kazanç garantisi vermez.
