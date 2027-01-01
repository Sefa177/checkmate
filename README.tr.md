# Checkmate

**Dil:** [🇬🇧 English](README.md) · [🇹🇷 Türkçe](README.tr.md)

![Version](https://img.shields.io/badge/Checkmate-v4.10.2-2f6feb?style=for-the-badge)
![Rust](https://img.shields.io/badge/Rust-2021-dea584?style=for-the-badge&logo=rust)
![SIMD](https://img.shields.io/badge/NASM-AVX1%2FFMA3-6f42c1?style=for-the-badge)
![Platforms](https://img.shields.io/badge/Linux%20%7C%20Windows%20%7C%20Android%20APK-1f883d?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-72%2F72%20Passing-0e8a16?style=for-the-badge)
![License](https://img.shields.io/badge/License-GPLv3-blue?style=for-the-badge)

Rust + egui ile geliştirilmiş yerel, çevrimdışı öncelikli bir satranç arayüzü: gömülü Stockfish 19 ile oyun ve düellolar, CAPS2 oyun incelemesi, sinirsel hamle sınıflandırıcısı, cihaz üzerinde çalışan Transformer koç ve tam PGN/FEN analizi — Linux, Windows ve Android'de.

## İndirmeler

Hazır derlenmiş dosyalar [Releases](https://github.com/Sefa177/checkmate/releases) sayfasında yayımlanır (v4.10.2):

| Platform | Doğrudan indirme |
| --- | --- |
| Linux x86_64 | [`Checkmate-linux-x64`](https://github.com/Sefa177/checkmate/releases/download/v4.10.2/Checkmate-linux-x64) |
| Windows x64 | [`Checkmate-windows-x64.exe`](https://github.com/Sefa177/checkmate/releases/download/v4.10.2/Checkmate-windows-x64.exe) |
| Android arm64 | [`Checkmate-android-arm64.apk`](https://github.com/Sefa177/checkmate/releases/download/v4.10.2/Checkmate-android-arm64.apk) |

Stockfish 19 her sürüm derlemesine gömülü olarak gelir; arayüzden özel bir motor da seçilebilir.

## v4.10.2 Öne Çıkanlar

### 1. Gömülü Stockfish 19 ve CAPS2 Analizi

Motora karşı oynayın, Stockfish–Stockfish düelloları çalıştırın veya içe aktarılan bir oyunu CAPS2 inceleme hattıyla etiketleyin:

- Arama derinliği ile tepki hızı arasında denge kurmak için **Quick / Balanced / Deep / Extra** (Hızlı / Dengeli / Derin / Ekstra) analiz hızları; 4. en derin mod olan **Ekstra**, kalibre edilmiş CAPS2 puanlamasını koruyarak `depth 24`, `2000 ms`, **`5-line MultiPV`** araması çalıştırır.
- İki taraf için **Accuracy%** (Doğruluk%) ve **Est. rating** (Tahmini ELO) özetleri; ayrıca sınıf dağılımı ve hamle bazlı değerlendirme çubukları.
- **Ezici üstünlük / mat ağı kalibrasyonu:** `±600 cp` veya daha üstün konumlarda (zorunlu matlar dahil) kazanma yüzdesi eğrisi doygunluğa ulaşır. Bu nedenle mat mesafesini kısaltmadan tempo harcayan veya `≥ 15 cp` kaybeden en iyi olmayan hamle, `★ Best` yığınına karışmak yerine `✓ Excellent` olarak notlandırılır. Daha büyük sapmalar (`≥ 110 cp` veya matı iki yarım hamleden fazla geciktirmek) `Good` sınıfına düşer; böylece Best/Excellent dağılımı Chess.com incelemeleriyle uyumlu kalır.

### 2. GM/IM Verisiyle Eğitilmiş FP16 Sinirsel Sınıflandırıcı ve NASM `AVX1/FMA3` Çekirdekleri

- `!! Brilliant`, `! Great`, `★ Best`, `✓ Excellent`, `Good`, `Inaccuracy`, `Miss`, `Mistake`, `?? Blunder` önderliğinde on hamle kalitesi sınıfı; ayrıca Book ve Tricky bağlam etiketleri.
- GM/IM oyunları üzerinde eğitilmiş, belirlenimci CAPS2 kurallarıyla birleşen kompakt FP16 sinirsel sınıflandırıcı (`data/classifier.bin`).
- Linux x86_64 üzerinde matris ve vektör işlemlerini hızlandıran el yazımı NASM `AVX1/FMA3` çekirdekleri (`asm/kernels.asm`); Windows ve Android'de otomatik olarak saf Rust yedeği (`src/kernels.rs`) devreye girer.

### 3. Çevrimdışı `hybrid-llm` Satranç Koçu ve Paul Morphy Portresi

- **RoPE**, **RMSNorm**, **SwiGLU** ve **KV-Cache** mimarilerine sahip 462 KB gömülü Transformer (`data/coach_weights.bin`), bağlama duyarlı yorumları tamamen cihaz üzerinde üretir — API anahtarı yok, ağ çağrısı yok.
- Kural tabanlı ve dil modeli tabanlı hibrit çözümleyici, `CoachContext` üzerinden dinamik **tepki şiddeti** ile konuma tepki verir; sakin konumsal hamleler ile gösterişli fedalar farklı tonlarda yorumlanır.
- Somut taktiksel motif motoru (`src/motifs.rs`) **çatal (fork)**, **açmaz (pin)** ve **açarak saldırı/şah (discovered attacks/checks)** motiflerini tespit eder; hata ve vahim hatalarda rakibin en iyi karşı taktik tehditlerini açıklar, çeşitlendirilmiş cümle kalıpları kullanır ve iki dilli **İngilizce / Türkçe** Koç yorumları sunar.
- Paul Morphy portresiyle (`assets/coach.png`) birlikte gelir; koç avatarını özelleştirmek için kendi `coach.png` (veya `coach.jpg`) dosyanızı çalıştırılabilir dosyanın yanına ya da `~/.config/checkmate/` klasörüne koyun.

### 4. Oyuncu Şeritleri, ELO ve Hamle Bazlı Dijital Saatler (`[%clk ...]`)

- Tahtanın üstündeki ve altındaki kompakt oyuncu şeritleri PGN `White` / `Black` isimlerini ve `WhiteElo` / `BlackElo` puanlarını gösterir; bu etiketler yoksa yerelleştirilmiş taraf adlarına düşer.
- Her yarım hamleden sonraki kalan süre `[%clk H:MM:SS]` / `[%clk M:SS.d]` yorumlarından okunur (`TimeControl` ve oyuncunun bir önceki kendi hamlesi devriyle birlikte); seçili hamle için dijital saat kutusunda gösterilir ve aktif oyuncu hafifçe vurgulanır.
- Şeritler **Flip board / Tahtayı Çevir** ile anında yer değiştirir; saat verisi bulunmayan PGN'lerde saat kutuları temiz biçimde gizlenir.

### 5. Anında `EN / TR` Arayüz Geçişi ve Cburnett Taşlar

- İngilizce ve Türkçe arayüz etiketleri arasında yeniden başlatma gerektirmeden anında geçiş.
- Açık/koyu karelerle dengeli kontrast sunan gömülü Cburnett satranç taşı seti (`assets/pieces/`).

### 6. Kaynaktan Derleme ve Mimari Genel Bakış

```sh
cargo build --release
cargo run --release
cargo test
```

| Alan | Konum |
| --- | --- |
| Motor UCI çalışanı ve Stockfish hazırlığı | `src/engine.rs` |
| CAPS2 değerlendirmesi, doğruluk ve hamle sınıflandırması | `src/analysis.rs` |
| FP16 sinirsel sınıflandırıcı ve SIMD çekirdekleri | `src/nn_classifier.rs`, `src/kernels.rs`, `asm/kernels.asm` |
| Çevrimdışı Transformer koç ve eğitim verisi | `src/coach_llm.rs`, `src/coach_llm/train.rs`, `examples/train_coach.rs` |
| Konumsal ve taktiksel motif motoru (çatal, açmaz, açarak saldırı/şah) | `src/motifs.rs` |
| PGN/FEN ayrıştırma, saatler ve dışa aktarma | `src/pgn.rs`, `src/board.rs` |
| egui arayüzü, yerelleştirme ve iletişim kutuları | `src/ui.rs` |
| Gömülü ağırlıklar, açılışlar ve varlıklar | `data/`, `assets/` |
| Veri kümesi ve sınıflandırıcı eğitim araçları | `scripts/`, `examples/gen_dataset.rs` |
| Çok platformlu sürüm derlemeleri | `.github/workflows/release.yml` |

## PGN İnceleme

PGN analizine bir PGN yapıştırın veya `.pgn` dosyası açın, ardından hamle listesi ya da sağ/sol ok tuşlarıyla oyun adım adım ilerleyin. Başlıklar, ELO puanları, `[%clk]` saatleri, FEN kurulumları ve notasyon ekleri görünümde korunur; inceleme sabitleri `src/analysis.rs` içinde yer alır.

## Yayınlar İçin Android İmzalama

İmzalama gizli anahtarları yapılandırılmadıysa Android yayın akışı geçici bir hata ayıklama anahtarı kullanır. Kalıcı bir imzalama anahtarı için yerelde bir keystore oluşturun (depoya eklemeyin):

```sh
keytool -genkeypair -v -keystore checkmate-release.keystore \
  -storepass YOUR_KEYSTORE_PASSWORD -keypass YOUR_KEYSTORE_PASSWORD \
  -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000
```

Depoda **Settings → Secrets and variables → Actions → New repository secret** yolunu izleyerek şunları ekleyin:

- `ANDROID_KEYSTORE_BASE64`: `base64 -w0 checkmate-release.keystore` komutunun çıktısı (macOS'te `base64 < checkmate-release.keystore | tr -d '\n'`).
- `ANDROID_KEYSTORE_PASSWORD`: keystore parolası.

Keystore dosyasını asla depoya işlemeyin. Yedek hata ayıklama anahtarıyla derlenen yayınlar, farklı bir anahtarla imzalanan derlemeler tarafından yerinde güncellenemez.

## Katkılar ve Lisans

- Stockfish 19 sürüm derlemelerine gömülü olarak gelir ve GPLv3 lisansıyla dağıtılır; Stockfish yazarları: <https://github.com/official-stockfish/Stockfish>.
- Açılış verileri CC0 lisanslı [lichess-org/chess-openings](https://github.com/lichess-org/chess-openings) projesinden türetilmiştir.
- Satranç taşı görselleri Cburnett setindendir (GPLv2 / LGPLv2.1).
