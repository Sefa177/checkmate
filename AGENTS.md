# Checkmate Proje Kuralları
- Kullanıcı aksini söylemedikçe çalışan görsellere (assets/pieces/*.png Cburnett taşları), fontlara ve UI düzenine dokunma.
- Yalnızca istenen dosya ve modülde değişiklik yap; gereksiz refaktör yapma.
- Her kod değişikliğinden sonra mutlaka `cargo test` çalıştır ve tüm testlerin geçtiğini doğrula.
- Sürüm güncellemelerinde `Cargo.toml` versiyonunu artırıp commit + tag (`vX.Y.Z`) ile `origin main --tags` olarak pushla.
