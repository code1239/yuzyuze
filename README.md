# Yüz Yüze

Kişisel, yerel çalışan bir uygulama: YouTube'dan (ya da bilgisayardan) bir video aralığı alır ve içindeki kişiyi verilen fotoğraftaki kişiyle değiştirir. Arka planda ComfyUI + Wan 2.2 Animate (replace modu) kullanır.

## Yapı
- `app/`: FastAPI arka uç (`server.py`, `comfy.py`, `runner.py`, `youtube.py`, `segments.py`, `estimate.py`) ve testler.
- `app/web/`: React + TypeScript (Vite) arayüz.
- `app/templates/`: ComfyUI API formatında iş akışı şablonu.
- `workflows/`: ComfyUI arayüzünde elle açılabilen iş akışları.
- `NASIL_KULLANILIR.md`: kurulum ve kullanım kılavuzu.

## Çalıştırma
Gereken: Windows, NVIDIA GPU (12 GB VRAM ile denendi), Python 3.13, Node 24, `ComfyUI_windows_portable` klasörü ve Wan 2.2 Animate modelleri (bkz. `NASIL_KULLANILIR.md`). Yollar `app/settings.json` içinde.

```
app\BASLAT.bat
```

Sayfa http://127.0.0.1:7860 adresinde açılır.

## Vercel
Vercel'de sadece arayüz yayınlanır (`app/web`). Video indirme ve üretim için arka ucun ve GPU'nun olduğu bilgisayarda uygulamanın çalışıyor olması gerekir.

## Not
Kişisel kullanım içindir. Yüzü değiştirilen videoyu paylaşmadan önce hakları ve izinleri düşün.
