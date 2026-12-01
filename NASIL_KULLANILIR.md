# Wan 2.2 Animate – Karakter Değiştirme (Replace) Rehberi

Kurulum klasörü: `C:\Users\user\Desktop\Coding\wan`

```
wan\
├─ ComfyUI_windows_portable\        ← ComfyUI (portable, torch 2.14 + CUDA 13.0)
│  ├─ run_nvidia_gpu.bat            ← ComfyUI'ı başlatır
│  └─ ComfyUI\
│     ├─ input\                     ← yüklediğin görsel/videolar buraya düşer
│     ├─ output\video\              ← üretilen videolar
│     └─ models\                    ← modeller (aşağıda)
├─ workflows\
│  ├─ wan_animate_replace.json      ← fp8 model (önce bunu dene)
│  └─ wan_animate_replace_gguf.json ← GGUF Q4_K_M (VRAM yetmezse)
└─ downloads\                       ← indirme arşivi ve log'lar
```

## 1. ComfyUI'ı açmak
1. `wan\ComfyUI_windows_portable\run_nvidia_gpu.bat` dosyasına çift tıkla.
2. Siyah pencerede `To see the GUI go to: http://127.0.0.1:8188` yazısını bekle (ilk açılış 1 dakikayı bulabilir).
3. Tarayıcıda **http://127.0.0.1:8188** adresini aç.
4. Kapatmak için siyah pencereyi kapat.

## 2. Workflow'u yüklemek
- `wan\workflows\wan_animate_replace.json` dosyasını ComfyUI sayfasına **sürükleyip bırak**
  (ya da üst menü → Workflow → Open).
- Eksik model uyarısı çıkarsa, dosya adlarının `models` klasöründekilerle aynı olduğunu kontrol et.

## 3. Girdiler
| Ne | Hangi node | Not |
|---|---|---|
| **Karakter görseli** (yeni kişi) | "Step 3 - Upload reference image" grubundaki **Load Image** | Tek kişi, tam boy ya da bel üstü, sade arka plan en iyisi |
| **Referans video** (değiştirilecek kişinin olduğu video) | "Step 4 - Load original video" grubundaki **Load Video** | Workflow ≈22,6 sn @25 fps'e kadar üretir. Kişi net görünsün |
| **Prompt** | "Step 2 - Prompt" → Positive Prompt | Kısa betim yeterli, kimin görüneceğini **fotoğraf** belirler |

Workflow şu an hazır ayarlı: fotoğraf, `klip_23sn_25fps.mp4` (Recep İvedik 0:28–0:51), prompt ve
maske noktaları dolu. Aynı klip için direkt **Çalıştır**'a basman yeter.

**Kişiyi seçmek (maske):** Yeni bir video yüklersen workflow'u bir kez çalıştır, sonra **Points Editor**'de:
- **Shift + sol tık** → yeşil nokta (değiştirilecek kişi: yüz, gövde, kol)
- **Shift + sağ tık** → kırmızı nokta (arka plan)
- **Noktaya sağ tık** → siler

Sonra tekrar çalıştır. Maskeyi görmek için "Character mask" grubundaki mor **Preview Image**'ı seçip Ctrl+B ile aç;
kişinin tamamı siyah olmalı.

**Video fps'i:** Klibi kaynağın kendi fps'iyle ver (bu klip 25 fps). Wan her kareyi üretir, çıktı da aynı fps olur.
Başka fps'li bir video kullanırsan bütün **CreateVideo** fps değerlerini ona eşitle (veya klibi 25 fps'e çevir).

Çalıştırmak için sağ üstteki **Çalıştır** (veya Ctrl+Enter). Sonuç `ComfyUI\output\video\wan_final_XXXXX_.mp4`.
7 bölüm (1 ana + 6 uzatma) sırayla üretilir; RTX 5070'te toplam **~25–30 dakika** sürer.

## 4. Değiştirebileceğin ayarlar
| Ayar | Nerede | Varsayılan | Açıklama |
|---|---|---|---|
| Genişlik / Yükseklik | "Video size" grubundaki **Width / Height** | 832 × 480 | 16'nın katı olmalı. ⚠ Uzatma bloklarının yüksekliği ayrı: değiştirirsen her extend alt grafiğindeki **WanAnimateToVideo → height**'ı da aynı yap |
| Bölüm uzunluğu | Alt grafiklerdeki **WanAnimateToVideo → length** | 85 kare (≈3,4 sn @25 fps) | 4'ün katı + 1. Toplam = 85 + 80 × (açık extend sayısı) |
| Toplam süre | **Video extend** blokları (6 adet, hepsi açık) | ≈22,6 sn | Kısa video için sondan bazılarını seçip Ctrl+B ile kapat; her blok ≈3,2 sn |
| Adım sayısı | Sampling node'ları → **steps** | 4 | lightx2v LoRA ile 4 adım yeterli; cfg **1** kalsın |
| Seed | Sampling node'u → **seed** | random | Beğendiğin sonucu sabitlemek için "fixed" yap |
| Daha akıcı (50 fps) | **RIFE VFI** node'u (sağ uçta, kapalı) | kapalı | Ctrl+B ile aç, yanındaki **CreateVideo** fps'ini 50 yap |
| Işık uyumu | **WanAnimate_relight_lora** | 1.0 | Karakterin ışığını sahneye uydurur; istemezsen gücü 0 yap |

Eski 5 saniyelik sürümler: `wan_animate_replace_v1_5sn.json`, `wan_animate_replace_gguf_v1_5sn.json`.

**Replace modu:** Bu workflow karakter değiştirme modundadır. `background_video` ve
`character_mask` bağlantıları bu modu sağlar, onları silme. Silersen workflow sadece hareket aktarır (Move modu).

## 5. "Out of memory" (VRAM yetmedi) hatası
Sırayla dene:
1. **Çözünürlüğü düşür:** Width/Height → 640 × 368 veya 480 × 272.
2. **Bölüm uzunluğunu kısalt:** length → 65 veya 49 (uzatma blokları ekleyerek toplam süreyi koru).
3. **GGUF sürümüne geç:** `wan\workflows\wan_animate_replace_gguf.json` dosyasını yükle (Q4_K_M, daha az VRAM).
4. Diğer GPU kullanan programları kapat (oyun, tarayıcıda video vb.).
5. Hâlâ olmuyorsa `run_nvidia_gpu.bat` dosyasını Not Defteri ile açıp `main.py` satırının sonuna
   ` --lowvram` ekle ve ComfyUI'ı yeniden başlat (daha yavaş ama daha az VRAM kullanır).

## Test sonucu (kurulum günü)
fp8 workflow RTX 5070 12 GB'ta 480×272, 17 kare, 4 adımlık testte VRAM hatası vermeden çalıştı
(~97 sn, adım başına ~14 sn). GGUF sürümü yüklendi ama testi tamamlanmadı.

## Kurulu modeller
| Klasör (`ComfyUI\models\...`) | Dosya |
|---|---|
| diffusion_models | Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors |
| unet | Wan2.2-Animate-14B-Q4_K_M.gguf |
| text_encoders | umt5_xxl_fp8_e4m3fn_scaled.safetensors |
| vae | wan_2.1_vae.safetensors |
| clip_vision | clip_vision_h.safetensors |
| loras | lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors, WanAnimate_relight_lora_fp16.safetensors |

İlk çalıştırmada SAM2 (kişi maskesi) ve DWPose (poz) modelleri otomatik olarak indirilir, bu yüzden ilk çalıştırma uzun sürer.

Kurulu eklentiler: ComfyUI-Manager, ComfyUI-GGUF, comfyui_controlnet_aux, ComfyUI-KJNodes, ComfyUI-segment-anything-2,
ComfyUI-Frame-Interpolation (RIFE).
