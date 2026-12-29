# Pong PPO Self-Play (Reinforcement Learning)

**Stable-Baselines3 (PPO)** ve **Gymnasium** kullanarak kendi dondurulmuş geçmiş kopyalarına (*frozen snapshot*) karşı self-play yöntemiyle eğitilen Pong yapay zekası ve Pygame tabanlı oyun arayüzü.

Repoda hazır eğitilmiş bir checkpoint (`checkpoints/pong_selfplay_latest.zip`) bulunduğu için eğitim yapmadan doğrudan oynayabilirsiniz.

---

## İçerik

- **`train_selfplay.py` (Self-Play Eğitimi):**
  - Öğrenen PPO modeli kendi geçmiş snapshot kopyasına karşı headless (penceresiz) ortamda eğitilir.
  - Her checkpoint adımında kazanma oranı, ortalama ödül ve ortalama episode uzunluğu raporlanır; güncel model yeni rakip olarak atanır.
  - Zaman aşımı sınırı, ölçekli ödül şekillendirme ve stokastik rakip davranışı içerir.
  - `Ctrl+C` ile durdurulduğunda güncel modeli `./checkpoints` klasörüne kaydeder.
- **`play_vs_ai.py` (İnsana Karşı Oyun - Pygame):**
  - `1`: Self-Play ile eğitilmiş PPO modeline (`checkpoints/pong_selfplay_latest.zip`) karşı oynar.
  - `2`: Topun duvar sekmelerini aynalama yöntemiyle önceden hesaplayan kural tabanlı bota karşı oynar.
  - Kontroller: `W` / `S` veya `Yukarı Ok` / `Aşağı Ok`.
- **`classic_pong_turtle.py` (Klasik İki Kişilik Pong - Turtle):**
  - Python standart kütüphanesindeki `turtle` modülü ile iki kişilik klasik Pong.
  - Kontroller: Sol oyuncu `W` / `S`, sağ oyuncu `Yukarı Ok` / `Aşağı Ok`.

---

## Kurulum ve Çalıştırma

```bash
pip install stable-baselines3 gymnasium numpy pygame
```

### 1. Hazır Modele veya Bota Karşı Oynama
```bash
python play_vs_ai.py
```

### 2. Modeli Yeniden / Devam Ederek Eğitme
```bash
python train_selfplay.py
```

### 3. Klasik İki Kişilik Pong
```bash
python classic_pong_turtle.py
```

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
