# Radar Darbe Sıkıştırma ve Yan Kulakçık Bastırma Filtreleri — Teknik Rapor

## 1. Amaç
Radarda menzil çözünürlüğü ile ortalama güç birbirinden bağımsızlaştırılabilir: uzun, bant genişliği `B` olan modüleli bir darbe gönderilir ve alıcıda uyumlu filtre ile `~1/B` genişliğine sıkıştırılır. Bu çalışma; dalga formu seçimi, pencereleme (uyumsuz filtre) ve gerçek zamanlı uygulama arasındaki ödünleşimleri ölçmektedir.

## 2. Uyumlu Filtre ve Optimallik
Beyaz gürültüde `x(t)=s(t-τ)+n(t)` için çıkış SNR'ı, `h` filtresi için
$$\mathrm{SNR}=\frac{|\int h(t)s(t_0-t)\,dt|^2}{\tfrac{N_0}{2}\int|h|^2dt}$$
Cauchy–Schwarz eşitsizliğine göre pay `≤ ∫|h|²·∫|s|²` olup eşitlik `h(t)=α s*(t₀−t)` iken sağlanır; maksimum SNR `2E/N₀`'dır ve dalga formundan bağımsızdır. Dolayısıyla işlem kazancı yalnızca `BT` çarpımına bağlıdır: LFM için `10·log10(BT)`. Çalışmadaki darbe (B=10 MHz, T=20 µs) için `BT=200` → **23.0 dB**.

Pencereli (uyumsuz) filtrede kayıp `L = 10log10(Σ|s|²Σ|h|²/|Σ s_k h_{M-1-k}|²)` ile hesaplanır ve tanım gereği ≥ 0 dB'dir. Birim testi, pencere uygulanmamış filtre için kaybı 1e-9 dB altında doğrular.

## 3. Dalga Formları
| Dalga formu | Özellik |
|---|---|
| LFM | `exp(jπ(B/T)t²)`; Doppler'e dayanıklı; menzil-Doppler kuplajı |
| NLFM | Durağan faz ilkesiyle `|S(f)|² ∝ W(f)`; pencere dalga formuna gömülü |
| Barker-13 | İkili faz, PSLR = `20log10(1/13)` = −22.28 dB |
| Frank / P4 | Çok fazlı kodlar; P4 Frank'e göre Doppler'e daha dayanıklı |

## 4. Pencereleme Ödünleşimi (ölçülen)
| Filtre | PSLR | ISLR | SNR kaybı | Ana lob genişlemesi |
|---|---:|---:|---:|---:|
| Pencere yok | −13.33 dB | −9.71 dB | 0.00 dB | 1.00× |
| Hamming | −42.27 | −26.71 | 1.35 | 1.47× |
| Blackman | −47.10 | −28.24 | 2.38 | 1.86× |
| Chebyshev −45 | −40.82 | −23.75 | 1.25 | 1.43× |
| Taylor −35 | −34.15 | −24.21 | 0.93 | 1.34× |
| Taylor −45 | −42.78 | −26.70 | 1.33 | 1.47× |
| NLFM (pencere yok) | −32.47 | −23.27 | **0.00** | – |

**Yorum.**
* Hamming ve Taylor −45 benzer PSLR verir; Taylor daha düşük ISLR/uzak-yan-lob davranışı sunar ve `SLL` hedefi doğrudan ayarlanabilir.
* Taylor taramasında (−20 → −55 dB) her +5 dB bastırma yaklaşık 0.15–0.27 dB ek SNR kaybı ve %5–9 ek ana lob genişlemesi getirir; getiri −50 dB üzerinde azalır (PSLR −46.4 → −48.0 dB, kayıp 1.49 → 1.63 dB).
* Nominal tasarım SLL'si, örneklenmiş sonlu-BT LFM'de tam elde edilmez (ör. Chebyshev −45 tasarımı için −40.8 dB). Bunun sebebi LFM spektrumundaki Fresnel dalgalanması ve ayrıklaştırmadır.
* **NLFM**, pencere kaybı olmadan −32 dB PSLR sağlar; bedeli daha karmaşık dalga formu üretimi ve Doppler duyarlılığıdır.

## 5. Belirsizlik Fonksiyonu ve Doppler Toleransı
`|χ(τ,f_d)|` hesaplandı. LFM'de tepe sırtı eğimlidir; Doppler kayması tepeyi `Δτ = −f_d·T/B` kadar öteler. Ölçüm: 200 kHz için **0.40 µs**, teorik değerle birebir; tepe kaybı yalnızca **−0.18 dB**. Barker-13 ise sıfır-Doppler'da düşük yan lob verirken Doppler arttıkça yan lob tabanı hızla yükselir (iğne-çivi/kalın bölge). Bu nedenle hareketli hedeflerde LFM/P4, düşük hızlı veya Doppler'ı bilinen uygulamalarda ikili fazlı kodlar tercih edilir.

## 6. Gerçek Zamanlı Uygulama
Doğrudan FIR `O(N·M)`, FFT overlap-save `O(N log L)`. C++17 (g++ -O3, karmaşık double) ölçümleri, M=4096 için:

| N | Doğrudan | Overlap-save | Hızlanma |
|---:|---:|---:|---:|
| 4 096 | 11.1 ms | 2.7 ms | 4.2× |
| 16 384 | 47.2 ms | 5.1 ms | 9.3× |
| 65 536 | 186.6 ms | 14.3 ms | 13.0× |

Küçük M (256) değerinde kazanç yalnızca 1.2–1.5×'tir; bu aralıkta doğrudan FIR rekabetçidir. Çıktılar arasındaki mutlak fark ≤ 7.4e-11'dir (4096 terimli toplamların yuvarlama gürültüsü; hedef 1e-12 bu büyüklükte mutlak fark için gerçekçi değildir).

## 7. Mühendislik Önerileri
1. Yan lob kısıtı sıkı değilse Taylor (−35…−40 dB) iyi bir başlangıçtır (<1.2 dB kayıp).
2. −45 dB üzeri hedefler için kayıp/getiri oranı kötüleşir; NLFM veya daha büyük BT düşünülmelidir.
3. `M ≳ 1000` için FFT tabanlı sıkıştırma kullanılmalıdır.
4. Doppler'ı yüksek hedeflerde LFM/P4; Barker yalnızca sınırlı Doppler için.

## 8. Sınırlamalar
Sonuçlar gürültüsüz nokta-hedef yanıtı üzerinde (8× sinc ara-değerlemeli) ölçülmüştür; çoklu hedef, ADC niceleme ve gerçek anten etkileri kapsam dışıdır. MATLAB betikleri **MATLAB R2025b** üzerinde doğrudan çalıştırılarak doğrulanmış ve Taylor pencere sentezi SciPy ile `3.3e-16` hassasiyetinde eşleşmiştir.

## 9. Yeniden Üretim
`python python/run_experiments.py` ve `python -m unittest discover -s tests`.
