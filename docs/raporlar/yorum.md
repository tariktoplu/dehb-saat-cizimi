### Sonuçların yorumu

1. **Saatten öğrenen kollar orta düzeyde ayırt ediyor.** En iyi saat kolları:
   - F5, DenseNet121 öznitelikleri + LR: AUC 0,79
   - F6, EfficientNet-B0: 0,74
   - H4/H7, el yapımı öznitelik + RF / LR: 0,73
   - T4, ince ayar: 0,67

   Ön kayıtlı ana kollar daha düşük kaldı: H1 0,63, F1 0,63, Y2 0,63. Permütasyon testinde H1 (p = 0,028) ve F5 (p = 0,003) şanstan anlamlı biçimde farklı, F1 değil (p = 0,097). Bu p değerleri sadeleştirilmiş bir protokolle hesaplandı: tek tekrar, sabit C = 1.
2. **Kontrol modelleri saat kollarından güçlü (Tablo 3).**
   - Saat çizimini hiç görmeyen, yalnızca fotoğrafın genel istatistiklerini kullanan K1, AUC 0,945 alıyor. Bütün saat kolları K1'den anlamlı biçimde düşük.
   - Saat kutusu maskelenmiş sayfayı kullanan K2 (AUC 0,74) ile en iyi saat kolları arasında anlamlı fark yok; örneğin F5 − K2 = +0,003.
   - Kırpılmamış tam sayfayı kullanan YOLO11 sınıflandırıcısı Y3 (0,78), yalnızca saati gören Y2'den (0,63) yüksek.
   - Önceden belirlenen karar kuralına göre **hiçbir kol için "saat çiziminden ayırt ediyor" denemez; kısayol riski ayrıştırılamadı.**
3. **Kısayol yalnızca çekim gününden kaynaklanmıyor.** Yalnızca 03.01.2022 oturumunda çekilmiş 44 fotoğrafta da K1 AUC 0,913 alıyor; saat kolları ise bu alt kümede düşüyor (F5 0,68, H1 0,60, F1 0,43). Kâğıttaki yazı miktarı, ışık ya da çekim mesafesi gibi fotoğraf farkları sınıfla ilişkili görünüyor.
4. **Danışmanın yöntemi saat çiziminde işe yaramadı.**
   - Y1a, danışman yönteminin birebir tekrarı: AUC 0,48. Danışmanın kullandığı conf = 0,25 eşiğinde bütün görüntüleri "DEHB" olarak etiketliyor; 3 tekrarda TP 117, FN 0, FP 30, TN 0. Doğruluk %80 görünüyor, ama bu çoğunluk sınıfı referansıyla aynı.
   - Y1b, çevirme ve mosaic kapalı: AUC 0,48.
   - Bu sonuç danışmanın el yazısı çalışmasındaki performansla doğrudan karşılaştırılamaz: görev farklı, ve 49 görüntülük bir veri nesne tespiti eğitimi için çok az.
5. **Doğruluk yanıltıcı.** Çoğu kolun duyarlılığı yüksek (0,85–1,00), özgüllüğü düşük (0,00–0,48). Modeller az örnekli sağlam sınıfı zor ayırıyor. Bu nedenle birincil metrikler AUC, dengeli doğruluk ve MCC olarak seçildi.
6. **Ablasyonların ilk işaretleri:**
   - Otomatik bulucunun daha geniş kutuları (R1) F1'i 0,63'ten 0,78'e çıkarıyor. Kırpmaya daha çok sayfa arka planı girdiği için bu da kısayolla tutarlı.
   - Fotometrik veri artırma (F9) ve P3 girdisi (F11) F1'i iyileştirmedi.
   - Az örnekli sınıfa fazla geometrik artırma (H7) H1'i 0,63'ten 0,73'e çıkardı.

**Sonuç:** Mevcut veriyle bir saat çizimi modelinin performansı, fotoğraf koşullarından bağımsız olarak gösterilemiyor. Sorun yöntemde değil, verinin toplanma koşullarında. Bu bulgu, sınıflar arasında aynı kâğıt, aynı ışık ve aynı çekim düzeniyle toplanmış ek veri ihtiyacını gösteriyor.
