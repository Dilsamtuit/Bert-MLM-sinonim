# O‘zbekcha sinonim tanlash

[Yagona Word maqolasi](Maqola/Maqola_MDPI.docx) · [Oldingi TATU tahririning matni](maqola.md) · Python 3.11 · Tkinter · PyTorch

Windows PowerShell uchun

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest
.venv\Scripts\python app.py
```

Ishga tushirishdan oldin app.py yonida UTF-8 formatida sinonimlar.txt yarating. Har qatorda bo‘shliq bilan ajratilgan bir ma’nodagi so‘zlar turadi. Masalan, `chiroyli go‘zal ko‘rkam`. Bir so‘z bir nechta qatorda qatnashishi mumkin. Dastur aynan yozilgan shaklni izlaydi. Qo‘shimchalarni ajratmaydi.

Oynada BERT belgilansa, birinchi safar model yuklanadi. CUDA mavjud bo‘lsa GPU ishlatiladi. Aks holda CPU ishlaydi. Terminalda quyidagi buyruqlar virtual muhit faollashtirilganda ishlaydi.

```powershell
.venv\Scripts\Activate.ps1
python app.py --text "Bu chiroyli bog‘." --word chiroyli
python corpus.py
python app.py --text "Bu chiroyli bog‘." --word chiroyli --model bigram
python evaluate.py --file data/digitaluz.tsv
python evaluate.py --file data/digitaluz.tsv --wide
```

`--offline` faqat lug‘atni ishlatadi. `--occurrence 2` ikkinchi uchrashuvni tanlaydi. BERT balli niqoblangan qismlarning o‘rtacha log ehtimolidir. Yuqori ball yaxshiroq.

## Ma’lumot va baholash

[Digitaluz, Uzbek Language Corpus](https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus), O‘zbekiston Respublikasi Raqamli texnologiyalar vazirligi, 2026. ODC-By 1.0 va manbalarning alohida shartlariga qarang. corpus.py train bo‘limining 20000–21999 indekslarini bigram uchun, 10000–10099 indekslarini alohida tekshiruv uchun oladi. Internet kerak.

Baholash uchun lokal UTF-8 TSV faylini sarlavhasiz tayyorlang. Uch ustunni tabulyatsiya bilan ajrating. Birinchi ustun gap, ikkinchi ustun izlanadigan so‘z, uchinchisi | bilan ajratilgan maqbul variantlar. Birinchi uchrashuv baholanadi. Test yorliqlari qo‘lda beriladi. Dataset, lug‘at va yorliqlar GitHub’ga kiritilmagan, shuning uchun aynan shu raqamlarni olish uchun lokal fayllar kerak.

## Natijalar

Top-k foizlarda. Vaqt modelni yuklashsiz bitta so‘rov uchun millisekundlarda.

| Sinov | Usul | Top-1 | Top-3 | Top-5 | Top-10 | MRR | ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Sun’iy 24 | Lug‘at |62.5|95.8|95.8|95.8|0.778|0.17|
| Sun’iy 24 | Bigram |62.5|95.8|95.8|95.8|0.771|0.20|
| Sun’iy 24 | mBERT |66.7|95.8|95.8|95.8|0.799|53.26|
| Digitaluz 18 | Lug‘at |83.3|100|100|100|0.917|0.20|
| Digitaluz 18 | Bigram |61.1|100|100|100|0.787|0.21|
| Digitaluz 18 | mBERT |61.1|100|100|100|0.787|28.62|
| Digitaluz 18 keng | Fayl tartibi |0|0|16.7|16.7|0.054|0.26|
| Digitaluz 18 keng | Bigram |11.1|16.7|16.7|22.2|0.151|0.84|
| Digitaluz 18 keng | mBERT |0|0|5.6|11.1|0.051|2016.12|

Oddiy rejimda ko‘pi bilan 4 variant, keng rejimda 114 ta so‘z bor. Qamrov mos ravishda sun’iy to‘plamda 23/24 va Digitaluz’da 18/18. Bular kichik tajriba natijalari. Imo-ishora tarjimasi baholanmagan.

## Digitaluz MLM va SBERT tajribasi

18 tabiiy va 24 sun’iy gap. Birinchi bosqichdagi uchlik Top-1 natijasi 16/18 va 16/24. Mustaqil tasdiqlash zarur.

Mahalliy data/clean Parquet fayllari, data/10000.json, data/digitaluz.tsv, data/test.tsv va lug‘atlar kerak. CUDA BF16 muhitida train_mlm.py, compare_sbert.py, ensemble.py, round2.py, ensemble2.py ketma-ket bajariladi. Word faylini yaratish uchun python-docx va article_build.py ishlatiladi.

```python
from ensemble import recommend
print(recommend("Bu chiroyli bog‘.", "chiroyli"))
```

XLM-R sinovi uchun python xl.py buyrug‘ini bajaring. python xl.py "Bu chiroyli bog‘." "chiroyli" uchta reytingni chiqaradi. Tartib XLM-R, teskari o‘rinlar yig‘indisi va o‘rinlar yig‘indisidan iborat. xl_final_results.json ichida 0 maqbul javob topilmaganini bildiradi.


BERT MLMning 200 qadamdan keyingi Top-1 natijasi Digitaluz uchun 13/18, sun’iy sinovda 16/24. Tanlov natijaga ta’sir qiladigan tabiiy gaplarda aniqlik 5/12 dan 7/12 ga o‘zgardi. O‘rinlar va ballar substitution_results.json da saqlangan.

## MDPI maqolasidagi Digitaluz tajribasi

[Maqola va o‘lchangan natijalar](Maqola/Maqola_MDPI.docx) · [Korpus manifesti](digitaluz_manifest.json)

Manifestda 66 ta Parquet fayli va ularning SHA-256 nazorat qiymatlari berilgan. Jami hajm 8 006 337 745 bayt. `fetch8.py` mavjud fayllarni tekshiradi va yetishmaganlarini yuklaydi. O‘qitish matnni Parquet faylidan o‘qiydi. Qo‘shimcha tozalangan korpus yozilmaydi.

GitHub’da kod va natijalar mavjud. To‘liq tajribani qaytarish uchun o‘sha mahalliy `sinonimlar.txt`, `imo_ishora_lugati.txt` va `data/digitaluz.tsv` kerak. TSV dagi gaplar Digitaluz’dan olingan. Maqbul almashtirishlar mahalliy tarzda belgilangan.

```powershell
python -m pip install -r requirements.txt
python fetch8.py
python stream8.py
python train_span8.py
python audit8.py
python evaluate8.py
python validate8.py
python mdpi_diagnostics.py
$env:CUDA_VISIBLE_DEVICES = '-1'
python bench8.py distil
python bench8.py full
Remove-Item Env:CUDA_VISIBLE_DEVICES
python build_mdpi.py
python -m unittest
```

O‘qitish va tajriba GPU’da, tezlik sinovi ikki hisoblash oqimi bilan CPU’da bajarilgan. O‘qitilgan modellar `models/mlm8` va `models/span8` manzillariga yoziladi. Imo-ishora lug‘atining embeddinglari `models/gloss8.npz` faylida keshlanadi.

```powershell
python app.py --text "Dunyo sportining rivojlanib borish tendensiyasida"
python app.py --text "Dunyo sportining rivojlanib borish tendensiyasida" --light
python gloss8.py "Dunyo sportining rivojlanib borish tendensiyasida" --checkpoint models/span8
```

`app.py` lug‘atga mos glosslarni katta harflarda chiqaradi. Mos gloss yoki tasdiqlangan sinonim topilmagan so‘zning asl shakli kichik harflarda qoladi. `gloss8.py` qo‘shimcha ravishda har bir birlikning topilish yo‘li, qo‘shimchalari va belgilar oralig‘ini JSON formatida qaytaradi.

`evaluation8.json` so‘z bo‘laklarini navbat bilan niqoblash sinovini, `validated8.json` bir yo‘la niqoblash bo‘yicha ikkala saqlangan modelning natijalarini beradi. `bench_full.json` va `bench_distil.json` CPU o‘lchovlarini saqlaydi.
