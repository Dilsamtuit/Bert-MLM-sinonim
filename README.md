# O‘zbekcha sinonim tanlash

[Yagona Word maqolasi](Maqola/Maqola_TATU.docx) · [Maqola matni](maqola.md) · Python 3.11 · Tkinter · PyTorch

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
