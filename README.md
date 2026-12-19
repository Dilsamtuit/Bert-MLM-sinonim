# O‘zbekcha sinonimlarni BERT MLM bilan saralash va gloss hosil qilish

Python 3.11, PyTorch, Hugging Face Transformers. Loyiha [Digitaluz](https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus) matnlarida o‘qitilgan ko‘p tilli BERT modelidan foydalanadi. Qayta o‘qitilgan uchinchi bosqich va nazorat tajribalarini [maqola kodi](build_mdpi.py) va [qo‘shimcha tahlil](mdpi_study.py) yoritadi.

## Dastur

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest
python app.py --text "Dunyo sportining rivojlanib borish tendensiyasida"
python app.py --text "Dunyo sportining rivojlanib borish tendensiyasida" --light
python gloss8.py "Dunyo sportining rivojlanib borish tendensiyasida"
python app.py --text "Dunyo sportining rivojlanib borish tendensiyasida" --word Dunyo
```

Gloss rejimining ikkala variantida ham natija quyidagicha.

```text
DUNYO SPORT RIVOJLANISH DAVOM ETISH YO‘NALISHI
```

`DAVOM ETISH` bitta gloss. Lug‘atda belgisi va ruxsat etilgan sinonimi bo‘lmagan so‘z qo‘shimchalari bilan kichik harfda qoladi. `gloss8.py` chiqishida belgilar oralig‘i, aniqlangan qo‘shimchalar, nomzodlar va daktil uchun harflar ham bor. `gloss_policy.json` dagi to‘rtta qo‘shimcha yozuv va kontekst qoidalari loyiha misoli asosida berilgan. `borish` faqat ro‘yxatdagi jarayon shaklidan keyin davomiylikni anglatadi. `olib borish` yoki `maktabga borish` ushbu qoidani ishga tushirmaydi. Keltirilgan misol qabul sinovi hisoblanadi.

- `python app.py` orqali grafik oynani oching. `--adapt` gloss rejimini tanlaydi. Avvalgi oddiy matnni qayta yozish uchun `--rewrite` mavjud.
- `--word` matndagi bitta so‘z uchun muqobillarni saralaydi. Yangi modelda lemmaga tegishli qo‘shimchalar nomzodga moslab tiklanadi. `--occurrence 2` ikkinchi uchrashuvni tanlaydi.
- To‘liq rejimning birinchi tanlovi `models/lex8-39`. U bo‘lmasa `models/span8`, `models/mlm8`, so‘ng asosiy mBERT yuklanadi. `gloss8.py --checkpoint models/lex8-40` boshqa saqlangan modelni tanlaydi. `--base-lexicon` loyiha qo‘shimchalarini o‘chiradi. `--light` ko‘p tilli DistilBERT bilan ishlaydi.
- To‘liq rejim bosh so‘zlarning SBERT vektorlarini `models/gloss8.npz` da saqlaydi. Leksik ruxsati yo‘q vektor qo‘shnilari avtomatik ravishda glossga aylanmaydi. Birinchi yuklashda model fayllari mahalliy keshda bo‘lmasa internet kerak.

## O‘lchovlarni tekshirish

`python -ISB verify_results8.py` ochiq JSON yozuvlaridan hisoblarning ichki mosligini qayta tekshiradi. Bu qadam uchun korpus va model kerak emas. [Qayd etilgan o‘rinlar](lex_eval8.json), [nazorat sinovlari](control_eval8.json), [sinonimlar](alternative8.json), [gloss qamrovi](gloss_audit8.json) va [chastota tahlili](cluster8.json) alohida saqlanadi.

| Mezon | Soni | Faqat MLM | MLM va saralash | Farq, foiz punkt |
|---|---:|---:|---:|---:|
| Asl shaklni tiklash, A | 1404 | 73,48% | 77,02% | +3,54 |
| Asl shaklni tiklash, B | 1548 | 71,53% | 72,87% | +1,34 |
| Asl so‘zsiz, ikki qo‘shnida uchrash | 57 | 74,27% | 76,61% | +2,34 |
| Asl so‘zsiz, yon juftlikda uchrash | 399 | 80,20% | 80,20% | 0,00 |
| Mahalliy maqbul sinonimlar | 18 | 74,07% | 77,78% | +3,70 |

Uchinchi bosqichda bir xil 15 883 bo‘lak uchun uch juft tajriba o‘tkazilgan. B tanlamasida saralash farqining sinonim guruhlari bo‘yicha 95% bootstrap oralig‘i +0,21 dan +2,50 foiz punktgacha. Oddiy n-gram va tenglikda unigram chastotasi 1189/1548 natija berdi. Asl so‘zni tiklash, birikmaning korpusda uchrashi, ma’nodosh so‘zning maqbulligi va gloss qamrovi turli mezonlardir. 18 gapdan 6 tasida hamma variantlar maqbul. 57 va 399 nishon A tanlamasidan olingan, ularning dalillari boshqa 65 030 hujjatdan qidirilgan.

O‘qitilgan modelni almashtirishning o‘zi qamrovga ta’sir qilmadi. Loyiha lug‘ati va qoidalari qo‘shilgach, ikki tanlamada jami 53 068 o‘rindan 13 560 o‘rniga 14 175 tasi gloss bilan qoplandi. [BERT](bench_project.json) va [DistilBERT](bench_project_distil.json) uchun ikki oqimli CPU sinovida nomzodlarni saralash median vaqti 113,4 va 76,7 ms. Imo-ishora tarjimasining tushunarliligi ekspertlar tomonidan baholangani yo‘q.

## Tajribalarni takrorlash

Asl [manifest](digitaluz_manifest.json) 66 ta Parquet fayli va 8 006 337 745 baytni qamrab oladi. `fetch8.py` fayllarni tekshiradi. O‘qitish manbadan o‘qiydi. Ikkinchi to‘liq matn korpusi yaratilmaydi. 36 342 ta tanlangan o‘quv parchasi va 1404 ta tekshiruv gapidan keyingi yangi 1548 ta gap hujjat identifikatori hamda me’yorlashtirilgan matn bo‘yicha ajratilgan.

To‘liq tajribaga mahalliy `sinonimlar.txt`, `imo_ishora_lugati.txt` va `data/digitaluz.tsv` zarur. Sinonimlar UTF-8 matnda qatorma-qator bo‘shliq bilan beriladi. Glosslar lug‘atida bosh so‘zlardan keyin ixtiyoriy qavsli izoh bo‘lishi mumkin. TSV faylida sarlavhasiz uchta ustun bo‘ladi — asl gap, nishon va `|` bilan ajratilgan maqbul muqobillar. Matnlar, mahalliy lug‘atlar, ekspert blankalari va model vaznlari ommaviy Git tarixiga qo‘shilmaydi.

```powershell
python fetch8.py
python stream8.py
python train_span8.py
python audit8.py
python evaluate8.py
python validate8.py
python mdpi_diagnostics.py
python cluster8.py
python fresh8.py
python attested8.py
python train_lex8.py
python train_lex8.py --control
python lex_eval8.py
python alternative8.py
python control_eval8.py
python gloss_audit8.py
python review8.py
$env:CUDA_VISIBLE_DEVICES = '-1'
python bench8.py distil
python bench8.py full
python bench8.py project
python bench8.py project_distil
Remove-Item Env:CUDA_VISIBLE_DEVICES
python -ISB verify_results8.py
python build_mdpi.py
```

GPU tajribalari RTX 3090, PyTorch 2.11.0, CUDA 12.8 va Transformers 4.57.6 bilan o‘tkazilgan. Tekshiruvdagi korpus va vazn xeshlari tanlangan manbalarni qayta topishga xizmat qiladi. Treningni qayta ishga tushirish shu nomdagi mahalliy vazn va natijalarni yangilaydi.

## Bitta Word maqolasi va mustaqil baholash

`python build_mdpi.py` tekshirilgan natijalar asosida `Maqola/Q1/Maqola_MDPI.docx` faylini tayyorlaydi. Bu qadam uchun vazn va korpus talab qilinmaydi. MDPI AI shabloni birinchi safar nashriyotdan olinadi. [Nashriyot ko‘rsatmalari](https://www.mdpi.com/journal/ai/instructions) bo‘yicha shablondagi yangi Word fayli mahalliy saqlanadi. Yangi versiya 3.5–3.8 va 4.5–4.8 bo‘limlarini o‘z ichiga oladi.

`python review8.py` mahalliy `data/blind_review_uz.tsv` faylida 200 ta tabiiy gapning 436 muqobili uchun bo‘sh baholash varag‘ini yaratadi. Har bir ekspert muqobilni aynan belgilangan o‘ringa qo‘yib, ma’no saqlanishi, grammatik moslik va tabiiylikni mustaqil tekshiradi. Har bir mezon uchun 1 — ha, 0 — yo‘q, ? — aniqlash uchun kontekst yetarli emas. Ballar va model nomlari berilmaydi. Baholar to‘planmaguncha blankalar natija sifatida talqin qilinmaydi.

[Avvalgi tajribalar va eski buyruqlar](https://github.com/Dilsamtuit/Bert-MLM-sinonim/blob/23eea9b/README.md)
