UDK 004.912

# O‘ZBEK TILIDAGI MATNLARDA SO‘ZLARNI BERT MLM ASOSIDA KONTEKSTGA MOS SINONIMLAR BILAN ALMASHTIRISH

Ushbu maqolada o‘zbek tilidagi matnlarda so‘zlarni gap mazmuniga mos sinonimlar bilan almashtirish usuli bayon etilgan. Dastlab almashtirilishi lozim bo‘lgan so‘zning ma’nodoshlari lug‘atdan ajratib olinadi. So‘ngra har bir ma’nodosh so‘z gapga qo‘yilib, uning tarkibidagi tokenlar navbat bilan niqoblanadi. Ko‘p tilli BERT modeli yordamida niqoblangan tokenlarni tiklash ehtimoli hisoblanadi. Olingan baholarga ko‘ra sinonimlar tartiblanadi. Model Digitaluz korpusi matnlarida qo‘shimcha o‘qitildi. Korpusdan olingan 18 ta gapda birinchi taklifning etalonga mosligi 61,1 foizdan 72,2 foizga oshdi. Sun’iy tuzilgan 24 ta gapda bu ko‘rsatkich 66,7 foizni tashkil etdi va o‘zgarmadi. Sinonim tanlashda so‘zning boshqa so‘zlar bilan birikishi hamda harakatning vaqt va sur’at ma’nolarini farqlash zarurati misollarda ko‘rsatildi.

**Tayanch iboralar.** O‘zbek tili, sinonim, kontekst, niqoblangan til modeli, BERT MLM, leksik almashtirish.

В статье рассматривается способ замены слов в узбекских текстах синонимами с учётом контекста. Из словаря выбираются синонимы заданного слова. Каждый вариант подставляется в предложение, после чего составляющие его токены поочерёдно маскируются. Многоязычная модель BERT ранжирует варианты по среднему логарифму вероятности восстановления токенов. После дополнительного обучения на текстах корпуса Digitaluz доля совпадений первого варианта с допустимым ответом на 18 предложениях корпуса возросла с 61,1 до 72,2 %. На 24 специально составленных предложениях результат остался прежним (66,7 %). На примерах показано, как сочетаемость слов и различие между временем начала действия и его темпом влияют на выбор синонима.

**Ключевые слова.** Узбекский язык, синоним, контекст, маскированная языковая модель, BERT MLM, лексическая замена.

This study examines how to select a synonym for a word in an Uzbek sentence. Each dictionary candidate replaces the target word in the original sentence. Multilingual BERT masks one constituent token at a time and ranks candidates by the mean log probability of recovering these tokens. After continued masked language modelling on texts from the Digitaluz corpus, first-choice agreement with the reference answers rose from 61.1% to 72.2% on 18 corpus sentences. It remained at 66.7% on 24 constructed sentences. Both gains involved the same adjective, katta. Examples illustrate how collocations and the distinction between response time and the pace of an action affect the choice of a substitute.

**Key words.** Uzbek, synonym, context, masked language modelling, BERT MLM, lexical substitution.

## I. Kirish

O‘zbek tilida bir tushuncha bir necha so‘z vositasida ifodalanadi. Masalan, “Menga ko‘mak bera olasizmi?” jumlasida “ko‘mak” so‘zini “yordam” bilan almashtirganda so‘rovning mazmuni saqlanadi. Bunday almashtirish matnni tahrirlashda, shuningdek, nutqni imo-ishora tiliga tarjima qilish tizimlarida matnga ishlov berishda qo‘llanilishi mumkin [18]. Tarjima tizimi lug‘atida “yordam” birligi bo‘lib, “ko‘mak” uchramagan holda mazkur ikki so‘z orasidagi ma’no munosabatini aniqlashga to‘g‘ri keladi.

Ma’nodosh so‘zlarning har biri ham birikma tarkibida bir xil vazifani bajara olmaydi. Misol uchun, “U tez javob berdi” va “Sanoat tez rivojlandi” gaplarini ko‘rib chiqamiz. Birinchi gapda javob kuttirmay berilganligi nazarda tutilsa, “tez” o‘rnida “darhol” so‘zini qo‘llash mumkin. Ikkinchi gapda rivojlanish sur’ati ifodalanganligi sababli “jadal” so‘zi mos keladi. “Sanoat darhol rivojlandi” deyilganda esa jarayonning boshlanish vaqti haqida boshqa ma’no hosil bo‘ladi.

O‘zbek tilida sinonimlarni avtomatik tanlashda lug‘at tuzish, qo‘shimchalarga ishlov berish va so‘zlarning qo‘llanish chastotasini hisobga olish masalalari [11] ishda yoritilgan. UZWORDNET bazasida so‘zlar ma’nolariga ko‘ra guruhlangan [12]. SimRelUz to‘plamida o‘zbekcha so‘z juftlarining o‘xshashligi va o‘zaro aloqadorligi baholangan [13]. So‘zlar orasidagi bunday munosabatni aniqlagach, ularni muayyan gapda o‘zaro almashtirish mumkinligini tekshirish talab etiladi [1].

BERT modeli so‘zning chap va o‘ng tomonida kelgan birliklarni hisobga oladi [2]. BERT yordamida muqobil so‘zlar hosil qilish va ularni kontekst asosida tanlash [3, 15] ishlarda tadqiq etilgan. O‘zbek tili uchun ishlab chiqilgan UzBERT modelida yashirilgan tokenlarni tiklash masalasi ko‘rilgan [14]. Sinonim tanlashda esa dastlabki so‘z nomzodlar qatoridan chiqariladi. Shu sababli asl so‘zni to‘g‘ri tiklash bilan uning o‘rniga boshqa so‘zni tanlash natijalari alohida baholanadi.

Mazkur ishning maqsadi o‘zbekcha gapda berilgan so‘zni ma’nodoshiga almashtirish ketma-ketligini ishlab chiqish hamda bir xil lug‘at asosida BERT MLM modelini qo‘shimcha o‘qitishning sinonim tanlash aniqligiga ta’sirini aniqlashdan iborat.

## II. ASOSIY QISM

### Kiruvchi matnga ishlov berish.

Taklif etilayotgan usulda kiruvchi gap, almashtiriladigan so‘z va uning gapdagi tartib raqami beriladi. Matnga ishlov berish so‘z chegaralarini aniqlash, sinonimlarni lug‘atdan qidirish, muqobil gaplarni hosil qilish va BERT MLM yordamida ularni baholash bosqichlaridan iborat.

Kirish ma’lumoti gap, nishon so‘z va shu so‘zning gapda nechanchi marta uchraganidan iborat. Dastur apostrof ko‘rinishlari va harf registrini qidiruv uchun birxillashtiradi. Lug‘atdagi mos guruhlardan takroriy birliklar va asl so‘z chiqariladi. Har bir muqobil belgilangan oraliqqa qo‘yiladi. Dastur bosh harf yoki to‘liq katta harf shaklini qaytaradi, qolgan matnni saqlaydi.

### Niqoblangan til modelining tuzilishi.

BERT asosidagi niqoblangan til modelining umumiy tuzilishi 1-rasmda keltirilgan. Har bir tokenning kirish vektori so‘z bo‘lagi, uning ketma-ketlikdagi o‘rni va tegishli segment vektorlarini qo‘shish orqali hosil qilinadi [2, 6].

![1-rasm. BERT MLM arxitekturasi. Qo‘lyozma [6], 3.6-rasm.](figures/bert.png)

Kirish vektorlarini 12 ta enkoder bloki qayta ishlaydi. Har bir blok ko‘p boshli e’tibor, oldinga yo‘naltirilgan tarmoq, qoldiq bog‘lanish va normallashtirishdan foydalanadi. MLM boshida chiziqli qatlam, GELU va LayerNorm qo‘llanadi. Softmax lug‘atdagi tokenlar bo‘yicha ehtimollarni hisoblaydi.

> Eᵢ = Token(xᵢ) + Pozitsiya(i) + Segment(s)     (1)
> P(v | X′) = softmax(Wz + b)ᵥ     (2)
> v* = arg max P(v | X′),   v ∈ V     (3)

Bu yerda V tokenlar lug‘ati, X′ niqoblangan gap, z niqob o‘rnidagi vektorning MLM boshida qayta ishlangan shakli, W va b esa chiqish qatlamining parametrlari. Bitta tokenni tanlashdan to‘liq so‘zni baholashga o‘tish uchun nomzodning barcha qismlari hisobga olinadi.

### Modelni o‘qitish uchun matnlarni tayyorlash.

Digitaluz korpusining [5] 17 ta mahalliy Parquet fayli ishlatildi [5]. Birinchi bosqichda har bir faylning dastlabki 512 tagacha yozuvi, ikkinchisida 513–1 024-oraliqdagi yozuvlari ko‘rib chiqildi. Unicode NFKC normallashtirish, kichik harfga o‘tkazish, bo‘shliq va apostroflarni birxillashtirish qo‘llandi. 100 belgidan qisqa matnlar, bosqich ichidagi to‘liq takrorlar, zaxiraga ajratilgan hujjatlar va normallashtirilgan test gapini aynan saqlagan matnlar chiqarildi.

Har hujjatning boshidan 500 tagacha belgi olindi. Parchalar 42 boshlang‘ich qiymati bilan aralashtirildi. Har bosqichda 3 200 parcha tanlandi. Ikki bosqich o‘rtasidagi yaqin takrorlar alohida qidirilmadi. Shuning uchun 6 400 ta o‘qitish misolini yagona hujjatlar soni deb talqin qilib bo‘lmaydi.

1-jadvalda matndan imo-ishora birligini hosil qilish uchun tavsiflangan model [6] hamda ushbu ishda sinonimlarni saralash uchun qo‘llanilgan model parametrlari keltirilgan. Imo-ishora birligini yozuvda ifodalovchi shartli belgi bundan keyin gloss deb yuritiladi.

**1-jadval. BERT MLM modelining tuzilishi va o‘qitish parametrlari**

| Tarkib | Gloss tajribasi | Digitaluz tajribasi |
|---|---|---|
| Kirish | 512 tagacha token, [CLS], [SEP], [MASK] | Model sig‘imi 512, o‘qitish chegarasi 96 |
| Vektorlar | Token, segment va pozitsiya uchun 768 o‘lcham | 768 o‘lcham, 2 segment turi, 512 pozitsiya |
| Enkoder | 12 blok, 12 e’tibor boshi, FFN 3 072 | Shu tuzilma, oxirgi 4 blok yangilandi |
| Faollashtirish | GELU, LayerNorm, dropout 0,10 | GELU, LayerNorm, dropout 0,10 |
| MLM boshi | 768 o‘lcham, Softmax, eng yaxshi 5 variant | 119 547 token, sinovda 0–4 ta sinonim |
| Niqoblash | 15% tanlov, 80% niqob, 10% tasodifiy, 10% o‘z holida | ID > 103 bo‘lgan tokenlar 0,15 ehtimol bilan tanlanib, barchasi niqoblandi |
| Optimallashtirish | AdamW, 2 × 10⁻⁵, paket 32, vazn so‘nishi 0,01 | AdamW, 2 × 10⁻⁵ va 1 × 10⁻⁵, paket 16, vazn so‘nishi 0,01 |

Ko‘p tilli google-bert/bert-base-multilingual-cased modelida oxirgi to‘rtta enkoder bloki bilan birga MLM boshining transformatsiya qismi yangilandi. Boshqa parametrlar saqlandi. Har bosqich 200 qadamdan iborat. Hisoblash NVIDIA GeForce RTX 3090 qurilmasida bfloat16 aralash aniqlikda bajarildi. Gradient normasi 1 bilan cheklandi. Yo‘qotish funksiyasi niqoblangan joylarda asl tokenlar uchun kesishma entropiyasidir. Sinonim yorliqlari modelga o‘qitish nishoni sifatida berilmadi.

### Ma’nodosh so‘zlarni tanlash algoritmi.

Misol tariqasida Digitaluz korpusidan olingan “Lekin mazkur rasm Internetda katta bahsga sabab boʻldi” gapini ko‘rib chiqamiz. Bunda “katta” so‘ziga lug‘atdan “ulkan”, “bahaybat” va “yirik” so‘zlari ajratib olinadi. Natijada gapning qolgan qismi o‘zgarmagan holda “ulkan bahs”, “bahaybat bahs” va “yirik bahs” birikmalari qatnashgan uchta gap hosil qilinadi.

X asl gapni, w tanlangan so‘zni, C(w) lug‘atdagi muqobillarni bildiradi. X(c) gapida w o‘rniga c sinonimi qo‘yilgan. Nomzod m tokenli bo‘lsa, har safar uning bitta tokeni niqoblanadi. Tokenlarni navbat bilan niqoblash usuli [4] faqat almashtirilayotgan so‘zga tatbiq etildi.

> S(c | X) = (1/m) ∑ᵢ₌₁ᵐ log Pθ(tᵢ | X(c) ning i-tokeni niqoblangan shakli)     (4)
> c* = arg max S(c | X),   c ∈ C(w)     (5)

Bu yerda tᵢ nomzodning i-tokenini, θ model parametrlarini bildiradi. Ball qanchalik katta bo‘lsa, muqobil shunchalik yuqori turadi. “Katta bahs” misolida “ulkan” uchun −6,386, “bahaybat” uchun −6,795 olindi. Birinchi son kattaroq bo‘lgani uchun “ulkan” tanlandi. Bu ballni ma’no saqlanish ehtimoli sifatida talqin qilib bo‘lmaydi.

> Rₖ = [(X(c₁), S₁), …, (X(cₖ), Sₖ)],   S₁ ≥ … ≥ Sₖ     (6)

Rₖ — eng yuqori ball olgan k tagacha tahrirlangan gap va ularning ballari. Birinchi gap dastur tavsiya qiladigan asosiy tahrirdir.

> Asl gap — Lekin mazkur rasm Internetda katta bahsga sabab boʻldi.
> Dastlabki tanlov — Lekin mazkur rasm Internetda bahaybat bahsga sabab boʻldi.
> 200 qadamdan keyin — Lekin mazkur rasm Internetda ulkan bahsga sabab boʻldi.

### Tajribalarni o‘tkazish tartibi.

Digitaluz korpusidan olingan 18 gap 13 xil nishon so‘zni, 24 sun’iy gap esa 21 xil so‘zni qamrab oldi. Har bir yozuvda gap, nishon so‘z va bir yoki bir nechta maqbul muqobil berilgan. Birinchi uchrashuv baholandi. Top-1 birinchi javobning maqbulligini, Top-3 dastlabki uchlikda kamida bitta maqbul javob mavjudligini o‘lchaydi.

Birinchi maqbul javob r-o‘rinda tursa, uning MRR ga hissasi 1/r, topilmasa nol. Barcha gaplar bo‘yicha o‘rtacha qiymat olindi. Takrorlangan so‘zlarning ta’sirini tekshirish uchun har bir nishon so‘z bo‘yicha Top-1 alohida hisoblanib, keyin so‘zlarga teng vazn berildi. Barcha bosqichlarda bir xil gaplar, nomzodlar va yorliqlar ishlatildi.

Qo‘shimcha tahlilda kamida bitta maqbul va bitta nomaqbul muqobili bor gaplar ajratildi. Bu guruh natijalar ko‘rilgach tuzildi. Asosiy bahoda ikki to‘plamdagi barcha 42 gap hisobga olingan.

### Sinonimlarni almashtirish natijalari.

BERT MLM modelining dastlabki holati, 200 va 400 qadamdan keyingi holatlari ayni gaplarda tekshirildi. Nomzodlar ro‘yxati har uchala holatda o‘zgarmas saqlandi. Olingan natijalar 2-jadvalda keltirilgan.

**2-jadval. Bir xil nomzodlar orasida BERT MLM yordamida sinonim tanlash**

| To‘plam | Jami qadam | Top-1 | Top-1, % | Top-3, % | MRR |
|---|---|---|---|---|---|
| Digitaluz | 0 | 11/18 | 61,1 | 100,0 | 0,787 |
| Digitaluz | 200 | 13/18 | 72,2 | 100,0 | 0,852 |
| Digitaluz | 400 | 13/18 | 72,2 | 100,0 | 0,852 |
| Sun’iy | 0 | 16/24 | 66,7 | 95,8 | 0,799 |
| Sun’iy | 200 | 16/24 | 66,7 | 95,8 | 0,799 |
| Sun’iy | 400 | 16/24 | 66,7 | 95,8 | 0,799 |

Birinchi 200 qadamdan so‘ng Digitaluz sinovida ikkita qo‘shimcha gap uchun maqbul sinonim birinchi o‘ringa chiqdi. O‘sish 11,1 foiz punktini tashkil etdi. Keyingi 200 qadam nomzodlarning sonli ballarini o‘zgartirdi, lekin 42 gapning birortasida ham birinchi maqbul javob o‘rnini o‘zgartirmadi. Bu natija saqlangan modellarni qayta yuklab, har bir misol bo‘yicha tekshirildi.

Digitaluz’da lug‘at tartibining o‘zi 15/18 natija berdi. “Katta” uchun “ulkan” lug‘atda birinchi turadi va uchala tabiiy gapda ham u etalon. Shu uch gap chiqarilganda lug‘at 12/15, BERT MLM esa qo‘shimcha o‘qitishdan oldin ham, keyin ham 11/15 natija berdi.

Digitaluz’dagi 18 gapdan bittasida faqat bir muqobil, yana beshtasida ikkita muqobilning har ikkisi maqbul edi. Sun’iy to‘plamdagi sakkizta gapda ham barcha nomzodlar maqbul. “U jasur askar edi” gapida esa “jasur” uchun lug‘at muqobil bermadi. Bunday holatda BERT etalondagi “mard” so‘zini tanlay olmaydi.

**3-jadval. Lug‘at tartibi va BERT MLM bo‘yicha birinchi javobning etalonga mosligi**

| Sinov | Lug‘at | BERT, 0 qadam | BERT, 200 qadam |
|---|---:|---:|---:|
| Digitaluz, barcha gaplar | 15/18 | 11/18 | 13/18 |
| Digitaluz, tanlov natijaga ta’sir qilganda | 9/12 | 5/12 | 7/12 |
| Sun’iy, barcha gaplar | 15/24 | 16/24 | 16/24 |
| Sun’iy, tanlov natijaga ta’sir qilganda | 7/15 | 8/15 | 8/15 |

Saralash ta’sir qiladigan 12 tabiiy gapda BERT MLM aniqligi 41,7% dan 58,3% ga yetdi. O‘sishni bergan ikki gap umumiy hisobdagi ikki gapning o‘zi. Har bir takrorlangan so‘zga teng vazn berilganda 13 ta nishon so‘z bo‘yicha o‘rtacha aniqlik 65,4% dan 70,5% ga ko‘tarildi. Bu 5,1 foiz punktlik o‘sish har bir gapga teng vazn berilgan 11,1 punktlik o‘sishdan kichik.

Birinchi maqbul javob ikkita gapda ikkinchi o‘rindan birinchiga, bitta gapda uchinchi o‘rindan ikkinchiga ko‘tarildi. Uchala siljish ham “katta” so‘ziga tegishli. Dastlabki ikki muqobil ko‘rsatilganda maqbul javob topiladigan gaplar soni 16 tadan 17 taga yetdi.

Qo‘shimcha o‘qitishdan keyin tanlov qanday o‘zgarganligini aniqlash maqsadida “katta” so‘zi qatnashgan uchta gap uchun hisoblangan ballar 4-jadvalda keltirildi.

**4-jadval. “Katta” uchun uch nomzodning o‘rtacha logarifmik ballari**

| Birikma | Qadam | ulkan | bahaybat | yirik | Birinchi |
|---|---|---|---|---|---|
| katta bahs | 0 | −6,865 | −6,611 | −10,802 | bahaybat |
| katta bahs | 200 | −6,386 | −6,795 | −7,470 | ulkan |
| katta qiziqish | 0 | −6,480 | −5,551 | −8,368 | bahaybat |
| katta qiziqish | 200 | −6,010 | −7,760 | −7,171 | ulkan |
| katta farq | 0 | −6,949 | −5,617 | −5,831 | bahaybat |
| katta farq | 200 | −6,150 | −6,855 | −5,333 | yirik |

Barcha satrlarda etalon “ulkan”. Baholash to‘liq gaplarda bajarildi. Jadvalda faqat nishon so‘z yonidagi ot ko‘rsatilgan. “Katta bahs” misolida “ulkan” dastlab “bahaybat”dan 0,254 ball ortda edi. Moslashtirishdan keyin 0,409 ball oldinga chiqdi. “Katta qiziqish” misolida ham tanlov etalonga o‘zgardi. “Katta farq”da “ulkan” uchinchi o‘rindan ikkinchiga ko‘tarildi. Bu siljish MRR ni oshirdi, lekin Top-1 ga hissa qo‘shmadi.

Sun’iy gaplar boshqacha manzarani ko‘rsatdi. “Katta korxona” uchun etalon “yirik”, “katta yutuq” uchun “ulkan” edi. Moslashtirilgan model ikkala gapda ham “bahaybat”ni birinchi o‘ringa chiqardi. Demak, tabiiy gaplardagi ikki tuzalishdan model korxonaning ko‘lami, yutuqning ahamiyati va bahsning ko‘lamini izchil ajrata boshladi, degan xulosa kelib chiqmaydi.

Wilson usuli [8] bo‘yicha Top-1 uchun 95% ishonch oralig‘i 11/18 da 38,6–79,7%, 13/18 da 49,1–87,5%, 16/24 da 46,7–82,0% bo‘ldi. Digitaluz’da ikki xato tuzaldi, to‘g‘ri javobdan xatoga o‘tish kuzatilmadi. Mos kelmagan ikki juftlik bo‘yicha ikki tomonlama aniq McNemar testi p = 0,50 berdi. Bir so‘zning takroriy kontekstlari o‘zaro bog‘liq bo‘lishi mumkin. Shu sababli oraliqlar taxminiy, xulosa esa ushbu tanlanma bilan chegaralangan.

### Sinonimlarni semantik jihatdan baholash.

So‘z almashtirilganda uch masala alohida tekshiriladi. Birinchisi, gapdagi voqea va ishtirokchilar o‘zgarmadimi? Ikkinchisi, belgi yoki harakatning darajasi, vaqti va uslubiy ohangi saqlandimi? Uchinchisi, muqobil so‘z grammatik shakl va yonidagi so‘zlar bilan tabiiy birikadimi? Etalon bilan moslik bu savollarning faqat bir qismini qamrab oladi.

“U tez javob berdi” uchun model “jadal”ni tanladi. Etalondagi “darhol” va “darrov” javob boshlanguncha o‘tgan vaqtni bildiradi. “Jadal” esa jarayon sur’atini ifodalaydi. “Tez rivojlanish boshlandi” misolida “jadal” aynan shu sababli maqbul. Bir xil so‘zning muvaffaqiyatli va muvaffaqiyatsiz almashtirilishini yonma-yon tekshirish modelning kontekstga sezgirligini baholashga yordam beradi.

“Bu chiroyli manzara” uchun model “Bu ko‘rkam manzara” jumlasini qaytardi. Yagona etalon “go‘zal” bo‘lgani uchun taklif xato sanaldi. Birgina etalon boshqa tabiiy tahrirlarni qamramasligi mumkin. Buni tekshirish uchun mustaqil baholovchilarning fikri kerak. Maqbul javoblar ro‘yxatini to‘ldirish va tahrirlangan gap sifatini baholash usullari [16, 17] ishlarda ko‘rib chiqilgan.

BERT MLM bo‘yicha saralangan variantlardan har biri dastlabki gapga mazmunan qanchalik yaqinligini aniqlash uchun SBERT [9] yordamida qo‘shimcha tajriba o‘tkazildi. Natijalar lug‘at, bigram va XLM-RoBERTa [10] usullari bilan solishtirildi (5-jadval).

Mahalliy qo‘shimcha sinovda tayyor paraphrase-multilingual-MiniLM-L12-v2 modeliga asl gap va almashtirilgan gaplar uzatildi. 128 tokengacha bo‘lgan kirishda to‘ldiruvchi pozitsiyalar chiqarilib, qolgan vektorlar o‘rtachasi olindi. Bu hisobda gloss indeksidan foydalanilmadi.

**5-jadval. Qo‘shimcha nazorat tajribalari, Top-1 bo‘yicha to‘g‘ri javoblar**

| Variant | Digitaluz, n = 18 | Sun’iy, n = 24 |
|---|---|---|
| Lug‘at tartibi | 15 (83,3%) | 15 (62,5%) |
| Bigram | 11 (61,1%) | 15 (62,5%) |
| BERT MLM, 200 qadam | 13 (72,2%) | 16 (66,7%) |
| SBERT bo‘yicha saralash | 14 (77,8%) | 16 (66,7%) |
| BERT MLM + SBERT | 13 (72,2%) | 16 (66,7%) |
| BERT MLM + SBERT + lug‘at tartibi | 16 (88,9%) | 16 (66,7%) |
| XLM-RoBERTa | 11 (61,1%) | 17 (70,8%) |
| Uchlik + XLM-R, o‘rinlar yig‘indisi | 14 (77,8%) | 16 (66,7%) |
| Uchlik + XLM-R, teskari o‘rinlar yig‘indisi | 14 (77,8%) | 15 (62,5%) |

[SBERT](https://aclanthology.org/D19-1410/) bilan asl va tahrirlangan gap vektorlari solishtirildi. Digitaluz’da SBERT uchta BERT MLM xatosini tuzatdi, lekin ikkita yangi xato keltirdi. Ikki ro‘yxatdagi o‘rinlar qo‘shilganda tenglik BERT MLM foydasiga hal qilindi. Ikki nomzod teskari tartibda joylashsa, 1 + 2 va 2 + 1 teng bo‘ladi. Bu holatda SBERT birinchi javobni o‘zgartira olmaydi.

Lug‘atdagi o‘rin uchinchi ovoz sifatida qo‘shilganda 16/18 natija qayd etildi. Bu uchta signalga teng vazn berilgan tajriba. Yakka BERT MLM natijasi 13/18. Uchlik uch xatoni tuzatdi va yangi xato kiritmadi (aniq p = 0,25). Uchlik avvalgi natijalar ko‘rilgach tanlangan. [XLM-RoBERTa](https://aclanthology.org/2020.acl-main.747/) qo‘shilganda ikkala usulda ham Digitaluz bo‘yicha to‘g‘ri javoblar soni 14 taga tushdi. Yordamchi usullar bo‘yicha xulosalar izlanish xarakteriga ega.

### Matndan imo-ishora birliklarini hosil qilishda sinonimlardan foydalanish.

Nutqni tanish modulidan olingan matnni imo-ishora lug‘ati bilan bog‘lashda yuqorida ko‘rilgan “ko‘mak bermoq” va “yordam bermoq” birikmalaridan foydalanish mumkin. Bunda “bera olasizmi” qismi iltimos va so‘roq ma’nosini ifodalaganligi sababli saqlanadi. Mazkur amal tarjimaga tayyorlash bosqichiga tegishli [18].

“Matndan imo-ishora tilidagi jumlalarni hosil qilish yondashuvini ishlab chiqish” qo‘lyozmasining 3.2-paragrafida nutq transkripsiyasidan gloss hosil qilish yo‘li bayon etilgan. Ushbu manbada [6] BERT MLM uchun 3 million jumla, gloss lug‘atiga moslash uchun 400 ta imo-ishora jumlasi qayd etilgan. Bu mustaqil tajribaning o‘lchovlari quyida alohida ko‘rsatilgan.

Manbada matn n-gramlarga ajratiladi, lemma topiladi va trigramma orqali yaqin kontekst aniqlanadi. Lemma gloss lug‘atida mavjud bo‘lsa, mos birlik olinadi. Aks holda BERT MLM eng ehtimolli besh variantni taklif qiladi. Ular gloss lug‘ati, keyin sinonimlar va so‘z birikmalari bazasi bilan solishtiriladi. Yetarli moslik topilmasa, so‘z harflarga ajratilib, daktil ifodaga uzatiladi.

![2-rasm. Morfologik tahlildan gloss yoki daktil ifodagacha bo‘lgan yo‘l. Manba [6], 3.8-rasm.](figures/flow.png)

2-rasmda ko‘rsatilgan qidiruv jarayonida bir nechta gloss aniqlansa, ularning kiruvchi matnga mosligi 3-rasmdagi tartibda baholanadi.

![3-rasm. SBERT yordamida o‘qitish, indekslash va saralash. Manba [6], 3.7-rasm.](figures/sbert.png)

Manbadagi usulda so‘rov, unga mos va chalg‘ituvchi glosslar vektorlari solishtiriladi. O‘rtacha birlashtirish va uzunlik bo‘yicha normallashtirishdan keyin kosinus baholari olinadi. O‘qitish bosqichida Softmax va yo‘qotish funksiyasi mos juftlikni boshqa variantlardan ajratishga xizmat qiladi. Indekslashda gloss vektorlari identifikatorlari bilan oldindan saqlanadi. So‘rov kelganda uning vektorini hisoblash kifoya.

> sim(t, g) = cos(E(t), E(g))     (7)
> sim(q, g) = (e_q · e_g) / (‖e_q‖₂ ‖e_g‖₂)     (8)
> g* = arg max sim(q, g),   g ∈ G     (9)

t so‘z yoki ibora, q so‘rov, G gloss nomzodlari to‘plami, e_q va e_g so‘rov va gloss vektorlaridir. O‘xshashlik belgilangan chegaraga yetganda eng yuqori baholangan gloss qabul qilinadi. Aks holda so‘zni harflar bilan ifodalash uchun daktil ketma-ketlik tuziladi. Glosslar keyingi bosqichda qo‘l, tana va yuz harakatlarini hosil qilish uchun uzatiladi. Chegaraning aniq qiymati qo‘lyozma parchasida berilmagan.

Quyidagi 6–8-jadvallarda [6] manbada berilgan gloss tanlash natijalari keltirilgan. Ular mazkur ishda o‘tkazilgan 42 ta gap bo‘yicha sinonim tanlash sinovidan alohida ko‘rib chiqildi.

**6-jadval. Qo‘lyozmaning 4.2-jadvali bo‘yicha gloss hosil qilish natijalari**

| BERT MLMga qo‘shilgan amallar | BLEU | ROUGE-L | Aniqlik | METEOR |
|---|---|---|---|---|
| Qo‘shimcha ishlovsiz | 0,64 | 0,68 | 0,83 | 0,60 |
| N-gramli tokenlash | 0,71 | 0,74 | 0,86 | 0,67 |
| N-gramli tokenlash va lemmalash | 0,78 | 0,81 | 0,89 | 0,74 |

Manbada BLEU 0,14, ROUGE-L 0,13, METEOR 0,14 birlikka ortgan. Bu mezonlar chiqish ketma-ketligini etalon bilan turli jihatlardan solishtiradi. Lug‘atdagi alohida sinonim tanlovini o‘lchaganda gapning o‘zgarmagan qismi matn o‘xshashligiga katta hissa qo‘shishi mumkin. Shu bois asosiy tajribada aynan almashtirilgan so‘z baholandi.

**7-jadval. Qo‘lyozmaning 4.3-jadvali bo‘yicha etalon glossni topish natijalari**

| BERT MLM va qo‘shimcha amallar | Top-1 | Top-3 | Top-5 | Semantik yaqinlik |
|---|---|---|---|---|
| BERT MLM | 0,82 | 0,87 | 0,90 | 0,74 |
| + n-gram | 0,85 | 0,90 | 0,93 | 0,78 |
| + n-gram va lemma | 0,89 | 0,94 | 0,96 | 0,82 |
| + n-gram, lemma va SBERT | 0,92 | 0,97 | 0,99 | 0,86 |

N-gram va lemma mavjud holatga SBERT qo‘shilganda manbada Top-1, Top-3 va Top-5 qiymatlari har biri 3 foiz punktiga oshgan. Semantik yaqinlik 0,82 dan 0,86 ga ko‘tarilgan. Top-5 o‘sishi uchun dastlabki beshtalikdan tashqaridagi variant ham yakuniy ro‘yxatga kira olishi kerak. Manba kengaytirilgan to‘plamdan beshta glossni qayta tanlashni tasvirlaydi. Faqat beshta o‘zgarmas nomzodning o‘zaro o‘rnini almashtirish Top-5 ni oshira olmaydi.

Gloss tanlashdagi 92% natija etalon imo-ishora birligini topish vazifasiga tegishli. Digitaluz’dagi 72,2% natija yozma gapda maqbul sinonim tanlashni o‘lchaydi. Savollar, ma’lumotlar va baholash birliklari boshqa bo‘lgani uchun bu ikki foiz orasidagi farqni modelning yaxshilanishi deb talqin qilib bo‘lmaydi.

![4-rasm. Manba [6], 4.2-rasm. Chapda so‘zni tiklash xatosi, o‘ngda bashorat aniqligi.](figures/training.png)

Qo‘lyozmaning 4.2-rasmida o‘qitish boshida tokenni tiklash xatosi tez pasayishi, keyinchalik o‘zgarishlar kichrayishi ko‘rinadi. Undagi bashorat aniqligi bilan gloss tanlash mezonlari boshqa vazifalarni o‘lchaydi. Manbaning A.7 va A.8 ilovalari hamda individual bashoratlari mavjud bo‘lmagani sababli 6–8-jadvallar mustaqil qayta tekshirilmadi.

**8-jadval. Qo‘lyozmaning 4.3-rasmida jamlangan natijalar**

| Ko‘rsatkich | BERT MLM | Kengaytirilgan tizim | Farq |
|---|---|---|---|
| Yo‘qotish | 1,00 | 0,90 | −0,10 |
| Aniqlik | 0,83 | 0,89 | +0,06 |
| BLEU | 0,64 | 0,78 | +0,14 |
| ROUGE-L | 0,68 | 0,81 | +0,13 |
| METEOR | 0,60 | 0,74 | +0,14 |
| Top-1 | 0,82 | 0,92 | +0,10 |
| Top-5 | 0,90 | 0,99 | +0,09 |
| Semantik yaqinlik | 0,74 | 0,86 | +0,12 |
| Gloss tanlash vaqti, s | 0,92 | 0,23 | −0,69 |

Manbada tanlash vaqti 75% qisqargan (0,92 / 0,23 = 4). Qurilma, indeks hajmi, takrorlar soni va vaqtni o‘lchash chegaralari berilmagani uchun bu nisbatni boshqa tizimga ko‘chirish mumkin emas. 8-jadval bir nechta o‘zgarishlarni umumlashtiradi. SBERTning alohida hissasini ko‘rish uchun 7-jadvalning oxirgi ikki satrini solishtirish lozim.

### Natijalarni tahlil qilish.

**Morfologik moslik.** “Ko‘makdan” uchun tizim “ko‘mak” asosini va chiqish kelishigini aniqlab, “yordamdan” shaklini tiklashi mumkin. Bu taklifni tekshirish uchun BERT MLM o‘zgarmagan holda uchta variant solishtiriladi. Birinchisi aynan yozilgan shaklni, ikkinchisi lemmani, uchinchisi qo‘shimchasi qayta tiklangan nomzodni baholaydi. Shakl to‘g‘riligi va ma’no mosligini alohida belgilash kerak.

**O‘qitish vazifasi.** BERT MLM asl tokenni tiklashga o‘rgatiladi. Sinonim tanlashda esa asl token ro‘yxatdan chiqariladi. Keyingi bosqichda bitta kontekst uchun ma’qul tahrir bilan chalg‘ituvchi tahrirni juftlab, BERT MLMning kontekstual bahosini saqlagan holda maqbul variantga yuqoriroq ball berish o‘rgatilishi mumkin. Misollar joriy sinovdan tashqarida yig‘ilishi zarur.

**Mustaqil baholash.** Ma’lumotlarni nishon so‘z, matn manbasi va yaqin takrorlar bo‘yicha ajratish kerak. Kamida ikki baholovchi model nomini ko‘rmasdan ma’no saqlanishi, tabiiylik va grammatik moslikni belgilashi taklif qilinadi. Kelishuv darajasi, kelishmovchiliklarni hal qilish tartibi va turli tasodifiy boshlang‘ich qiymatlardagi natijalar berilishi kerak. Joriy tajribada bunday tekshiruvlar o‘tkazilmadi.

[Loyiha kodi va dastlabki natijalar](https://github.com/Dilsamtuit/Bert-MLM-sinonim) hamda [Digitaluz korpusi](https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus) tajribaning asosiy manbalaridir. Qo‘shimcha tahlil mahalliy sinonimlar lug‘ati, TSV yorliqlari va saqlangan model natijalariga asoslandi. To‘liq takrorlash uchun mahalliy ma’lumot va model og‘irliklari kerak.

Barcha o‘qitish bosqichlarida bitta tasodifiy boshlang‘ich qiymat ishlatildi. Tokenizator yuklanganda kutubxona muntazam ifoda bo‘yicha ogohlantirish berdi. Uning ta’siri alohida tekshirilmadi. Qayta yuklangan modellar uchun 42 ta gapdagi jamlangan Top-1 va MRR avval saqlangan qiymatlarga mos keldi.

## III. XULOSA

O‘zbek tilidagi gapda belgilangan so‘zni ma’nodoshiga almashtirish uchun lug‘atdan muqobillarni ajratish, ularni gapga qo‘yish hamda BERT MLM yordamida kontekstga mosligini hisoblash ketma-ketligi ishlab chiqildi. Ushbu usulda gapning qolgan qismi va almashtiriladigan so‘zning o‘rni saqlanadi.

Digitaluz matnlarida 200 qadam qo‘shimcha o‘qitish natijasida 18 ta gapdan 13 tasida birinchi taklif etalonga mos keldi. Dastlab bu ko‘rsatkich 11 tani tashkil etgan edi. “Katta bahs” va “katta qiziqish” birikmalarida “bahaybat” o‘rniga “ulkan” so‘zi tanlandi. “Katta farq” birikmasida “ulkan” ikkinchi o‘ringa ko‘tarilgan bo‘lsa ham, birinchi o‘rinda “yirik” qoldi.

Lug‘atdagi dastlabki tartib 18 ta gapning 15 tasida maqbul javob berdi. Sun’iy tuzilgan 24 ta gapda BERT MLMning 16 ta javobi to‘g‘ri bo‘ldi. Shuning uchun hozirgi sinov natijalari asosida tahrirchiga birinchi taklif bilan birga keyingi muqobillarni ham ko‘rsatish maqsadga muvofiq. Usulni yanada takomillashtirish uchun bir so‘z turli ma’nolarda qo‘llanilgan gap juftlarida har ikkala tanlovning to‘g‘riligini alohida tekshirish lozim.

## FOYDALANILGAN ADABIYOTLAR

[1] McCarthy, D., & Navigli, R. (2007). SemEval-2007 Task 10: English Lexical Substitution Task. SemEval, 48–53. [Manba](https://aclanthology.org/S07-1009/)

[2] Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL-HLT, 4171–4186. [Manba](https://doi.org/10.18653/v1/N19-1423)

[3] Zhou, W., Ge, T., Xu, K., Wei, F., & Zhou, M. (2019). BERT-based Lexical Substitution. ACL, 3368–3373. [Manba](https://doi.org/10.18653/v1/P19-1328)

[4] Salazar, J., Liang, D., Nguyen, T. Q., & Kirchhoff, K. (2020). Masked Language Model Scoring. ACL, 2699–2712. [Manba](https://doi.org/10.18653/v1/2020.acl-main.240)

[5] Digitaluz. Uzbek Language Corpus. Hugging Face Datasets. [Manba](https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus)

[6] Matndan imo-ishora tilidagi jumlalarni hosil qilish yondashuvini ishlab chiqish. §3.2 va tajriba natijalaridan parcha. Taqdim etilgan qo‘lyozma. Muallif va yil parchada ko‘rsatilmagan.

[7] Dilsamtuit. Bert-MLM-sinonim. Kod va baholash natijalari. [Manba](https://github.com/Dilsamtuit/Bert-MLM-sinonim)

[8] Wilson, E. B. (1927). Probable Inference, the Law of Succession, and Statistical Inference. Journal of the American Statistical Association, 22(158), 209–212. [Manba](https://doi.org/10.1080/01621459.1927.10502953)

[9] Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP, 3982–3992. [Manba](https://doi.org/10.18653/v1/D19-1410)

[10] Conneau, A., et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. ACL, 8440–8451. [Manba](https://doi.org/10.18653/v1/2020.acl-main.747)

[11] Uzokova, M., & Abjalova, M. [Software Features and Linguistic Features of Uzbek Synonymizer](https://api.alishernavoicorpus.uz/media/works/2024/08/04/UBMK-2022_Kitap._Sinonimayzer.pdf#page=3). UBMK, 178–181.

[12] Agostini, A., et al. (2021). [UZWORDNET: A Lexical-Semantic Database for the Uzbek Language](https://aclanthology.org/2021.gwc-1.2/). Global Wordnet Conference.

[13] Salaev, U., Kuriyozov, E., & Gómez-Rodríguez, C. (2022). [SimRelUz](https://aclanthology.org/2022.sigul-1.26/). SIGUL.

[14] Mansurov, B., & Mansurov, A. (2021). [UzBERT: pretraining a BERT model for Uzbek](https://arxiv.org/abs/2108.09814). arXiv.

[15] Arefyev, N., et al. (2020). [Always Keep your Target in Mind](https://aclanthology.org/2020.coling-main.107/). COLING.

[16] Lee, M., et al. (2021). [Swords: A Benchmark for Lexical Substitution with Improved Data Coverage and Quality](https://aclanthology.org/2021.naacl-main.345/). NAACL.

[17] Liu, H., & Henao, R. (2025). [Learning to Substitute Words with Model-based Score Ranking](https://aclanthology.org/2025.naacl-long.576/). NAACL.

[18] Jurayev D.B., Ochilov M.M., Abdullayeva M.I. Nutqni imo-ishora tiliga tarjima qilish tizimlarida matnlarga ishlov berish. TATU Xabarlari, 2023, № 4 (68), 102–118-b.

# O‘ZBEK TILIDAGI MATNLARDA SO‘ZLARNI BERT MLM ASOSIDA KONTEKSTGA MOS SINONIMLAR BILAN ALMASHTIRISH

# ЗАМЕНА СЛОВ В УЗБЕКСКИХ ТЕКСТАХ КОНТЕКСТУАЛЬНО ПОДХОДЯЩИМИ СИНОНИМАМИ НА ОСНОВЕ BERT MLM

# CONTEXTUAL SYNONYM SUBSTITUTION IN UZBEK TEXTS USING BERT MLM
