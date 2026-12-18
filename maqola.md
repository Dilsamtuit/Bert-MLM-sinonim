# Kundalik o‘zbekcha gaplarni imo-ishora tiliga tarjima qilishga tayyorlashda kontekstual sinonim tanlash

## Annotatsiya

Kundalik suhbatda bir maqsad turli iboralar bilan ifodalanadi. Masalan, “Menga ko‘mak bera olasizmi?” va “Menga yordam bera olasizmi?” bir xil iltimosni bildiradi. Tarjima tizimida ikkinchi ifoda uchun tasdiqlangan ishora mavjud bo‘lsa, birinchi gapni unga moslashtirish foydali bo‘lishi mumkin. Ushbu maqolada shunday moslashtirishning birinchi bosqichi, ya’ni yozma gapda sinonim tanlash tekshirildi. Lug‘at tartibi, bigram modeli va ko‘p tilli BERT ikki kichik to‘plamda taqqoslandi. Digitaluz korpusidan tanlangan 18 gapda lug‘at tartibi 15 holatda, ikkala model esa 11 tadan holatda maqbul javobni birinchi o‘ringa qo‘ydi. Natijalar ishora tilidagi tarjima sifatini o‘lchamaydi.

**Kalit so‘zlar** — o‘zbek tili, imo-ishora tili, sinonim, leksik almashtirish, niqoblangan til modeli, mBERT.

## 1. Muammo

“Uning ko‘ngli tog‘dek ko‘tarildi” jumlasida “tog‘” so‘ziga sinonim izlash suhbatdoshga yordam bermaydi. Gap quvonch haqida. “U juda xursand bo‘ldi” mazmunni sodda ifodalaydi. Bunday o‘zgarish butun iborani tanishni talab qiladi. “Ko‘mak” va “yordam” misolida esa bitta so‘zni almashtirish yetarli bo‘lishi mumkin.

Imo-ishora tillari o‘z grammatik tuzilishiga ega tabiiy tillardir [1]. Shuning uchun yozma gapning soddalashtirilgan shakli tarjimon uchun oraliq taklif vazifasini bajaradi. Tadqiqot savoli quyidagicha. Gapdagi ma’noni saqlaydigan so‘zni tanlashda kontekstga asoslangan model lug‘atdagi birinchi variantdan qanchalik yaxshi ishlaydi?

## 2. Material va usul

Digitaluz korpusining [2] bir-biridan ajratilgan ikki qismi olindi. Birinchi qismdagi 2 000 hujjatdan yonma-yon so‘zlar chastotasi hisoblandi. Ikkinchi qismdagi 100 hujjatdan lug‘atga mos 18 ta gap tanlandi. Har bir gap uchun bir yoki bir nechta maqbul javobni maqola tayyorlash jarayonida belgiladik. Qo‘shimcha 24 ta gap sun’iy tuzildi. Mustaqil ekspertlar bu yorliqlarni tekshirmagan.

Lug‘at usuli sinonimlarni faylda berilgan tartibda qaytaradi. Bigram modeli nomzodning chap va o‘ng qo‘shnilari bilan uchrash chastotasidan foydalanadi. Kam uchraydigan birikmalarga ham ball berish uchun juftlik chastotasiga 0,1 qo‘shildi. Nomzodning umumiy chastotasi va 1 000 yig‘indisi normallashtirish uchun ishlatildi.

Ko‘p tilli BERT [3] oldindan o‘qitilgan holatda ishlatildi. Har bir nomzod gapga qo‘yildi. Nomzod bir necha token bo‘lagiga ajralsa, ular navbat bilan niqoblandi. Modelning asl bo‘lakka bergan log ehtimollari o‘rtachasi yakuniy ball sifatida olindi. Apostrofning turli yozilishlari hisoblashdan oldin birlashtirildi. BERT Digitaluz korpusida qayta o‘qitilmadi.

## 3. Natijalar

Top-k mezoni dastlabki k taklif orasida kamida bitta maqbul javob chiqqan gaplar ulushidir. MRR birinchi maqbul javob o‘rnining teskari qiymatini barcha gaplar bo‘yicha o‘rtachalaydi. Masalan, javob ikkinchi bo‘lsa, shu gap uchun 0,5 ball beriladi. Javob topilmasa, ball nolga teng.

| Digitaluz, 18 gap | Top‑1 | Top‑3 | Top‑5 | Top‑10 | MRR |
|---|---:|---:|---:|---:|---:|
| Lug‘at tartibi |83,3%|100%|100%|100%|0,917|
| Bigram |61,1%|100%|100%|100%|0,787|
| mBERT |61,1%|100%|100%|100%|0,787|

Har bir so‘zga ko‘pi bilan to‘rtta variant berilgan. Shuning uchun Top‑5 va Top‑10 bu tajribada saralash sifatini ajrata olmaydi. Ikkinchi tajribada asl so‘z chiqarilib, lug‘atdagi qolgan 114 so‘z taklif qilindi. Bigram Top‑10 bo‘yicha 4 ta, mBERT 2 ta gapda maqbul javobni topdi. Kontekstga grammatik jihatdan mos so‘z asl ma’noni o‘zgartirishi mumkin. Natijalar nomzodlarni oldindan ma’no bo‘yicha cheklash foydasini ko‘rsatadi.

Sun’iy tuzilgan 24 gapda mBERT birinchi taklif bilan 16 marta, lug‘at va bigram 15 martadan to‘g‘ri javob berdi. Bir gaplik farq barqaror ustunlik haqida xulosa qilish uchun yetarli emas. Digitaluz tanlovida bir gap natijani 5,6 foiz punktga o‘zgartiradi. Bundan tashqari, korpusdagi yozma matn kundalik yuzma-yuz suhbatni to‘liq aks ettirmaydi.

## 4. Kundalik suhbatda qo‘llash

Quyidagi misollar tarjimon ko‘rib chiqishi uchun tuzilgan yozma takliflardir. Ular dastur sinovidan o‘tgan ishora ketma-ketliklari emas.

| Asl gap | Oraliq jumla | Saqlanishi kerak bo‘lgan ma’no |
|---|---|---|
| Menga ko‘mak bera olasizmi? | Menga yordam bera olasizmi? | Iltimos va savol shakli |
| Men bundan bexabar edim. | Men buni bilmas edim. | O‘tgan zamon va inkor |
| U kelishga va’da bermadi. | Asl gap saqlanadi. | Va’da bermaslik kelmaslikni anglatmaydi |
| Boshim osmonga yetdi. | Men juda xursand bo‘ldim. | Quvonch darajasi va so‘zlovchi |

Hozirgi prototip bitta so‘zni almashtiradi. Jadvaldagi ibora va grammatik o‘zgarishlar keyingi bosqichga tegishli. Amaliy tizim avval ishora tilidan foydalanadigan mutaxassislar tasdiqlagan video lug‘atdan mos tushunchani izlashi kerak. Har bir yozuvda ma’no, qo‘llanish vaziyati, hududiy variant va videoga havola saqlanishi mumkin. Bir nechta talqin qolsa, foydalanuvchiga asl gap bilan birga variantlar ko‘rsatiladi.

## 5. Keyingi tadqiqot va xulosa

Keyingi sinovda transport, ta’lim va kundalik xizmatlar mavzularidan rozilik bilan yig‘ilgan suhbatlar kerak. Bir suhbat yoki so‘zlovchi o‘quv va test qismlariga bir vaqtda tushmasligi lozim. O‘zbek imo-ishora tilidan muntazam foydalanadigan kamida ikki mustaqil baholovchi videolarni ko‘rib, mazmun saqlanishi va tabiiylikni alohida baholashi mumkin. Tinglovchi o‘rnidagi ishtirokchi videodan nimani tushunganini o‘z so‘zlari bilan qayta bayon qilsa, inkor, vaqt va ishtirokchilar haqidagi xatolarni aniqlash osonlashadi.

Dastlabki natijalarga ko‘ra, kichik lug‘atda inson belgilagan tartibni saqlash va model takliflarini qo‘shimcha variant sifatida ko‘rsatish maqsadga muvofiq. To‘liq tarjima uchun yozma sinonimlardan tashqari ishora tilida tasdiqlangan ifodalar va foydalanuvchilar ishtirokidagi tushunarlilik sinovi zarur.

## Manbalar

1. [BMT. International Day of Sign Languages](https://www.un.org/observances/sign-languages-day).
2. [O‘zbekiston Respublikasi Raqamli texnologiyalar vazirligi. Uzbek Language Corpus, 2026](https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus).
3. [Google. BERT base multilingual cased](https://huggingface.co/google-bert/bert-base-multilingual-cased).
4. [Tajriba kodi va batafsil natijalar](README.md).
