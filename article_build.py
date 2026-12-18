from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import json
from pathlib import Path
d=Document()
s=d.sections[0]
s.page_width=Cm(21);s.page_height=Cm(29.7)
s.left_margin=s.right_margin=Cm(2.3)
s.top_margin=s.bottom_margin=Cm(2.2)
n=d.styles['Normal']
n.font.name='Times New Roman';n.font.size=Pt(12)
n.paragraph_format.space_after=Pt(7)
n.paragraph_format.line_spacing=1.15
def label(p,t):
 r=p.add_run(t);r.bold=True;r.font.size=Pt(10);r.font.color.rgb=RGBColor.from_string('146963')
label(s.header.paragraphs[0],'KOMPYUTER LINGVISTIKASI     /     O‘ZBEK TILI                                      NLP')
f=s.footer.paragraphs[0];f.alignment=2
label(f,'Digitaluz    /    mBERT va SBERT       •       ')
x=OxmlElement('w:fldSimple');x.set(qn('w:instr'),'PAGE');f._p.append(x)
def p(t):
 for line in t.splitlines():d.add_paragraph(line).alignment=3
def h(t):d.add_heading(t,2)
def page(t):
 d.add_page_break();d.add_heading(t,1)
def table(t):
 rows=t.splitlines()
 a=d.add_table(rows=0,cols=len(rows[0].split('|')))
 a.style='Table Grid'
 for i,line in enumerate(rows):
  for c,v in zip(a.add_row().cells,line.split('|')):
   shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'164B60' if not i else ('E5F3F1' if i%2 else 'F7FAFC'));c._tc.get_or_add_tcPr().append(shade)
   b=c.paragraphs[0];b.paragraph_format.space_before=Pt(3);b.paragraph_format.space_after=Pt(3)
   r=b.add_run(v);r.font.size=Pt(10.5);r.bold=not i
   if not i:r.font.color.rgb=RGBColor.from_string('FFFFFF')
d.add_heading('O‘zbekcha gaplarda kontekstga mos sinonim tanlash',0)
h('Imo-ishora tarjimasiga tayyorgarlik uchun mBERT va SBERT usullarining qiyosiy tahlili')
h('Annotatsiya')
p("""O‘zbekcha matnda bir so‘zning turli ma’nolari uchun bir xil sinonimni qo‘llash gapning tabiiyligini buzishi mumkin. Ushbu tadqiqotda lug‘atdagi nomzodlarni saralash uchun ikki signal tekshirildi. Birinchisi so‘zning kontekstda kelish ehtimolini, ikkinchisi almashtirishdan keyin gap ma’nosining asl gapga yaqinligini baholaydi. Digitaluz korpusidagi 3 200 hujjat parchasida ko‘p tilli BERT modeli qo‘shimcha o‘qitildi. Korpusdan olingan 18 gapda birinchi taklifning aniqligi 61,1 foizdan 72,2 foizga ko‘tarildi. SBERT bilan saralash 77,8 foiz, lug‘at tartibi esa 83,3 foiz aniqlik berdi. Sun’iy tuzilgan 24 gapda uchala neyron yondashuv 66,7 foiz natija ko‘rsatdi. Xatolar tahlili mBERT yaxshilanishi bitta leksemaning ikki qo‘llanishiga to‘g‘ri kelganini ko‘rsatdi. Natijalar yozma tahrir bosqichiga tegishli. Imo-ishora tarjimasining sifati alohida baholanishi lozim.""")
p('Kalit so‘zlar — leksik almashtirish, o‘zbek tili, niqoblangan til modeli, mBERT, SBERT, semantik o‘xshashlik, imo-ishora tili.')
h('1. Kirish')
p("""“Katta bahs” va “katta bino” birikmalarida sifat turli belgilarga ishora qiladi. Birinchi holda bahsning ko‘lami, ikkinchisida jismning o‘lchami muhim. “Bahaybat” so‘zini har ikkala o‘rinda qo‘llash mumkin degan qaror faqat lug‘atdagi yaqinlikka tayansa, matn tahririda xato yuzaga keladi.
Yozma gapni imo-ishora tarjimasiga tayyorlashda ham shu muammo uchraydi. Masalan, “Menga ko‘mak bera olasizmi?” gapida “yordam” variantini taklif qilish mumkin. So‘roq shakli va iltimos ohangini saqlash esa keyingi bosqich uchun zarur. Imo-ishora tillari o‘z grammatik tizimiga ega [1]. Shu sababli tadqiqot chegarasi yozma gapdagi bitta nishon so‘z bilan belgilandi.""")
page('2. Materiallar va usullar')
h('2.1. Tadqiqot savollari va tanlanma')
p("""Birinchi savol o‘zbekcha matnda qo‘shimcha o‘qitish tayyor mBERT modelining birinchi tanlovini yaxshilaydimi, degan masalaga qaratildi. Ikkinchi savol asl va tahrirlangan gap vektorlarini solishtirish so‘z darajasidagi bahoga qanday ta’sir qilishini tekshiradi. Har bir tajribada nomzodlar bir xil lug‘atdan olindi.
Digitaluz korpusining [2] mahalliy nusxasidagi 17 ta Parquet faylining har biridan dastlabki 512 tagacha yozuv ko‘rib chiqildi. Matn Unicode NFKC shakliga keltirildi. Harflar kichraytirildi, apostrof va bo‘shliqlar birxillashtirildi. Uzunligi 100 belgidan kam matnlar, to‘liq takrorlar, zaxiradagi hujjatlar hamda test gapini aynan saqlagan matnlar chiqarildi. Qolgan hujjatlar boshidan 500 tagacha belgi olinib, parchalar aralashtirildi. Tasodifiy tanlash urug‘i 42 ga tenglashtirildi.""")
table("""Tanlanma|Hajm|Vazifa
Digitaluz parchalari|3 200|MLM o‘qitish
Digitaluz gaplari|18|Tabiiy kontekst sinovi
Sun’iy gaplar|24|Nazorat misollari""")
p("""Test yozuvi gap, nishon so‘z va maqbul javoblar ro‘yxatidan iborat. Bir nechta javobga ruxsat etildi. Masalan, “inson” uchun “odam” va “kishi” maqbul deb belgilangan o‘rinda ularning almashishi aniqlikka ta’sir qilmaydi. Moslik birinchi uchragan nishon so‘zda o‘lchandi.""")
h('2.2. mBERT modelini moslashtirish')
p("""Boshlang‘ich model sifatida google-bert/bert-base-multilingual-cased [3] tanlandi. Har bir paketga 16 ta parcha kiritildi. Ketma-ketlik 96 token bilan cheklandi. Identifikatori 103 dan katta tokenlarning har biri 0,15 ehtimol bilan niqoblandi. Model asl tokenlarni tiklash uchun kesishma entropiya yo‘qotishini kamaytirdi. Bu vazifa uchun sinonim yorliqlari ishlatilmadi.
NVIDIA GeForce RTX 3090 qurilmasida 200 qadam bajarildi. Enkoderning oxirgi to‘rtta qatlami va MLM boshining transformatsiya qismi yangilandi. Qolgan parametrlar o‘zgartirilmadi. AdamW optimizatorining o‘rganish tezligi 0,00002, gradient normasining chegarasi 1 bo‘ldi. Hisoblashda bfloat16 aralash aniqlik ishlatildi.""")
page('2.3. Nomzodlarni saralash va baholash')
h('Lug‘at va bigram')
p("""Eng sodda usul lug‘atdagi dastlabki tartibni saqlaydi. Bigram esa nomzodning chap va o‘ng qo‘shnilari bilan yonma-yon kelishiga tayanadi. Loyihaning avvalgi tajribasida bigram uchun 2 000 hujjat ishlatilgan [6]. Bu usullar qo‘shimcha o‘qitish xarajatini baholash uchun solishtirish nuqtasi vazifasini bajaradi.""")
h('Niqoblangan tokenlar bahosi')
p("""Har bir nomzod gapga qo‘yilib, unga tegishli tokenlar navbatma-navbat niqoblandi. Qolgan tokenlar ko‘rinib turadi. Model har bir yashirilgan tokenning logarifmik ehtimolini hisoblaydi. Nomzodning m ta tokeni uchun o‘rtacha ball quyidagicha ifodalanadi [3].""")
d.add_paragraph('Sₘ(w) = (1/m) ∑ᵢ log P(tᵢ | x ning i-tokeni niqoblangan shakli)').alignment=1
p("""O‘rtacha qiymat uzun so‘zlarning ko‘p manfiy had yig‘ishi bilan bog‘liq ta’sirni yumshatadi. Shu bilan birga, so‘zning ko‘rinib qolgan qismlari niqoblangan bo‘lakni topishni osonlashtirishi mumkin. Yuqori ball sinonimlikni o‘zi kafolatlamaydi.""")
h('SBERT va ikki reytingni birlashtirish')
p("""SBERT yondashuvida [4] paraphrase-multilingual-MiniLM-L12-v2 modeli [5] ishlatildi. Asl gap va har bir tahrirlangan gap alohida kodlandi. 128 tokengacha bo‘lgan kirishda to‘ldiruvchi pozitsiyalar chiqarilib, qolgan vektorlar o‘rtachasi olindi. Asl gap vektori u va tahrirlangan gap vektori v o‘rtasidagi kosinus o‘xshashligi hisoblandi.""")
d.add_paragraph('Sₛ(w) = (u · v) / (‖u‖ ‖v‖)').alignment=1
p("""Gibrid tajribada har bir nomzodning mBERT va SBERT ro‘yxatlaridagi o‘rinlari qo‘shildi. Yig‘indisi kichik variant ustun qo‘yildi. Tenglikda mBERT tartibi saqlandi. Bu qoida natijani talqin qilishda muhim, chunki ikki nomzod bo‘yicha modellar kelishmasa, ikkala yig‘indi ham 3 ga teng bo‘ladi.""")
h('Baholash mezonlari')
p("""Top-1 birinchi javobi maqbul bo‘lgan gaplar ulushini, Top-3 dastlabki uchlikda maqbul javob mavjudligini bildiradi. MRR hisobida birinchi maqbul javobning r o‘rni uchun 1/r olinadi. Javob topilmasa, hissa nolga teng. Ko‘pi bilan to‘rtta nomzod bo‘lgani sababli Top-5 va Top-10 saralash sifatini ajratmaydi.""")
page('3. Natijalar')
h('3.1. O‘qitish va saralash usullarini solishtirish')
p("""Birinchi sinovdan keyin uchinchi signal sifatida lug‘atdagi o‘rin qo‘shildi. Uch o‘rin teng vaznda jamlandi. Tenglikda mBERT ustun qo‘yildi. Ikkinchi bosqichda har bir faylning keyingi 512 yozuvidan yana 3 200 parcha tanlanib, birinchi model 0,00001 tezlikda 200 qadam davomida qayta o‘qitildi. Bosqichlar orasida takrorlar bo‘lishi mumkin. Quyidagi jadvallarda dastlabki ikki satr avvalgi loyiha hisobotidan [6], qolganlari joriy tajribadan olindi.""")
sb=json.loads(Path('sbert_results.json').read_text())
for i,key in enumerate(['digitaluz','test']):
 h(['1-jadval. Digitaluz korpusidan 18 gap','2-jadval. Sun’iy tuzilgan 24 gap'][i])
 rows=['Usul|To‘g‘ri|Top-1, %|Top-3, %|MRR']
 rows+=['Lug‘at|15|83,3|100|0,917','Bigram|11|61,1|100|0,787'] if not i else ['Lug‘at|15|62,5|95,8|0,778','Bigram|15|62,5|95,8|0,771']
 def add(name,n,a,b,c):
  rows.append(f'{name}|{round(n*a)}|{a*100:.1f}|{b*100:.1f}|{c:.3f}'.replace('.',','))
 def model(name,file,stage):
  r=json.loads(Path(file+'_results.json').read_text())[stage][key]
  add(name,r['n'],r['top1'],r['top3'],r['mrr'])
 def rank(name,r):
  n=len(r)
  add(name,n,r.count(1)/n,sum(0<x<=3 for x in r)/n,sum(1/x for x in r if x)/n)
 model('mBERT','mlm','before')
 model('MLM 1','mlm','after')
 rank('SBERT',sb[key]['sbert'])
 rank('MLM 1 + SBERT',sb[key]['hybrid'])
 rank('Uchlik 1',json.loads(Path('ensemble_results.json').read_text())[key])
 model('MLM 2','round2','after')
 rank('Uchlik 2',json.loads(Path('ensemble2_results.json').read_text())[key])
 table('\n'.join(rows))
p("""MLM 1 va MLM 2 mos ravishda birinchi va ikkinchi o‘qitish bosqichini bildiradi. Uchlik shu bosqichdagi mBERT, SBERT va lug‘at tartibini birlashtiradi. Har bir satrda ayni test gaplari ishlatildi. Takroriy baholashlar mustaqil kuzatuvlar sonini oshirmaydi.""")
page('4. Muhokama')
h('4.1. Yaxshilanish qayerda yuz berdi?')
p("""Digitaluz sinovida birinchi o‘qitishdan so‘ng mBERT beshta gapda birinchi taklifini almashtirdi. Ulardan ikkitasida avvalgi xato tuzaldi. Yana ikkitasida ikkala javob ham maqbul edi. Bitta gapda esa yangi variant ham yorliqqa mos kelmadi. Quyidagi jadvalda matnlar qisqartirib berilgan.""")
table("""Birikma|Dastlab|MLM 1|Natija
katta bahs|bahaybat|ulkan|Tuzaldi
katta qiziqish|bahaybat|ulkan|Tuzaldi
uchta inson|odam|kishi|Ikkisi maqbul
boshlanishidan oldin|avval|ilgari|Ikkisi maqbul
katta farq|bahaybat|yirik|Yorliqqa mos emas""")
p("""“Katta farq” uchun testda faqat “ulkan” qabul qilingan. “Yirik” so‘zining bahosi ko‘tarilgani modelning jismoniy o‘lchamga xos “bahaybat” variantidan uzoqlashganini ko‘rsatadi. Lekin bu o‘zgarish belgilangan mezonda ball bermaydi. Natijani sharhlashda tilga xos maqbullik bilan oldindan qayd etilgan javobga moslikni farqlash zarur.""")
h('4.2. SBERT nimani o‘zgartirdi?')
p("""Digitaluz’da SBERT birinchi bosqich mBERT xato qilgan uchta gapni to‘g‘ri saraladi. Ayni vaqtda mBERT to‘g‘ri topgan ikkita gapda xatoga yo‘l qo‘ydi. Sof farq bitta gap bo‘ldi. Sun’iy testda esa to‘rtta xato tuzaldi va to‘rtta yangi xato paydo bo‘ldi. Bir xil umumiy aniqlik ostida turli qarorlar yashiringan.
Ikki reyting qo‘shilganda har ikkala sinovda ham birinchi maqbul javobning o‘rni mBERT bilan bir xil qoldi. Lug‘at tartibi uchinchi ovoz sifatida qo‘shilgach, birinchi bosqichda Digitaluz’dagi 13 ta to‘g‘ri javob 16 taga yetdi. Bu lug‘atning o‘zidan bitta ortiq. Sun’iy testda xuddi shu usul 16 ta to‘g‘ri javob berdi. Bunday farq lug‘at tartibining foydasi tanlangan gaplarga bog‘liq bo‘lishi mumkinligini ko‘rsatadi.""")
page('4.3. Natijalarning ishonchliligi')
p("""Digitaluz sinovida bitta gap 5,56 foiz punktiga teng. Uchlik usuli bilan boshlang‘ich mBERT orasidagi 27,8 punktlik farq beshta qo‘shimcha to‘g‘ri javobdan iborat. Quyida har bir ulush uchun Wilson usulida hisoblangan 95 foizlik ishonch oraliqlari keltirilgan [7]. Hisobda z = 1,96 olindi.""")
from math import sqrt, comb
def wilson(k,n):
 z=1.96
 c=(k+z*z/2)/(n+z*z)
 w=z*sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
 return f'{100*(c-w):.1f}–{100*(c+w):.1f}'.replace('.',',')
table('Usul|To‘g‘ri|Top-1, %|95% oraliq, %\n'+'\n'.join(f'{name}|{k}/{n}|'+str(round(100*k/n,1)).replace('.',',')+'|'+wilson(k,n) for name,k,n in [('mBERT',11,18),('MLM 1',13,18),('SBERT',14,18),('Lug‘at',15,18),('Uchlik 1',16,18),('Uchlik 1',16,24)]))
p("""Juftlangan kuzatuvlar uchun McNemar testining ikki tomonlama aniq shakli qo‘llandi. Birinchi MLM bosqichidan keyin ikki xato tuzaldi va avvalgi to‘g‘ri javoblardan hech biri yo‘qolmadi. Nol gipotezada ikki kelishmovchilikning bir yo‘nalishga tushish ehtimoli ikki tomon uchun jami 0,50. MLM 1 bilan uchlik orasida uchta tuzalish va nol yo‘qotish kuzatildi (p = 0,25). Bu taqqoslashlar 0,05 darajada statistik ustunlikni tasdiqlamaydi.
Bir leksema bir nechta gapda takrorlangan. Shu bois mustaqil kuzatuv faraziga tayangan oraliqlar taxminiydir. Baholash to‘plami ko‘rilgach uchlik usuli tanlandi. Natijada ayni misollarga moslashish xavfi bor. Barcha p qiymatlari izlanish xarakterida, ko‘p martalik taqqoslashga tuzatish kiritilmadi.""")
h('4.4. Ikkinchi o‘qitish bosqichining ta’siri')
p("""Keyingi 200 qadamdan so‘ng mustaqil MLM va uchlikning Top-1 hamda MRR qiymatlari har ikki to‘plamda saqlandi. Ayrim paketlardagi yo‘qotishning pasayishi sinonim tanlash yaxshilanganini bildirmaydi. MLM asl tokenni tiklashga o‘rgatiladi. Amaliy vazifada esa ayni token o‘rniga boshqa maqbul ifoda topish talab etiladi. Ushbu tajribada ikkinchi bosqich xarajati o‘lchangan natijaga qo‘shimcha foyda bermadi.""")
page('4.5. Modelni takomillashtirish yo‘llari')
h('Nomzodlarni topish va tartiblashni ajratish')
p("""Sun’iy sinovda bir gap uchun javob olinmadi. Mavjud nomzodlar bilan ushbu to‘plamdagi yuqori chegara 23/24 ga teng. Keyingi tajribada avval lug‘at qamrovi va maqbul nomzod mavjudligi, so‘ng shunday nomzod bor gaplardagi Top-1 alohida hisoblanishi kerak. Bu usul qaysi xatoni lug‘atni kengaytirish, qaysi birini saralash orqali tuzatish mumkinligini ajratadi.
O‘zbekcha qo‘shimchalarni qayta tiklash uchun “yordamdan” kabi so‘zlarda asos va kelishikni ajratish, mos asosni tanlash va “ko‘makdan” shaklini hosil qilish mumkin. Yangi shaklni gapga qaytarishda egalik, ko‘plik va kelishik saqlanishi tekshiriladi. Bunday sinov uchun bir xil asosning turli shakllari alohida guruh sifatida belgilanishi lozim.""")
h('Kontekstga mos va chalg‘ituvchi juftliklar')
p("""Keyingi o‘qitish uchun bir gapning ikkita tahriri tayyorlanadi. Masalan, “katta qiziqish” uchun maqbul “ulkan qiziqish” va chalg‘ituvchi “bahaybat qiziqish” juftligi beriladi. Modelga maqbul tahrir ballini oshirish vazifasi qo‘yiladi. Yangi misollar joriy testdan tashqarida yig‘ilishi zarur. Bir manbadan olingan gaplar va bir xil nishon leksemalar o‘qitish hamda yakuniy sinov o‘rtasida ajratiladi.
SBERT uchun uzun gapda bitta so‘z o‘zgarganda umumiy vektor juda kam siljishi mumkin. Buni tekshirish uchun butun gap, nishon atrofidagi beshtadan so‘z va to‘liq gap bilan mahalliy kontekstning qo‘shma bahosi bir xil sharoitda taqqoslanadi. Vaznlar faqat validatsiya to‘plamida tanlanadi.""")
h('Inson bahosi va tarjimada qo‘llanish chegarasi')
p("""Kamida ikki mustaqil baholovchi har bir tahrirda ma’no, grammatik moslik va tabiiylikni alohida belgilashi taklif etiladi. Baholovchilar qaysi model taklif berganini ko‘rmasligi kerak. Kelishuv darajasi va bahsli javoblarni hal qilish tartibi e’lon qilinadi. Imo-ishora tili mutaxassislari hamda kar foydalanuvchilar ishtirokidagi alohida sinovda tahrir tarjima qilishni yengillashtirganmi va mazmun saqlanganmi, degan savollar tekshiriladi. Bu tajribalar joriy ishda bajarilmadi.""")
page('5. Xulosa')
p("""O‘zbekcha sinonim tanlashda uchta axborot manbai turlicha natija berdi. Digitaluz gaplarida mBERT modelini mahalliy matnga moslashtirish to‘g‘ri birinchi javoblar sonini 11 tadan 13 taga yetkazdi. Gaplar o‘xshashligi bo‘yicha saralash 14 ta, lug‘at tartibi 15 ta, uchala reyting yig‘indisi 16 ta to‘g‘ri javob berdi. Sun’iy misollarda uchlik va boshlang‘ich mBERT bir xil natija qayd etdi.
Amaliy prototipda birinchi bosqich modelini saqlash va uchlik takliflarini foydalanuvchiga tahrir uchun ko‘rsatish maqsadga muvofiq. Lug‘at usuli bilan farq kichik bo‘lgani sababli keyingi mustaqil sinovda hisoblash vaqti va inson tahririga ketgan vaqt ham o‘lchanishi kerak. Hozirgi dalillar keng ko‘lamli joriy etish haqida xulosa chiqarish uchun yetarli emas.""")
h('Ma’lumotlar va takrorlanuvchanlik')
p("""Korpus Digitaluz sahifasida ODC-By litsenziyasi bilan berilgan [2]. Tajriba kodi va jamlangan ko‘rsatkichlar loyiha repozitoriysida [6] saqlanadi. Lokal sinonimlar lug‘ati, TSV yorliqlari va model og‘irliklari repozitoriyga kiritilmagan. Shu sababli tashqi tadqiqotchi barcha natijalarni aynan takrorlashi uchun qo‘shimcha materiallar kerak. O‘qitish bitta tasodifiy urug‘ bilan o‘tkazildi. Tokenizatorni yuklashda muntazam ifoda bo‘yicha kutubxona ogohlantirishi kuzatildi. Uning natijalarga ta’siri alohida tekshirilmadi.""")
h('Foydalanilgan adabiyotlar')
for t in ['[1] United Nations. International Day of Sign Languages. https://www.un.org/observances/sign-languages-day','[2] Digitaluz. Uzbek Language Corpus. https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus','[3] Devlin J., Chang M.-W., Lee K., Toutanova K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL-HLT, 4171–4186. https://doi.org/10.18653/v1/N19-1423','[4] Reimers N., Gurevych I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP, 3982–3992. https://doi.org/10.18653/v1/D19-1410','[5] Sentence Transformers. https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2','[6] Bert-MLM-sinonim. https://github.com/Dilsamtuit/Bert-MLM-sinonim','[7] Wilson E. B. (1927). Probable Inference, the Law of Succession, and Statistical Inference. JASA, 22(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953']:
 r=d.add_paragraph().add_run(t);r.font.size=Pt(10)
d.save('Maqola_IMRAD.docx')
print(len(Document('Maqola_IMRAD.docx').tables))
page('Ilova A. XLM-RoBERTa bilan qo‘shimcha sinov')
p("""Dastlabki natijalardan so‘ng ikkinchi ko‘p tilli niqoblangan model sifatida xlm-roberta-base sinovga qo‘shildi. Uning parametrlari yangilanmadi. Nomzod tokenlar navbat bilan niqoblanib, mBERT uchun ishlatilgan o‘rtacha logarifmik ehtimol hisoblandi. Tokenizatorlar turlicha bo‘lgani uchun modellar orasida nomzodlarning tartibi solishtirildi.
To‘rtta ro‘yxat lug‘at, birinchi bosqich mBERT, SBERT va XLM-RoBERTa orqali hosil qilindi. Birinchi qoida har bir nomzodning to‘rtta teskari o‘rnini (1/r) jamlaydi. Ikkinchi qoida o‘rinlar yig‘indisini minimallashtiradi. Teskari o‘rinlar usulida birinchi va ikkinchi o‘rin farqi 0,5, ikkinchi va uchinchi o‘rin farqi esa taxminan 0,167 ga teng. Shu tariqa birinchi tanlovga ko‘proq vazn beriladi.""")
rows=['Test|Saralash|To‘g‘ri|Top-1, %|MRR']
for key,sets in json.loads(Path('xl_final_results.json').read_text()).items():
 for name,r in zip(['XLM-R','Teskari o‘rinlar','O‘rinlar jami'],sets):
  rows.append(('Digitaluz' if key=='digitaluz' else 'Sun’iy')+f'|{name}|{r.count(1)}/{len(r)}|{100*r.count(1)/len(r):.1f}|{sum(1/x for x in r if x)/len(r):.3f}'.replace('.',','))
table('\n'.join(rows))
h('Amaliy qaror')
p("""XLM-RoBERTa sun’iy gaplarda 17 ta to‘g‘ri javob bilan uchlikdan bitta ko‘p, Digitaluz’da 11 ta javob bilan beshta kam natija berdi. Har ikki to‘rtlik Digitaluz’da 14 ta javobni topdi. To‘rtinchi signal qo‘shilganda uchlikka nisbatan ikkita to‘g‘ri javob yo‘qoldi. Shu sababli Digitaluz uchun asosiy tavsiya o‘zgarmadi.
Har bir testda eng yaxshi usulni tanlab, 16 va 17 ni qo‘shish yagona tizimning xolis natijasini bermaydi. Bunday tanlov uchun yangi gapning qaysi turga kirishini oldindan aniqlaydigan qoida va mustaqil tekshiruv zarur. Ushbu qo‘shimcha sinov ham avvalgi 42 ta misolda bajarildi.""")
p('Model manbasi — https://huggingface.co/FacebookAI/xlm-roberta-base')
d.save('Maqola_IMRAD.docx')
assert len(Document('Maqola_IMRAD.docx').tables)==6
