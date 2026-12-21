"""Hindi and Marathi written in English letters, put back in Devanagari before the voice reads them.

Models often answer in roman Hinglish: "Haan bilkul, aapki awaaz clear aa rahi hai." A Hindi voice reads that with
an English rhythm, and the name speller has to guess which Latin words are names. The same line as "हाँ बिल्कुल,
आपकी आवाज़ clear आ रही है" sounds like a person on the phone: Hindi grammar in Devanagari, the English words people
really say kept in English letters.

Only a sentence that is clearly roman Hindi or Marathi changes, and only words in the lists below. An unknown Latin
word stays as it is: guessing its spelling would turn English ("verification") into nonsense, which is worse than an
English reading of a rare Hindi word.
"""

from __future__ import annotations

import re

from .fillers import _ENGLISH_FUNCTION_WORDS


def _table(pairs: str) -> dict[str, str]:
    out = {}
    for pair in pairs.split():
        roman, _, native = pair.partition("=")
        out[roman] = native.replace("_", " ")
    return out


# Everyday spoken Hindi, the way models spell it in English letters. "_" is a space in the Devanagari.
_HINDI = _table("""
main=मैं mai=मैं mein=में me=में mujhe=मुझे mujhko=मुझको mera=मेरा meri=मेरी mere=मेरे
hum=हम hamara=हमारा hamari=हमारी hamare=हमारे humara=हमारा humari=हमारी humare=हमारे humein=हमें hume=हमें
humko=हमको aap=आप aapka=आपका aapki=आपकी aapke=आपके aapko=आपको aapse=आपसे aapne=आपने apka=आपका apki=आपकी
apke=आपके apko=आपको apse=आपसे apne=अपने tum=तुम tumhara=तुम्हारा tumhari=तुम्हारी tumhe=तुम्हें tumhein=तुम्हें
woh=वो wo=वो vo=वो voh=वो yeh=ये ye=ये yah=यह yahi=यही wahi=वही ise=इसे isse=इससे iska=इसका iski=इसकी
iske=इसके isko=इसको uska=उसका uski=उसकी uske=उसके usko=उसको usse=उससे unka=उनका unki=उनकी unke=उनके
unko=उनको unse=उनसे inka=इनका inki=इनकी inke=इनके kisi=किसी koi=कोई kuch=कुछ kuchh=कुछ sab=सब sabhi=सभी
sabko=सबको apna=अपना apni=अपनी khud=ख़ुद
ka=का ki=की ke=के ko=को se=से par=पर pe=पे tak=तक liye=लिए lie=लिए wala=वाला wali=वाली wale=वाले
waala=वाला waali=वाली waale=वाले saath=साथ sath=साथ baad=बाद pehle=पहले pahle=पहले andar=अंदर bahar=बाहर
upar=ऊपर neeche=नीचे niche=नीचे paas=पास taraf=तरफ़ jaisa=जैसा jaise=जैसे jaisi=जैसी bina=बिना tarah=तरह
aur=और ya=या lekin=लेकिन magar=मगर kyunki=क्योंकि kyuki=क्योंकि kyonki=क्योंकि toh=तो to=तो bhi=भी hi=ही
na=ना nahi=नहीं nahin=नहीं nhi=नहीं mat=मत haan=हाँ han=हाँ haa=हाँ haanji=हाँजी hanji=हाँजी ji=जी jee=जी
accha=अच्छा achha=अच्छा acha=अच्छा achcha=अच्छा theek=ठीक thik=ठीक theek-thaak=ठीक-ठाक bilkul=बिल्कुल
zaroor=ज़रूर jaroor=ज़रूर zarur=ज़रूर jarur=ज़रूर sahi=सही galat=ग़लत bas=बस abhi=अभी kabhi=कभी phir=फिर
fir=फिर ab=अब jab=जब agar=अगर warna=वरना matlab=मतलब yani=यानी yaani=यानी shayad=शायद sirf=सिर्फ़
bahut=बहुत bohot=बहुत bohat=बहुत zyada=ज़्यादा jyada=ज़्यादा kam=कम thoda=थोड़ा thodi=थोड़ी thode=थोड़े
jaldi=जल्दी turant=तुरंत ekdum=एकदम aaj=आज kal=कल parso=परसों subah=सुबह shaam=शाम sham=शाम raat=रात
din=दिन dopahar=दोपहर hafte=हफ़्ते hafta=हफ़्ता mahine=महीने mahina=महीना saal=साल ghanta=घंटा ghante=घंटे
waqt=वक़्त samay=समय yahan=यहाँ yaha=यहाँ wahan=वहाँ waha=वहाँ kahan=कहाँ idhar=इधर udhar=उधर kidhar=किधर
kya=क्या kyu=क्यों kyun=क्यों kyon=क्यों kaise=कैसे kaisa=कैसा kaisi=कैसी kab=कब kaun=कौन kon=कौन
kitna=कितना kitni=कितनी kitne=कितने kaunsa=कौनसा konsa=कौनसा kaunsi=कौनसी konsi=कौनसी
hai=है hain=हैं hoon=हूँ hun=हूँ hu=हूँ ho=हो tha=था thi=थी hoga=होगा hogi=होगी honge=होंगे hoge=होगे
hona=होना hota=होता hoti=होती hote=होते hua=हुआ hui=हुई hue=हुए
kar=कर karo=करो karna=करना karni=करनी karne=करने karta=करता karti=करती karte=करते karenge=करेंगे
karega=करेगा karegi=करेगी karungi=करूँगी karunga=करूँगा karoon=करूँ karu=करूँ karke=करके kariye=करिए
kariyega=करिएगा karein=करें karen=करें kijiye=कीजिए kijiyega=कीजिएगा kiya=किया kiye=किए kia=किया
karwa=करवा karwana=करवाना karwaya=करवाया karwate=करवाते karwani=करवानी
de=दे dena=देना deta=देता deti=देती dete=देते denge=देंगे dega=देगा degi=देगी dungi=दूँगी dunga=दूँगा
diya=दिया di=दी diye=दिए dijiye=दीजिए dijie=दीजिए dein=दें
le=ले lena=लेना leta=लेता leti=लेती lete=लेते lenge=लेंगे lega=लेगा legi=लेगी lungi=लूँगी lunga=लूँगा
liya=लिया li=ली lijiye=लीजिए lein=लें
ja=जा jaa=जा jana=जाना jata=जाता jati=जाती jate=जाते jayega=जाएगा jaayega=जाएगा jaega=जाएगा
jayegi=जाएगी jaayegi=जाएगी jaegi=जाएगी jayenge=जाएँगे jaenge=जाएँगे jaiye=जाइए jaaiye=जाइए gaya=गया
gayi=गई gai=गई gaye=गए gye=गए gya=गया
aa=आ aana=आना aata=आता aati=आती aate=आते aayega=आएगा aaega=आएगा ayega=आएगा aayegi=आएगी aaegi=आएगी
ayegi=आएगी aayenge=आएँगे aaenge=आएँगे aaiye=आइए aaya=आया aayi=आई aai=आई aaye=आए aarahi=आ_रही
aaraha=आ_रहा aarahe=आ_रहे arahi=आ_रही araha=आ_रहा
raha=रहा rahi=रही rahe=रहे rahega=रहेगा rahegi=रहेगी rahenge=रहेंगे rehna=रहना rahna=रहना rahiye=रहिए
sakta=सकता sakti=सकती sakte=सकते sakenge=सकेंगे sakega=सकेगा sakegi=सकेगी
bata=बता batao=बताओ bataiye=बताइए batayiye=बताइए bataye=बताए bataen=बताएँ batana=बताना batata=बताता
batati=बताती batate=बताते bataya=बताया batayi=बताई bataunga=बताऊँगा bataungi=बताऊँगी batadunga=बता_दूँगा
batadungi=बता_दूँगी
bol=बोल bolo=बोलो boliye=बोलिए bola=बोला boli=बोली bole=बोले bolna=बोलना bolta=बोलता bolti=बोलती
bolte=बोलते suno=सुनो suniye=सुनिए suna=सुना sunai=सुनाई sunayi=सुनाई
dekh=देख dekho=देखो dekhiye=देखिए dekha=देखा dekhi=देखी dekhte=देखते dekhta=देखता dekhti=देखती
dekhna=देखना samajh=समझ samjha=समझा samjhi=समझी samjhe=समझे samajhta=समझता samajhti=समझती
mil=मिल mila=मिला mili=मिली mile=मिले milega=मिलेगा milegi=मिलेगी milenge=मिलेंगे milta=मिलता
milti=मिलती chahiye=चाहिए chahte=चाहते chahta=चाहता chahti=चाहती bhej=भेज bheja=भेजा bheji=भेजी
bheje=भेजे bhejenge=भेजेंगे bhejungi=भेजूँगी bhejunga=भेजूँगा bhejiye=भेजिए bhejte=भेजते bhejti=भेजती
ruk=रुक ruko=रुको rukiye=रुकिए chal=चल chalo=चलो chaliye=चलिए chalega=चलेगा chalegi=चलेगी chalta=चलता
pata=पता lagega=लगेगा lagegi=लगेगी lagta=लगता lagti=लगती laga=लगा lagi=लगी lage=लगे
pooch=पूछ puch=पूछ poochna=पूछना puchna=पूछना poocha=पूछा pucha=पूछा poochiye=पूछिए puchiye=पूछिए
baat=बात baatein=बातें kaam=काम cheez=चीज़ chiz=चीज़ jagah=जगह ghar=घर naam=नाम paise=पैसे paisa=पैसा
rupaye=रुपये rupay=रुपये dhanyavaad=धन्यवाद dhanyawad=धन्यवाद dhanyavad=धन्यवाद shukriya=शुक्रिया
maaf=माफ़ maafi=माफ़ी madad=मदद awaaz=आवाज़ awaz=आवाज़ aawaz=आवाज़ saaf=साफ़ jaankari=जानकारी
jankari=जानकारी sawaal=सवाल sawal=सवाल jawab=जवाब pareshani=परेशानी dikkat=दिक्कत takleef=तकलीफ़
zaroorat=ज़रूरत jarurat=ज़रूरत intezaar=इंतज़ार intezar=इंतज़ार swagat=स्वागत
ek=एक teen=तीन chaar=चार paanch=पाँच panch=पाँच chhe=छह saat=सात aath=आठ nau=नौ das=दस sau=सौ
hazaar=हज़ार hazar=हज़ार dedh=डेढ़ dhai=ढाई
bura=बुरा naya=नया nayi=नई naye=नए purana=पुराना purani=पुरानी bada=बड़ा badi=बड़ी bade=बड़े
chhota=छोटा chhoti=छोटी chhote=छोटे poora=पूरा pura=पूरा puri=पूरी poori=पूरी khali=ख़ाली alag=अलग
aasaan=आसान asaan=आसान mushkil=मुश्किल sasta=सस्ता mehnga=महँगा khush=ख़ुश pakka=पक्का
namaste=नमस्ते namaskar=नमस्कार sahab=साहब saab=साहब bhaiya=भैया didi=दीदी
kripya=कृपया kripaya=कृपया krupaya=कृपया
""")

# Spoken Marathi. Used for a sentence with a Marathi-only word ("aahe", "mala"), or in a Marathi call; Hindi spellings
# fill in the rest ("order", "ka" stay what they are).
_MARATHI = _table("""
aahe=आहे ahe=आहे aahet=आहेत ahet=आहेत nahi=नाही naahi=नाही nahiye=नाहीये kay=काय kaay=काय kasa=कसा
kashi=कशी kase=कसे kuthe=कुठे kadhi=कधी kiti=किती kon=कोण mala=मला tumhi=तुम्ही tumhala=तुम्हाला
tumcha=तुमचा tumchi=तुमची tumche=तुमचे tumchya=तुमच्या aamhi=आम्ही amhi=आम्ही aamcha=आमचा amcha=आमचा
aamchi=आमची amchi=आमची aamchya=आमच्या amchya=आमच्या mi=मी majha=माझा maza=माझा mazha=माझा majhi=माझी
mazi=माझी mazhi=माझी majhe=माझे maze=माझे ho=हो hoy=होय bara=बरं sanga=सांगा saanga=सांगा
sangto=सांगतो sangte=सांगते sangen=सांगेन sangu=सांगू karto=करतो karte=करते karu=करू kara=करा
karaa=करा kela=केला keli=केली kele=केले kelay=केलंय zala=झाला jhala=झाला zali=झाली jhali=झाली
zale=झाले jhale=झाले zalay=झालंय hoil=होईल yeil=येईल yeto=येतो yete=येते yeta=येता ya=या ja=जा
aata=आता ata=आता udya=उद्या kal=काल parva=परवा aaj=आज pan=पण ani=आणि aani=आणि mhanje=म्हणजे
thamba=थांबा bagha=बघा baghto=बघतो baghte=बघते baghu=बघू chalel=चालेल nakki=नक्की khup=खूप thoda=थोडा
thodi=थोडी thode=थोडे ekdum=एकदम barobar=बरोबर kahi=काही kahihi=काहीही sagla=सगळा sagle=सगळे sagli=सगळी
la=ला na=ना pahije=पाहिजे pahijel=पाहिजेल dya=द्या dyaa=द्या ghya=घ्या ghyaa=घ्या deto=देतो dete=देते
gheto=घेतो ghete=घेते zhala=झाला mhanun=म्हणून ki=की ka=का
aala=आला ala=आला aali=आली aale=आले gela=गेला geli=गेली gele=गेले yenar=येणार karnar=करणार
honar=होणार denar=देणार asel=असेल asa=असं tar=तर tumhala=तुम्हाला kalel=कळेल kalavto=कळवतो
kalavte=कळवते kalvu=कळवू
""")

# Only in Marathi: one of these makes the sentence Marathi.
_MARATHI_ONLY = {
    "aahe", "ahe", "aahet", "ahet", "nahiye", "kay", "kaay", "kuthe", "kadhi", "kiti", "mala", "tumhi", "tumhala",
    "tumcha", "tumchi", "tumche", "tumchya", "aamhi", "amhi", "aamcha", "amcha", "aamchi", "amchi", "aamchya",
    "amchya", "mi", "majha", "maza", "mazha", "majhi", "mazi", "mazhi", "majhe", "maze", "hoy", "sanga", "saanga",
    "sangto", "sangte", "sangen", "sangu", "karto", "kara", "karaa", "kela", "keli", "kele", "kelay", "zala", "jhala",
    "zali", "jhali", "zale", "jhale", "zalay", "zhala", "hoil", "yeil", "yeto", "udya", "parva", "ani", "aani",
    "mhanje", "thamba", "bagha", "baghto", "baghte", "baghu", "chalel", "nakki", "khup", "barobar", "kahi", "kahihi",
    "sagla", "sagle", "sagli", "pahije", "pahijel", "dya", "dyaa", "ghya", "ghyaa", "gheto", "ghete", "mhanun",
    "aala", "aali", "aale", "gela", "geli", "gele", "yenar", "karnar", "honar", "denar", "asel", "kalel",
    "kalavto", "kalavte", "kalvu",
}
# Only in Hindi: in a Marathi call, one of these still makes the sentence Hindi.
_HINDI_ONLY = {
    "hai", "hain", "hoon", "hun", "mujhe", "mera", "meri", "mere", "aapka", "aapki", "aapke", "aapko", "kya", "kyun",
    "kaise", "kaun", "kitna", "raha", "rahi", "rahe", "gaya", "gayi", "jayega", "hoga", "hogi", "chahiye", "lekin",
    "bahut", "abhi", "nahin", "theek", "thik", "bataiye", "dijiye", "kijiye",
}
# English words too ("main road", "to", "me", "hi", "par"): changed inside a roman Hindi sentence, never counted as
# evidence that a sentence is one.
_AMBIGUOUS = {"main", "to", "me", "hi", "par", "hum", "din", "mat", "pan", "ya", "na", "la", "kar", "bas", "das",
              "ab", "ho", "ki", "ka", "ke", "se", "de", "le", "li", "di", "ja", "aa", "kam", "pata", "mil", "bata",
              "chal", "ruk"}
# "Main road", "main gate": the English "main".
_MAIN_NOUNS = {"road", "gate", "door", "branch", "office", "line", "market", "entrance", "building", "page", "menu",
               "reason", "problem", "issue", "thing", "point", "area", "hall", "counter", "number", "account"}

_LATIN_WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)?")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def _kind(words: list[str], language: str, mixed: bool) -> str:
    """"hi" or "mr" when the Latin words are roman Hindi or Marathi, "" when they are English (or names)."""
    strong = [w for w in words if (w in _HINDI or w in _MARATHI) and w not in _AMBIGUOUS]
    english = sum(w in _ENGLISH_FUNCTION_WORDS and w not in _HINDI and w not in _MARATHI for w in words)
    roman = (
        (len(strong) >= 2 and len(strong) > english)
        or (len(strong) >= 1 and english == 0 and (len(words) <= 3 or mixed))
    )
    if not roman:
        return ""
    if any(w in _MARATHI_ONLY for w in words):
        return "mr"
    if language == "mr" and not any(w in _HINDI_ONLY for w in words):
        return "mr"
    return "hi"


def to_devanagari(text: str, language: str = "hi") -> str:
    """A roman Hindi or Marathi sentence with its Hindi or Marathi words in Devanagari and its English words, names
    and codes as they were. Anything else comes back unchanged. `language` is the call's language: it decides
    between Hindi and Marathi when the words alone don't ("nahi" is नहीं or नाही)."""
    if not text or not _LATIN_WORD.search(text):
        return text or ""
    tokens = list(_LATIN_WORD.finditer(text))
    words = [m.group(0).lower() for m in tokens]
    kind = _kind(words, language, mixed=bool(_DEVANAGARI.search(text)))
    if not kind:
        return text
    table = {**_HINDI, **_MARATHI} if kind == "mr" else _HINDI
    out = []
    last = 0
    for i, match in enumerate(tokens):
        word = match.group(0)
        low = words[i]
        out.append(text[last:match.start()])
        last = match.end()
        starts = not text[:match.start()].strip() or text[:match.start()].rstrip()[-1:] in ".?!।,"
        if (word.isupper() and len(word) > 1) or (word[:1].isupper() and not starts):
            out.append(word)  # "OTP", or a name in the middle of the sentence ("Das", "Kiran")
        elif low in ("main", "mai") and i + 1 < len(words) and words[i + 1] in _MAIN_NOUNS:
            out.append(word)
        elif low == "hi" and starts:
            out.append(word)  # "Hi Rahul ji, ...": the greeting, not ही
        else:
            out.append(table.get(low, word))
    out.append(text[last:])
    return "".join(out)
