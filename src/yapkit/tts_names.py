"""Write person and place names in Devanagari before they are spoken.

A Hindi or Marathi voice reads "Kothrud" and "Rahul" with an English accent. The same names in
Devanagari ("कोथरूड", "राहुल") are pronounced properly. English words the agent deliberately keeps
("pickup", "Andes", "WhatsApp") stay in English letters.
"""

from __future__ import annotations

import re
from importlib.resources import files
from pathlib import Path

# Words spoken as English even when they are capitalised. Service words, brands, and ordinary English.
_KEEP = frozenset(
    """
    a an the this that these those it we you they i me my our your their
    is are was were be been am do does did have has had can could will would
    shall should may might must not no yes ok okay sure hi hey hello
    and or but if then than so because just also still even really actually
    to of in on at for with from by about as into over after before again
    only very here there what which who when where why how want need let
    get got make take give tell please thank thanks you bye goodbye sorry
    right well done ready good fine alright now later already anything else
    something nothing sir madam
    andes whatsapp instagram linkedin android iphone google facebook youtube
    amazon flipkart paytm phonepe gpay uber ola
    pickup delivery wash fold iron ironing dry clean cleaning combo kg
    order app time number offer problem confirm book call slot team code
    link sms note check address area name phone flat email website office
    regular instant express premium stain refund cash card online upi otp
    today tomorrow yesterday morning evening night afternoon noon midnight
    sunday monday tuesday wednesday thursday friday saturday
    early late same next free home hour hours day days week date month
    customer service support price total bill payment paid pending status
    tracking rider partner hotel booking booked cancel cancelled reschedule
    subscription complaint request token account details instruction special
    delicate weight count clothes cloth item items minimum maximum approx
    approximately around minute second moment window
    shirt pant blazer jeans kurta kurti saree sari lehenga hoodie jacket
    sweater trouser trousers pajama salwar dupatta blouse sherwani sharara
    dhoti gown skirt top tshirt shorts suit coat muffler shawl bedsheet
    blanket quilt curtain pillow cushion shoe shoes sandal sandals crocs
    loafer loafers sneaker sneakers backpack trolley handbag bag bags laundry
    heavy light door single double woolen embroidered designer puffer winter
    bathrobe apron hanky petticoat pagdi joggers sports laptop travel duffle
    luxury birkenstocks cover mat gloves installation
    rupee rupees per piece pair
    english hindi marathi hinglish wait hello
    """.split()
)
# Ordinary English that is often the first word of a sentence, so it is capitalised but is not a name.
_KEEP = _KEEP | frozenset(
    """
    more most some any all many much other another first last new old big small
    long little few maybe perhaps great nice welcome cool perfect awesome wonderful
    excellent lovely amazing super best better bad happy glad wow oops yeah yep yup
    nope nah hmm one two three four five six seven eight nine ten
    someone everyone somebody everybody nobody anybody myself yourself himself herself
    something everything anything nothing somewhere anywhere
    his her him she he them they their ours
    play store stays treebo zolo fab ibis
    make made go come came going gone say said ask answer tell look see know think
    feel hear listen try tried wait hold start stop end open close closed send sent
    share show put keep let work works working help helping sound sounds sense worry
    moment good morning evening night
    near main left full half both either each every side set tell customers areas
    exactly between during without within across under above once twice usually
    normally probably definitely absolutely basically generally especially including
    except plus versus via roughly almost quite rather fair enough never mind
    january february march april june july august september october november december
    dont cant wont isnt arent wasnt werent havent hasnt hadnt didnt doesnt
    couldnt wouldnt shouldnt im youre theyre weve theyve ive youve ill youll
    well thats theres whats lets its
    silk wool cotton leather linen starch
    property hotels hotel hostel
    """.split()
)

# Address words. Capitalised ones are part of a place name. In a Hindi or Marathi sentence a lowercase
# one is too ("building में"), so those are spoken in Hindi as well.
_LOAN = {
    "road": "रोड",
    "nagar": "नगर",
    "colony": "कॉलोनी",
    "society": "सोसायटी",
    "chowk": "चौक",
    "peth": "पेठ",
    "park": "पार्क",
    "baug": "बाग",
    "bagh": "बाग",
    "city": "सिटी",
    "phata": "फाटा",
    "budruk": "बुद्रुक",
    "khurd": "खुर्द",
    "wadi": "वाडी",
    "malwadi": "माळवाडी",
    "building": "बिल्डिंग",
    "apartment": "अपार्टमेंट",
    "apartments": "अपार्टमेंट्स",
    "tower": "टावर",
    "towers": "टॉवर्स",
    "heights": "हाइट्स",
    "plaza": "प्लाजा",
    "enclave": "एन्क्लेव",
    "residency": "रेसिडेंसी",
    "avenue": "एवेन्यू",
    "street": "स्ट्रीट",
    "lane": "लेन",
    "marg": "मार्ग",
    "path": "पथ",
    "vihar": "विहार",
    "kunj": "कुंज",
    "corner": "कॉर्नर",
    "phase": "फेज",
    "sector": "सेक्टर",
    "floor": "फ्लोर",
    "wing": "विंग",
    "block": "ब्लॉक",
    "house": "हाउस",
    "garden": "गार्डन",
    "gardens": "गार्डन्स",
    "palace": "पैलेस",
    "mahal": "महल",
    "chawl": "चाळ",
    "galli": "गली",
    "gali": "गली",
    "market": "मार्केट",
    "bazaar": "बाज़ार",
    "bazar": "बाज़ार",
    "station": "स्टेशन",
    "depot": "डेपो",
    "university": "युनिवर्सिटी",
    "college": "कॉलेज",
    "school": "स्कूल",
    "hospital": "हॉस्पिटल",
    "mall": "मॉल",
    "complex": "कॉम्प्लेक्स",
    "hostel": "हॉस्टेल",
    "hotel": "होटल",
    "point": "पॉइंट",
    "bridge": "ब्रिज",
    "circle": "सर्कल",
    "square": "स्क्वायर",
    "gate": "गेट",
    "flats": "फ्लैट्स",
    "flat": "फ्लैट",
    "plot": "प्लॉट",
    "test": "टेस्ट",
    "legend": "लेजेंड",
    "pebbles": "पेबल्स",
    "property": "प्रॉपर्टी",
    "west": "वेस्ट",
    "east": "ईस्ट",
    "north": "नॉर्थ",
    "south": "साउथ",
}

# Person and place names whose English spelling is not phonetic (Pune is पुणे, not पुने).
# Keys are lowercase; a space separates words of one name.
_NAMES = {
    "pune": "पुणे",
    "mumbai": "मुंबई",
    "maharashtra": "महाराष्ट्र",
    "delhi": "दिल्ली",
    "nashik": "नाशिक",
    "nagpur": "नागपुर",
    "kolhapur": "कोल्हापूर",
    "kothrud": "कोथरूड",
    "kothrud depot": "कोथरूड डेपो",
    "paud": "पाउड",
    "paud road": "पाउड रोड",
    "karve": "कर्वे",
    "karve road": "कर्वे रोड",
    "karve nagar": "कर्वे नगर",
    "mayur": "मयूर",
    "mayur colony": "मयूर कॉलोनी",
    "dahanukar": "दहानुकर",
    "dahanukar colony": "दहानुकर कॉलोनी",
    "ideal colony": "आयडियल कॉलोनी",
    "bhusari": "भुसारी",
    "bhusari colony": "भुसारी कॉलोनी",
    "mahatma": "महात्मा",
    "mahatma society": "महात्मा सोसायटी",
    "kumbre": "कुंबे",
    "kumbre park": "कुंबे पार्क",
    "shastri": "शास्त्री",
    "shastri nagar": "शास्त्री नगर",
    "sutardara": "सुतारदरा",
    "rambaug": "रामबाग",
    "rambaug colony": "रामबाग कॉलोनी",
    "lokmanya": "लोकमान्य",
    "lokmanya colony": "लोकमान्य कॉलोनी",
    "vanaz": "वनाझ",
    "chandani": "चांदनी",
    "chandani chowk": "चांदनी चौक",
    "hingne": "हिंगणे",
    "hingne budruk": "हिंगणे बुद्रुक",
    "hingne khurd": "हिंगणे खुर्द",
    "hingne home colony": "हिंगणे होम कॉलोनी",
    "erandwane": "एरंडवणे",
    "erandawane": "एरंडवणे",
    "warje": "वारजे",
    "warje malwadi": "वारजे माळवाडी",
    "popular nagar": "पॉप्युलर नगर",
    "ramnagar": "रामनगर",
    "shivane": "शिवाने",
    "uttam": "उत्तम",
    "uttam nagar": "उत्तम नगर",
    "nda road": "एनडीए रोड",
    "deccan": "डेक्कन",
    "gymkhana": "जिमखाना",
    "deccan gymkhana": "डेक्कन जिमखाना",
    "prabhat": "प्रभात",
    "prabhat road": "प्रभात रोड",
    "bhandarkar": "भांडारकर",
    "bhandarkar road": "भांडारकर रोड",
    "law college road": "लॉ कॉलेज रोड",
    "fc road": "एफसी रोड",
    "jm road": "जेएम रोड",
    "sb road": "एसबी रोड",
    "shivaji": "शिवाजी",
    "shivajinagar": "शिवाजीनगर",
    "wakdewadi": "वाकडेवाडी",
    "model colony": "मॉडल कॉलोनी",
    "gokhale": "गोखले",
    "gokhale nagar": "गोखले नगर",
    "senapati": "सेनापती",
    "bapat": "बापट",
    "senapati bapat road": "सेनापती बापट रोड",
    "pune university": "पुणे युनिवर्सिटी",
    "sadashiv": "सदाशिव",
    "sadashiv peth": "सदाशिव पेठ",
    "narayan": "नारायण",
    "narayan peth": "नारायण पेठ",
    "navi peth": "नवी पेठ",
    "shaniwar": "शनिवार",
    "shaniwar peth": "शनिवार पेठ",
    "tilak": "टिळक",
    "tilak road": "टिळक रोड",
    "dattawadi": "दत्तवाडी",
    "shukrawar": "शुक्रवार",
    "shukrawar peth": "शुक्रवार पेठ",
    "kasba": "कसबा",
    "kasba peth": "कसबा पेठ",
    "sahakar": "सहकार",
    "sahakar nagar": "सहकार नगर",
    "sinhagad": "सिंहगड",
    "sinhagad road": "सिंहगड रोड",
    "vitthal": "विठ्ठल",
    "vitthalwadi": "विठ्ठलवाडी",
    "anand": "आनंद",
    "anand nagar": "आनंद नगर",
    "manik": "माणिक",
    "manik baug": "माणिक बाग",
    "vadgaon": "वडगाव",
    "vadgaon budruk": "वडगाव बुद्रुक",
    "dhayari": "धायरी",
    "dhayari phata": "धायरी फाटा",
    "ambegaon": "आंबेगाव",
    "ambegaon budruk": "आंबेगाव बुद्रुक",
    "ambegaon khurd": "आंबेगाव खुर्द",
    "bavdhan": "बावधन",
    "ganga": "गंगा",
    "ganga legend": "गंगा लेजेंड",
    "nanded": "नांदेड",
    "nanded city": "नांदेड सिटी",
    "narhe": "नऱ्हे",
    "bhugaon": "भुगाव",
    "aundh": "औंध",
    "ganeshkhind": "गणेशखिंड",
    "sus": "सुस",
    "katraj": "कात्रज",
    "bibwewadi": "बिबवेवाडी",
    "parvati": "पार्वती",
    "pashan": "पाषाण",
    "baner": "बाणेर",
    "wakad": "वाकड",
    "hinjewadi": "हिंजवडी",
    "hinjawadi": "हिंजवडी",
    "hadapsar": "हडपसर",
    "viman": "विमान",
    "viman nagar": "विमान नगर",
    "kharadi": "खराडी",
    "pimpri": "पिंपरी",
    "chinchwad": "चिंचवड",
    "pimpri chinchwad": "पिंपरी चिंचवड",
    "india": "इंडिया",
    "indian": "इंडियन",
    "aaalay": "आलय",
    "shreya": "श्रेया",
    "shubham": "शुभम",
    "aryan": "आर्यन",
    "gaurav": "गौरव",
    "bind": "बिंद",
    "prathamesh": "प्रथमेश",
    "birajdar": "बिराजदार",
    "pranay": "प्रणय",
    "rahul": "राहुल",
    "priya": "प्रिया",
    "amit": "अमित",
    "anjali": "अंजलि",
    "neha": "नेहा",
    "rohan": "रोहन",
    "sneha": "स्नेहा",
    "pooja": "पूजा",
    "deepak": "दीपक",
    "vikram": "विक्रम",
    "arjun": "अर्जुन",
    "kumar": "कुमार",
    "anita": "अनीता",
    "sunita": "सुनीता",
    "kavita": "कविता",
    "nikita": "निकिता",
    "suresh": "सुरेश",
    "ramesh": "रमेश",
    "mahesh": "महेश",
    "ganesh": "गणेश",
    "rajesh": "राजेश",
    "vijay": "विजय",
    "ajay": "अजय",
    "sanjay": "संजय",
    "manoj": "मनोज",
    "anil": "अनिल",
    "sunil": "सुनील",
    "sachin": "सचिन",
    "rohit": "रोहित",
    "mohit": "मोहित",
    "varun": "वरुण",
    "karan": "करण",
    "aarav": "आरव",
    "aarya": "आर्या",
    "diya": "दिया",
    "riya": "रिया",
    "meera": "मीरा",
    "nisha": "निशा",
    "rekha": "रेखा",
    "geeta": "गीता",
    "seeta": "सीता",
    "sita": "सीता",
    "asha": "आशा",
    "usha": "उषा",
    "kabir": "कबीर",
    "imran": "इमरान",
    "sameer": "समीर",
    "samir": "समीर",
    "tanvi": "तन्वी",
    "aditya": "आदित्य",
    "akash": "आकाश",
    "aakash": "आकाश",
    "pallavi": "पल्लवी",
    "shruti": "श्रुति",
    "pranav": "प्रणव",
    "saurav": "सौरव",
    "nikhil": "निखिल",
    "ankit": "अंकित",
    "sahil": "साहिल",
    "vihaan": "विहान",
    "ananya": "अनन्या",
    "ishita": "इशिता",
    "omkar": "ओंकार",
    "tejas": "तेजस",
    "komal": "कोमल",
    "swati": "स्वाती",
    "shweta": "श्वेता",
    "vaishnavi": "वैष्णवी",
    "sakshi": "साक्षी",
    "yash": "यश",
    "dev": "देव",
    "om": "ओम",
    "ram": "राम",
    "krishna": "कृष्ण",
    "radha": "राधा",
    "lakshmi": "लक्ष्मी",
    "laxmi": "लक्ष्मी",
    "gopal": "गोपाल",
    "mohan": "मोहन",
    "sohan": "सोहन",
    "raghav": "राघव",
    "manish": "मनीष",
    "ashish": "आशीष",
    "vinod": "विनोद",
    "vinay": "विनय",
    "sandeep": "संदीप",
    "sandip": "संदीप",
    "pradeep": "प्रदीप",
    "prakash": "प्रकाश",
    "sagar": "सागर",
    "aarti": "आरती",
    "arti": "आरती",
    "gupta": "गुप्ता",
    "sharma": "शर्मा",
    "singh": "सिंह",
    "patil": "पाटिल",
    "deshmukh": "देशमुख",
    "joshi": "जोशी",
    "kulkarni": "कुलकर्णी",
    "deshpande": "देशपांडे",
    "apte": "आपटे",
    "agrawal": "अग्रवाल",
    "agarwal": "अग्रवाल",
    "mehta": "मेहता",
    "shah": "शाह",
    "jain": "जैन",
    "reddy": "रेड्डी",
    "rao": "राव",
    "nair": "नायर",
    "iyer": "अय्यर",
    "menon": "मेनन",
    "pillai": "पिल्लई",
    "shetty": "शेट्टी",
    "yadav": "यादव",
    "verma": "वर्मा",
    "varma": "वर्मा",
    "mishra": "मिश्रा",
    "pandey": "पांडे",
    "tiwari": "तिवारी",
    "dubey": "दुबे",
    "shukla": "शुक्ला",
    "chauhan": "चौहान",
    "thakur": "ठाकुर",
    "khan": "खान",
    "shaikh": "शेख",
    "sheikh": "शेख",
    "kapoor": "कपूर",
    "khanna": "खन्ना",
    "chopra": "चोपड़ा",
    "bhatt": "भट्ट",
    "bhat": "भट",
    "dave": "दवे",
    "shinde": "शिंदे",
    "jadhav": "जाधव",
    "chavan": "चव्हाण",
    "pawar": "पवार",
    "gaikwad": "गायकवाड",
    "kamble": "कांबळे",
    "bhosale": "भोसले",
    "sawant": "सावंत",
    "kadam": "कदम",
    "rane": "राणे",
    "patel": "पटेल",
    "bhai": "भाई",
    "didi": "दीदी",
    "ji": "जी",
    "shri": "श्री",
}

# Names and places across India whose English spelling the speller gets wrong ("Hyderabad" is not "ह्यदेरबद"). On by
# default for every call; SessionConfig.pronunciations adds a business's own words on top.
_COMMON_NAMES = {
    # Cities and towns
    "bengaluru": "बेंगलुरु", "bangalore": "बैंगलोर", "chennai": "चेन्नई", "hyderabad": "हैदराबाद",
    "kolkata": "कोलकाता", "ahmedabad": "अहमदाबाद", "jaipur": "जयपुर", "lucknow": "लखनऊ", "kanpur": "कानपुर",
    "indore": "इंदौर", "bhopal": "भोपाल", "surat": "सूरत", "vadodara": "वडोदरा", "thane": "ठाणे", "noida": "नोएडा",
    "gurgaon": "गुड़गाँव", "gurugram": "गुरुग्राम", "ghaziabad": "ग़ाज़ियाबाद", "faridabad": "फ़रीदाबाद",
    "patna": "पटना", "ranchi": "राँची", "bhubaneswar": "भुवनेश्वर", "kochi": "कोच्चि", "cochin": "कोचीन",
    "thiruvananthapuram": "तिरुवनंतपुरम", "coimbatore": "कोयंबटूर", "madurai": "मदुरै", "mysuru": "मैसूरु",
    "mysore": "मैसूर", "mangaluru": "मंगलुरु", "mangalore": "मैंगलोर", "goa": "गोवा", "panaji": "पणजी",
    "aurangabad": "औरंगाबाद", "solapur": "सोलापूर", "amravati": "अमरावती", "chandigarh": "चंडीगढ़",
    "ludhiana": "लुधियाना", "amritsar": "अमृतसर", "dehradun": "देहरादून", "varanasi": "वाराणसी",
    "prayagraj": "प्रयागराज", "allahabad": "इलाहाबाद", "agra": "आगरा", "meerut": "मेरठ", "raipur": "रायपुर",
    "guwahati": "गुवाहाटी", "visakhapatnam": "विशाखापट्टनम", "vizag": "वाइज़ैग", "vijayawada": "विजयवाड़ा",
    "navi mumbai": "नवी मुंबई", "kalyan": "कल्याण", "dombivli": "डोंबिवली", "vasai": "वसई", "virar": "विरार",
    "panvel": "पनवेल", "mira road": "मीरा रोड", "bhiwandi": "भिवंडी", "sangli": "सांगली", "satara": "सातारा",
    "ahmednagar": "अहमदनगर", "jalgaon": "जळगाव", "latur": "लातूर", "nanded": "नांदेड", "akola": "अकोला",
    "ratnagiri": "रत्नागिरी", "lonavala": "लोणावळा", "pimpri": "पिंपरी", "chinchwad": "चिंचवड",
    # Neighbourhoods
    "andheri": "अंधेरी", "bandra": "बांद्रा", "borivali": "बोरीवली", "dadar": "दादर", "powai": "पवई",
    "kurla": "कुर्ला", "malad": "मालाड", "goregaon": "गोरेगाँव", "vashi": "वाशी", "chembur": "चेंबूर",
    "ghatkopar": "घाटकोपर", "dwarka": "द्वारका", "rohini": "रोहिणी", "saket": "साकेत", "lajpat nagar": "लाजपत नगर",
    "karol bagh": "करोल बाग", "connaught place": "कनॉट प्लेस", "koramangala": "कोरमंगला",
    "indiranagar": "इंदिरानगर", "whitefield": "व्हाइटफ़ील्ड", "jayanagar": "जयनगर", "marathahalli": "मराठाहल्ली",
    "electronic city": "इलेक्ट्रॉनिक सिटी",
    # States
    "karnataka": "कर्नाटक", "kerala": "केरल", "gujarat": "गुजरात", "rajasthan": "राजस्थान", "bihar": "बिहार",
    "odisha": "ओडिशा", "telangana": "तेलंगाना", "punjab": "पंजाब", "haryana": "हरियाणा", "assam": "असम",
    "jharkhand": "झारखंड", "chhattisgarh": "छत्तीसगढ़", "uttarakhand": "उत्तराखंड", "tamil nadu": "तमिलनाडु",
    "west bengal": "वेस्ट बंगाल", "uttar pradesh": "उत्तर प्रदेश", "madhya pradesh": "मध्य प्रदेश",
    "andhra pradesh": "आंध्र प्रदेश", "himachal pradesh": "हिमाचल प्रदेश",
    # First names
    "srinivas": "श्रीनिवास", "venkatesh": "वेंकटेश", "mohammed": "मोहम्मद", "mohammad": "मोहम्मद",
    "muhammad": "मुहम्मद", "fatima": "फ़ातिमा", "vivaan": "विवान", "ishaan": "ईशान", "ishan": "ईशान",
    "kiran": "किरण", "ravi": "रवि", "dinesh": "दिनेश", "nitin": "नितिन", "meena": "मीना", "seema": "सीमा",
    "divya": "दिव्या", "siddharth": "सिद्धार्थ", "saurabh": "सौरभ", "abhishek": "अभिषेक", "akshay": "अक्षय",
    "aarti": "आरती", "bharti": "भारती", "jyoti": "ज्योति", "preeti": "प्रीति", "shruti": "श्रुति", "komal": "कोमल",
    "kunal": "कुणाल", "vishal": "विशाल", "rakesh": "राकेश", "mukesh": "मुकेश", "naresh": "नरेश",
    "sandeep": "संदीप", "manish": "मनीष", "ashish": "आशीष", "girish": "गिरीश", "satish": "सतीश",
    "harish": "हरीश", "jagdish": "जगदीश", "lalit": "ललित", "sunil": "सुनील", "anil": "अनिल", "kapil": "कपिल",
    "tushar": "तुषार", "omkar": "ओंकार", "prasad": "प्रसाद", "mangesh": "मंगेश", "santosh": "संतोष",
    "kishore": "किशोर", "vinod": "विनोद", "pramod": "प्रमोद", "ashok": "अशोक", "alok": "आलोक",
    "shivani": "शिवानी", "bhavna": "भावना", "rashmi": "रश्मि", "archana": "अर्चना", "vandana": "वंदना",
    "madhuri": "माधुरी", "sonali": "सोनाली", "rupali": "रूपाली", "vaishali": "वैशाली", "ashwini": "अश्विनी",
    "manasi": "मानसी", "aishwarya": "ऐश्वर्या", "tejas": "तेजस", "chetan": "चेतन", "hemant": "हेमंत",
    "yogesh": "योगेश", "umesh": "उमेश", "rupesh": "रूपेश", "hitesh": "हितेश", "ritesh": "रितेश",
    "jitendra": "जितेंद्र", "narendra": "नरेंद्र", "mahendra": "महेंद्र", "surendra": "सुरेंद्र",
    "devendra": "देवेंद्र", "rajendra": "राजेंद्र", "lokesh": "लोकेश", "kamlesh": "कमलेश", "shailesh": "शैलेश",
    "nilesh": "नीलेश", "swapnil": "स्वप्निल", "sagar": "सागर", "pranav": "प्रणव", "rohan": "रोहन",
    "kartik": "कार्तिक", "aniket": "अनिकेत", "sameer": "समीर", "imran": "इमरान", "salman": "सलमान",
    "irfan": "इरफ़ान", "ayesha": "आयशा", "zoya": "ज़ोया", "harsh": "हर्ष",
    # Surnames
    "chatterjee": "चटर्जी", "banerjee": "बनर्जी", "mukherjee": "मुखर्जी", "kaur": "कौर", "chaudhary": "चौधरी",
    "choudhary": "चौधरी", "desai": "देसाई", "naidu": "नायडू", "iyengar": "अयंगर", "bose": "बोस", "das": "दास",
    "ghosh": "घोष", "sen": "सेन", "ansari": "अंसारी", "qureshi": "क़ुरैशी", "siddiqui": "सिद्दीक़ी",
    "pathan": "पठान", "thakur": "ठाकुर", "rathod": "राठोड़", "chauhan": "चौहान", "rajput": "राजपूत",
    "bhatt": "भट्ट", "trivedi": "त्रिवेदी", "chaturvedi": "चतुर्वेदी", "dwivedi": "द्विवेदी", "saxena": "सक्सेना",
    "srivastava": "श्रीवास्तव", "shrivastava": "श्रीवास्तव", "kapoor": "कपूर", "khanna": "खन्ना",
    "malhotra": "मल्होत्रा", "arora": "अरोड़ा", "bajaj": "बजाज", "goyal": "गोयल", "bansal": "बंसल",
    "mittal": "मित्तल", "sinha": "सिन्हा", "kumar": "कुमार", "kumari": "कुमारी", "nayak": "नायक", "naik": "नाइक",
    "kamat": "कामत", "shetty": "शेट्टी", "hegde": "हेगड़े", "gowda": "गौड़ा", "murthy": "मूर्ति",
    "krishnan": "कृष्णन", "subramanian": "सुब्रमण्यम", "raghavan": "राघवन", "swamy": "स्वामी", "apte": "आपटे",
    "gokhale": "गोखले", "bhide": "भिडे", "sathe": "साठे", "kale": "काळे", "mane": "माने", "chavan": "चव्हाण",
    "kadam": "कदम", "jagtap": "जगताप", "mhatre": "म्हात्रे", "wagh": "वाघ", "lokhande": "लोखंडे",
    "sawant": "सावंत", "bhagat": "भगत", "salunkhe": "साळुंखे",
}
# These are English words too ("a harsh tone", "kale salad"): a name only when capitalised.
_CAPITAL_ONLY = {"harsh", "kale", "mane", "sen", "das", "bose"}
_NAMES = {**_COMMON_NAMES, **_NAMES}  # the older, local entries win where both have a name

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z][A-Za-z']*")


def _norm(text: str) -> str:
    return re.sub(r"[\s\-]+", " ", text.lower()).strip()


def _alt(phrase: str) -> str:
    return r"[\s\-]+".join(re.escape(bit) for bit in phrase.split(" "))


_NAME_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(_alt(p) for p in sorted(_NAMES, key=len, reverse=True)) + r")(?![A-Za-z])",
    re.IGNORECASE,
)

# Longest Latin spelling first, so "aa" wins over "a" and "chh" over "ch".
_CONS = (
    ("ksh", "क्ष"),
    ("chh", "छ"),
    ("kh", "ख"),
    ("gh", "घ"),
    ("ph", "फ"),
    ("bh", "भ"),
    ("jh", "झ"),
    ("sh", "श"),
    ("ch", "च"),
    ("th", "थ"),
    ("dh", "ध"),
    ("ck", "क"),
    ("k", "क"),
    ("g", "ग"),
    ("c", "क"),
    ("j", "ज"),
    ("t", "त"),
    ("d", "द"),
    ("n", "न"),
    ("p", "प"),
    ("b", "ब"),
    ("m", "म"),
    ("y", "य"),
    ("r", "र"),
    ("l", "ल"),
    ("v", "व"),
    ("w", "व"),
    ("s", "स"),
    ("h", "ह"),
    ("f", "फ़"),
    ("z", "ज़"),
    ("q", "क़"),
    ("x", "क्स"),
)
# matra is None for the short "a" (the consonant's own vowel). The third value is the standalone vowel.
_VOW = (
    ("aa", "ा", "आ"),
    ("ai", "ै", "ऐ"),
    ("au", "ौ", "औ"),
    ("ee", "ी", "ई"),
    ("ii", "ी", "ई"),
    ("oo", "ू", "ऊ"),
    ("ou", "ौ", "औ"),
    ("uu", "ू", "ऊ"),
    ("a", None, "अ"),
    ("e", "े", "ए"),
    ("i", "ि", "इ"),
    ("o", "ो", "ओ"),
    ("u", "ु", "उ"),
)
# "a" before "h" plus one of these is the long आ of Rahul and Sahil, not the short अ of Mahesh.
_AH_LONG = {"ि", "ी", "ु", "ू"}


def _take(table: tuple, word: str, i: int):
    for row in table:
        if word.startswith(row[0], i):
            return row
    return None


def _tokens(word: str) -> list[tuple]:
    out = []
    i = 0
    while i < len(word):
        vowel = _take(_VOW, word, i)
        if vowel is not None:
            out.append(("v", vowel[1], vowel[2]))
            i += len(vowel[0])
            continue
        cons = _take(_CONS, word, i)
        if cons is not None:
            out.append(("c", cons[1]))
            i += len(cons[0])
            continue
        i += 1
    return out


def _write(out: list[str], cluster: list[str], matra: str) -> None:
    if not cluster:
        return
    for cons in cluster[:-1]:
        out.append(cons + "्")
    out.append(cluster[-1] + matra)


def _schwa_matra(tok: list[tuple], vowel_at: int) -> tuple[str, bool]:
    """How to write a short 'a', and whether the following र is a reph (शर्मा)."""
    nxt = vowel_at + 1
    n = len(tok)
    if (
        nxt < n
        and tok[nxt][0] == "c"
        and tok[nxt][1] == "ह"
        and nxt + 1 < n
        and tok[nxt + 1][0] == "v"
        and tok[nxt + 1][1] in _AH_LONG
    ):
        return "ा", False
    if nxt < n and tok[nxt][0] == "c" and tok[nxt][1] == "र" and nxt + 1 < n and tok[nxt + 1][0] == "c":
        return "", True
    if nxt >= n or (nxt == n - 1 and tok[nxt][0] == "c" and tok[nxt][1] in ("र", "ह")):
        return "ा", False
    return "", False


def _phonetic(word: str) -> str:
    """Indian-English spelling of an unknown name, close enough for the voice to say it."""
    tok = _tokens(word.lower())
    if not tok:
        return word
    out: list[str] = []
    i = 0
    n = len(tok)
    while i < n:
        if tok[i][0] == "v":
            out.append(tok[i][2])
            if (
                i + 2 < n
                and tok[i + 1][0] == "c"
                and tok[i + 1][1] == "र"
                and tok[i + 2][0] == "c"
            ):
                out.append("र्")
                i += 2
                continue
            i += 1
            continue
        cluster: list[str] = []
        j = i
        while j < n and tok[j][0] == "c":
            cluster.append(tok[j][1])
            j += 1
            # ह in Mehta is its own syllable (मेहता), not the conjunct मेह्ता.
            if cluster[-1] == "ह" and j < n and tok[j][0] == "c":
                break
        vowel = tok[j] if j < n and tok[j][0] == "v" else None
        if cluster and cluster[0] in ("न", "म") and len(cluster) > 1 and cluster[1] != cluster[0]:
            out.append("ं")
            cluster = cluster[1:]
        matra = ""
        reph = False
        if vowel is not None:
            if vowel[1] is None:
                matra, reph = _schwa_matra(tok, j)
            else:
                matra = vowel[1]
        if reph:
            _write(out, cluster, "")
            out.append("र्")
            i = j + 2
            continue
        _write(out, cluster, matra)
        i = j + 1 if vowel is not None else j
    spoken = "".join(out)
    return spoken or word


def _load_words() -> frozenset[str]:
    """Ordinary English words from resources/english_words.txt. A capitalised one at the start of a sentence
    ("Reason बता देंगे?", "Wallet balance…") used to be taken for a name and spelled out in Devanagari."""
    path = Path(str(files("yapkit").joinpath("resources/english_words.txt")))
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return frozenset()
    return frozenset(w.strip().lower() for w in lines if w.strip() and not w.startswith("#"))


_WORDS = _load_words()


def _known(low: str) -> bool:
    return low in _KEEP or low in _WORDS


def _english(word: str) -> bool:
    """A normal English word, including "don't" and "customers". Not a person or place name."""
    if "'" in word:
        return True
    low = word.lower()
    if _known(low) or len(low) <= 2:
        return True
    for suffix in ("s", "es", "ed", "ing", "ly", "er", "ment", "tion"):
        stem = low[: -len(suffix)]
        if len(stem) >= 3 and low.endswith(suffix) and (_known(stem) or _known(stem + "e")):
            return True
    return False


# "Miyar जी, ..." opens with a name even though any first word is capitalised.
_HONORIFIC_NEXT = re.compile(r"\s+(?:जी|ji|sir|madam|ma'?am|साहब|सर|मैडम)(?![\w\u0900-\u097F])", re.IGNORECASE)


def names_for_tts(text: str) -> str:
    """Person and place names in Devanagari, so TTS pronounces them. Other words stay as written."""
    if not text or not _LATIN.search(text):
        return text or ""
    hindi = _DEVANAGARI.search(text) is not None
    def name(match: re.Match) -> str:
        key = _norm(match.group(0))
        if key in _CAPITAL_ONLY and not match.group(0)[:1].isupper():
            return match.group(0)
        return _NAMES[key]

    text = _NAME_RE.sub(name, text)

    def one(match: re.Match) -> str:
        word = match.group(0)
        low = word.lower()
        capital = word[:1].isupper() or word.isupper()
        if low in _LOAN and (capital or hindi):
            return _LOAN[low]
        if _english(word):
            return word
        if word.isupper() and len(low) <= 4:
            return word
        # A capitalised word that is not ordinary English is a name the list didn't have ("Miyar"). Not the first
        # word of a line, whose capital says nothing: "Technician कल आएगा" was read as "तेच्निकिअन".
        if capital and (text[:match.start()].strip(" \t\"'(“‘") or _HONORIFIC_NEXT.match(text, match.end())):
            return _phonetic(low)
        return word

    return _LATIN.sub(one, text)
