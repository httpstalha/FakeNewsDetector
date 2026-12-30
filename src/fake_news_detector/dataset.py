"""Deterministic synthetic labeled corpus (English + Roman Urdu).

No real news is copied. Samples are generated from templates: real-style
items use attribution, measured language, a named institution/place and
specific numbers; fake-style items use sensational language, urgent
forwarding pressure, miracle/conspiracy claims and no named source.
Labels: 1 = fake-style, 0 = real-style.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

CITIES = ["Lahore", "Karachi", "Islamabad", "Bahawalpur", "Faisalabad",
          "Multan", "Peshawar", "Quetta", "Rawalpindi", "Sialkot"]
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
INSTITUTIONS_EN = ["State Bank", "Ministry of Health", "Ministry of Education",
                   "Election Commission", "Pakistan Meteorological Department",
                   "Pakistan Bureau of Statistics", "district administration",
                   "Higher Education Commission", "Ministry of Finance", "NDMA"]
INSTITUTIONS_RU = ["State Bank", "Wazarat e Sehat", "Wazarat e Taleem",
                   "Election Commission", "Mehkama e Mausamiyat",
                   "Pakistan Bureau of Statistics", "zila intizamia",
                   "Higher Education Commission", "Wazarat e Khazana"]

REAL_EN_TEMPLATES = [
    "According to the {inst}, {topic} in {city} changed by {n} percent in {month}, officials said in a statement.",
    "The {inst} reported that {topic} in {city} reached {n} units during {month}, according to data released on Tuesday.",
    "A spokesperson for the {inst} told reporters that {topic} in {city} will be reviewed in {month} after a survey found {n} percent compliance.",
    "Data shows {topic} in {city} increased by {n} percent compared with last year, the {inst} said in a press release.",
    "The {inst} announced a scheduled maintenance programme for {topic} in {city} starting in {month}, affecting an estimated {n} households.",
    "Researchers at a public university published a study on {topic} in {city}, based on {n} survey responses collected in {month}.",
    "Officials said {topic} in {city} remained stable in {month}, with {n} cases recorded, according to the {inst}.",
    "The {inst} issued revised guidelines on {topic} for {city} on Monday, and said {n} offices will implement them from {month}.",
]
REAL_RU_TEMPLATES = [
    "{inst} ke mutabiq, {city} mein {topic} mein {month} ke dauran {n} feesad tabdeeli record ki gayi, tarjuman ne kaha ke report jald jari hogi.",
    "{inst} ki report ke mutabiq {city} mein {topic} ki sharah {n} feesad rahi, data ke mutabiq yeh pichle saal se kam hai.",
    "{city} mein {topic} ke hawale se {inst} ne official bayan jari kiya aur kaha ke {month} mein {n} afraad ko sahulat di jayegi.",
    "{inst} ke tarjuman ne bataya ke {city} mein {topic} ka jaiza {month} mein mukammal hoga aur {n} daftaron mein naya nizam lagega.",
    "Data ke mutabiq {city} mein {topic} mein {n} feesad izafa hua, {inst} ke mutabiq wajah mausami tabdeeli hai.",
    "{inst} ne {city} ke liye {topic} ki nayi hidayat jari keen, jin par {month} se amal hoga aur takreeban {n} khandaan mustafeed honge.",
]
FAKE_EN_TEMPLATES = [
    "SHOCKING!!! Secret revealed about {topic} in {city} — they don't want you to know! Forward this before it is deleted, share to everyone!!",
    "You won't believe this miracle cure linked to {topic}!! Doctors hate this secret, 100% guaranteed results, act now and share this urgent message!!!",
    "BREAKING!!! Hidden truth exposed: {topic} conspiracy in {city}, wake up people, send to all groups before they delete this!!!",
    "Free money alert!! Earn daily from {topic}, double your money with no investment, limited time, click here and forward this to everyone!!!",
    "Unbelievable!! Anonymous sources say {topic} in {city} will change overnight, trust me, do not ignore this warning, share before it is deleted!!!",
    "Mind blowing secret about {topic} they are hiding from you!! This cures all problems instantly, viral karen, forward this message now!!!",
    "WARNING!!! Deadly danger from {topic} in {city}, everyone knows the cover up, spread this panic message to all your contacts immediately share!!!",
    "Get rich quick with {topic} scheme, guaranteed cure for poverty, risk free income, send to everyone before it is deleted!!!",
]
FAKE_RU_TEMPLATES = [
    "Hairan kun khabar!!! {city} mein {topic} ka raaz khul gaya, asal sach chhupa hua hai, delete hone se pehle sab ko bhejen, forward karen!!!",
    "Yaqeen nahi aayega!! {topic} ka mojza ilaj mil gaya, har bemari ka ilaj sirf aik cheez se, jaldi share karen, har group mein bhejen!!!",
    "Bari khabar!!! {city} mein {topic} ki sazish benaqab, zarae kehte hain ke kal sab badal jayega, share karen warna mita diya jayega!!!",
    "Muft paisa!!! Ghar baithe kamaen {topic} se lakho kamaen, koi investment nahi, foran share karen aur sab ko bhejen!!!",
    "Dhamaka khabar!! Suna hai ke {city} mein {topic} band ho raha hai, andar ki khabar hai, viral karen, delete hone se pehle forward karen!!!",
    "Khatarnak warning!!! {topic} se sab ko khatra hai, log kehte hain hukumat chhupa rahi hai, abhi share karen, har group me bhejen!!!",
]
TOPICS_EN = ["electricity supply", "school enrolment", "wheat prices",
             "hospital admissions", "rainfall levels", "bus fares",
             "internet subscriptions", "water supply", "road repairs",
             "vaccination coverage", "exports", "inflation"]
TOPICS_RU = ["bijli ki farahmi", "school dakhlon", "gandum ki qeematon",
             "hospital dakhlon", "barish ki satah", "bus kirayon",
             "internet sarfeen", "pani ki farahmi", "sarak marammat",
             "teeka kari", "baraamdat", "mehngai"]


@dataclass(frozen=True)
class Sample:
    text: str
    label: int  # 1 fake-style, 0 real-style
    language: str

    @property
    def label_name(self) -> str:
        return "fake" if self.label == 1 else "real"


def _fill(template: str, rng: random.Random, topics, institutions) -> str:
    return template.format(
        inst=rng.choice(institutions), topic=rng.choice(topics),
        city=rng.choice(CITIES), month=rng.choice(MONTHS),
        n=rng.choice([3, 5, 7, 9, 12, 15, 18, 24, 40, 120, 350, 1200, 4500]),
    )


def generate_corpus(n_per_class: int = 100, seed: int = 42) -> list[Sample]:
    """Balanced corpus: half English, half Roman Urdu within each class."""
    rng = random.Random(seed)
    samples: list[Sample] = []
    seen: set[str] = set()

    def add(template, topics, institutions, label, language):
        for _ in range(50):
            text = _fill(template, rng, topics, institutions)
            if text not in seen:
                seen.add(text)
                samples.append(Sample(text=text, label=label, language=language))
                return
        samples.append(Sample(text=text, label=label, language=language))

    half = n_per_class // 2
    for i in range(half):
        add(REAL_EN_TEMPLATES[i % len(REAL_EN_TEMPLATES)], TOPICS_EN, INSTITUTIONS_EN, 0, "english")
        add(REAL_RU_TEMPLATES[i % len(REAL_RU_TEMPLATES)], TOPICS_RU, INSTITUTIONS_RU, 0, "roman_urdu")
        add(FAKE_EN_TEMPLATES[i % len(FAKE_EN_TEMPLATES)], TOPICS_EN, INSTITUTIONS_EN, 1, "english")
        add(FAKE_RU_TEMPLATES[i % len(FAKE_RU_TEMPLATES)], TOPICS_RU, INSTITUTIONS_RU, 1, "roman_urdu")
    if n_per_class % 2:
        add(REAL_EN_TEMPLATES[0], TOPICS_EN, INSTITUTIONS_EN, 0, "english")
        add(FAKE_RU_TEMPLATES[0], TOPICS_RU, INSTITUTIONS_RU, 1, "roman_urdu")
    rng.shuffle(samples)
    return samples


def train_test_split(samples: list[Sample], test_ratio: float = 0.25,
                     seed: int = 42) -> tuple[list[Sample], list[Sample]]:
    """Stratified, deterministic split."""
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")
    rng = random.Random(seed)
    train, test = [], []
    for label in (0, 1):
        group = [s for s in samples if s.label == label]
        rng.shuffle(group)
        cut = max(1, round(len(group) * test_ratio))
        test.extend(group[:cut])
        train.extend(group[cut:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test
