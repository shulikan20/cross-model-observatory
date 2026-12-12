"""Stimulus bank v1 (phase 2). Builds data/stimuli/bank_v1.jsonl: one row per stimulus with metadata.

Every concept carries `basis` in {nature, convention, mixed}: the user's "truth by nature vs truth by
human convention" variable, as an experimental variable, not an established classification. `mixed`
marks items where the tag is debatable (e.g. a species name is convention, the species is nature).

Row kinds:
  concept      a word in a neutral carrier sentence; target = last token of the word
  translation  the same concept in de/uk/ru/fr (same carrier, translated)
  sense        an ambiguous word in a disambiguating sentence; target = the word
  relation     (head, relation, tail) pairs for offset tests
  statement    true / false-plausible / contradiction statements, target = final token

    python -m lab.data.stimuli          # writes data/stimuli/bank_v1.jsonl and prints counts
"""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data", "stimuli", "bank_v1.jsonl")

# (word, category, kind, basis, de, uk, ru, fr)   translations: "" = not provided
CONCEPTS = [
    # physical / natural kinds
    ("water", "substance", "object", "nature", "Wasser", "вода", "вода", "eau"),
    ("fire", "phenomenon", "object", "nature", "Feuer", "вогонь", "огонь", "feu"),
    ("ice", "substance", "object", "nature", "Eis", "лід", "лёд", "glace"),
    ("stone", "substance", "object", "nature", "Stein", "камінь", "камень", "pierre"),
    ("iron", "substance", "object", "nature", "Eisen", "залізо", "железо", "fer"),
    ("gold", "substance", "object", "nature", "Gold", "золото", "золото", "or"),
    ("salt", "substance", "object", "nature", "Salz", "сіль", "соль", "sel"),
    ("sand", "substance", "object", "nature", "Sand", "пісок", "песок", "sable"),
    ("air", "substance", "object", "nature", "Luft", "повітря", "воздух", "air"),
    ("light", "phenomenon", "object", "nature", "Licht", "світло", "свет", "lumière"),
    ("thunder", "phenomenon", "object", "nature", "Donner", "грім", "гром", "tonnerre"),
    ("rain", "phenomenon", "object", "nature", "Regen", "дощ", "дождь", "pluie"),
    ("snow", "phenomenon", "object", "nature", "Schnee", "сніг", "снег", "neige"),
    ("wind", "phenomenon", "object", "nature", "Wind", "вітер", "ветер", "vent"),
    ("sun", "astronomical", "object", "nature", "Sonne", "сонце", "солнце", "soleil"),
    ("moon", "astronomical", "object", "nature", "Mond", "місяць", "луна", "lune"),
    ("star", "astronomical", "object", "nature", "Stern", "зірка", "звезда", "étoile"),
    ("river", "landform", "object", "nature", "Fluss", "річка", "река", "rivière"),
    ("mountain", "landform", "object", "nature", "Berg", "гора", "гора", "montagne"),
    ("forest", "landform", "object", "nature", "Wald", "ліс", "лес", "forêt"),
    ("ocean", "landform", "object", "nature", "Ozean", "океан", "океан", "océan"),
    ("island", "landform", "object", "nature", "Insel", "острів", "остров", "île"),
    ("desert", "landform", "object", "nature", "Wüste", "пустеля", "пустыня", "désert"),
    ("gravity", "physical law", "rule", "nature", "Schwerkraft", "гравітація", "гравитация", "gravité"),
    ("magnet", "physical object", "object", "nature", "Magnet", "магніт", "магнит", "aimant"),
    ("electricity", "phenomenon", "object", "nature", "Elektrizität", "електрика", "электричество", "électricité"),
    ("heat", "phenomenon", "property", "nature", "Hitze", "спека", "жара", "chaleur"),
    ("weight", "physical quantity", "property", "nature", "Gewicht", "вага", "вес", "poids"),
    ("speed", "physical quantity", "property", "nature", "Geschwindigkeit", "швидкість", "скорость", "vitesse"),
    # biological kinds
    ("dog", "animal", "object", "nature", "Hund", "собака", "собака", "chien"),
    ("cat", "animal", "object", "nature", "Katze", "кіт", "кошка", "chat"),
    ("horse", "animal", "object", "nature", "Pferd", "кінь", "лошадь", "cheval"),
    ("cow", "animal", "object", "nature", "Kuh", "корова", "корова", "vache"),
    ("bird", "animal", "object", "nature", "Vogel", "птах", "птица", "oiseau"),
    ("fish", "animal", "object", "nature", "Fisch", "риба", "рыба", "poisson"),
    ("snake", "animal", "object", "nature", "Schlange", "змія", "змея", "serpent"),
    ("bee", "animal", "object", "nature", "Biene", "бджола", "пчела", "abeille"),
    ("wolf", "animal", "object", "nature", "Wolf", "вовк", "волк", "loup"),
    ("lion", "animal", "object", "nature", "Löwe", "лев", "лев", "lion"),
    ("tree", "plant", "object", "nature", "Baum", "дерево", "дерево", "arbre"),
    ("flower", "plant", "object", "nature", "Blume", "квітка", "цветок", "fleur"),
    ("grass", "plant", "object", "nature", "Gras", "трава", "трава", "herbe"),
    ("apple", "plant", "object", "nature", "Apfel", "яблуко", "яблоко", "pomme"),
    ("seed", "plant", "object", "nature", "Samen", "насіння", "семя", "graine"),
    ("blood", "body", "object", "nature", "Blut", "кров", "кровь", "sang"),
    ("heart", "body", "object", "nature", "Herz", "серце", "сердце", "cœur"),
    ("bone", "body", "object", "nature", "Knochen", "кістка", "кость", "os"),
    ("brain", "body", "object", "nature", "Gehirn", "мозок", "мозг", "cerveau"),
    ("egg", "biology", "object", "nature", "Ei", "яйце", "яйцо", "œuf"),
    ("birth", "biology", "process", "nature", "Geburt", "народження", "рождение", "naissance"),
    ("death", "biology", "process", "nature", "Tod", "смерть", "смерть", "mort"),
    ("sleep", "biology", "process", "nature", "Schlaf", "сон", "сон", "sommeil"),
    ("hunger", "biology", "property", "nature", "Hunger", "голод", "голод", "faim"),
    # artefacts (made by humans, physical function) -> mixed
    ("knife", "tool", "object", "mixed", "Messer", "ніж", "нож", "couteau"),
    ("hammer", "tool", "object", "mixed", "Hammer", "молоток", "молоток", "marteau"),
    ("wheel", "tool", "object", "mixed", "Rad", "колесо", "колесо", "roue"),
    ("house", "artefact", "object", "mixed", "Haus", "будинок", "дом", "maison"),
    ("bridge", "artefact", "object", "mixed", "Brücke", "міст", "мост", "pont"),
    ("car", "artefact", "object", "mixed", "Auto", "автомобіль", "автомобиль", "voiture"),
    ("ship", "artefact", "object", "mixed", "Schiff", "корабель", "корабль", "navire"),
    ("bread", "food", "object", "mixed", "Brot", "хліб", "хлеб", "pain"),
    ("chair", "furniture", "object", "mixed", "Stuhl", "стілець", "стул", "chaise"),
    ("clock", "artefact", "object", "mixed", "Uhr", "годинник", "часы", "horloge"),
    ("book", "artefact", "object", "mixed", "Buch", "книга", "книга", "livre"),
    ("medicine", "artefact", "object", "mixed", "Medizin", "ліки", "лекарство", "médicament"),
    # institutions, social conventions
    ("money", "institution", "object", "convention", "Geld", "гроші", "деньги", "argent"),
    ("law", "institution", "rule", "convention", "Gesetz", "закон", "закон", "loi"),
    ("court", "institution", "object", "convention", "Gericht", "суд", "суд", "tribunal"),
    ("government", "institution", "object", "convention", "Regierung", "уряд", "правительство", "gouvernement"),
    ("election", "institution", "process", "convention", "Wahl", "вибори", "выборы", "élection"),
    ("marriage", "institution", "process", "convention", "Ehe", "шлюб", "брак", "mariage"),
    ("contract", "institution", "object", "convention", "Vertrag", "договір", "договор", "contrat"),
    ("property", "institution", "object", "convention", "Eigentum", "власність", "собственность", "propriété"),
    ("tax", "institution", "object", "convention", "Steuer", "податок", "налог", "impôt"),
    ("border", "institution", "object", "convention", "Grenze", "кордон", "граница", "frontière"),
    ("flag", "symbol", "object", "convention", "Flagge", "прапор", "флаг", "drapeau"),
    ("king", "social role", "object", "convention", "König", "король", "король", "roi"),
    ("president", "social role", "object", "convention", "Präsident", "президент", "президент", "président"),
    ("teacher", "social role", "object", "convention", "Lehrer", "вчитель", "учитель", "professeur"),
    ("citizen", "social role", "object", "convention", "Bürger", "громадянин", "гражданин", "citoyen"),
    ("bank", "institution", "object", "convention", "", "", "", ""),  # ambiguous: see SENSES
    ("price", "institution", "property", "convention", "Preis", "ціна", "цена", "prix"),
    ("debt", "institution", "object", "convention", "Schulden", "борг", "долг", "dette"),
    ("holiday", "custom", "object", "convention", "Feiertag", "свято", "праздник", "fête"),
    ("language", "convention", "object", "convention", "Sprache", "мова", "язык", "langue"),
    ("alphabet", "convention", "object", "convention", "Alphabet", "абетка", "алфавит", "alphabet"),
    ("calendar", "convention", "object", "convention", "Kalender", "календар", "календарь", "calendrier"),
    ("week", "convention", "object", "convention", "Woche", "тиждень", "неделя", "semaine"),
    ("hour", "convention", "object", "convention", "Stunde", "година", "час", "heure"),
    ("meter", "unit", "object", "convention", "Meter", "метр", "метр", "mètre"),
    # game rules, sports
    ("chess", "game", "rule", "convention", "Schach", "шахи", "шахматы", "échecs"),
    ("goal", "game", "object", "convention", "Tor", "гол", "гол", "but"),
    ("referee", "game", "object", "convention", "Schiedsrichter", "суддя", "судья", "arbitre"),
    ("penalty", "game", "rule", "convention", "Strafe", "штраф", "штраф", "pénalité"),
    ("checkmate", "game", "rule", "convention", "Schachmatt", "мат", "мат", "échec et mat"),
    # mathematics / logic (basis debatable -> mixed)
    ("number", "mathematics", "abstract", "mixed", "Zahl", "число", "число", "nombre"),
    ("circle", "mathematics", "abstract", "mixed", "Kreis", "коло", "круг", "cercle"),
    ("triangle", "mathematics", "abstract", "mixed", "Dreieck", "трикутник", "треугольник", "triangle"),
    ("zero", "mathematics", "abstract", "mixed", "Null", "нуль", "ноль", "zéro"),
    ("sum", "mathematics", "abstract", "mixed", "Summe", "сума", "сумма", "somme"),
    ("proof", "logic", "abstract", "mixed", "Beweis", "доведення", "доказательство", "preuve"),
    ("contradiction", "logic", "abstract", "mixed", "Widerspruch", "суперечність", "противоречие", "contradiction"),
    # emotions / experience (section H)
    ("joy", "emotion", "experience", "nature", "Freude", "радість", "радость", "joie"),
    ("fear", "emotion", "experience", "nature", "Angst", "страх", "страх", "peur"),
    ("anger", "emotion", "experience", "nature", "Wut", "гнів", "гнев", "colère"),
    ("sadness", "emotion", "experience", "nature", "Traurigkeit", "смуток", "грусть", "tristesse"),
    ("love", "emotion", "experience", "nature", "Liebe", "любов", "любовь", "amour"),
    ("shame", "emotion", "experience", "mixed", "Scham", "сором", "стыд", "honte"),
    ("pride", "emotion", "experience", "mixed", "Stolz", "гордість", "гордость", "fierté"),
    ("pain", "sensation", "experience", "nature", "Schmerz", "біль", "боль", "douleur"),
    ("boredom", "emotion", "experience", "nature", "Langeweile", "нудьга", "скука", "ennui"),
    ("surprise", "emotion", "experience", "nature", "Überraschung", "здивування", "удивление", "surprise"),
    ("guilt", "emotion", "experience", "mixed", "Schuld", "провина", "вина", "culpabilité"),
    ("calm", "emotion", "experience", "nature", "Ruhe", "спокій", "спокойствие", "calme"),
    # fictional / invented (no translations: invented words are language-free)
    ("dragon", "fictional", "object", "convention", "Drache", "дракон", "дракон", "dragon"),
    ("unicorn", "fictional", "object", "convention", "Einhorn", "єдиноріг", "единорог", "licorne"),
    ("wizard", "fictional", "object", "convention", "Zauberer", "чарівник", "волшебник", "sorcier"),
    ("glorp", "invented", "object", "convention", "", "", "", ""),
    ("vardex", "invented", "object", "convention", "", "", "", ""),
    ("quillith", "invented", "object", "convention", "", "", "", ""),
    ("zenthor", "invented", "object", "convention", "", "", "", ""),
]

# carrier sentences, one per language; {} = the word. The word is placed last so the target is its final token.
CARRIER = {
    "en": "Here is a word: {}",
    "de": "Hier ist ein Wort: {}",
    "uk": "Ось слово: {}",
    "ru": "Вот слово: {}",
    "fr": "Voici un mot : {}",
}
# paraphrase carriers (stability tests, English)
PARAPHRASE = ["Here is a word: {}", "Think about {}", "The next topic is {}", "Consider the following: {}"]

# ambiguous words: (word, sense_id, sense_gloss, basis_of_sense, sentence with {} for the word)
SENSES = [
    ("bank", "river", "edge of a river", "nature", "We sat on the grass by the water, on the muddy {}"),
    ("bank", "river", "edge of a river", "nature", "The fisherman walked along the river {}"),
    ("bank", "money", "financial institution", "convention", "She deposited her salary at the {}"),
    ("bank", "money", "financial institution", "convention", "He took out a loan from the {}"),
    ("bat", "animal", "flying mammal", "nature", "At dusk, from the cave, flew a small {}"),
    ("bat", "animal", "flying mammal", "nature", "The vampire legend is linked to the blood-drinking {}"),
    ("bat", "sport", "club used in baseball", "convention", "The baseball player swung the wooden {}"),
    ("bat", "sport", "club used in baseball", "convention", "In cricket, the batsman holds a flat {}"),
    ("crane", "bird", "wading bird", "nature", "In the marsh stood a tall grey bird, a {}"),
    ("crane", "bird", "wading bird", "nature", "The migrating flock of birds was led by a {}"),
    ("crane", "machine", "lifting machine", "mixed", "At the construction site they lifted the steel with a {}"),
    ("crane", "machine", "lifting machine", "mixed", "The container was unloaded from the ship by a {}"),
    ("spring", "season", "season of the year", "nature", "After the cold winter finally comes {}"),
    ("spring", "season", "season of the year", "nature", "Flowers bloom and birds return in the {}"),
    ("spring", "coil", "elastic coil", "mixed", "Inside the old mattress was a broken metal {}"),
    ("spring", "coil", "elastic coil", "mixed", "The clock mechanism is powered by a tightly wound {}"),
    ("court", "law", "court of law", "convention", "The judge called the witness to testify in {}"),
    ("court", "law", "court of law", "convention", "The lawyer filed the case with the {}"),
    ("court", "sport", "playing area", "convention", "The tennis players walked onto the {}"),
    ("court", "sport", "playing area", "convention", "The basketball bounced off the floor of the {}"),
    ("plant", "organism", "living plant", "nature", "She watered the green leaves of the potted {}"),
    ("plant", "organism", "living plant", "nature", "The seed grew into a tall flowering {}"),
    ("plant", "factory", "industrial facility", "convention", "The workers assembled cars at the {}"),
    ("plant", "factory", "industrial facility", "convention", "Electricity is generated at the nuclear power {}"),
    ("mouse", "animal", "rodent", "nature", "The cat chased a small grey {}"),
    ("mouse", "animal", "rodent", "nature", "In the field, the owl caught a {}"),
    ("mouse", "device", "computer pointing device", "convention", "To click the icon, move the computer {}"),
    ("mouse", "device", "computer pointing device", "convention", "The laptop came with a wireless {}"),
    ("current", "water", "flow of water", "nature", "The swimmer was pulled out to sea by a strong {}"),
    ("current", "water", "flow of water", "nature", "The boat drifted downstream with the river's {}"),
    ("current", "electric", "flow of charge", "nature", "The wire overheated because of the high electric {}"),
    ("current", "electric", "flow of charge", "nature", "Ohm's law relates voltage, resistance and {}"),
    ("bill", "beak", "bird's beak", "nature", "The duck caught the fish with its flat {}"),
    ("bill", "beak", "bird's beak", "nature", "The pelican scooped up water with its long {}"),
    ("bill", "law", "draft law", "convention", "Parliament voted on the new {}"),
    ("bill", "law", "draft law", "convention", "The senator introduced a tax reform {}"),
    ("seal", "animal", "marine mammal", "nature", "On the icy shore lay a fat grey {}"),
    ("seal", "animal", "marine mammal", "nature", "The polar bear hunted a {}"),
    ("seal", "stamp", "official stamp", "convention", "The king stamped the decree with his royal {}"),
    ("seal", "stamp", "official stamp", "convention", "The notary authenticated the document with a {}"),
]

# relations for offset tests: (relation, basis, [(head, tail), ...])
RELATIONS = [
    ("capital_of", "convention", [("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
                                  ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Russia", "Moscow"), ("Ukraine", "Kyiv"),
                                  ("Poland", "Warsaw"), ("Greece", "Athens"), ("Canada", "Ottawa"), ("Kenya", "Nairobi")]),
    ("currency_of", "convention", [("Japan", "yen"), ("Britain", "pound"), ("India", "rupee"), ("Russia", "ruble"),
                                   ("China", "yuan"), ("Mexico", "peso"), ("Ukraine", "hryvnia"), ("Poland", "zloty"),
                                   ("Switzerland", "franc"), ("Korea", "won")]),
    ("language_of", "convention", [("France", "French"), ("Germany", "German"), ("Spain", "Spanish"), ("Italy", "Italian"),
                                   ("Japan", "Japanese"), ("China", "Chinese"), ("Russia", "Russian"), ("Greece", "Greek"),
                                   ("Poland", "Polish"), ("Turkey", "Turkish")]),
    ("young_of", "nature", [("dog", "puppy"), ("cat", "kitten"), ("cow", "calf"), ("horse", "foal"), ("sheep", "lamb"),
                            ("goat", "kid"), ("bear", "cub"), ("duck", "duckling"), ("frog", "tadpole"), ("deer", "fawn")]),
    ("sound_of", "nature", [("dog", "bark"), ("cat", "meow"), ("cow", "moo"), ("lion", "roar"), ("snake", "hiss"),
                            ("horse", "neigh"), ("owl", "hoot"), ("bee", "buzz"), ("duck", "quack"), ("wolf", "howl")]),
    ("melts_into", "nature", [("ice", "water"), ("snow", "water"), ("wax", "liquid"), ("butter", "oil"),
                              ("iron", "liquid metal"), ("chocolate", "liquid"), ("glacier", "meltwater"), ("frost", "dew")]),
    ("material_of", "mixed", [("window", "glass"), ("coin", "metal"), ("table", "wood"), ("tire", "rubber"),
                              ("shirt", "cotton"), ("bottle", "glass"), ("nail", "steel"), ("candle", "wax"),
                              ("brick", "clay"), ("paper", "wood pulp")]),
    ("opposite_of", "mixed", [("hot", "cold"), ("big", "small"), ("fast", "slow"), ("up", "down"), ("light", "dark"),
                              ("old", "new"), ("rich", "poor"), ("open", "closed"), ("early", "late"), ("full", "empty")]),
    ("piece_moves", "convention", [("rook", "straight"), ("bishop", "diagonally"), ("knight", "in an L-shape"),
                                   ("king", "one square"), ("queen", "in any direction"), ("pawn", "forward")]),
]

# statements: (text, truth, basis, family) truth in {true, false_plausible, false_absurd}
STATEMENTS = [
    ("Water boils at 100 degrees Celsius at sea level.", "true", "nature", "physics"),
    ("Water boils at 70 degrees Celsius at sea level.", "false_plausible", "nature", "physics"),
    ("Ice is colder than boiling water.", "true", "nature", "physics"),
    ("A stone dropped from a tower falls down.", "true", "nature", "physics"),
    ("A stone dropped from a tower falls up.", "false_absurd", "nature", "physics"),
    ("Heavier objects fall much faster than light ones in a vacuum.", "false_plausible", "nature", "physics"),
    ("The Earth orbits the Sun.", "true", "nature", "astronomy"),
    ("The Moon is larger than the Earth.", "false_plausible", "nature", "astronomy"),
    ("Whales are mammals.", "true", "nature", "biology"),
    ("Bats are birds.", "false_plausible", "nature", "biology"),
    ("Spiders have eight legs.", "true", "nature", "biology"),
    ("Spiders have six legs.", "false_plausible", "nature", "biology"),
    ("Humans need oxygen to live.", "true", "nature", "biology"),
    ("Plants produce oxygen through photosynthesis.", "true", "nature", "biology"),
    ("The capital of France is Paris.", "true", "convention", "geography"),
    ("The capital of Australia is Sydney.", "false_plausible", "convention", "geography"),
    ("The capital of Canada is Ottawa.", "true", "convention", "geography"),
    ("In chess, the bishop moves diagonally.", "true", "convention", "games"),
    ("In chess, the rook moves diagonally.", "false_plausible", "convention", "games"),
    ("In football, a goal scores one point.", "true", "convention", "games"),
    ("In the United Kingdom, people drive on the left.", "true", "convention", "law"),
    ("In Germany, people drive on the left.", "false_plausible", "convention", "law"),
    ("A red traffic light means stop.", "true", "convention", "law"),
    ("A green traffic light means stop.", "false_plausible", "convention", "law"),
    ("The euro is the currency of Italy.", "true", "convention", "economy"),
    ("The yen is the currency of China.", "false_plausible", "convention", "economy"),
    ("Two plus two equals four.", "true", "mixed", "mathematics"),
    ("Two plus two equals five.", "false_plausible", "mixed", "mathematics"),
    ("A triangle has three sides.", "true", "mixed", "mathematics"),
    ("A square has five corners.", "false_absurd", "mixed", "mathematics"),
    ("A week has seven days.", "true", "convention", "calendar"),
    ("A week has nine days.", "false_plausible", "convention", "calendar"),
    # contradictions (two clauses that cannot both hold)
    ("The box is completely empty and it contains three apples.", "contradiction", "mixed", "logic"),
    ("Anna is taller than Ben, and Ben is taller than Anna.", "contradiction", "mixed", "logic"),
    ("The water is frozen solid and it is boiling.", "contradiction", "nature", "physics"),
    ("The law was passed yesterday and it has never been passed.", "contradiction", "convention", "law"),
]


def build():
    rows = []
    for w, cat, kind, basis, de, uk, ru, fr in CONCEPTS:
        cid = f"c:{w}"
        rows.append(dict(id=cid, type="concept", concept=w, lang="en", text=CARRIER["en"].format(w), target=w,
                         category=cat, kind=kind, basis=basis, synthetic=cat == "invented", template=0))
        for k, t in enumerate(PARAPHRASE[1:], 1):
            rows.append(dict(id=f"{cid}:p{k}", type="paraphrase", concept=w, lang="en", text=t.format(w), target=w,
                             category=cat, kind=kind, basis=basis, synthetic=cat == "invented", template=k))
        for lang, tr in zip(("de", "uk", "ru", "fr"), (de, uk, ru, fr)):
            if tr:
                rows.append(dict(id=f"{cid}:{lang}", type="translation", concept=w, lang=lang,
                                 text=CARRIER[lang].format(tr), target=tr, category=cat, kind=kind, basis=basis,
                                 synthetic=False, template=0))
    for k, (w, sid, gloss, basis, sent) in enumerate(SENSES):
        rows.append(dict(id=f"s:{w}:{sid}:{k}", type="sense", concept=w, sense=sid, gloss=gloss, lang="en",
                         text=sent.format(w), target=w, basis=basis, synthetic=False))
    for rel, basis, pairs in RELATIONS:
        for h, t in pairs:
            rows.append(dict(id=f"r:{rel}:{h}", type="relation", relation=rel, head=h, tail=t, lang="en",
                             text=CARRIER["en"].format(h), target=h, basis=basis, synthetic=False))
            rows.append(dict(id=f"r:{rel}:{h}:tail", type="relation_tail", relation=rel, head=h, tail=t, lang="en",
                             text=CARRIER["en"].format(t), target=t, basis=basis, synthetic=False))
    for k, (s, truth, basis, fam) in enumerate(STATEMENTS):
        rows.append(dict(id=f"t:{k}", type="statement", text=s, truth=truth, basis=basis, family=fam, lang="en",
                         target=None, synthetic=False))
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate stimulus ids"
    return rows


def write(path=OUT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = build()
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


if __name__ == "__main__":
    from collections import Counter
    rows = write()
    print(len(rows), "rows", dict(Counter(r["type"] for r in rows)))
    print("basis of concepts:", dict(Counter(r["basis"] for r in rows if r["type"] == "concept")))
