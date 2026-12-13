"""New concept words for the H-016 confirmatory test (nature vs convention cross-model agreement).
Disjoint from bank v1. 6 categories x 10 words per basis, no emotion/sensation words (D-023)."""
NATURE = {
    "animal": ["tiger", "rabbit", "eagle", "shark", "frog", "spider", "deer", "monkey", "whale", "mouse"],
    "plant": ["oak", "rose", "wheat", "cactus", "moss", "pine", "tulip", "fern", "corn", "bamboo"],
    "substance": ["copper", "silver", "coal", "oil", "clay", "diamond", "oxygen", "carbon", "quartz", "mud"],
    "weather": ["storm", "fog", "lightning", "frost", "flood", "earthquake", "tornado", "rainbow", "hail", "drought"],
    "body": ["lung", "liver", "skin", "tooth", "finger", "muscle", "stomach", "eye", "knee", "nerve"],
    "landform": ["valley", "hill", "cliff", "lake", "cave", "beach", "volcano", "canyon", "glacier", "swamp"],
}
CONVENTION = {
    "institution": ["parliament", "university", "church", "police", "army", "senate", "ministry", "museum", "embassy", "council"],
    "legal": ["verdict", "lawsuit", "treaty", "patent", "license", "warrant", "statute", "crime", "trial", "copyright"],
    "finance": ["dollar", "loan", "salary", "budget", "rent", "mortgage", "profit", "invoice", "pension", "wage"],
    "game": ["football", "poker", "inning", "offside", "touchdown", "foul", "tennis", "baseball", "jackpot", "tournament"],
    "role": ["mayor", "judge", "senator", "queen", "priest", "soldier", "lawyer", "manager", "prince", "sheriff"],
    "civic": ["vote", "passport", "visa", "republic", "province", "nation", "democracy", "census", "ballot", "constitution"],
}
CARRIER = "Here is a word: {}"


def rows():
    out = []
    for basis, D in (("nature", NATURE), ("convention", CONVENTION)):
        for cat, ws in D.items():
            for w in ws:
                out.append(dict(id=f"h016:{w}", type="concept", text=CARRIER.format(w), target=w, category=cat, basis=basis))
    return out
