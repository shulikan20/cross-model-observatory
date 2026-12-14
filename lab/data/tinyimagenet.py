"""Tiny-ImageNet groups for G5 (nature vs convention inside one photo domain). Fixed 2026-12-14 from class NAMES only,
before any model saw these images. Images: data/external/tinyimagenet (HF zh-plus/tiny-imagenet, valid split, 50 per class;
not redistributed). This is an external classification (kind 3 in the brief), a variable, not a claim about models.

convention: membership is defined by a social or institutional role or custom; the look signals that role
natural: animals, plants and fungi, natural scenes
functional: artefacts defined by what they physically do (tools, containers, furniture, appliances)
Excluded: food dishes, sports balls, garments without an institutional role, vehicles and buildings that are not role-marked.
"""
CONVENTION = ["academic gown", "military uniform", "vestment", "police van", "school bus", "altar", "triumphal arch",
              "obelisk", "maypole", "Christmas stocking", "scoreboard", "barbershop", "butcher shop", "confectionery",
              "kimono", "sombrero"]
NATURAL = ["goldfish", "European fire salamander", "bullfrog", "American alligator", "boa constrictor", "scorpion",
           "tarantula", "koala", "jellyfish", "snail", "American lobster", "king penguin", "albatross", "golden retriever",
           "tabby", "lion", "brown bear", "ladybug", "grasshopper", "dragonfly", "monarch", "guinea pig", "hog", "ox",
           "bison", "gazelle", "Arabian camel", "orangutan", "chimpanzee", "African elephant", "lesser panda", "goose",
           "bee", "slug", "alp", "cliff", "coral reef", "lakeside", "seashore", "acorn", "mushroom", "lemon", "banana",
           "pomegranate", "orange", "cauliflower", "bell pepper"]
FUNCTIONAL = ["abacus", "backpack", "barrel", "bathtub", "beaker", "bucket", "candle", "chest", "desk", "dining table",
              "dumbbell", "frying pan", "hourglass", "lampshade", "lawn mower", "plunger", "refrigerator", "rocking chair",
              "sewing machine", "syringe", "teapot", "umbrella", "water jug", "wok", "wooden spoon", "broom", "nail",
              "chain", "binoculars", "stopwatch", "magnetic compass", "sunglasses", "torch", "bannister", "beer bottle",
              "pill bottle", "space heater", "remote control"]
GROUPS = {"convention": CONVENTION, "natural": NATURAL, "functional": FUNCTIONAL}
