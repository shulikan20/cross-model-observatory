"""CIFAR-100 classes for the vision experiments (G). Images: data/external/cifar100 (HF uoft-cs/cifar100, test split;
not redistributed). Class split per coarse superclass, seeded: 3 fine classes explore, 2 held out (D-024)."""
import numpy as np

FINE = ["apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle", "bowl", "boy",
        "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
        "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur", "dolphin", "elephant", "flatfish", "forest",
        "fox", "girl", "hamster", "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion", "lizard",
        "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse", "mushroom", "oak_tree", "orange", "orchid",
        "otter", "palm_tree", "pear", "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine", "possum",
        "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper",
        "snail", "snake", "spider", "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone",
        "television", "tiger", "tractor", "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf",
        "woman", "worm"]
COARSE = ["aquatic_mammals", "fish", "flowers", "food_containers", "fruit_and_vegetables", "household_electrical_devices",
          "household_furniture", "insects", "large_carnivores", "large_man-made_outdoor_things",
          "large_natural_outdoor_scenes", "large_omnivores_and_herbivores", "medium_mammals", "non-insect_invertebrates",
          "people", "reptiles", "small_mammals", "trees", "vehicles_1", "vehicles_2"]
ARTIFACT = {"food_containers", "household_electrical_devices", "household_furniture", "large_man-made_outdoor_things",
            "vehicles_1", "vehicles_2"}
WORD = {"aquarium_fish": "aquarium fish", "lawn_mower": "lawn mower", "maple_tree": "maple tree", "oak_tree": "oak tree",
        "palm_tree": "palm tree", "pickup_truck": "pickup truck", "pine_tree": "pine tree", "sweet_pepper": "sweet pepper",
        "willow_tree": "willow tree", "ray": "stingray", "plain": "grassland"}  # 'ray' and 'plain' are ambiguous words


def word(fine):
    return WORD.get(fine, fine)


def split(fine_to_coarse, seed=0):
    """{fine index: 'explore' | 'test'}: per coarse class, a seeded 3/2 split of its 5 fine classes."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in range(20):
        fs = sorted(f for f, cc in fine_to_coarse.items() if cc == c)
        p = rng.permutation(fs)
        for k, f in enumerate(p):
            out[int(f)] = "explore" if k < 3 else "test"
    return out
