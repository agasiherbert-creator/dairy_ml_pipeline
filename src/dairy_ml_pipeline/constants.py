"""Centralized mappings, lookup dictionaries, and visual constants."""

R_EARTH_KM = 6371.0088

COUNTRY_MAP = {
    10: "Tanzania",
    11: "Kenya",
    12: "Ethiopia",
    15: "Uganda",
}

FARM_MAP = {
    1: "Small Scale Farm",
    2: "Large Scale Farm",
    3: "Medium Scale Farm",
}

BREED_MAP = {
    0: "Unknown", -66: "Others", 1: "Ankole", 2: "Arsi", 3: "Ayrshire", 4: "Begait",
    5: "Boran", 6: "Brown Swiss ", 7: "Fogera", 8: "Guernsey", 9: "Holstein Friesian",
    10: "Iringa Red", 11: "Jersey", 12: "Masaai", 13: "Mbulu", 14: "Mpwapwa",
    15: "Sahiwal", 16: "Sheko", 17: "Simmental", 18: "Singida White", 19: "Sukuma",
    20: "Tanzania Short Horn Zebu", 21: "Tarime", 22: "Ufipa", 23: "Unknown",
    24: "Zebu", 25: "Holstein", 26: "Local Zebu", 27: "Ethiopian highland zebu",
    28: "Afar / Kereyu", 30: "Horro", 31: "Gamo Gofa", 33: "Holstein-Friesian crosses",
    34: "Jersey crosses", 35: "Aberdeen Angus", 36: "Brahman", 37: "Hereford",
    38: "Santa Gertrudis", 39: "Fleckvieh", 40: "Nganda", 41: "N'Dama", 42: "Red Poll",
    43: "Charolaise", 67: "Ayrshire crosses", 68: "Sahiwal crosses", 71: "Guernsey crosses",
    72: "Australian Illawarra Shorthorn", 73: "Girolando", 74: "Milking Shorthorn",
    75: "Meuse Rhine Issel", 76: "Scandinavian Red", 77: "Montbéliarde", 78: "Arado",
    79: "Gir", 80: "Friesian", 81: "Bunaji", 82: "Gudali", 83: "Red Bororo", 84: "Azwak",
    85: "Limousine", 86: "Piemontese", 87: "Brangus", 88: "Magic", 89: "Lulu", 90: "Siri",
    91: "Achhami", 92: "Khaila", 93: "Terai", 94: "Pahadi", 95: "Lime", 96: "Parkote",
    97: "Gaddi", 98: "Terai", 99: "Murrah", 100: "Nili Ravi", 101: "Murrah - Lime",
    102: "Murrah - Terai", 103: "Murrah - Parkote", 104: "Gaddi - Nili Ravi",
    105: "Milking Gyr", 106: "Kobe (Wagyu)", 107: "Mons Mara", 108: "Nelore", 109: "Nelore Mocho",
}

BREED_GROUP_MAP = {
    "Holstein Friesian": "Holstein Friesian",
    "Sahiwal": "Sahiwal",
    "Holstein-Friesian crosses": "Holstein Friesian",
    "Sahiwal crosses": "Sahiwal",
    "Ayrshire": "Ayrshire",
    "Unknown": "Unknown",
    "Ethiopian highland zebu": "Ethiopian highland zebu",
    "Jersey": "Jersey",
    "Ankole": "Ankole",
    "Others": "Unknown",
    "Iringa Red": "Others_local",
    "Boran": "Others_exotic",
    "Local Zebu": "Others_local",
    "Guernsey": "Others_exotic",
    "Ayrshire crosses": "Ayrshire",
    "Jersey crosses": "Jersey",
    "Arsi": "Others_local",
    "Brown Swiss ": "Others_exotic",
    "Fogera": "Others_local",
    "Begait": "Others_local",
    "Zebu": "Others_local",
    "Arado": "Others_local",
    "Gir": "Others_exotic",
    "Sheko": "Others_local",
    "Friesian": "Others_exotic",
    "Red Poll": "Others_exotic",
    "Tanzania Short Horn Zebu": "Others_local",
    "Guernsey crosses": "Others_exotic",
    "Scandinavian Red": "Others_exotic",
    "Nganda": "Others_local",
    "Horro": "Others_local",
    "Afar / Kereyu": "Others_local",
    "Magic": "Others_exotic",
    "Fleckvieh": "Others_exotic",
    "Simmental": "Others_exotic",
    "Mpwapwa": "Others_local",
    "Masaai": "Others_local",
    "Mbulu": "Others_local",
    "Charolaise": "Others_exotic",
    "Hereford": "Others_exotic",
    "Girolando": "Others_exotic",
    "Holstein": "Others_exotic",
    "Tarime": "Others_local",
    "Limousine": "Others_exotic",
    "Brahman": "Others_exotic",
    "Ufipa": "Others_local",
    "Gamo Gofa": "Others_local",
    "Meuse Rhine Issel": "Others_exotic",
    "Australian Illawarra Shorthorn": "Others_exotic",
    "Aberdeen Angus": "Others_exotic",
}

ANIMAL_TYPE_MAP = {
    1: "Heifer", 2: "Cow", 3: "Male Calf", 4: "Female Calf",
    5: "Bull", 6: "AI Straw", 7: "Unknown", 8: "Heifer - Buffalo",
    9: "Mature female Buffalo", 10: "Male Calf - Buffalo",
    11: "Female Calf - Buffalo", 12: "Bull - Buffalo",
}

BCS_MAP = {1: "Poor", 2: "Moderate", 3: "Good", 4: "Fat", 5: "Grossly Fat"}

BREED_COMP_MAP = {
    1: "Pure bred", 2: ">75%", 3: "50%", 4: "25%",
    5: "Dont know", -66.0: "Dont know", 9.0: "Dont know",
}

FEED_MAP = {
    "1": "Concentrate mixes",
    "2": "Tef straw",
    "3": "Wheat bran/Furshika",
    "4": "Wheatshort/Furshikelo",
    "5": "Maize stover",
    "6": "Wheat straw",
    "7": "Maize Middling",
}
