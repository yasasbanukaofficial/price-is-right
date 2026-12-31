import json, re

from .constants import (
    MAX_PRICE,
    MAX_TEXT_EACH,
    MAX_TEXT_TOTAL,
    MIN_CHARS,
    MIN_PRICE,
    REMOVALS,
)

def simplify(text_list):
    """
    Return a simplified string without too much whitespace and limited to MAX_TEXT characters
    """
    if isinstance(text_list, list):
        text_list = " ".join(map(str, text_list))

    return (
        str(text_list)
        .replace("\n", " ")
        .replace("\r", "")
        .replace("\t", "")
        .replace("w/", "")
        .replace("  ", " ")
        .strip()[:MAX_TEXT_EACH]
    )

def get_weight(details):
    """
    Returns a weight for the item.
    """
    weight_str = details.get("Item Weight")
    if weight_str:
        parts = weight_str.split(" ")
        amount = float(parts[0])
        unit = parts[1].lower()
        if unit in ["pounds", "pound", "lb", "lbs"]:
            return amount # convert to pounds
        elif unit in ["ounces", "ounce", "oz"]:
            return amount / 16 # convert to pounds
        elif unit in ["kilograms", "kilogram", "kg"]:
            return amount * 2.20462 # convert to pounds
        elif unit in ["grams", "gram", "g"]:
            return amount / 453.592 # convert to pounds
    return 0

def scrub(title, description, features, average_rating, details) -> str:
    """
    Scrubs the data to remove any unwanted characters and formats it into a string.
    """
    for remove in REMOVALS:
        if remove in details:
            details.pop(remove, None)
    result = f"{title}\n"
    if description:
        result += simplify(description) + "\n"
    if features:
        result += simplify(features) + "\n"
    if average_rating:
        result += f"Average rating: {average_rating}\n"
    if details:
        result += json.dumps(details) + "\n"
        
    # Remove any markdown links, images, or alphanumeric strings that contain both letters and numbers.
    result = re.sub(r"!?\[[^\]\n]*\]\([^)\n]*\)|!?\[[^\]\n]*\]\[[^\]\n]*\]|\b(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]+\b", " ", result)
    result = re.sub(r"\([ \t]*Model[ \t]*(?:/[ \t]*)*\)|\([ \t]*\)|(?:/[ \t]*){2,}", " ", result, flags=re.I)
    return re.sub(r"[ \t]+", " ", result).strip()[:MAX_TEXT_TOTAL]

def parse(cls, datapoint, category):
    try:
        price = float(datapoint["price"])
    except (TypeError, ValueError):
        return None
    if MIN_PRICE <= price <= MAX_PRICE:
        title = datapoint["title"]
        description = datapoint["description"]
        features = datapoint["features"]
        average_rating = datapoint["average_rating"]
        details = json.loads(datapoint["details"])
        weight = get_weight(details)
        full = scrub(
            title=title,
            description=description,
            features=features,
            average_rating=average_rating,
            details=details,
        )
        if len(full) >= MIN_CHARS:
            return cls(
                title=title,
                price=price,
                category=category,
                full=full,
                weight=weight,
            )
