import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


THEMEALDB_API = "https://www.themealdb.com/api/json/v1/1"
USDA_API = "https://api.nal.usda.gov/fdc/v1"
CATALOG_SEARCH_TERMS = (
    "chicken",
    "pasta",
    "salmon",
    "beef",
    "curry",
    "bean",
    "tofu",
    "vegetarian",
)

SUBSTITUTIONS = {
    "buttermilk": ("Milk + lemon juice", "Add 1 tablespoon lemon juice per cup of milk; rest 5 minutes."),
    "chicken": ("Firm tofu or chickpeas", "Use an equal volume; adjust cooking time and season to taste."),
    "chicken stock": ("Vegetable stock", "Swap cup for cup; check the label for allergens."),
    "cream": ("Coconut milk or unsweetened oat cream", "Use the same volume; expect a different flavor."),
    "egg": ("Ground flaxseed + water", "For baking: mix 1 tablespoon flax with 3 tablespoons water per egg; rest 5 minutes."),
    "fish sauce": ("Tamari + lime", "Start with half the amount and adjust to taste; this changes the flavor."),
    "milk": ("Unsweetened oat or soy milk", "Use the same volume; choose an unsweetened version."),
    "parmesan": ("Nutritional yeast", "Start with half the amount and add to taste."),
    "peanut": ("Sunflower seed butter", "Use an equal amount; verify allergy safety on the label."),
    "pork": ("Mushrooms or firm tofu", "Use an equal volume; cook until browned and adjust seasoning."),
    "rice": ("Quinoa", "Use the same dry volume and follow the package cook time."),
    "sour cream": ("Plain unsweetened yogurt", "Use an equal amount; choose dairy-free yogurt if needed."),
    "soy sauce": ("Tamari or coconut aminos", "Use an equal amount; verify the gluten-free label if needed."),
    "tofu": ("Tempeh or chickpeas", "Use an equal volume; adjust cooking time and seasoning."),
    "wheat flour": ("A 1:1 gluten-free baking blend", "Use a blend formulated for the recipe; results can differ."),
}

ANIMAL_INGREDIENTS = (
    "beef", "pork", "chicken", "turkey", "duck", "lamb", "mutton", "bacon",
    "ham", "sausage", "fish", "salmon", "tuna", "anchovy", "shrimp", "prawn",
    "crab", "lobster", "seafood", "oyster", "mussel", "clam", "gelatin",
    "fish sauce", "chicken stock", "beef stock", "bone broth",
)
DAIRY_EGG_HONEY = (
    "milk", "cream", "butter", "cheese", "yogurt", "yoghurt", "whey",
    "casein", "ghee", "egg", "honey",
)
GLUTEN_INGREDIENTS = (
    "wheat", "flour", "pasta", "noodle", "bread", "barley", "rye",
    "couscous", "semolina", "bulgur", "breadcrumbs", "soy sauce", "malt",
)
PROTEIN_INGREDIENTS = (
    "chicken", "beef", "pork", "turkey", "fish", "salmon", "tuna", "shrimp",
    "egg", "tofu", "tempeh", "lentil", "bean", "chickpea", "peanut",
    "almond", "cashew", "cheese", "yogurt", "yoghurt",
)

INGREDIENT_ALIASES = {
    "aubergine": "eggplant",
    "bell pepper": "pepper",
    "capsicum": "pepper",
    "chickpeas": "chickpea",
    "chilli": "chili",
    "chillies": "chili",
    "cilantro": "coriander",
    "garbanzo beans": "chickpea",
    "green onions": "spring onion",
    "scallion": "spring onion",
    "scallions": "spring onion",
    "spring onions": "spring onion",
    "zucchini": "courgette",
}

MACRO_IDS = {
    "203": "protein_g",
    "204": "fat_g",
    "205": "carbohydrate_g",
    "208": "calories",
}


class RecipeSourceError(Exception):
    pass


def fetch_meal_search(search_term, timeout=15):
    url = f"{THEMEALDB_API}/search.php?s={urllib.parse.quote(search_term)}"
    request = urllib.request.Request(url, headers={"User-Agent": "mise-recipe-assistant/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict) or "meals" not in payload:
        raise RecipeSourceError(f"TheMealDB returned an unexpected response for '{search_term}'.")
    return payload.get("meals") or []


def load_catalog(search_terms=CATALOG_SEARCH_TERMS, fetcher=fetch_meal_search):
    meals_by_id = {}
    errors = []
    with ThreadPoolExecutor(max_workers=min(8, len(search_terms))) as executor:
        futures = {executor.submit(fetcher, term): term for term in search_terms}
        for future in as_completed(futures):
            term = futures[future]
            try:
                meals = future.result()
            except (
                RecipeSourceError,
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
            ) as error:
                errors.append(f"{term}: {error}")
                continue
            for meal in meals:
                meal_id = meal.get("idMeal")
                if meal_id and meal.get("strMeal"):
                    meals_by_id[meal_id] = meal
    recipes = [parse_meal(meal) for meal in meals_by_id.values()]
    recipes.sort(key=lambda recipe: recipe["name"].casefold())
    return recipes, errors


def parse_meal(meal):
    ingredients = []
    for index in range(1, 21):
        name = (meal.get(f"strIngredient{index}") or "").strip()
        if not name:
            continue
        ingredients.append(
            {
                "name": name,
                "measure": (meal.get(f"strMeasure{index}") or "").strip(),
            }
        )

    raw_instructions = (meal.get("strInstructions") or "").strip()
    steps = [
        re.sub(r"\s+", " ", part).strip()
        for part in re.split(r"(?:\r?\n)+|(?<=[.!?])\s+", raw_instructions)
        if part.strip()
    ]
    return {
        "id": str(meal.get("idMeal", "")),
        "name": (meal.get("strMeal") or "Untitled recipe").strip(),
        "image": (meal.get("strMealThumb") or "").strip(),
        "cuisine": (meal.get("strArea") or "Not specified").strip(),
        "category": (meal.get("strCategory") or "Not specified").strip(),
        "tags": [tag.strip() for tag in (meal.get("strTags") or "").split(",") if tag.strip()],
        "ingredients": ingredients,
        "steps": steps,
        "source_url": (meal.get("strSource") or "").strip(),
        "source_name": "TheMealDB",
    }


def normalize_ingredient(value):
    text = re.sub(r"[^a-z0-9\s-]", " ", str(value).casefold())
    text = re.sub(r"\s+", " ", text).strip()
    if text in INGREDIENT_ALIASES:
        return INGREDIENT_ALIASES[text]
    return text


def ingredients_match(pantry_item, recipe_item):
    pantry = normalize_ingredient(pantry_item)
    recipe = normalize_ingredient(recipe_item)
    if not pantry or not recipe:
        return False
    if pantry == recipe or pantry in recipe or recipe in pantry:
        return True
    pantry_words = set(pantry.split())
    recipe_words = set(recipe.split())
    return bool(pantry_words & recipe_words) and min(len(pantry_words), len(recipe_words)) == 1


def contains_ingredient_term(text, term):
    pluralized = re.escape(term).replace(r"\ ", r"\s+")
    return re.search(
        rf"(?<![a-z]){pluralized}(?:s|es)?(?![a-z])",
        text,
    ) is not None


def match_ingredients(recipe, pantry):
    matched = []
    missing = []
    for ingredient in recipe["ingredients"]:
        target = matched if any(
            ingredients_match(item, ingredient["name"]) for item in pantry
        ) else missing
        target.append(ingredient)
    return matched, missing


def dietary_labels(recipe):
    ingredient_text = " ".join(
        normalize_ingredient(item["name"]) for item in recipe["ingredients"]
    )
    tags_text = " ".join(normalize_ingredient(tag) for tag in recipe.get("tags", []))
    has_animal = any(contains_ingredient_term(ingredient_text, term) for term in ANIMAL_INGREDIENTS)
    has_dairy_egg_honey = any(
        contains_ingredient_term(ingredient_text, term) for term in DAIRY_EGG_HONEY
    )
    labels = []
    if not has_animal:
        labels.append("Vegetarian")
        if not has_dairy_egg_honey:
            labels.append("Vegan")
    if not any(contains_ingredient_term(ingredient_text, term) for term in GLUTEN_INGREDIENTS):
        labels.append("Gluten-Free (check labels)")
    if any(
        contains_ingredient_term(ingredient_text, term)
        for term in PROTEIN_INGREDIENTS
    ):
        labels.append("Protein-rich ingredients")
    if "vegetarian" in tags_text and "Vegetarian" not in labels:
        labels.append("Vegetarian (source tag)")
    return labels


def estimate_effort(recipe):
    """Provide explicit, heuristic estimates; TheMealDB does not publish timings or difficulty."""
    steps = recipe["steps"]
    ingredients = recipe["ingredients"]
    prep_terms = ("chop", "dice", "slice", "mince", "peel", "grate", "wash", "drain")
    cook_terms = (
        "bake", "boil", "fry", "roast", "simmer", "cook", "grill", "saute",
        "sauté", "steam", "heat", "brown",
    )
    lower_steps = [step.casefold() for step in steps]
    prep_actions = sum(any(term in step for term in prep_terms) for step in lower_steps)
    cook_actions = sum(any(term in step for term in cook_terms) for step in lower_steps)
    prep_minutes = max(5, round((len(ingredients) * 1.2 + prep_actions * 2) / 5) * 5)
    explicit_minutes = []
    for step in lower_steps:
        for amount, unit in re.findall(r"\b(\d+)\s*(minutes?|mins?|hours?|hrs?)\b", step):
            minutes = int(amount) * (60 if unit.startswith(("hour", "hr")) else 1)
            explicit_minutes.append(minutes)
    if explicit_minutes:
        cook_minutes = sum(explicit_minutes)
    else:
        cook_minutes = max(5, round(max(1, cook_actions) * 4 / 5) * 5)
    technique_count = sum(
        any(term in step for term in ("marinate", "fold", "temper", "reduce", "caramelize"))
        for step in lower_steps
    )
    complexity = len(steps) + technique_count + max(0, len(ingredients) - 6) // 3
    difficulty = "Easy" if complexity <= 5 else "Moderate" if complexity <= 9 else "Advanced"
    return {
        "prep_minutes": prep_minutes,
        "cook_minutes": cook_minutes,
        "total_minutes": prep_minutes + cook_minutes,
        "difficulty": difficulty,
        "is_estimate": True,
    }


def recommend_recipes(recipes, pantry, diet="Any", max_minutes=120, search=""):
    search_term = normalize_ingredient(search)
    results = []
    for recipe in recipes:
        effort = estimate_effort(recipe)
        labels = dietary_labels(recipe)
        if effort["total_minutes"] > max_minutes:
            continue
        if search_term and search_term not in normalize_ingredient(recipe["name"]):
            continue
        if diet != "Any":
            wanted = {
                "Vegetarian": ("Vegetarian", "Vegetarian (source tag)"),
                "Vegan": ("Vegan",),
                "High protein": ("Protein-rich ingredients",),
                "Gluten-Free": ("Gluten-Free (check labels)",),
            }.get(diet, ())
            if not any(label in labels for label in wanted):
                continue
        matched, missing = match_ingredients(recipe, pantry)
        coverage = len(matched) / len(recipe["ingredients"]) if recipe["ingredients"] else 0
        results.append(
            {
                **recipe,
                "effort": effort,
                "dietary_labels": labels,
                "matched": matched,
                "missing": missing,
                "coverage": coverage,
            }
        )
    results.sort(
        key=lambda item: (
            item["coverage"],
            len(item["matched"]),
            -item["effort"]["total_minutes"],
            item["name"].casefold(),
        ),
        reverse=True,
    )
    return results


def substitutions_for(ingredients):
    suggestions = []
    for ingredient in ingredients:
        name = normalize_ingredient(ingredient["name"])
        match = next(
            (key for key in SUBSTITUTIONS if contains_ingredient_term(name, key)),
            None,
        )
        if match:
            substitute, note = SUBSTITUTIONS[match]
            suggestions.append(
                {"ingredient": ingredient["name"], "substitute": substitute, "note": note}
            )
    return suggestions


def scale_measure(measure, factor):
    if not measure or factor == 1:
        return measure or "As listed"
    match = re.match(
        r"^(\s*)(\d+\s*/\s*\d+|\d+(?:\.\d+)?|[½¼¾⅓⅔⅛⅜⅝⅞])"
        r"(?:\s+(\d+)\s*/\s*(\d+))?(.*)$",
        measure,
    )
    if not match:
        return measure
    leading_amount = match.group(2).replace(" ", "")
    unicode_fractions = {
        "½": 0.5,
        "¼": 0.25,
        "¾": 0.75,
        "⅓": 1 / 3,
        "⅔": 2 / 3,
        "⅛": 0.125,
        "⅜": 0.375,
        "⅝": 0.625,
        "⅞": 0.875,
    }
    if leading_amount in unicode_fractions:
        whole = unicode_fractions[leading_amount]
    elif "/" in leading_amount:
        numerator, denominator = leading_amount.split("/", 1)
        whole = float(numerator) / float(denominator)
    else:
        whole = float(leading_amount)
    if match.group(3) and int(match.group(4)):
        whole += int(match.group(3)) / int(match.group(4))
    scaled = whole * factor
    if scaled.is_integer():
        number = str(int(scaled))
    else:
        number = f"{scaled:.2f}".rstrip("0").rstrip(".")
    return f"{number}{match.group(5)}"


def parse_weight_grams(measure):
    match = re.search(
        r"^\s*(\d+(?:\.\d+)?)(?:\s*(kg|kilograms?|g|grams?|oz|ounces?|lbs?|pounds?))\b",
        measure.casefold(),
    )
    if not match:
        return None
    amount = float(match.group(1))
    unit = match.group(2)
    if unit.startswith("kg") or unit.startswith("kilogram"):
        return amount * 1000
    if unit.startswith("oz") or unit.startswith("ounce"):
        return amount * 28.349523125
    if unit.startswith("lb") or unit.startswith("pound"):
        return amount * 453.59237
    return amount


def fetch_usda_nutrients(ingredient_name, api_key="DEMO_KEY", timeout=15):
    query = urllib.parse.urlencode(
        {
            "api_key": api_key,
            "query": ingredient_name,
            "dataType": "Foundation,SR Legacy",
            "pageSize": 10,
        }
    )
    request = urllib.request.Request(
        f"{USDA_API}/foods/search?{query}",
        headers={"User-Agent": "mise-recipe-assistant/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 429:
            raise RecipeSourceError("USDA rate limit reached. Try later or add a free USDA API key.") from error
        raise RecipeSourceError(f"USDA FoodData Central returned HTTP {error.code}.") from error
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RecipeSourceError(f"Could not retrieve USDA nutrition data: {error}") from error

    foods = payload.get("foods") or []
    if not foods:
        raise RecipeSourceError(f"USDA has no matching nutrition record for '{ingredient_name}'.")
    foods.sort(key=lambda food: 0 if food.get("dataType") == "Foundation" else 1)
    nutrients = {}
    for nutrient in foods[0].get("foodNutrients", []):
        nutrient_id = str(nutrient.get("nutrientNumber", ""))
        name = MACRO_IDS.get(nutrient_id)
        value = nutrient.get("value")
        if name and value is not None and name not in nutrients:
            nutrients[name] = float(value)
    missing = set(MACRO_IDS.values()) - nutrients.keys()
    if missing:
        raise RecipeSourceError(
            f"USDA's best match for '{ingredient_name}' is missing macro fields."
        )
    return nutrients


def calculate_per_serving_nutrition(ingredients, weights_grams, serving_yield, lookup):
    if not math.isfinite(serving_yield) or serving_yield <= 0:
        raise ValueError("Enter the source recipe yield before calculating per-serving nutrition.")
    if len(ingredients) != len(weights_grams) or any(weight <= 0 for weight in weights_grams):
        raise ValueError("Enter a positive gram weight for every ingredient.")
    totals = {name: 0.0 for name in MACRO_IDS.values()}
    for ingredient, grams in zip(ingredients, weights_grams):
        nutrients = lookup(ingredient["name"])
        for nutrient in totals:
            totals[nutrient] += nutrients[nutrient] * grams / 100
    return {name: value / serving_yield for name, value in totals.items()}
