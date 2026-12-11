import argparse
import sys

from dotenv import load_dotenv

from granite import (
    GraniteRequestError,
    WatsonxConfigurationError,
    generate_with_granite,
    load_watsonx_config,
)
from rag import RecipeKnowledgeBase, build_retrieved_context
from recipe_agent import (
    RecipeSourceError,
    dietary_labels,
    load_catalog,
    parse_meal,
    recommend_recipes,
    substitutions_for,
)


def verify_local_features():
    print("[1/6] Loading the live TheMealDB recipe catalog...")
    recipes, errors = load_catalog()
    if not recipes:
        raise RecipeSourceError(
            "TheMealDB did not return any recipes. Check internet access and try again."
        )
    print(f"PASS: loaded {len(recipes)} source recipes ({len(errors)} search errors).")

    print("[2/6] Testing ingredient-based RAG retrieval...")
    knowledge_base = RecipeKnowledgeBase(recipes)
    retrieved = knowledge_base.retrieve("chicken rice pasta vegetables", top_k=4)
    if not retrieved:
        raise AssertionError("The live recipe corpus returned no RAG matches.")
    context = build_retrieved_context(retrieved)
    if not context.strip() or retrieved[0]["recipe"]["name"] not in context:
        raise AssertionError("Retrieved source context is empty or malformed.")
    print(
        f"PASS: retrieved {len(retrieved)} source recipes; "
        f"top result: {retrieved[0]['recipe']['name']}."
    )

    print("[3/6] Testing pantry-based recommendations and cooking instructions...")
    top_recipe = retrieved[0]["recipe"]
    pantry = [item["name"] for item in top_recipe["ingredients"][:3]]
    recommendations = recommend_recipes(
        recipes,
        pantry,
        max_minutes=180,
    )
    recommended = next(
        (item for item in recommendations if item["id"] == top_recipe["id"]),
        None,
    )
    if not recommended or not recommended["matched"]:
        raise AssertionError("Ingredient recommendations did not match the pantry.")
    if not top_recipe["steps"]:
        raise AssertionError("The retrieved recipe has no cooking instructions.")
    print(
        f"PASS: pantry matched {len(recommended['matched'])}/"
        f"{len(recommended['ingredients'])} ingredients; "
        f"{len(top_recipe['steps'])} instructions available."
    )

    print("[4/6] Testing substitutions and dietary filters...")
    swaps = substitutions_for([{"name": "chicken breast"}])
    if not swaps or not swaps[0]["substitute"]:
        raise AssertionError("Chicken substitution lookup returned no suggestion.")
    sample_meal = parse_meal(
        {
            "idMeal": "verification-vegan",
            "strMeal": "Verification lentil bowl",
            "strCategory": "Vegan",
            "strIngredient1": "red lentils",
            "strIngredient2": "spinach",
            "strInstructions": "Rinse lentils. Simmer until tender.",
        }
    )
    sample_meat = parse_meal(
        {
            "idMeal": "verification-meat",
            "strMeal": "Verification chicken bowl",
            "strIngredient1": "chicken",
            "strInstructions": "Cook chicken until done.",
        }
    )
    vegan_candidates = recommend_recipes(
        [sample_meal, sample_meat],
        ["lentils"],
        diet="Vegan",
        max_minutes=180,
    )
    if [item["id"] for item in vegan_candidates] != ["verification-vegan"]:
        raise AssertionError("Dietary recommendation filter failed its controlled check.")
    print(
        f"PASS: substitution suggestion available ({swaps[0]['substitute']}); "
        f"Vegan filter excludes meat in the controlled test."
    )
    return recipes, retrieved, pantry, context


def verify_granite(retrieved, pantry, context, required):
    print("[5/6] Checking IBM watsonx.ai configuration...")
    try:
        config = load_watsonx_config()
    except WatsonxConfigurationError as error:
        print(f"NOT CONFIGURED: {error}")
        if required:
            return False
        print("SKIP: live Granite API request not made.")
        return True

    print("PASS: required credentials and Granite model settings are present.")
    print("[6/6] Sending a minimal live request to IBM watsonx.ai Granite...")
    recipe_name = retrieved[0]["recipe"]["name"]
    try:
        answer = generate_with_granite(
            config,
            f"Give one concise cooking tip grounded in the retrieved recipe {recipe_name}.",
            pantry,
            "Any",
            context,
            max_tokens=120,
        )
    except GraniteRequestError as error:
        print(f"FAILED: {error}")
        return False
    print(f"PASS: Granite returned a non-empty answer ({len(answer)} characters).")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Verify live recipe retrieval and optionally call IBM Granite."
    )
    parser.add_argument(
        "--require-granite",
        action="store_true",
        help="Exit with an error if watsonx.ai credentials are not configured.",
    )
    args = parser.parse_args()

    load_dotenv()
    try:
        _, retrieved, pantry, context = verify_local_features()
    except (AssertionError, RecipeSourceError, OSError) as error:
        print(f"FAILED: {error}")
        return 1
    if not verify_granite(retrieved, pantry, context, args.require_granite):
        return 1
    print("Verification complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
