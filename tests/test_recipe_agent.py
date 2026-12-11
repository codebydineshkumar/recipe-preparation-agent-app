import unittest

from recipe_agent import (
    calculate_per_serving_nutrition,
    dietary_labels,
    estimate_effort,
    ingredients_match,
    match_ingredients,
    parse_meal,
    parse_weight_grams,
    recommend_recipes,
    scale_measure,
    substitutions_for,
)


class RecipeAgentTests(unittest.TestCase):
    def setUp(self):
        self.recipe = parse_meal(
            {
                "idMeal": "42",
                "strMeal": "Simple lentil bowl",
                "strMealThumb": "https://example.test/meal.jpg",
                "strArea": "Indian",
                "strCategory": "Vegetarian",
                "strTags": "Vegan,Healthy",
                "strSource": "https://example.test/recipe",
                "strInstructions": "Rinse lentils.\r\nCook for 20 minutes.",
                "strIngredient1": "red lentils",
                "strMeasure1": "200 g",
                "strIngredient2": "spinach",
                "strMeasure2": "1 cup",
                "strIngredient3": "",
            }
        )

    def test_parses_source_recipe_and_instructions(self):
        self.assertEqual(self.recipe["id"], "42")
        self.assertEqual(len(self.recipe["ingredients"]), 2)
        self.assertEqual(self.recipe["steps"], ["Rinse lentils.", "Cook for 20 minutes."])
        self.assertEqual(self.recipe["source_url"], "https://example.test/recipe")

    def test_pantry_matching_handles_common_aliases(self):
        self.assertTrue(ingredients_match("garbanzo beans", "chickpeas"))
        matched, missing = match_ingredients(self.recipe, ["lentils"])
        self.assertEqual([item["name"] for item in matched], ["red lentils"])
        self.assertEqual([item["name"] for item in missing], ["spinach"])

    def test_recommendations_rank_pantry_overlap_and_apply_filters(self):
        recipes = recommend_recipes([self.recipe], ["lentils"], max_minutes=60)
        self.assertEqual(recipes[0]["coverage"], 0.5)
        meat_recipe = parse_meal(
            {
                "idMeal": "43",
                "strMeal": "Chicken bowl",
                "strIngredient1": "chicken",
                "strInstructions": "Cook chicken.",
            }
        )
        self.assertEqual(recommend_recipes([meat_recipe], [], diet="Vegan"), [])
        self.assertEqual(
            len(recommend_recipes([self.recipe], [], diet="Vegetarian")),
            1,
        )

    def test_diet_and_effort_are_explicitly_ingredient_derived(self):
        labels = dietary_labels(self.recipe)
        self.assertIn("Vegan", labels)
        effort = estimate_effort(self.recipe)
        self.assertTrue(effort["is_estimate"])
        self.assertGreater(effort["total_minutes"], 0)
        eggplant_recipe = parse_meal(
            {
                "idMeal": "44",
                "strMeal": "Eggplant and black beans",
                "strIngredient1": "eggplant",
                "strIngredient2": "black beans",
            }
        )
        self.assertIn("Vegan", dietary_labels(eggplant_recipe))

    def test_measure_scaling_and_weight_parsing(self):
        self.assertEqual(scale_measure("1 1/2 cups", 2), "3 cups")
        self.assertEqual(scale_measure("1/2 cup", 2), "1 cup")
        self.assertEqual(scale_measure("½ cup", 2), "1 cup")
        self.assertEqual(scale_measure("to taste", 2), "to taste")
        self.assertAlmostEqual(parse_weight_grams("1.2 kg"), 1200)
        self.assertAlmostEqual(parse_weight_grams("150 g"), 150)
        self.assertIsNone(parse_weight_grams("1 cup"))

    def test_substitutions_are_only_returned_for_known_swaps(self):
        swaps = substitutions_for(
            [{"name": "Chicken breast"}, {"name": "Fresh basil"}]
        )
        self.assertEqual(len(swaps), 1)
        self.assertEqual(swaps[0]["substitute"], "Firm tofu or chickpeas")

    def test_nutrition_uses_source_weights_and_yield(self):
        result = calculate_per_serving_nutrition(
            [{"name": "lentils"}],
            [200],
            2,
            lambda name: {
                "calories": 100,
                "protein_g": 10,
                "carbohydrate_g": 20,
                "fat_g": 1,
            },
        )
        self.assertEqual(result["calories"], 100)
        self.assertEqual(result["protein_g"], 10)


if __name__ == "__main__":
    unittest.main()
