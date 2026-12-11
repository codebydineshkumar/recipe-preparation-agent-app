import unittest

from rag import RecipeKnowledgeBase, build_retrieved_context


def recipe(recipe_id, name, ingredients, steps, cuisine="Not specified"):
    return {
        "id": recipe_id,
        "name": name,
        "cuisine": cuisine,
        "category": "Main",
        "tags": [],
        "ingredients": [
            {"name": ingredient, "measure": "1 cup"} for ingredient in ingredients
        ],
        "steps": steps,
        "source_url": f"https://example.test/{recipe_id}",
    }


class RecipeRagTests(unittest.TestCase):
    def setUp(self):
        self.recipes = [
            recipe(
                "1",
                "Tomato chickpea stew",
                ["chickpeas", "tomatoes", "spinach"],
                ["Simmer the chickpeas and tomatoes, then fold in spinach."],
                "Mediterranean",
            ),
            recipe(
                "2",
                "Ginger tofu bowl",
                ["tofu", "rice", "ginger"],
                ["Cook the rice and sear the tofu with ginger."],
                "East Asian",
            ),
        ]
        self.knowledge_base = RecipeKnowledgeBase(self.recipes)

    def test_retrieves_recipes_relevant_to_multiple_pantry_terms(self):
        results = self.knowledge_base.retrieve(
            "Use chickpeas and tomatoes for dinner",
            top_k=2,
        )
        self.assertEqual(results[0]["recipe"]["id"], "1")
        self.assertEqual(self.knowledge_base.document_count, 2)

    def test_no_term_overlap_returns_no_fabricated_context(self):
        self.assertEqual(self.knowledge_base.retrieve("spaceship moon", top_k=3), [])
        self.assertEqual(self.knowledge_base.retrieve("   "), [])

    def test_context_contains_source_recipe_and_instructions(self):
        results = self.knowledge_base.retrieve("tofu ginger")
        context = build_retrieved_context(results)
        self.assertIn("[R1] Ginger tofu bowl", context)
        self.assertIn("Cook the rice", context)
        self.assertIn("https://example.test/2", context)


if __name__ == "__main__":
    unittest.main()
