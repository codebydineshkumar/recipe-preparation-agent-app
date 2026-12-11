import math
import re
from collections import Counter


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "for", "from", "have", "i",
    "in", "is", "it", "me", "my", "of", "on", "or", "that", "the", "this",
    "to", "we", "with",
}


def tokenize(text):
    return [
        token
        for token in TOKEN_PATTERN.findall(str(text).casefold())
        if token not in STOP_WORDS and len(token) > 1
    ]


def recipe_document(recipe):
    ingredients = " ".join(
        f"{item.get('measure', '')} {item['name']}"
        for item in recipe.get("ingredients", [])
    )
    instructions = " ".join(recipe.get("steps", []))
    labels = " ".join(recipe.get("tags", []))
    return " ".join(
        (
            recipe.get("name", ""),
            recipe.get("cuisine", ""),
            recipe.get("category", ""),
            labels,
            ingredients,
            instructions,
        )
    )


class RecipeKnowledgeBase:
    """In-memory BM25 index over source recipes, rebuilt from the live catalog."""

    def __init__(self, recipes, k1=1.5, b=0.75):
        self.recipes = list(recipes)
        self.k1 = k1
        self.b = b
        self.documents = [tokenize(recipe_document(recipe)) for recipe in self.recipes]
        self.average_length = (
            sum(map(len, self.documents)) / len(self.documents)
            if self.documents
            else 0
        )
        self.document_frequencies = Counter(
            token
            for document in self.documents
            for token in set(document)
        )

    @property
    def document_count(self):
        return len(self.recipes)

    def retrieve(self, query, top_k=4):
        query_terms = set(tokenize(query))
        if not query_terms or not self.documents or top_k <= 0:
            return []

        count = len(self.documents)
        scored = []
        for index, document in enumerate(self.documents):
            term_counts = Counter(document)
            score = 0.0
            for term in query_terms:
                frequency = term_counts.get(term, 0)
                if not frequency:
                    continue
                document_frequency = self.document_frequencies[term]
                inverse_frequency = math.log(
                    1 + (count - document_frequency + 0.5) / (document_frequency + 0.5)
                )
                length_normalization = (
                    frequency
                    + self.k1
                    * (1 - self.b + self.b * len(document) / self.average_length)
                )
                score += inverse_frequency * (
                    frequency * (self.k1 + 1) / length_normalization
                )
            if score > 0:
                scored.append(
                    {
                        "recipe": self.recipes[index],
                        "score": score,
                    }
                )

        scored.sort(
            key=lambda item: (-item["score"], item["recipe"].get("id", ""))
        )
        return scored[:top_k]


def build_retrieved_context(retrievals, max_chars_per_recipe=3600):
    context_sections = []
    for rank, result in enumerate(retrievals, start=1):
        recipe = result["recipe"]
        ingredients = "\n".join(
            f"- {item.get('measure') or 'Amount not listed'} {item['name']}".strip()
            for item in recipe.get("ingredients", [])
        )
        instructions = "\n".join(
            f"{index}. {step}"
            for index, step in enumerate(recipe.get("steps", []), start=1)
        )
        section = (
            f"[R{rank}] {recipe['name']} (TheMealDB ID {recipe['id']})\n"
            f"Cuisine: {recipe.get('cuisine', 'Not specified')}; "
            f"Category: {recipe.get('category', 'Not specified')}\n"
            f"Ingredients:\n{ingredients or 'Not listed'}\n"
            f"Instructions:\n{instructions or 'Not listed'}\n"
            f"Source: {recipe.get('source_url') or 'https://www.themealdb.com/'}"
        )
        context_sections.append(section[:max_chars_per_recipe])
    return "\n\n---\n\n".join(context_sections)
