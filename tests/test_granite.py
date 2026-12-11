import unittest
from unittest.mock import patch

from granite import (
    DEFAULT_GRANITE_MODEL,
    GraniteRequestError,
    WatsonxConfigurationError,
    generate_with_granite,
    load_watsonx_config,
)


class GraniteConfigurationTests(unittest.TestCase):
    def test_missing_credentials_are_reported_without_api_calls(self):
        with self.assertRaisesRegex(WatsonxConfigurationError, "WATSONX_APIKEY"):
            load_watsonx_config({})

    def test_config_uses_granite_defaults_and_env_overrides(self):
        config = load_watsonx_config(
            {
                "WATSONX_APIKEY": "test-key",
                "WATSONX_PROJECT_ID": "project-id",
                "WATSONX_URL": "https://eu-de.ml.cloud.ibm.com/",
            }
        )
        self.assertEqual(config.model_id, DEFAULT_GRANITE_MODEL)
        self.assertEqual(config.url, "https://eu-de.ml.cloud.ibm.com")

    def test_rejects_non_granite_model_configuration(self):
        with self.assertRaisesRegex(WatsonxConfigurationError, "IBM Granite"):
            load_watsonx_config(
                {
                    "WATSONX_APIKEY": "test-key",
                    "WATSONX_PROJECT_ID": "project-id",
                    "WATSONX_MODEL_ID": "some-other-provider/model",
                }
            )

    def test_generation_requires_retrieved_recipe_context(self):
        config = load_watsonx_config(
            {"WATSONX_APIKEY": "test-key", "WATSONX_PROJECT_ID": "project-id"}
        )
        with self.assertRaisesRegex(GraniteRequestError, "No recipe context"):
            generate_with_granite(config, "Suggest dinner", [], "Any", "")

    @patch("ibm_watsonx_ai.foundation_models.ModelInference")
    @patch("ibm_watsonx_ai.Credentials")
    def test_generation_calls_granite_with_retrieved_context(
        self,
        credentials_factory,
        model_factory,
    ):
        config = load_watsonx_config(
            {"WATSONX_APIKEY": "test-key", "WATSONX_PROJECT_ID": "project-id"}
        )
        model_factory.return_value.chat.return_value = {
            "choices": [{"message": {"content": "Try the lentil bowl [R1]."}}]
        }
        answer = generate_with_granite(
            config,
            "Suggest dinner",
            ["lentils", "spinach"],
            "Vegan",
            "[R1] Lentil bowl\nIngredients: lentils, spinach",
        )
        self.assertEqual(answer, "Try the lentil bowl [R1].")
        model_factory.assert_called_once()
        sent_messages = model_factory.return_value.chat.call_args.kwargs["messages"]
        self.assertIn("[R1] Lentil bowl", sent_messages[1]["content"])
        self.assertIn("lentils, spinach", sent_messages[1]["content"])
        credentials_factory.assert_called_once_with(
            api_key="test-key",
            url=config.url,
        )


if __name__ == "__main__":
    unittest.main()
