# mise. — RAG + IBM Granite recipe assistant

This project keeps the existing Streamlit recipe-preparation app and adds a real retrieval-augmented generation flow using IBM watsonx.ai and an IBM Granite model. The regular recipe, cooking, shopping, nutrition, and meal-planning features still work when IBM credentials are not configured.

## What the IBM integration does

1. **Recipe knowledge base:** on startup, the app loads its live TheMealDB recipe catalog and builds an in-memory BM25 index over recipe names, cuisines, ingredients, tags, and instructions.
2. **Retrieval:** the Granite tab searches that index for up to four recipes relevant to the question, pantry, and dietary filter.
3. **Generation:** on submit, the retrieved source recipes and user request are sent to watsonx.ai through IBM's official `ibm-watsonx-ai` SDK. Granite is instructed to ground its answer in those sources; the UI links the retrieved records.

The knowledge base is rebuilt from TheMealDB on app startup/cache refresh; it is not a persistent vector database. RAG retrieval itself works locally. Granite generation requires valid watsonx.ai credentials, a project, network access, and model entitlement. The app does not simulate an answer when those are unavailable.

## Configure watsonx.ai locally

Create/access a watsonx.ai project and an IBM Cloud API key. Find the project ID in the project's **Manage → General → Details** page. The default model is `ibm/granite-4-h-small`; use `WATSONX_MODEL_ID` to select another Granite model that is available to your account and region.

The app and verification script load a local `.env` file automatically (the file is git-ignored). Create it in the project root:

```dotenv
WATSONX_APIKEY=your-IBM-Cloud-API-key
WATSONX_PROJECT_ID=your-watsonx-project-id
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_MODEL_ID=ibm/granite-4-h-small
```

Alternatively, set these values as environment variables before launching:

```powershell
$env:WATSONX_APIKEY = "your-IBM-Cloud-API-key"
$env:WATSONX_PROJECT_ID = "your-watsonx-project-id"
$env:WATSONX_URL = "https://us-south.ml.cloud.ibm.com"
$env:WATSONX_MODEL_ID = "ibm/granite-4-h-small"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

`WATSONX_APIKEY` and `WATSONX_PROJECT_ID` are required for Granite. `WATSONX_URL` defaults to the US South endpoint and `WATSONX_MODEL_ID` defaults to the model above. Select the URL for your watsonx.ai region. Never commit API keys, `.env` files, or Streamlit secrets.

Without those two required values, the **IBM Granite RAG** tab explains what is missing and disables generation; the rest of the app remains available. A configured key is not proof of service access: submit a request to verify that the project, region, account plan, and Granite model are enabled.

## Verify the app end-to-end

The verification command exercises the **live** TheMealDB catalog, BM25 RAG retrieval, ingredient ranking, substitutions, controlled dietary filtering, and retrieved cooking steps. If credentials are configured, it sends a small real request to Granite:

```powershell
python verify_project.py --require-granite
```

The script reports only whether required settings are present; it never prints credential values or raw IBM error payloads. A successful response verifies current credentials, project, endpoint, model access, and connectivity. This makes a live inference request and consumes watsonx.ai model quota.

Run local unit tests separately (the Granite SDK call in these tests is mocked):

```powershell
python -m unittest discover -s tests -v
```

## Run the Streamlit app locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the localhost URL printed by Streamlit. The **IBM Granite RAG** tab is disabled when `WATSONX_APIKEY` or `WATSONX_PROJECT_ID` is missing; browsing, retrieval, cooking, shopping, and other existing features remain available.

Tests cover recipe retrieval/ranking, source-context construction, environment validation, and a mocked SDK invocation. They do not authenticate to IBM Cloud or verify live Granite access.

## Deploy publicly on Streamlit Community Cloud

1. Push this existing project to a GitHub repository. Keep `.env`, `.streamlit/secrets.toml`, virtual environments, and caches out of Git; `.gitignore` excludes them.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that can access the repository.
3. Choose **Create app**, select the repository, choose branch `main`, set **Main file path** to `app.py`, and deploy.
4. In the deployed app's **Settings → Secrets**, add the TOML values from `.streamlit/secrets.toml.example` with your actual IBM watsonx values. Enter secrets only in the Cloud UI; do not upload the template with real values or commit any credentials.
5. Save/reboot the app, open its HTTPS URL, and verify recipe browsing. To verify Granite, submit a question in the **IBM Granite RAG** tab. Streamlit Cloud must be able to reach your watsonx endpoint and the configured project/model must be entitled.

The Community Cloud secrets settings are read directly by the app; locally, `.env` or process environment variables are used. An optional `USDA_FDC_API_KEY` can also be added in Cloud secrets. Do not copy secrets into GitHub Actions, source files, or this repository.

## IBM Cloud deployment

The repository includes a Dockerfile for IBM Cloud Code Engine. Code Engine can build the image from this repository and inject watsonx settings as environment variables from a service secret.

1. Push the project to a Git repository accessible to Code Engine.
2. In IBM Cloud, create/select a Code Engine project and a generic secret containing `WATSONX_APIKEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`, and `WATSONX_MODEL_ID`. Add credentials in the IBM Cloud console or Code Engine secret manager—never in the repository or image.
3. Create an application from the Git source using the included `Dockerfile`, port `8080`, and map the secret keys to environment variables.
4. Open the Code Engine application URL and verify the IBM Granite RAG tab with a real request.

Alternatively, after installing the IBM Cloud CLI and Code Engine plug-in, create the application from the project directory:

```text
ibmcloud ce project create --name mise-recipe
ibmcloud ce project select --name mise-recipe
ibmcloud ce application create --name mise-recipe --build-source . --build-strategy dockerfile --port 8080
```

Then attach a Code Engine secret containing the four environment variables to the application in the IBM Cloud console and redeploy its revision.

**Lite/free-tier note:** Code Engine has a free usage tier, but IBM's current Code Engine prerequisites require a Pay-As-You-Go account, and usage beyond free allowances can incur charges. A Lite-only account may not be sufficient. Check current IBM account eligibility and pricing before deploying. watsonx.ai model access also depends on the plan, region, and model availability attached to your IBM account.

## Existing application features

- Live TheMealDB recipes and photos, pantry matching, ingredient gaps, search, diet filters, and substitutions.
- Step-by-step cook mode, timer, serving adjustment, shopping list, favorites, cooking history, and meal planning.
- USDA FoodData Central nutrition estimates with explicitly supplied weights and yield; no fabricated macros.
- Interactive dashboard charts and mobile-responsive Streamlit layout.

Time/difficulty labels are heuristics because TheMealDB does not provide those fields. Dietary filters inspect listed ingredients only and do not guarantee allergen safety.

## References

- [IBM watsonx.ai Python SDK](https://ibm.github.io/watsonx-ai-python-sdk/)
- [IBM Granite models](https://www.ibm.com/granite/docs/models/granite/)
- [IBM Code Engine application deployment](https://cloud.ibm.com/docs/codeengine?topic=codeengine-deploy-app-tutorial)
- [IBM Code Engine pricing and free tier](https://cloud.ibm.com/docs/codeengine?topic=codeengine-pricing)
