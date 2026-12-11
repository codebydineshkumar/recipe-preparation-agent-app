import os
import re
import time
from collections import Counter
from datetime import date, datetime

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

from granite import (
    DEFAULT_GRANITE_MODEL,
    GraniteRequestError,
    WatsonxConfigurationError,
    generate_with_granite,
    load_watsonx_config,
)
from rag import RecipeKnowledgeBase, build_retrieved_context
from recipe_agent import (
    RecipeSourceError,
    calculate_per_serving_nutrition,
    dietary_labels,
    estimate_effort,
    fetch_usda_nutrients,
    load_catalog,
    match_ingredients,
    parse_weight_grams,
    recommend_recipes,
    scale_measure,
    substitutions_for,
)

load_dotenv()

st.set_page_config(
    page_title="mise. | Your recipe kitchen",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=21600, show_spinner=False)
def get_catalog():
    return load_catalog()


@st.cache_data(ttl=2592000, show_spinner=False)
def get_usda_nutrients(ingredient_name, api_key):
    return fetch_usda_nutrients(ingredient_name, api_key)


def safe_recipe_url(recipe):
    source_url = recipe.get("source_url", "")
    if source_url.startswith(("https://", "http://")):
        return source_url
    return f"https://www.themealdb.com/meal/{recipe['id']}"


def load_configured_watsonx():
    config_values = dict(os.environ)
    try:
        cloud_secrets = st.secrets
    except StreamlitSecretNotFoundError:
        cloud_secrets = {}
    for name in (
        "WATSONX_APIKEY",
        "WATSONX_PROJECT_ID",
        "WATSONX_URL",
        "WATSONX_MODEL_ID",
    ):
        if not config_values.get(name) and cloud_secrets.get(name):
            config_values[name] = str(cloud_secrets[name])
    return load_watsonx_config(config_values)


def servings_factor(recipe_id):
    raw_yield = st.session_state.get(f"source_yield_{recipe_id}", "").strip()
    if not raw_yield:
        return None, None
    try:
        source_yield = float(raw_yield)
    except ValueError:
        return None, "Enter a number for the source recipe yield."
    if source_yield <= 0:
        return None, "The source recipe yield must be greater than zero."
    target_servings = st.session_state.get(f"target_servings_{recipe_id}", 2)
    return target_servings / source_yield, None


def add_pantry_items():
    new_items = [
        item.strip()
        for item in re.split(r"[,;]", st.session_state.get("pantry_entry", ""))
        if item.strip()
    ]
    existing = st.session_state.get("pantry_items", [])
    st.session_state["pantry_items"] = list(dict.fromkeys(existing + new_items))
    st.session_state["pantry_entry"] = ""


def choose_recipe(recipe_id):
    st.session_state["prep_recipe_id"] = recipe_id


@st.fragment(run_every="1s")
def cooking_timer(recipe_id, step_number):
    key = f"timer_{recipe_id}_{step_number}"
    started_key = f"{key}_started"
    ends_at = st.session_state.get(key)
    if ends_at and time.time() >= ends_at:
        st.session_state.pop(key, None)
        st.session_state.pop(started_key, None)
        st.success("Timer finished — check your food.")
        return

    if ends_at:
        remaining = max(0, int(ends_at - time.time() + 0.999))
        st.markdown(f"### ⏱️ {remaining // 60:02d}:{remaining % 60:02d}")
        started = st.session_state.get(started_key, ends_at - 300)
        duration = max(1, ends_at - started)
        st.progress(max(0.0, min(1.0, 1 - remaining / duration)))
        if st.button("Stop timer", key=f"{key}_stop"):
            st.session_state.pop(key, None)
            st.session_state.pop(started_key, None)
        return

    minutes = st.number_input(
        "Timer length (minutes)",
        min_value=1,
        max_value=180,
        value=5,
        step=1,
        key=f"{key}_minutes",
    )
    if st.button("Start timer", type="primary", key=f"{key}_start"):
        now = time.time()
        st.session_state[key] = now + minutes * 60
        st.session_state[started_key] = now


st.markdown(
    """
    <style>
    :root { --ink: #20332c; --muted: #718078; --leaf: #426d53; --cream: #f7f7f1; }
    .stApp { background: var(--cream); color: var(--ink); }
    [data-testid="stSidebar"] { background: #eef1e8; }
    h1, h2, h3 { color: var(--ink); letter-spacing: -.025em; }
    .hero { padding: .8rem 0 1.15rem; }
    .eyebrow { color: var(--leaf); font-size: .75rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }
    .hero h1 { font-size: clamp(2.2rem, 5vw, 3.5rem); line-height: 1.05; margin: .45rem 0; }
    .hero p { color: var(--muted); font-size: 1rem; max-width: 760px; }
    [data-testid="stMetric"] { background: white; border: 1px solid #e8ebe3; padding: 1rem; border-radius: 14px; }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    .stButton > button[kind="primary"] { background: var(--leaf); border-color: var(--leaf); }
    [data-testid="stImage"] img { border-radius: 12px; }
    @media (max-width: 700px) {
      .hero { padding-top: .2rem; }
      [data-testid="stMetric"] { padding: .65rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("# 🥗 mise.")
st.sidebar.caption("A practical, ingredient-first kitchen companion")
st.sidebar.divider()

with st.sidebar:
    with st.spinner("Connecting to TheMealDB recipe catalog..."):
        recipes, source_errors = get_catalog()

if not recipes:
    st.error(
        "The live recipe source is unavailable right now. Check your internet connection "
        "and try again; this app does not replace source recipes with fabricated data."
    )
    with st.expander("Connection details"):
        for error in source_errors:
            st.code(error)
    if st.button("Retry recipe source"):
        get_catalog.clear()
        st.rerun()
    st.stop()

try:
    watsonx_config = load_configured_watsonx()
    watsonx_config_error = None
except WatsonxConfigurationError as error:
    watsonx_config = None
    watsonx_config_error = str(error)

if source_errors:
    st.sidebar.warning(
        f"Loaded {len(recipes)} recipes; {len(source_errors)} catalog searches were unavailable."
    )
else:
    st.sidebar.success(f"{len(recipes)} recipes loaded from TheMealDB")

source_ingredients = sorted(
    {ingredient["name"] for recipe in recipes for ingredient in recipe["ingredients"]},
    key=str.casefold,
)
recipe_knowledge_base = RecipeKnowledgeBase(recipes)
st.session_state.setdefault("pantry_items", [])
st.session_state.setdefault("favorites", set())
st.session_state.setdefault("history", [])
st.session_state.setdefault("meal_plan", {})
st.session_state.setdefault("nutrition_results", {})
st.session_state.setdefault("granite_result", None)

with st.sidebar:
    st.markdown("### Your kitchen")
    pantry_entry = st.text_input(
        "Add ingredients",
        placeholder="e.g. tomatoes, spinach, rice",
        help="Separate several ingredients with commas or semicolons.",
        key="pantry_entry",
    )
    st.button(
        "＋ Add to pantry",
        width="stretch",
        disabled=not pantry_entry.strip(),
        on_click=add_pantry_items,
    )

    pantry_options = sorted(
        set(source_ingredients) | set(st.session_state["pantry_items"]),
        key=str.casefold,
    )
    pantry = st.multiselect(
        "Available ingredients · remove with ×",
        options=pantry_options,
        key="pantry_items",
        help="These pantry choices stay in this browser session; they are not sent to the recipe source.",
    )
    st.caption(f"{len(pantry)} ingredients selected")
    st.divider()
    diet_filter = st.selectbox(
        "Dietary filter",
        ["Any", "Vegetarian", "Vegan", "High protein", "Gluten-Free"],
        help=(
            "Filters inspect listed recipe ingredients only. Verify product labels, "
            "allergens, and cross-contact yourself."
        ),
    )
    time_limit = st.slider(
        "Estimated time available",
        min_value=10,
        max_value=180,
        value=60,
        step=5,
    )
    favorites_only = st.toggle("Favorites only", value=False)
    st.caption(
        "Time and difficulty are transparent estimates because the source rarely provides them."
    )

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Good food, less guesswork</div>
      <h1>Make room for<br>something delicious.</h1>
      <p>Find a real recipe for what’s in your kitchen, then cook along at your own pace.
      Recipes and photos come from TheMealDB; ingredient retrieval is local and IBM Granite
      can personalize a grounded answer when watsonx.ai credentials are configured.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

search_term = st.text_input(
    "Search recipes",
    placeholder="Search recipe names...",
    label_visibility="collapsed",
)
st.caption(
    "Recipe search and pantry matching run locally against the loaded catalog. "
    "Recommendations rank ingredient coverage first, then estimated effort."
)

recommendations = recommend_recipes(
    recipes,
    pantry,
    diet=diet_filter,
    max_minutes=time_limit,
    search=search_term,
)
if favorites_only:
    favorites = st.session_state["favorites"]
    recommendations = [item for item in recommendations if item["id"] in favorites]

if recommendations:
    best = recommendations[0]
    best_match_count = len(best["matched"])
    st.success(
        f"Kitchen pick: **{best['name']}** — matches {best_match_count} of "
        f"{len(best['ingredients'])} listed ingredients"
        + (
            f"; {len(best['missing'])} still needed."
            if best["missing"]
            else "; you have everything listed."
        )
    )
else:
    st.info("No recipes match all current filters. Try a broader search, more time, or another diet filter.")

discover_tab, cook_tab, shop_tab, nutrition_tab, granite_tab, kitchen_tab = st.tabs(
    [
        "🍽️ Discover",
        "🧑‍🍳 Cook along",
        "🛒 Shopping list",
        "📊 Nutrition",
        "🤖 IBM Granite RAG",
        "♡ My kitchen",
    ]
)

with discover_tab:
    st.subheader(f"Real recipes for your kitchen · {len(recommendations)} found")
    st.caption(
        "Pantry matches compare ingredient names; pantry staples and recipe variations may not match exactly."
    )
    if not recommendations:
        st.info("Try adding an ingredient, clearing the search, or relaxing the filters.")
    else:
        display_limit = st.select_slider(
            "Recipes to show",
            options=[6, 12, 18, 24],
            value=12,
        )
        for start in range(0, min(display_limit, len(recommendations)), 3):
            columns = st.columns(3)
            for column, recipe in zip(columns, recommendations[start : start + 3]):
                with column:
                    with st.container(border=True):
                        if recipe["image"]:
                            st.image(recipe["image"], caption="Photo: TheMealDB", width="stretch")
                        st.markdown(f"### {recipe['name']}")
                        st.caption(
                            f"{recipe['cuisine']} · {recipe['category']} · "
                            f"Prep ~{recipe['effort']['prep_minutes']} min · "
                            f"Cook ~{recipe['effort']['cook_minutes']} min"
                        )
                        st.caption(
                            f"Estimated difficulty: {recipe['effort']['difficulty']} · "
                            f"{len(recipe['matched'])}/{len(recipe['ingredients'])} pantry matches"
                        )
                        if recipe["dietary_labels"]:
                            st.markdown(" · ".join(recipe["dietary_labels"]))
                        if recipe["id"] in st.session_state["favorites"]:
                            favorite_label = "♥ Remove favorite"
                        else:
                            favorite_label = "♡ Add favorite"
                        favorite_column, cook_column = st.columns(2)
                        if favorite_column.button(
                            favorite_label,
                            key=f"favorite_{recipe['id']}",
                            width="stretch",
                        ):
                            updated = set(st.session_state["favorites"])
                            if recipe["id"] in updated:
                                updated.remove(recipe["id"])
                            else:
                                updated.add(recipe["id"])
                            st.session_state["favorites"] = updated
                            st.rerun()
                        if cook_column.button(
                            "Cook this",
                            key=f"cook_{recipe['id']}",
                            type="primary",
                            width="stretch",
                        ):
                            st.session_state["prep_recipe_id"] = recipe["id"]
                            st.rerun()
                        with st.expander("Matching & missing ingredients"):
                            matched, missing = match_ingredients(recipe, pantry)
                            st.markdown("**You have**")
                            st.write(
                                ", ".join(item["name"] for item in matched)
                                if matched
                                else "No listed ingredients matched yet."
                            )
                            st.markdown("**Still needed**")
                            st.write(
                                ", ".join(item["name"] for item in missing)
                                if missing
                                else "Nothing — your pantry covers this recipe."
                            )
                        st.markdown(f"[Open original recipe ↗]({safe_recipe_url(recipe)})")

with cook_tab:
    if not recommendations:
        st.info("Find a recipe in Discover to start cooking.")
    else:
        recipe_ids = [item["id"] for item in recommendations]
        if st.session_state.get("prep_recipe_id") not in recipe_ids:
            st.session_state["prep_recipe_id"] = recipe_ids[0]
        selected_id = st.selectbox(
            "Recipe to prepare",
            recipe_ids,
            format_func=lambda recipe_id: next(
                item["name"] for item in recommendations if item["id"] == recipe_id
            ),
            key="prep_recipe_id",
        )
        recipe = next(item for item in recommendations if item["id"] == selected_id)
        left, right = st.columns([1.0, 1.2], gap="large")
        with left:
            if recipe["image"]:
                st.image(recipe["image"], width="stretch")
            st.markdown(f"### {recipe['name']}")
            st.caption(
                f"{recipe['cuisine']} · {recipe['category']} · "
                f"Estimated prep {recipe['effort']['prep_minutes']} min + "
                f"cook {recipe['effort']['cook_minutes']} min · "
                f"Estimated difficulty: {recipe['effort']['difficulty']}"
            )
            st.caption(
                "TheMealDB does not provide standard prep/cook times or difficulty. "
                "These are rough step/ingredient-count estimates, not source values."
            )
            if st.button("Start cooking · add to history", type="primary"):
                history = st.session_state["history"]
                history.insert(
                    0,
                    {
                        "recipe_id": recipe["id"],
                        "name": recipe["name"],
                        "cooked_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
                    },
                )
                st.session_state["history"] = history[:30]
                st.toast("Cooking session added to your history.")
            if recipe["source_url"]:
                st.markdown(f"[Recipe source ↗]({safe_recipe_url(recipe)})")
            else:
                st.markdown("[Recipe source: TheMealDB ↗](https://www.themealdb.com/)")

        with right:
            st.markdown("#### Set your servings")
            serving_column, yield_column = st.columns(2)
            with serving_column:
                target_servings = st.number_input(
                    "People to feed",
                    min_value=1,
                    max_value=24,
                    value=2,
                    step=1,
                    key=f"target_servings_{recipe['id']}",
                )
            with yield_column:
                source_yield_text = st.text_input(
                    "Original recipe yield (if stated)",
                    placeholder="Leave blank if unknown",
                    key=f"source_yield_{recipe['id']}",
                )
            try:
                source_yield_value = float(source_yield_text) if source_yield_text.strip() else None
            except ValueError:
                source_yield_value = None
                st.warning("Enter a numeric source yield to scale ingredient quantities.")
            if source_yield_text.strip() and source_yield_value and source_yield_value > 0:
                factor = target_servings / source_yield_value
                st.caption(
                    f"Quantities scaled from the source yield ({source_yield_value:g} servings) "
                    f"to {target_servings}."
                )
            else:
                factor = 1
                st.caption(
                    "The source does not state serving yield. Quantities remain exactly as listed "
                    "until you enter the original yield."
                )

            st.markdown("#### Ingredients")
            for ingredient in recipe["ingredients"]:
                amount = scale_measure(ingredient["measure"], factor)
                st.markdown(f"- **{amount}** {ingredient['name']}")

            st.markdown("#### Cook along")
            if not recipe["steps"]:
                st.info("Step-by-step instructions are not listed by the recipe source.")
            else:
                step_key = f"step_{recipe['id']}"
                step_index = st.session_state.get(step_key, 0)
                step_index = min(step_index, len(recipe["steps"]) - 1)
                st.progress((step_index + 1) / len(recipe["steps"]))
                st.caption(f"Step {step_index + 1} of {len(recipe['steps'])}")
                st.markdown(f"### {recipe['steps'][step_index]}")
                previous_column, next_column = st.columns(2)
                if previous_column.button(
                    "← Previous step",
                    key=f"previous_{recipe['id']}",
                    disabled=step_index == 0,
                    width="stretch",
                ):
                    st.session_state[step_key] = step_index - 1
                    st.rerun()
                if next_column.button(
                    "Next step →",
                    key=f"next_{recipe['id']}",
                    disabled=step_index >= len(recipe["steps"]) - 1,
                    type="primary",
                    width="stretch",
                ):
                    st.session_state[step_key] = step_index + 1
                    st.rerun()
                with st.expander("Set a cooking timer for this step"):
                    cooking_timer(recipe["id"], step_index)

        st.markdown("#### Ingredient substitutions")
        recipe_matched, recipe_missing = match_ingredients(recipe, pantry)
        swap_suggestions = substitutions_for(recipe_missing)
        if swap_suggestions:
            for suggestion in swap_suggestions:
                st.markdown(
                    f"- **{suggestion['ingredient']} → {suggestion['substitute']}**  \n"
                    f"  {suggestion['note']}"
                )
            st.caption("Substitutions are general cooking ideas, not allergy or medical advice.")
        else:
            st.caption(
                "No vetted swap is available for the missing ingredients. "
                "Choose another recipe rather than assuming an untested substitute."
            )

        alternatives = [
            item for item in recommendations
            if item["id"] != recipe["id"] and item["coverage"] >= recipe["coverage"]
        ][:3]
        if alternatives:
            st.markdown("#### Similar pantry-friendly alternatives")
            alternative_columns = st.columns(len(alternatives))
            for column, alternative in zip(alternative_columns, alternatives):
                with column:
                    st.markdown(f"**{alternative['name']}**")
                    st.caption(
                        f"{len(alternative['matched'])}/{len(alternative['ingredients'])} "
                        f"ingredients matched · {alternative['cuisine']}"
                    )
                    if st.button(
                        "Prepare this instead",
                        key=f"alternative_{alternative['id']}",
                        on_click=choose_recipe,
                        args=(alternative["id"],),
                    ):
                        st.toast(f"Selected {alternative['name']}.")

with shop_tab:
    if not recommendations:
        st.info("Find a recipe in Discover to generate its shopping list.")
    else:
        shopping_id = st.session_state.get("prep_recipe_id", recommendations[0]["id"])
        if shopping_id not in {item["id"] for item in recommendations}:
            shopping_id = recommendations[0]["id"]
        recipe = next(item for item in recommendations if item["id"] == shopping_id)
        st.subheader(f"Shopping list · {recipe['name']}")
        st.caption("Only ingredients not currently matched in your pantry are listed.")
        _, missing = match_ingredients(recipe, pantry)
        factor, factor_error = servings_factor(recipe["id"])
        if factor_error:
            st.warning(factor_error)
        if factor is None:
            factor = 1
        if not missing:
            st.success("Your pantry covers every listed ingredient.")
        else:
            checked_names = []
            lines = []
            for index, ingredient in enumerate(missing):
                amount = scale_measure(ingredient["measure"], factor)
                label = f"{amount} {ingredient['name']}".strip()
                checked = st.checkbox(
                    label,
                    key=f"shopping_{recipe['id']}_{index}",
                )
                lines.append(f"[{'x' if checked else ' '}] {label}")
                if checked:
                    checked_names.append(ingredient["name"])
            st.caption(f"{len(checked_names)} of {len(missing)} shopping items checked")
            st.download_button(
                "Download shopping list",
                data=f"Shopping list — {recipe['name']}\n\n" + "\n".join(lines),
                file_name=f"{re.sub(r'[^a-z0-9]+', '-', recipe['name'].lower()).strip('-')}-shopping-list.txt",
                mime="text/plain",
                width="stretch",
            )
        alternatives_swaps = substitutions_for(missing)
        if alternatives_swaps:
            with st.expander("Possible ingredient swaps"):
                for suggestion in alternatives_swaps:
                    st.markdown(
                        f"- **{suggestion['ingredient']} → {suggestion['substitute']}**: "
                        f"{suggestion['note']}"
                    )

with nutrition_tab:
    st.subheader("Nutrition, with sources and assumptions")
    st.caption(
        "TheMealDB does not publish nutrition facts. mise. calculates estimates from "
        "USDA FoodData Central records only when you provide a gram weight for every "
        "ingredient and the original recipe yield."
    )
    saved_nutrition = st.session_state["nutrition_results"]
    if saved_nutrition:
        nutrition_rows = []
        for nutrition_id, result in saved_nutrition.items():
            nutrition_rows.append(
                {
                    "Recipe": result["name"],
                    "Calories / serving": round(result["values"]["calories"]),
                    "Protein (g)": round(result["values"]["protein_g"], 1),
                    "Carbs (g)": round(result["values"]["carbohydrate_g"], 1),
                    "Fat (g)": round(result["values"]["fat_g"], 1),
                    "Servings used": result["yield"],
                }
            )
        st.dataframe(
            pd.DataFrame(nutrition_rows),
            hide_index=True,
            width="stretch",
        )
        if len(nutrition_rows) == 1:
            selected_nutrition = next(iter(saved_nutrition.values()))
            values = selected_nutrition["values"]
            metric_columns = st.columns(4)
            metric_columns[0].metric("Calories / serving", f"{values['calories']:.0f} kcal")
            metric_columns[1].metric("Protein", f"{values['protein_g']:.1f} g")
            metric_columns[2].metric("Carbohydrates", f"{values['carbohydrate_g']:.1f} g")
            metric_columns[3].metric("Fat", f"{values['fat_g']:.1f} g")
        macro_rows = [
            {"Recipe": result["name"], "Macro": label, "Grams / serving": result["values"][key]}
            for result in saved_nutrition.values()
            for label, key in (
                ("Protein", "protein_g"),
                ("Carbohydrates", "carbohydrate_g"),
                ("Fat", "fat_g"),
            )
        ]
        macro_chart = px.bar(
            pd.DataFrame(macro_rows),
            x="Macro",
            y="Grams / serving",
            color="Recipe",
            barmode="group",
            title="USDA-derived macronutrients per serving",
            color_discrete_sequence=["#426d53", "#a9b88c", "#d39a67", "#8195a3"],
        )
        macro_chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#405148",
            margin=dict(l=8, r=8, t=55, b=8),
            yaxis_title="Grams",
            xaxis_title=None,
        )
        st.plotly_chart(macro_chart, width="stretch")
    else:
        st.info(
            "No recipe nutrition has been calculated in this session. Open Cook along, "
            "enter measured ingredient weights and the source yield, then run the USDA calculator."
        )

    if recommendations:
        selected_id_for_nutrition = st.selectbox(
            "Recipe to calculate",
            [item["id"] for item in recommendations],
            format_func=lambda recipe_id: next(
                item["name"] for item in recommendations if item["id"] == recipe_id
            ),
            key="nutrition_recipe_id",
        )
        nutrition_recipe = next(
            item for item in recommendations if item["id"] == selected_id_for_nutrition
        )
        st.markdown(f"#### Ingredient weights for {nutrition_recipe['name']}")
        st.warning(
            "Weights must describe the full source recipe, in grams. Source measures are "
            "prefilled only when they explicitly state a mass; convert other measures yourself "
            "or leave them at 0. No volume-to-weight guesses are made."
        )
        weight_values = []
        weight_columns = st.columns(2)
        for index, ingredient in enumerate(nutrition_recipe["ingredients"]):
            initial_grams = parse_weight_grams(ingredient["measure"]) or 0
            with weight_columns[index % 2]:
                grams = st.number_input(
                    f"{ingredient['name']} · grams in full recipe",
                    min_value=0,
                    max_value=100000,
                    value=int(round(initial_grams)),
                    step=10,
                    key=f"nutrition_weight_{nutrition_recipe['id']}_{index}",
                )
            weight_values.append(grams)
        yield_text = st.text_input(
            "Original recipe yield · servings",
            placeholder="Required: enter the yield from the original recipe",
            key=f"nutrition_yield_{nutrition_recipe['id']}",
        )
        try:
            configured_key = st.secrets.get("USDA_FDC_API_KEY", "")
        except StreamlitSecretNotFoundError:
            configured_key = ""
        api_key = os.getenv("USDA_FDC_API_KEY") or configured_key or "DEMO_KEY"
        st.caption(
            "Food data source: USDA FoodData Central (Foundation / SR Legacy). "
            "DEMO_KEY is used by default; a free USDA API key can be configured for higher limits."
        )
        if st.button("Calculate nutrition from USDA", type="primary"):
            try:
                recipe_yield = float(yield_text)
                with st.spinner("Looking up USDA ingredient nutrition records..."):
                    nutrition_values = calculate_per_serving_nutrition(
                        nutrition_recipe["ingredients"],
                        weight_values,
                        recipe_yield,
                        lambda name: get_usda_nutrients(name, api_key),
                    )
            except ValueError as error:
                st.error(str(error) or "Enter a positive recipe yield.")
            except RecipeSourceError as error:
                st.error(str(error))
            else:
                st.session_state["nutrition_results"][nutrition_recipe["id"]] = {
                    "name": nutrition_recipe["name"],
                    "yield": recipe_yield,
                    "values": nutrition_values,
                }
                st.success(
                    "Nutrition calculated per serving from the supplied gram weights "
                    "and USDA ingredient matches. Values are estimates, not laboratory analysis."
                )
                st.rerun()

    if recommendations:
        cuisine_data = pd.DataFrame(
            [
                {"Cuisine": name, "Recipes": count}
                for name, count in Counter(item["cuisine"] for item in recommendations).items()
            ]
        )
        cuisine_chart = px.bar(
            cuisine_data,
            x="Cuisine",
            y="Recipes",
            title="Available recipes by cuisine",
            color_discrete_sequence=["#64866a"],
        )
        cuisine_chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#405148",
            margin=dict(l=8, r=8, t=55, b=8),
        )
        st.plotly_chart(cuisine_chart, width="stretch")

with kitchen_tab:
    st.subheader("Your personal kitchen")
    favorites = st.session_state["favorites"]
    favorite_recipes = [item for item in recipes if item["id"] in favorites]
    favorite_column, history_column = st.columns(2, gap="large")
    with favorite_column:
        st.markdown("#### ♡ Favorite recipes")
        if favorite_recipes:
            for recipe in favorite_recipes:
                st.markdown(f"- [{recipe['name']}]({safe_recipe_url(recipe)}) · {recipe['cuisine']}")
                if st.button("Remove", key=f"remove_favorite_{recipe['id']}"):
                    updated = set(st.session_state["favorites"])
                    updated.discard(recipe["id"])
                    st.session_state["favorites"] = updated
                    st.rerun()
        else:
            st.caption("Tap ♡ Add favorite on any recipe to save it for this session.")
    with history_column:
        st.markdown("#### ⏱️ Cooking history")
        if st.session_state["history"]:
            for item in st.session_state["history"]:
                st.markdown(f"- **{item['name']}** · {item['cooked_at']}")
        else:
            st.caption("Start a cooking session to build your history.")

    st.divider()
    st.markdown("#### Meal plan")
    plan_date = st.date_input("Choose a day", value=date.today())
    plan_key = plan_date.isoformat()
    saved_day = st.session_state["meal_plan"].get(plan_key, {})
    recipe_names = ["— Not planned —"] + [item["name"] for item in recipes]
    meal_columns = st.columns(3)
    meal_selections = {}
    for column, meal_name in zip(meal_columns, ("Breakfast", "Lunch", "Dinner")):
        with column:
            old_value = saved_day.get(meal_name, "— Not planned —")
            default_index = recipe_names.index(old_value) if old_value in recipe_names else 0
            meal_selections[meal_name] = st.selectbox(
                meal_name,
                recipe_names,
                index=default_index,
                key=f"plan_{plan_key}_{meal_name}",
            )
    if st.button("Save this day's plan", type="primary"):
        st.session_state["meal_plan"][plan_key] = {
            meal_name: recipe_name
            for meal_name, recipe_name in meal_selections.items()
            if recipe_name != "— Not planned —"
        }
        st.success("Meal plan saved for this session.")
    if st.session_state["meal_plan"]:
        with st.expander("View saved meal plans"):
            for planned_date, meals in sorted(st.session_state["meal_plan"].items()):
                st.markdown(
                    f"**{planned_date}** · "
                    + (" · ".join(f"{meal}: {name}" for meal, name in meals.items()) or "No meals planned")
                )

with granite_tab:
    st.subheader("Recipe-grounded assistant · IBM Granite")
    st.caption(
        f"Retrieval: BM25 over {recipe_knowledge_base.document_count} live TheMealDB recipes. "
        "Retrieved recipe context is sent to IBM watsonx.ai only when you submit a question."
    )
    if watsonx_config is None:
        st.warning(
            "IBM Granite generation is not configured and will not run. "
            f"{watsonx_config_error}"
        )
        st.markdown("Configure these environment variables, then restart the app:")
        st.code(
            '$env:WATSONX_APIKEY = "your-IBM-Cloud-API-key"\n'
            '$env:WATSONX_PROJECT_ID = "your-watsonx-project-id"\n'
            '$env:WATSONX_URL = "https://us-south.ml.cloud.ibm.com"\n'
            f'$env:WATSONX_MODEL_ID = "{DEFAULT_GRANITE_MODEL}"',
            language="powershell",
        )
        st.caption(
            "WATSONX_URL and WATSONX_MODEL_ID have defaults; the API key and project ID are required. "
            "No credentials are stored in the repository or browser."
        )
    else:
        st.info(
            f"Configuration is present for `{watsonx_config.model_id}` at "
            f"`{watsonx_config.url}`. The live IBM request runs only after submission."
        )

    with st.form("granite_recipe_question"):
        granite_question = st.text_area(
            "Ask for a personalized recipe, substitution, cooking tip, or dietary adjustment",
            placeholder="Example: Suggest a quick dinner using my pantry and adapt it to be vegan.",
            max_chars=1200,
        )
        granite_submit = st.form_submit_button(
            "Retrieve recipes and ask IBM Granite",
            type="primary",
            disabled=watsonx_config is None,
        )

    if granite_submit:
        retrieval_query = "\n".join(
            [
                granite_question,
                f"Available ingredients: {', '.join(pantry)}",
                f"Dietary preference: {diet_filter}",
            ]
        ).strip()
        if not granite_question.strip() and not pantry:
            st.warning("Enter a request or add ingredients to your pantry before asking.")
        else:
            retrieved = recipe_knowledge_base.retrieve(retrieval_query, top_k=4)
            if not retrieved:
                st.warning(
                    "No recipe documents matched those terms, so Granite was not called. "
                    "Try ingredients or dish names found in the recipe catalog."
                )
            elif watsonx_config is not None:
                context = build_retrieved_context(retrieved)
                try:
                    with st.spinner(
                        f"Retrieving {len(retrieved)} recipes and calling IBM Granite..."
                    ):
                        granite_answer = generate_with_granite(
                            watsonx_config,
                            granite_question or "Suggest a recipe using the available ingredients.",
                            pantry,
                            diet_filter,
                            context,
                        )
                except GraniteRequestError as error:
                    st.error(str(error))
                else:
                    st.session_state["granite_result"] = {
                        "question": granite_question,
                        "answer": granite_answer,
                        "sources": [
                            {
                                "id": item["recipe"]["id"],
                                "name": item["recipe"]["name"],
                                "url": safe_recipe_url(item["recipe"]),
                                "score": item["score"],
                            }
                            for item in retrieved
                        ],
                    }

    granite_result = st.session_state["granite_result"]
    if granite_result:
        st.markdown("### Granite's answer")
        st.markdown(granite_result["answer"])
        st.markdown("#### Retrieved recipe sources")
        for index, source in enumerate(granite_result["sources"], start=1):
            st.markdown(
                f"- [R{index}: {source['name']} ↗]({source['url']}) "
                f"· BM25 score {source['score']:.3f}"
            )
    st.caption(
        "RAG grounds the answer in these retrieved recipes; it does not guarantee allergy safety "
        "or nutritional accuracy. Verify original instructions and labels."
    )

st.markdown("---")
st.caption(
    "mise. · Recipe source and photos: TheMealDB. Nutrition: USDA FoodData Central, "
    "calculated only from supplied weights and yield. Dietary filters and cooking estimates "
    "are informational; check original sources, product labels, allergens, and food-safety guidance."
)
