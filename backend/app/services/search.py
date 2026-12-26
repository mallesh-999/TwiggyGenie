"""Reusable dish search service with authoritative profile safety enforcement."""

from __future__ import annotations

from collections.abc import Iterable
import re

from fastapi import HTTPException, status
from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from app.models.dish import Dish
from app.models.restaurant import Restaurant
from app.models.user import User
from app.schemas.dish import (
    AllergenMetadataStatus,
    CompatibilityReason,
    DietType,
    DishCompatibility,
    DishSearchItem,
    DishSearchResponse,
)


# Lower rank = stricter dietary restriction.
_DIET_STRICTNESS: dict[str, int] = {
    "jain": 0,
    "veg": 1,
    "eggetarian": 2,
    "nonveg": 3,
}

_VALID_VEG_TYPES: frozenset[str] = frozenset({"veg", "egg", "nonveg"})

_ALLERGEN_SPLIT_RE = re.compile(r"[,;]+")

UNKNOWN_ALLERGEN_TOKENS: frozenset[str] = frozenset({
    "unknown",
    "unspecified",
    "unverified",
    "not_specified",
    "tbd",
    "n/a",
    "na",
    "n_a",
    "n.a.",
    "none_specified",
    "?",
})

ALLERGEN_ALIASES: dict[str, str] = {
    "peanut": "peanut",
    "peanuts": "peanut",
    "groundnut": "peanut",
    "groundnuts": "peanut",
    "tree_nut": "tree_nut",
    "tree nut": "tree_nut",
    "tree nuts": "tree_nut",
    "treenut": "tree_nut",
    "treenuts": "tree_nut",
    "egg": "egg",
    "eggs": "egg",
    "dairy": "dairy",
    "milk": "dairy",
    "lactose": "dairy",
    "gluten": "gluten",
    "wheat": "gluten",
    "soy": "soy",
    "soya": "soy",
    "shellfish": "shellfish",
    "prawn": "shellfish",
    "prawns": "shellfish",
    "shrimp": "shellfish",
}


def normalize_allergen(raw: str) -> str:
    """Normalize an allergen string to its canonical lowercase token."""
    if not isinstance(raw, str):
        return ""
    cleaned = " ".join(raw.strip().lower().replace("-", " ").replace("_", " ").split())
    if not cleaned:
        return ""
    if cleaned in ALLERGEN_ALIASES:
        return ALLERGEN_ALIASES[cleaned]
    return cleaned.replace(" ", "_")


def normalize_allergens(values: Iterable[str] | None) -> set[str]:
    """Normalize an iterable (or delimited string) of allergens into canonical tokens."""
    if not values:
        return set()
    if isinstance(values, str):
        raw_items: Iterable[object] = _ALLERGEN_SPLIT_RE.split(values)
    elif isinstance(values, Iterable):
        raw_items = values
    else:
        return set()
    normalized: set[str] = set()
    for value in raw_items:
        if not isinstance(value, str) or not value:
            continue
        for part in _ALLERGEN_SPLIT_RE.split(value):
            token = normalize_allergen(part)
            if token:
                normalized.add(token)
    return normalized


def parse_dish_allergens(raw: str | None) -> list[str]:
    """Parse and normalize a dish's comma- or semicolon-separated allergens field."""
    if not raw or not isinstance(raw, str):
        return []
    seen: list[str] = []
    seen_set: set[str] = set()
    for part in _ALLERGEN_SPLIT_RE.split(raw):
        token = normalize_allergen(part)
        if token and token not in seen_set:
            seen.append(token)
            seen_set.add(token)
    return seen


def _is_unknown_or_malformed_token(token: str) -> bool:
    """Return True when a normalized token cannot be trusted as a known allergen."""
    if token in UNKNOWN_ALLERGEN_TOKENS:
        return True
    return not any(ch.isalnum() for ch in token)


def inspect_dish_allergens(
    raw: str | None,
) -> tuple[list[str], AllergenMetadataStatus]:
    """Return canonical dish allergens and metadata completeness status.

    The empty string ``""`` (or whitespace-only string) represents an explicitly
    empty allergen list (matching the imported dataset format ``",".join([])``).
    ``None`` is treated as missing metadata. Unknown sentinels (e.g.
    ``"unknown"``, ``"n/a"``), non-alphanumeric segments (e.g. ``"---"``,
    ``"???"``), and non-empty strings yielding no valid tokens (e.g. ``",,,"``,
    ``";;;"``) are treated as ``"unknown"`` so callers fail closed.
    """
    if raw is None:
        return [], "missing"
    if not isinstance(raw, str):
        return [], "unknown"
    if not raw.strip():
        return [], "known"

    known_allergens: list[str] = []
    seen_set: set[str] = set()
    has_unknown = False

    for part in _ALLERGEN_SPLIT_RE.split(raw):
        if not part.strip():
            continue
        token = normalize_allergen(part)
        if not token or _is_unknown_or_malformed_token(token):
            has_unknown = True
            continue
        if token not in seen_set:
            known_allergens.append(token)
            seen_set.add(token)

    if has_unknown or not known_allergens:
        return known_allergens, "unknown"
    return known_allergens, "known"


def evaluate_dish_compatibility(
    dish: Dish,
    user: User,
) -> DishCompatibility:
    """Evaluate a dish against the user's authoritative dietary profile.

    Conservatively rejects dishes when required dietary or allergen metadata
    is missing or unknown and safety cannot be established.
    """
    effective_diet = resolve_effective_diet(user.diet, None)
    user_allergens = normalize_allergens(user.allergens)

    reasons: list[CompatibilityReason] = []

    raw_veg_type = dish.veg_type
    veg_type = raw_veg_type.strip().lower() if isinstance(raw_veg_type, str) else ""

    if effective_diet == "nonveg":
        diet_compatible = True
    elif veg_type not in _VALID_VEG_TYPES:
        diet_compatible = False
        reasons.append("diet_metadata_unknown")
    elif effective_diet == "veg":
        diet_compatible = veg_type == "veg"
        if not diet_compatible:
            reasons.append("diet_incompatible")
    elif effective_diet == "jain":
        if veg_type != "veg":
            diet_compatible = False
            reasons.append("diet_incompatible")
        elif dish.jain_friendly is None:
            diet_compatible = False
            reasons.append("diet_metadata_unknown")
        elif dish.jain_friendly is True:
            diet_compatible = True
        else:
            diet_compatible = False
            reasons.append("diet_incompatible")
    else:  # eggetarian
        diet_compatible = veg_type in ("veg", "egg")
        if not diet_compatible:
            reasons.append("diet_incompatible")

    dish_allergens, allergen_status = inspect_dish_allergens(dish.allergens)
    conflicting_allergens = sorted(user_allergens & set(dish_allergens))
    allergen_compatible = True

    if conflicting_allergens:
        allergen_compatible = False
        reasons.append("allergen_conflict")

    if user_allergens and allergen_status == "missing":
        allergen_compatible = False
        reasons.append("allergen_metadata_missing")
    elif user_allergens and allergen_status == "unknown":
        allergen_compatible = False
        reasons.append("allergen_metadata_unknown")

    return DishCompatibility(
        is_compatible=diet_compatible and allergen_compatible,
        diet_compatible=diet_compatible,
        allergen_compatible=allergen_compatible,
        allergen_metadata_status=allergen_status,
        conflicting_allergens=conflicting_allergens,
        reasons=reasons,
    )


def format_compatibility_rejection_detail(
    compatibility: DishCompatibility,
) -> str:
    """Format a safe, client-friendly error detail without exposing profile secrets."""
    messages: list[str] = []
    for reason in compatibility.reasons:
        if reason == "diet_incompatible":
            messages.append("incompatible with your dietary restrictions")
        elif reason == "diet_metadata_unknown":
            messages.append("dietary metadata is missing or unknown")
        elif reason == "allergen_conflict":
            allergens = ", ".join(compatibility.conflicting_allergens)
            messages.append(f"contains restricted allergen(s): {allergens}")
        elif reason == "allergen_metadata_missing":
            messages.append("allergen metadata is missing")
        elif reason == "allergen_metadata_unknown":
            messages.append("allergen metadata is unknown")

    if not messages:
        return "Cannot add dish: incompatible with your dietary profile"
    return f"Cannot add dish: {'; '.join(messages)}"


def resolve_effective_diet(
    profile_diet: str | None,
    requested_diet: DietType | None,
) -> DietType:
    """Return the stricter of the user's profile diet and requested diet.

    Callers/LLMs may narrow results (e.g. nonveg -> veg -> jain) but can never
    weaken the user's stored dietary restriction.
    """
    profile_clean = (profile_diet or "nonveg").strip().lower()
    if profile_clean not in _DIET_STRICTNESS:
        profile_clean = "nonveg"

    if requested_diet is None:
        return profile_clean  # type: ignore[return-value]

    if _DIET_STRICTNESS[requested_diet] < _DIET_STRICTNESS[profile_clean]:
        return requested_diet
    return profile_clean  # type: ignore[return-value]


def search_dishes(
    db: Session,
    current_user: User,
    *,
    query: str | None = None,
    city: str | None = None,
    restaurant_id: str | None = None,
    max_price: int | None = None,
    spice_min: int | None = None,
    spice_max: int | None = None,
    max_prep_minutes: int | None = None,
    diet: DietType | None = None,
    exclude_allergens: Iterable[str] | None = None,
    only_open: bool = True,
    limit: int = 20,
) -> DishSearchResponse:
    """Search dishes with mandatory user-profile dietary and allergen safety."""
    if spice_min is not None and spice_max is not None and spice_min > spice_max:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="spice_min cannot be greater than spice_max",
        )

    effective_diet = resolve_effective_diet(current_user.diet, diet)
    effective_allergens = normalize_allergens(current_user.allergens) | normalize_allergens(
        exclude_allergens
    )

    stmt = (
        db.query(Dish, Restaurant)
        .join(Restaurant, Dish.restaurant_id == Restaurant.id)
    )

    if only_open:
        stmt = stmt.filter(Restaurant.is_open.is_(True))

    if city and city.strip():
        stmt = stmt.filter(Restaurant.city.ilike(f"%{city.strip()}%"))

    if restaurant_id and restaurant_id.strip():
        stmt = stmt.filter(Dish.restaurant_id == restaurant_id.strip())

    if query and query.strip():
        stmt = stmt.filter(Dish.name.ilike(f"%{query.strip()}%"))

    if max_price is not None:
        stmt = stmt.filter(Dish.price <= max_price)

    if spice_min is not None:
        stmt = stmt.filter(Dish.spice_level >= spice_min)

    if spice_max is not None:
        stmt = stmt.filter(Dish.spice_level <= spice_max)

    if max_prep_minutes is not None:
        stmt = stmt.filter(Dish.prep_minutes <= max_prep_minutes)

    if effective_diet == "veg":
        stmt = stmt.filter(Dish.veg_type == "veg")
    elif effective_diet == "jain":
        stmt = stmt.filter(
            and_(Dish.veg_type == "veg", Dish.jain_friendly.is_(True))
        )
    elif effective_diet == "eggetarian":
        stmt = stmt.filter(or_(Dish.veg_type == "veg", Dish.veg_type == "egg"))
    # nonveg: no veg_type restriction.

    rows = (
        stmt.order_by(
            Dish.rating.desc(),
            Dish.price.asc(),
            Dish.id.asc(),
        )
        .all()
    )

    matched: list[DishSearchItem] = []
    for dish, restaurant in rows:
        dish_allergens, allergen_status = inspect_dish_allergens(dish.allergens)
        if effective_allergens and (
            allergen_status != "known" or (effective_allergens & set(dish_allergens))
        ):
            continue

        matched.append(
            DishSearchItem(
                dish_id=dish.id,
                dish_name=dish.name,
                restaurant_id=restaurant.id,
                restaurant_name=restaurant.name,
                city=restaurant.city,
                cuisine=restaurant.cuisine,
                is_open=bool(restaurant.is_open),
                veg_type=dish.veg_type,
                jain_friendly=bool(dish.jain_friendly),
                spice_level=dish.spice_level,
                allergens=dish_allergens,
                price=dish.price,
                prep_minutes=dish.prep_minutes,
                rating=dish.rating,
            )
        )
        if len(matched) >= limit:
            break

    return DishSearchResponse(
        applied_diet=effective_diet,
        excluded_allergens=sorted(effective_allergens),
        total_results=len(matched),
        dishes=matched,
    )
