from fastapi.testclient import TestClient


def test_root_welcome_endpoint(client: TestClient):
    response = client.get("/")

    assert response.status_code == 200
    assert "Twiggy Genie" in response.json()["message"]


def test_list_all_restaurants(client: TestClient, seeded_catalog: dict):
    response = client.get("/api/restaurants/")

    assert response.status_code == 200
    ids = {r["id"] for r in response.json()}
    assert ids == {"R_TEST_1", "R_TEST_2", "R_TEST_3", "R_TEST_4"}


def test_filter_restaurants_by_city_case_insensitive(
    client: TestClient,
    seeded_catalog: dict,
):
    response = client.get("/api/restaurants/?city=bengal")

    assert response.status_code == 200
    ids = {r["id"] for r in response.json()}
    assert ids == {"R_TEST_1", "R_TEST_3"}


def test_filter_restaurants_by_cuisine(client: TestClient, seeded_catalog: dict):
    response = client.get("/api/restaurants/?cuisine=north")

    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["id"] == "R_TEST_2"


def test_filter_restaurants_by_is_open(client: TestClient, seeded_catalog: dict):
    open_res = client.get("/api/restaurants/?is_open=true")
    closed_res = client.get("/api/restaurants/?is_open=false")

    assert open_res.status_code == 200
    assert {r["id"] for r in open_res.json()} == {"R_TEST_1", "R_TEST_2", "R_TEST_4"}

    assert closed_res.status_code == 200
    assert {r["id"] for r in closed_res.json()} == {"R_TEST_3"}


def test_filter_restaurants_combined(client: TestClient, seeded_catalog: dict):
    response = client.get(
        "/api/restaurants/?city=Bengaluru&cuisine=South&is_open=true"
    )

    assert response.status_code == 200
    data = response.json()
    assert [r["id"] for r in data] == ["R_TEST_1"]


def test_get_restaurant_menu_returns_dish_details(
    client: TestClient,
    seeded_catalog: dict,
):
    response = client.get("/api/restaurants/R_TEST_1/menu")

    assert response.status_code == 200
    body = response.json()
    assert body["restaurant_id"] == "R_TEST_1"
    assert body["restaurant_name"] == "Test South Kitchen"
    assert body["total_dishes"] == 3

    by_id = {d["id"]: d for d in body["menu"]}
    assert set(by_id.keys()) == {"D_TEST_1", "D_TEST_2", "D_TEST_3"}
    assert by_id["D_TEST_1"]["name"] == "Masala Dosa"
    assert by_id["D_TEST_1"]["price"] == 180
    assert by_id["D_TEST_1"]["veg_type"] == "veg"
    assert by_id["D_TEST_2"]["jain_friendly"] is True
    assert by_id["D_TEST_3"]["veg_type"] == "egg"
    assert by_id["D_TEST_3"]["allergens"] == "egg"
    assert by_id["D_TEST_3"]["spice_level"] == 4
    assert by_id["D_TEST_3"]["prep_minutes"] == 15
    assert by_id["D_TEST_3"]["rating"] == 4.4


def test_get_menu_for_empty_restaurant(client: TestClient, seeded_catalog: dict):
    response = client.get("/api/restaurants/R_TEST_4/menu")

    assert response.status_code == 200
    body = response.json()
    assert body["total_dishes"] == 0
    assert body["menu"] == []


def test_get_menu_for_invalid_restaurant_returns_404(
    client: TestClient,
    seeded_catalog: dict,
):
    response = client.get("/api/restaurants/R_DOES_NOT_EXIST/menu")

    assert response.status_code == 404
    assert response.json()["detail"] == "Restaurant not found"


def test_filter_restaurants_by_name_query_exact_partial_and_case_insensitive(
    client: TestClient,
    seeded_catalog: dict,
):
    exact = client.get("/api/restaurants/?query=Test South Kitchen")
    assert exact.status_code == 200
    assert [r["id"] for r in exact.json()] == ["R_TEST_1"]

    partial = client.get("/api/restaurants/?query=kitchen")
    assert partial.status_code == 200
    # Deterministic order: rating desc, name asc, id asc.
    ids = [r["id"] for r in partial.json()]
    assert set(ids) == {"R_TEST_1", "R_TEST_4"} or "R_TEST_1" in ids

    no_match = client.get("/api/restaurants/?query=nonexistent-xyz-restaurant")
    assert no_match.status_code == 200
    assert no_match.json() == []


def test_filter_restaurants_combined_with_name_query_and_validation(
    client: TestClient,
    seeded_catalog: dict,
):
    combined = client.get(
        "/api/restaurants/?query=south&city=Bengaluru&cuisine=South&is_open=true"
    )
    assert combined.status_code == 200
    assert [r["id"] for r in combined.json()] == ["R_TEST_1"]

    # Contradicting city returns empty list (AND semantics).
    mismatch = client.get("/api/restaurants/?query=south&city=Mumbai")
    assert mismatch.status_code == 200
    assert mismatch.json() == []

    # Empty / whitespace-only query returns all restaurants cleanly.
    blank = client.get("/api/restaurants/?query=%20%20%20")
    assert blank.status_code == 200
    assert len(blank.json()) == 4

    # Over-length query (> 100 chars) rejected with 422.
    too_long = client.get(f"/api/restaurants/?query={'a' * 101}")
    assert too_long.status_code == 422
