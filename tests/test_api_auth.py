"""Accounts, sign-in, and who may see and delete which assessment."""

import uuid
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from src.auth.passwords import hash_password, verify_password
from src.auth.sessions import COOKIE_NAME
from src.db.models import Assessment, CostEstimate, User, UserSession
from src.retention import purge_expired
from src.settings import RateLimits
from tests.conftest import PASSWORD, image_bytes, sign_up


def create(client) -> str:
    response = client.post(
        "/api/v1/assessments", files=[("photos", ("car.jpg", image_bytes("JPEG"), "image/jpeg"))]
    )
    assert response.status_code == 202
    return response.json()["id"]


def finish(services, assessment_id: str) -> None:
    with services.session_factory() as session:
        session.get(Assessment, uuid.UUID(assessment_id)).status = "done"
        session.commit()


def test_a_password_verifies_against_its_own_hash_only():
    stored = hash_password("s3cret-enough", log_n=4)

    assert verify_password("s3cret-enough", stored)
    assert not verify_password("s3cret-enougH", stored)
    assert not verify_password("s3cret-enough", "bcrypt$whatever")


def test_signing_up_signs_in_with_an_http_only_cookie(anonymous):
    response = sign_up(anonymous, "New.User@Example.com")

    assert response.status_code == 201
    assert response.json() == {"email": "new.user@example.com"}
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE_NAME}=")
    assert "HttpOnly" in cookie and "SameSite=lax" in cookie
    assert anonymous.get("/api/v1/auth/me").json() == {"email": "new.user@example.com"}


def test_the_database_keeps_only_the_hash_of_the_session_token(anonymous, services):
    sign_up(anonymous)
    token = anonymous.cookies[COOKIE_NAME]

    with services.session_factory() as session:
        (stored,) = session.query(UserSession).all()
        user = session.query(User).one()
    assert stored.token_hash != token and len(stored.token_hash) == 64
    assert PASSWORD not in user.password_hash


def test_an_email_signs_up_once(anonymous):
    sign_up(anonymous)

    assert sign_up(anonymous, "OWNER@example.com").status_code == 409


def test_a_short_password_or_a_bad_email_is_refused(anonymous):
    assert sign_up(anonymous, password="short").status_code == 422
    assert sign_up(anonymous, email="not-an-email").status_code == 422


# One client per browser; each stays open, as closing one shuts the app down
# and with it the in-memory database


def test_signing_in_needs_the_right_password(app):
    with TestClient(app) as first, TestClient(app) as second:
        sign_up(first)

        def login(password):
            return second.post(
                "/api/v1/auth/login", json={"email": "owner@example.com", "password": password}
            )

        assert login("wrong password").status_code == 401
        assert second.get("/api/v1/auth/me").status_code == 401
        assert login(PASSWORD).status_code == 200
        assert second.get("/api/v1/auth/me").status_code == 200


def test_an_unknown_email_gets_the_same_answer_as_a_wrong_password(anonymous):
    response = anonymous.post(
        "/api/v1/auth/login", json={"email": "nobody@example.com", "password": PASSWORD}
    )

    assert (response.status_code, response.json()["detail"]) == (401, "Wrong email or password.")


def test_a_disabled_account_cannot_sign_in(app, services):
    with TestClient(app) as first, TestClient(app) as second:
        sign_up(first)
        with services.session_factory() as session:
            session.query(User).one().is_active = False
            session.commit()

        response = second.post(
            "/api/v1/auth/login", json={"email": "owner@example.com", "password": PASSWORD}
        )

        assert response.status_code == 403
        assert first.get("/api/v1/auth/me").status_code == 401


def test_signing_out_ends_the_session(client, services):
    token = client.cookies[COOKIE_NAME]

    assert client.post("/api/v1/auth/logout").status_code == 204

    with services.session_factory() as session:
        assert session.query(UserSession).count() == 0
    client.cookies.set(COOKIE_NAME, token)
    assert client.get("/api/v1/auth/me").status_code == 401


def test_an_expired_session_signs_nobody_in(client, services):
    with services.session_factory() as session:
        session.query(UserSession).one().expires_at = datetime.now(UTC) - timedelta(minutes=1)
        session.commit()

    assert client.get("/api/v1/assessments").status_code == 401


def test_assessments_need_a_signed_in_user(anonymous):
    assert anonymous.get("/api/v1/assessments").status_code == 401
    assert anonymous.get(f"/api/v1/assessments/{uuid.uuid4()}").status_code == 401
    assert anonymous.post("/api/v1/assessments").status_code == 401


def test_reference_and_health_stay_public(anonymous):
    assert anonymous.get("/api/v1/reference").status_code == 200
    assert anonymous.get("/api/health").status_code == 200


def test_someone_elses_assessment_is_not_found(app):
    with TestClient(app) as owner, TestClient(app) as other:
        sign_up(owner)
        assessment_id = create(owner)
        seen = owner.get(f"/api/v1/assessments/{assessment_id}")
        photo_url = seen.json()["photos"][0]["url"]
        sign_up(other, "other@example.com")

        assert other.get("/api/v1/assessments").json() == []
        assert other.get(f"/api/v1/assessments/{assessment_id}").status_code == 404
        assert other.get(
            f"/api/v1/assessments/{assessment_id}", headers={"If-None-Match": seen.headers["ETag"]}
        ).status_code == 404
        assert other.get(photo_url).status_code == 404
        assert other.delete(f"/api/v1/assessments/{assessment_id}").status_code == 404
        assert other.post(f"/api/v1/assessments/{assessment_id}/rerun").status_code == 404


def test_deleting_an_assessment_removes_its_photos_and_estimate(client, services):
    assessment_id = create(client)
    finish(services, assessment_id)
    with services.session_factory() as session:
        session.add(
            CostEstimate(
                assessment_id=uuid.UUID(assessment_id),
                segment="mid",
                segment_basis="default",
                low_usd=0,
                expected_usd=0,
                high_usd=0,
                priced_on=datetime.now(UTC).date(),
            )
        )
        session.commit()

    assert client.delete(f"/api/v1/assessments/{assessment_id}").status_code == 204

    assert services.file_store.objects == {}
    with services.session_factory() as session:
        assert session.query(Assessment).count() == 0
        assert session.query(CostEstimate).count() == 0
    assert client.get(f"/api/v1/assessments/{assessment_id}").status_code == 404


def test_an_assessment_being_processed_cannot_be_deleted(client, services):
    assessment_id = create(client)

    response = client.delete(f"/api/v1/assessments/{assessment_id}")

    assert response.status_code == 409
    assert len(services.file_store.objects) == 1


def test_the_purge_goes_on_past_a_batch_it_cannot_delete(client, services, monkeypatch):
    stuck, other = create(client), create(client)
    month_ago = datetime.now(UTC) - timedelta(days=31)
    with services.session_factory() as session:
        for assessment in session.query(Assessment).all():
            assessment.created_at = month_ago
        stuck_key = session.get(Assessment, uuid.UUID(stuck)).photos[0].storage_key
        session.commit()
    delete = services.file_store.delete

    def refuse_stuck(keys):
        if stuck_key in keys:
            raise ConnectionError("storage refused")
        delete(keys)

    monkeypatch.setattr(services.file_store, "delete", refuse_stuck)
    monkeypatch.setattr("src.retention.PURGE_BATCH", 1)

    deleted = purge_expired(services.session_factory, services.file_store, days=30)

    assert deleted == 1
    assert [item["id"] for item in client.get("/api/v1/assessments").json()] == [stuck]
    assert other not in str(services.file_store.objects)


def test_deleting_the_account_removes_its_assessments_files_and_sessions(client, services):
    finish(services, create(client))

    response = client.request("DELETE", "/api/v1/auth/account", json={"password": PASSWORD})

    assert response.status_code == 204
    assert services.file_store.objects == {}
    with services.session_factory() as session:
        counts = [session.query(table).count() for table in (User, UserSession, Assessment)]
    assert counts == [0, 0, 0]
    assert client.get("/api/v1/auth/me").status_code == 401


def test_deleting_the_account_needs_the_password_and_no_run_in_progress(client, services):
    assessment_id = create(client)

    wrong = client.request("DELETE", "/api/v1/auth/account", json={"password": "not it at all"})
    busy = client.request("DELETE", "/api/v1/auth/account", json={"password": PASSWORD})
    finish(services, assessment_id)
    done = client.request("DELETE", "/api/v1/auth/account", json={"password": PASSWORD})

    assert (wrong.status_code, busy.status_code, done.status_code) == (403, 409, 204)


def test_the_purge_deletes_what_is_older_than_the_retention_period(client, services):
    old, recent = create(client), create(client)
    with services.session_factory() as session:
        session.get(Assessment, uuid.UUID(old)).created_at = datetime.now(UTC) - timedelta(days=31)
        session.commit()

    deleted = purge_expired(services.session_factory, services.file_store, days=30)

    assert deleted == 1
    assert [item["id"] for item in client.get("/api/v1/assessments").json()] == [recent]
    assert len(services.file_store.objects) == 1


def test_without_a_retention_period_the_purge_keeps_assessments(client, services):
    create(client)

    later = datetime.now(UTC) + timedelta(days=365)
    assert purge_expired(services.session_factory, services.file_store, None, now=later) == 0


def test_the_purge_removes_expired_sessions(client, services):
    with services.session_factory() as session:
        session.query(UserSession).one().expires_at = datetime.now(UTC) - timedelta(days=1)
        session.commit()

    purge_expired(services.session_factory, services.file_store, days=30)

    with services.session_factory() as session:
        assert session.query(UserSession).count() == 0


def test_photos_already_stored_are_removed_when_the_upload_fails(client, services):
    calls = []
    put = services.file_store.put

    def fail_second(key, data, content_type):
        calls.append(key)
        if len(calls) == 2:
            raise ConnectionError("store down")
        put(key, data, content_type)

    services.file_store.put = fail_second
    response = client.post(
        "/api/v1/assessments",
        files=[("photos", (f"{n}.jpg", image_bytes("JPEG"), "image/jpeg")) for n in "ab"],
    )

    assert response.status_code == 503
    assert services.file_store.objects == {}


def test_the_sign_up_form_gets_the_password_length_the_api_enforces(anonymous):
    length = anonymous.get("/api/v1/reference").json()["password_length"]

    assert sign_up(anonymous, password="x" * (length["min"] - 1)).status_code == 422
    assert sign_up(anonymous, password="x" * length["min"]).status_code == 201


def count_hashes(monkeypatch):
    from src.auth import passwords

    calls = []
    real = passwords._derive

    def counting(*args):
        calls.append(args[2])
        return real(*args)

    monkeypatch.setattr(passwords, "_derive", counting)
    return calls


def test_an_unknown_email_costs_as_many_hashes_as_a_known_one(anonymous, monkeypatch):
    sign_up(anonymous)
    wrong = {"email": "nobody@example.com", "password": PASSWORD}
    anonymous.post("/api/v1/auth/login", json=wrong)
    calls = count_hashes(monkeypatch)

    anonymous.post("/api/v1/auth/login", json=wrong)
    unknown = len(calls)
    anonymous.post("/api/v1/auth/login", json={"email": "owner@example.com", "password": "x" * 9})

    assert unknown == len(calls) - unknown == 1


def test_sign_in_is_turned_away_while_every_hashing_turn_is_taken(anonymous, monkeypatch):
    from src.auth import passwords

    sign_up(anonymous)
    monkeypatch.setattr(passwords, "WAIT_SECONDS", 0.01)
    for _ in range(passwords.MAX_CONCURRENT):
        passwords._turns.acquire()
    try:
        response = anonymous.post(
            "/api/v1/auth/login", json={"email": "owner@example.com", "password": PASSWORD}
        )
    finally:
        for _ in range(passwords.MAX_CONCURRENT):
            passwords._turns.release()

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert response.json()["detail"] == "Too many sign-ins at once. Try again in a moment."


def test_routes_without_their_own_limit_get_the_default_one():
    from src.api.app import create_app
    from src.api.limiter import limiter
    from tests.conftest import make_services

    services = make_services()
    api = services.settings.api.model_copy(update={"rate_limit": RateLimits(default="2/minute")})
    services.settings = services.settings.model_copy(update={"api": api})
    limiter._storage.reset()
    try:
        with TestClient(create_app(services)) as client:
            answers = [client.get("/api/v1/reference").status_code for _ in range(3)]
            health = [client.get("/api/health").status_code for _ in range(3)]
    finally:
        limiter._storage.reset()

    assert answers == [200, 200, 429]
    assert health == [200, 200, 200]


def test_every_api_route_but_the_health_check_has_a_rate_limit():
    from src.api.limiter import limiter
    from src.api.routers import assessments, auth, reference

    endpoints = {
        f"{route.endpoint.__module__}.{route.endpoint.__name__}"
        for router in (assessments.router, auth.router, reference.router)
        for route in router.routes
    }

    limited = {*limiter._route_limits, *limiter._dynamic_route_limits}
    assert endpoints - limited == set()
