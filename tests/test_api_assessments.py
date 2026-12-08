import json
import uuid
from datetime import date

from src.db.catalogue import AdviceRule
from src.db.models import Assessment, CostEstimate
from src.domain.results import Advice
from tests.conftest import RecordingQueue, image_bytes, make_services


def post(client, files, lot=None):
    data = {"lot": json.dumps(lot)} if lot is not None else {}
    return client.post("/api/v1/assessments", files=files, data=data)


def jpeg(name="car.jpg", **kwargs):
    return ("photos", (name, image_bytes("JPEG", **kwargs), "image/jpeg"))


def test_create_stores_photos_and_queues_the_job(client, services):
    response = post(client, [jpeg("a.jpg"), jpeg("b.jpg")], {"make": "Toyota", "year": 2019})

    assert response.status_code == 202
    body = response.json()
    assessment_id = uuid.UUID(body["id"])
    assert body["status"] == "queued"
    assert services.job_queue.queued == [assessment_id]
    assert len(services.file_store.objects) == 2

    with services.session_factory() as session:
        assessment = session.get(Assessment, assessment_id)
        assert [p.filename for p in assessment.photos] == ["a.jpg", "b.jpg"]
        assert assessment.lot["make"] == "Toyota"
        assert set(assessment.stages.values()) == {"pending"}


def test_get_returns_progress_photos_and_lot(client):
    created = post(client, [jpeg()], {"make": "Ford", "model": "Fusion", "year": 2017}).json()

    response = client.get(f"/api/v1/assessments/{created['id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "2017 Ford Fusion"
    assert [stage["name"] for stage in body["stages"]] == [
        "photos", "vehicle", "parts", "damage", "cost", "advice",
    ]
    assert body["photos"][0]["width"] == 32
    assert body["lot"]["destination_country"] is None


def test_photo_download_returns_the_stored_bytes(client):
    created = post(client, [jpeg()]).json()
    photo = client.get(f"/api/v1/assessments/{created['id']}").json()["photos"][0]

    response = client.get(photo["url"])

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == image_bytes("JPEG")


def test_photo_of_another_assessment_is_not_served(client):
    first = post(client, [jpeg()]).json()
    second = post(client, [jpeg()]).json()
    photo_id = client.get(f"/api/v1/assessments/{first['id']}").json()["photos"][0]["id"]

    response = client.get(f"/api/v1/assessments/{second['id']}/photos/{photo_id}")

    assert response.status_code == 404


def test_unknown_assessment_is_404(client):
    assert client.get(f"/api/v1/assessments/{uuid.uuid4()}").status_code == 404


def test_type_comes_from_the_file_not_the_header(client):
    response = client.post(
        "/api/v1/assessments",
        files=[("photos", ("fake.jpg", b"not an image at all", "image/jpeg"))],
    )

    assert response.status_code == 415


def test_unsupported_format_is_415(client):
    response = client.post(
        "/api/v1/assessments",
        files=[("photos", ("car.gif", image_bytes("GIF"), "image/gif"))],
    )

    assert response.status_code == 415
    assert "GIF" in response.json()["detail"]


def test_too_many_photos_is_400(client):
    response = post(client, [jpeg(f"{i}.jpg") for i in range(4)])

    assert response.status_code == 400


def test_too_many_pixels_is_413(client):
    response = post(client, [jpeg(width=1200, height=1000)])

    assert response.status_code == 413


def test_invalid_lot_is_422_with_field_errors(client):
    response = post(client, [jpeg()], {"vin": "TOO-SHORT", "year": 1800})

    assert response.status_code == 422
    fields = {tuple(error["loc"]) for error in response.json()["detail"]}
    assert ("vin",) in fields and ("year",) in fields


def test_unknown_lot_field_is_rejected(client):
    response = post(client, [jpeg()], {"colour": "red"})

    assert response.status_code == 422


def test_queue_outage_fails_the_assessment_and_returns_503(client, services):
    services.job_queue.fail = True

    response = post(client, [jpeg()])

    assert response.status_code == 503
    with services.session_factory() as session:
        (assessment,) = session.query(Assessment).all()
        assert assessment.status == "failed"


ADVICE = Advice(
    source="llm",
    verdict="caution",
    summary="Check the frame.",
    reasons=[],
    risks=[],
    registration_notes=[],
    likely_hidden_damage=[],
    checklist_before_bidding=[],
    confidence="medium",
    note=None,
    rules=[],
    calls=[],
).model_dump()


def test_list_shows_recent_first_with_bid_repair_cost_and_verdict(client, services):
    post(client, [jpeg()], {"make": "Kia", "current_bid": 1250})
    audi = post(client, [jpeg()], {"make": "Audi"}).json()["id"]
    with services.session_factory() as session:
        assessment = session.get(Assessment, uuid.UUID(audi))
        assessment.results = {"advice": ADVICE}
        session.add(CostEstimate(
            assessment_id=assessment.id,
            segment="mid",
            segment_basis="default",
            low_usd=525,
            expected_usd=1357.5,
            high_usd=2230,
            priced_on=date(2026, 12, 7),
        ))
        session.commit()

    body = client.get("/api/v1/assessments").json()

    assert [
        (item["title"], item["current_bid"], item["repair_low_usd"], item["repair_high_usd"],
         item["verdict"])
        for item in body
    ] == [("Audi", None, 525.0, 2230.0, "caution"), ("Kia", 1250.0, None, None, None)]


def test_reference_lists_choices_and_stages(client):
    body = client.get("/api/v1/reference").json()

    assert {"value": "salvage", "label": "Salvage"} in body["title_types"]
    assert body["stages"][0] == {"name": "photos", "label": "Load photos"}
    assert body["part_colors"] == {"Bumper": "#ff8c00"}
    # The test settings have no damage model
    assert body["damage_types"] == []


def test_reference_lists_the_countries_the_registration_rules_cover(client, services):
    assert client.get("/api/v1/reference").json()["countries"] == []
    with services.session_factory() as session:
        for code, country in [("PL-1", "PL"), ("UA-1", "UA"), ("UA-2", "UA")]:
            session.add(AdviceRule(
                code=code, country=country, topic="title", text="t", source_title="s",
                source_url="https://example.com", verified_on=date(2026, 12, 8),
            ))
        session.commit()

    assert client.get("/api/v1/reference").json()["countries"] == ["PL", "UA"]


def test_reference_gives_the_upload_limits_of_the_settings(client):
    body = client.get("/api/v1/reference").json()

    assert body["limits"] == {"max_photos": 3, "max_upload_mb": 1, "max_megapixels": 1.0}


def test_reference_says_which_fuel_types_have_an_engine_and_a_battery(client):
    body = client.get("/api/v1/reference").json()

    assert {"value": "plug_in_hybrid", "label": "Plug-in hybrid"} in body["fuel_types"]
    assert body["powertrain"] == {
        "no_engine": ["electric"],
        "battery": ["electric", "plug_in_hybrid"],
    }


def test_health_reports_every_dependency(client):
    body = client.get("/api/health").json()

    assert body == {
        "status": "ok", "version": "9.9.9", "database": "ok", "queue": "ok", "storage": "ok"
    }


def test_health_is_degraded_while_the_queue_is_down():
    from fastapi.testclient import TestClient

    from src.api.app import create_app

    with TestClient(create_app(make_services(RecordingQueue(fail=True)))) as client:
        body = client.get("/api/health").json()

    assert (body["status"], body["queue"], body["database"]) == ("degraded", "unavailable", "ok")


def test_cross_origin_requests_may_only_read_create_and_delete():
    from fastapi.testclient import TestClient

    from src.api.app import create_app

    with TestClient(create_app(make_services())) as client:
        def preflight(method):
            return client.options("/api/v1/assessments", headers={
                "Origin": "http://localhost:8000", "Access-Control-Request-Method": method,
            })

        assert preflight("DELETE").status_code == 200
        assert preflight("PUT").status_code == 400


def finish(services, assessment_id, status="done"):
    with services.session_factory() as session:
        assessment = session.get(Assessment, uuid.UUID(assessment_id))
        assessment.status = status
        assessment.stages = {name: "done" for name in assessment.stages}
        assessment.results = {"advice": ADVICE}
        assessment.error = "advice: model down" if status == "failed" else None
        assessment.attempts = 2
        session.add(CostEstimate(
            assessment_id=assessment.id,
            segment="mid",
            segment_basis="default",
            low_usd=100,
            expected_usd=150,
            high_usd=200,
            priced_on=date(2026, 12, 7),
        ))
        session.commit()


def test_a_rerun_clears_the_results_and_queues_the_job_again(client, services):
    assessment_id = post(client, [jpeg()]).json()["id"]
    finish(services, assessment_id, "failed")

    response = client.post(f"/api/v1/assessments/{assessment_id}/rerun")

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert services.job_queue.queued == [uuid.UUID(assessment_id)] * 2
    body = client.get(f"/api/v1/assessments/{assessment_id}").json()
    assert (body["status"], body["error"]) == ("queued", None)
    assert set(body["results"].values()) == {None}
    assert {stage["status"] for stage in body["stages"]} == {"pending"}
    with services.session_factory() as session:
        assert session.query(CostEstimate).count() == 0
        assert session.get(Assessment, uuid.UUID(assessment_id)).attempts == 0
    assert len(services.file_store.objects) == 1


def test_an_assessment_still_being_processed_cannot_be_rerun(client, services):
    assessment_id = post(client, [jpeg()]).json()["id"]

    response = client.post(f"/api/v1/assessments/{assessment_id}/rerun")

    assert response.status_code == 409
    assert services.job_queue.queued == [uuid.UUID(assessment_id)]


def test_a_rerun_while_the_queue_is_down_fails_the_assessment(client, services):
    assessment_id = post(client, [jpeg()]).json()["id"]
    finish(services, assessment_id)
    services.job_queue.fail = True

    response = client.post(f"/api/v1/assessments/{assessment_id}/rerun")

    assert response.status_code == 503
    assert client.get(f"/api/v1/assessments/{assessment_id}").json()["status"] == "failed"


def test_an_unchanged_assessment_is_answered_304(client):
    assessment_id = post(client, [jpeg()]).json()["id"]
    first = client.get(f"/api/v1/assessments/{assessment_id}")

    again = client.get(
        f"/api/v1/assessments/{assessment_id}", headers={"If-None-Match": first.headers["ETag"]}
    )

    assert first.headers["Cache-Control"] == "private, no-cache"
    assert again.status_code == 304
    assert again.content == b""
    assert again.headers["ETag"] == first.headers["ETag"]


def test_a_changed_assessment_is_sent_again_with_a_new_etag(client, services):
    assessment_id = post(client, [jpeg()]).json()["id"]
    etag = client.get(f"/api/v1/assessments/{assessment_id}").headers["ETag"]
    with services.session_factory() as session:
        session.get(Assessment, uuid.UUID(assessment_id)).status = "running"
        session.commit()

    response = client.get(
        f"/api/v1/assessments/{assessment_id}", headers={"If-None-Match": etag}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.headers["ETag"] != etag
