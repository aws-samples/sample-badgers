"""Vision for PowerPoint pictures: original bytes, in parallel, bounded, never the authority."""

from __future__ import annotations

import io
import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("pptx")
PIL_Image = pytest.importorskip("PIL.Image")
pytest.importorskip("defusedxml")

from defusedxml.ElementTree import fromstring  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.util import Inches  # noqa: E402

PROCESSOR = Path(__file__).resolve().parents[2] / "lambdas" / "containers" / "pptx_processor"
sys.path.insert(0, str(PROCESSOR))
import pptx_vision as vision  # noqa: E402

from test_pptx_scene import RECORDED, blank, box, handler, new_deck, png  # noqa: E402,F401

CONFIG = {
    "max_output_tokens": 4000, "max_visual_objects": 24, "vision_concurrency": 4, "vision_call_timeout_seconds": 30,
    "vision_max_attempts": 1, "vision_time_reserve_seconds": 0,
    "model_selections": {"primary": "us.anthropic.claude-sonnet-5-5", "fallback_list": []},
}


def answer(object_id: str, **changes) -> dict:
    value = {
        "object_id": object_id, "classification": "chart", "visual_summary": "A bar chart of revenue by region.",
        "visible_text": ["EMEA", "APAC"], "alt_text_assessment": "consistent", "alt_text_note": "",
        "confidence_percent": 91, "confidence_grade": "A", "requires_human_review": False,
        "call_metrics": {"input_tokens": 900, "output_tokens": 120, "total_tokens": 1020},
    }
    value.update(changes)
    return value


def item(number: int, **changes) -> dict:
    buffer = io.BytesIO()
    PIL_Image.new("RGB", (30 + number, 30), (number * 20 % 255, 10, 10)).save(buffer, format="PNG")
    base = {
        "key": f"sha{number}", "object_id": f"s1_p{number}", "slide": 1, "slide_count": 1, "name": f"Picture {number}",
        "x": 0.1, "y": 0.1, "width": 0.3, "height": 0.3, "visible": 1.0, "slide_text": "Quarterly results",
        "alt_text": "", "alt_is_filename": False, "blob": buffer.getvalue(), "content_type": "image/png",
    }
    base.update(changes)
    return base


# ------------------------------------------------------------------ the picture


def test_a_picture_bedrock_accepts_is_sent_exactly_as_stored():
    original = item(1)["blob"]
    data, fmt, note = vision.prepare_picture(original, "image/png")
    assert data is original and fmt == "png" and note == ""


def test_a_format_bedrock_does_not_take_is_converted_and_the_note_says_so():
    buffer = io.BytesIO()
    PIL_Image.new("RGB", (40, 40), (5, 5, 5)).save(buffer, format="BMP")
    data, fmt, note = vision.prepare_picture(buffer.getvalue(), "image/bmp")
    assert fmt == "jpeg" and "re-encoded" in note and PIL_Image.open(io.BytesIO(data)).format == "JPEG"


def test_a_picture_over_the_pixel_limit_is_scaled_down_not_dropped(monkeypatch):
    monkeypatch.setattr(vision, "MAX_IMAGE_SIDE", 50)
    monkeypatch.setattr(vision, "REENCODE_SIDE", 30)
    buffer = io.BytesIO()
    PIL_Image.new("RGB", (100, 80), (200, 0, 0)).save(buffer, format="PNG")
    data, fmt, note = vision.prepare_picture(buffer.getvalue(), "image/png")
    assert max(PIL_Image.open(io.BytesIO(data)).size) <= 30 and "re-encoded" in note


def test_a_vector_picture_vision_cannot_read_is_an_error_with_a_code():
    with pytest.raises(vision.PictureVisionError) as caught:
        vision.prepare_picture(b"not an image at all", "image/x-emf")
    assert caught.value.code == "UnsupportedImage"


def test_the_alt_text_is_labelled_a_hint_and_a_file_name_is_called_out():
    text = vision.build_context(item(1, alt_text="Revenue by region"))
    assert "Author-supplied alt text (a hint, not a fact): Revenue by region" in text
    assert "Quarterly results" in text and "authoritative" in text
    assert "looks like a file name" in vision.build_context(item(1, alt_text="chart.png", alt_is_filename=True))
    assert "alt text: none" in vision.build_context(item(1))


# ------------------------------------------------------------------ the answer


def test_a_valid_answer_is_accepted_and_a_wrong_one_is_refused():
    good = {k: v for k, v in answer("x").items() if k != "call_metrics"}
    assert vision.parse_response(json.dumps(good), expected_id="x", has_alt_text=True)["classification"] == "chart"
    for change in ({"object_id": "other"}, {"classification": "meme"}, {"confidence_grade": "F"}, {"visible_text": "no"}):
        with pytest.raises(vision.PictureVisionError):
            vision.parse_response(json.dumps({**good, **change}), expected_id="x", has_alt_text=True)
    assert vision.parse_response("```json\n" + json.dumps(good) + "\n```", expected_id="x", has_alt_text=False)[
        "alt_text_assessment"] == "not_provided"


def test_the_converse_call_carries_the_original_bytes(monkeypatch):
    sent = {}

    class Client:
        def converse(self, **kwargs):
            sent.update(kwargs)
            body = {k: v for k, v in answer("s1_p1").items() if k != "call_metrics"}
            return {"output": {"message": {"content": [{"text": json.dumps(body)}]}}, "stopReason": "end_turn",
                    "usage": {"inputTokens": 7, "outputTokens": 3, "totalTokens": 10},
                    "ResponseMetadata": {"RequestId": "rid"}, "metrics": {"latencyMs": 5}}

    boto3 = types.ModuleType("boto3")
    boto3.Session = lambda: types.SimpleNamespace(client=lambda *a, **k: Client())
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    picture = item(1)
    result = vision.invoke(system_prompt="SYSTEM", selection={"model_id": "m", "max_tokens": 100}, item=picture,
                           image_bytes=picture["blob"], fmt="png", aws_region="us-west-2",
                           call_timeout_seconds=None, max_attempts=None)
    content = sent["messages"][0]["content"]
    assert content[1]["image"]["source"]["bytes"] == picture["blob"] and content[1]["image"]["format"] == "png"
    assert sent["system"] == [{"text": "SYSTEM"}] and "object_id: s1_p1" in content[0]["text"]
    assert result["call_metrics"]["input_tokens"] == 7 and result["call_metrics"]["request_id"] == "rid"


# ------------------------------------------------------------------ running the calls


def test_pictures_are_analyzed_in_parallel(monkeypatch):
    live, peak, lock = [0], [0], threading.Lock()

    def fake(**kwargs):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.15)
        with lock:
            live[0] -= 1
        return answer(kwargs["item"]["object_id"])

    monkeypatch.setattr(vision, "invoke", fake)
    started = time.monotonic()
    result = vision.analyze_pictures([item(n) for n in range(1, 5)], system_prompt="p", config=CONFIG)
    assert len(result["analyses"]) == 4 and peak[0] >= 3
    assert time.monotonic() - started < 0.5  # four sequential calls would take 0.6 s


def test_one_failed_picture_does_not_discard_the_others(monkeypatch):
    def fake(**kwargs):
        if kwargs["item"]["key"] == "sha2":
            raise vision.PictureVisionError("boom", code="ThrottlingException")
        return answer(kwargs["item"]["object_id"])

    monkeypatch.setattr(vision, "invoke", fake)
    result = vision.analyze_pictures([item(1), item(2), item(3)], system_prompt="p", config=CONFIG)
    assert sorted(result["analyses"]) == ["sha1", "sha3"]
    assert result["failures"][0]["key"] == "sha2" and result["failures"][0]["error"]["code"] == "ThrottlingException"
    assert {c["status"] for c in result["calls"]} == {"complete", "failed"}


def test_the_picture_limit_and_the_time_budget_skip_with_a_reason(monkeypatch):
    monkeypatch.setattr(vision, "invoke", lambda **kw: answer(kw["item"]["object_id"]))
    limited = vision.analyze_pictures([item(n) for n in range(1, 4)], system_prompt="p",
                                      config={**CONFIG, "max_visual_objects": 2})
    assert [s["reason"] for s in limited["skipped"]] == ["picture_limit"] and len(limited["analyses"]) == 2

    one_worker = {**CONFIG, "vision_concurrency": 1, "vision_time_reserve_seconds": 100}
    out_of_time = vision.analyze_pictures([item(n) for n in range(1, 4)], system_prompt="p", config=one_worker,
                                          seconds_remaining=lambda: 10)
    assert len(out_of_time["analyses"]) == 1  # the first always runs
    assert [s["reason"] for s in out_of_time["skipped"]] == ["vision_time_budget"] * 2 and out_of_time["time_budget_reached"]


def test_an_undecodable_picture_never_reaches_the_model(monkeypatch):
    calls = []
    monkeypatch.setattr(vision, "invoke", lambda **kw: calls.append(kw) or answer(kw["item"]["object_id"]))
    result = vision.analyze_pictures([item(1, blob=b"junk", content_type="image/x-emf"), item(2)], system_prompt="p", config=CONFIG)
    assert len(calls) == 1 and result["failures"][0]["error"]["code"] == "UnsupportedImage"


# ------------------------------------------------------------------ the plan


@pytest.fixture()
def planner(handler, monkeypatch):
    stored, calls = {}, []
    s3 = types.SimpleNamespace(
        put_object=lambda **kw: stored.__setitem__(kw["Key"], kw["Body"]),
        get_object=lambda Bucket, Key: {"Body": types.SimpleNamespace(read=lambda: stored[Key])},
    )
    monkeypatch.setattr(handler.boto3, "client", lambda *a, **k: s3, raising=False)
    for name in ("mark_running", "mark_complete"):
        monkeypatch.setattr(handler.job_state, name, lambda *a, **k: None, raising=False)
    monkeypatch.setattr(handler.job_state, "image_identifier", lambda path: "id", raising=False)
    monkeypatch.setenv("OUTPUT_BUCKET", "out")
    monkeypatch.setattr(handler.pptx_vision, "load_configuration", lambda bucket: ("PROMPT", CONFIG))
    monkeypatch.setattr(handler.pptx_vision, "invoke",
                        lambda **kw: calls.append(kw["item"]) or answer(kw["item"]["object_id"]))
    RECORDED.clear()

    def find(suffix):
        """The one stored object whose key ends with ``suffix`` (the prefix holds the document digest)."""
        keys = [key for key in stored if key.endswith(suffix)]
        assert len(keys) == 1, (suffix, sorted(stored))
        return stored[keys[0]]

    return types.SimpleNamespace(handler=handler, stored=stored, calls=calls, find=find)


def deck_bytes(*slides):
    deck = new_deck()
    for build in slides:
        build(blank(deck))
    buffer = io.BytesIO()
    deck.save(buffer)
    return buffer.getvalue()


def picture_slide(slide):
    box(slide, 0.5, 0.2, 4, 0.5, "Regional revenue")
    photo = slide.shapes.add_picture(png(), Inches(1), Inches(1.2), Inches(5), Inches(3))
    photo._element.xpath(".//p:cNvPr")[0].set("descr", "Revenue by region")  # noqa: SLF001


def test_a_slide_whose_pictures_were_analyzed_stays_native(planner):
    plan = planner.handler._plan(deck_bytes(picture_slide), "s3://in/d.pptx", "sess", "job", "doc", "pptx_processor")
    slide = plan["slides"][0]
    assert slide["route"] == "native_pptx" and slide["vision_region"] is None and slide["picture_hints"] == []
    assert slide["pictures"][0]["status"] == "analyzed" and slide["pictures"][0]["classification"] == "chart"
    spine = planner.find("/slide_001.xml").decode()
    assert "A bar chart of revenue by region." in spine and 'vision="analyzed"' in spine and "Revenue by region" in spine
    assert plan["picture_vision"]["pictures_analyzed"] == 1 and plan["picture_vision"]["input_tokens"] == 900
    analysis = json.loads(planner.find("/pptx-analysis.json"))
    assert analysis["analyzed_keys"] and analysis["pictures"][0]["picture_uri"].endswith(".png")
    assert analysis["pictures"][0]["occurrences"][0]["element_id"] == "pptx_s001_" + slide["pictures"][0]["shape_id"] + "_picture"
    assert planner.find("/01-s1_p" + slide["pictures"][0]["shape_id"] + ".png")  # the original bytes, kept for the report
    assert analysis["processing_profile"]["vision"]["totals"]["calls"] == 1
    assert [p["name"] for p in analysis["processing_profile"]["phases"]] == [
        "read_deck", "picture_vision", "store_pictures", "route_and_write_slides"]
    assert planner.calls[0]["alt_text"] == "Revenue by region"
    assert RECORDED and RECORDED[0]["source"] == "pptx_vision" and RECORDED[0]["usage"]["inputTokens"] == 900


def test_a_picture_repeated_on_two_slides_is_described_once(planner):
    plan = planner.handler._plan(deck_bytes(picture_slide, picture_slide), "s3://in/d.pptx", "sess", "job", "doc", "pptx_processor")
    assert len(planner.calls) == 1
    assert [s["route"] for s in plan["slides"]] == ["native_pptx", "native_pptx"]
    assert all(s["pictures"][0]["status"] == "analyzed" for s in plan["slides"])


def test_when_vision_is_unavailable_the_slide_falls_back_to_a_cropped_render(planner, monkeypatch):
    def refuse(bucket):
        raise vision.PictureVisionError("no configuration", code="ResourceNotFoundException")

    monkeypatch.setattr(planner.handler.pptx_vision, "load_configuration", refuse)
    plan = planner.handler._plan(deck_bytes(picture_slide), "s3://in/d.pptx", "sess", "job", "doc", "pptx_processor")
    slide = plan["slides"][0]
    assert slide["route"] == "hybrid" and slide["vision_region"] and slide["picture_hints"][0]["alt_text"] == "Revenue by region"
    assert slide["pictures"][0]["status"] == "not_analyzed" and "no configuration" in slide["pictures"][0]["reason"]
    assert plan["picture_vision"]["status"] == "unavailable"


def test_a_failed_picture_is_reported_and_left_on_the_render_route(planner, monkeypatch):
    def fail(**kwargs):
        raise vision.PictureVisionError("model refused", code="ValidationException")

    monkeypatch.setattr(planner.handler.pptx_vision, "invoke", fail)
    plan = planner.handler._plan(deck_bytes(picture_slide), "s3://in/d.pptx", "sess", "job", "doc", "pptx_processor")
    assert plan["slides"][0]["route"] == "hybrid"
    assert plan["picture_vision"]["failed"] == 1 and plan["slides"][0]["pictures"][0]["status"] == "not_analyzed"


def test_a_hidden_slide_never_reaches_vision(planner):
    def hidden_picture(slide):
        picture_slide(slide)
        slide._element.set("show", "0")  # noqa: SLF001

    plan = planner.handler._plan(deck_bytes(hidden_picture), "s3://in/d.pptx", "sess", "job", "doc", "pptx_processor")
    assert planner.calls == [] and plan["slides"][0]["route"] == "native_pptx"
    assert plan["slides"][0]["pictures"][0]["status"] == "not_analyzed"


def test_render_leaves_out_pictures_the_plan_already_described(planner):
    plan = planner.handler._plan(deck_bytes(picture_slide), "s3://in/d.pptx", "sess", "job", "doc", "pptx_processor")
    prefix = next(key for key in planner.stored if key.endswith("/pptx-analysis.json")).rsplit("/", 1)[0]
    s3 = types.SimpleNamespace(get_object=lambda Bucket, Key: {"Body": types.SimpleNamespace(read=lambda: planner.stored[Key])})
    assert planner.handler._analyzed_picture_keys(s3, "out", prefix) == {plan["slides"][0]["pictures"][0]["sha1"]}
    assert planner.handler._analyzed_picture_keys(types.SimpleNamespace(get_object=lambda **kw: 1 / 0), "out", "none") == set()


# ------------------------------------------------------------------ hidden slides and notes left out by configuration


def hidden_with_notes(slide):
    box(slide, 1, 1, 4, 1, "SECRET hidden draft")
    slide._element.set("show", "0")  # noqa: SLF001
    slide.notes_slide.notes_text_frame.text = "SECRET speaker note"


def visible_with_notes(slide):
    box(slide, 1, 1, 4, 1, "Public content")
    slide.notes_slide.notes_text_frame.text = "SECRET speaker note"


def test_the_settings_come_from_the_manifest_and_a_bad_value_stops_the_run(handler, monkeypatch):
    assert handler._processing_settings() == {"exclude_hidden_slides": False, "exclude_slide_notes": False}  # no config bucket
    monkeypatch.setenv("CONFIG_BUCKET", "cfg")
    loader = types.ModuleType("foundation.s3_config_loader")
    manifests = {"specialist": {"exclude_hidden_slides": True, "exclude_slide_notes": True}}
    loader.load_manifest_from_s3 = lambda bucket, name: manifests
    monkeypatch.setitem(sys.modules, "foundation.s3_config_loader", loader)
    assert handler._processing_settings() == {"exclude_hidden_slides": True, "exclude_slide_notes": True}
    manifests["specialist"] = {}
    assert handler._processing_settings() == {"exclude_hidden_slides": False, "exclude_slide_notes": False}
    manifests["specialist"] = {"exclude_hidden_slides": "yes"}
    with pytest.raises(ValueError, match="exclude_hidden_slides"):
        handler._processing_settings()

    def unreadable(bucket, name):
        raise OSError("no such key")

    loader.load_manifest_from_s3 = unreadable
    with pytest.raises(RuntimeError, match="release-pinned PPTX configuration"):
        handler._processing_settings()


def test_the_deployed_manifest_turns_both_settings_on():
    manifest = json.loads((PROCESSOR.parents[2] / "s3_files" / "manifests" / "pptx_processor.json").read_text(encoding="utf-8"))
    assert manifest["specialist"]["exclude_hidden_slides"] is True and manifest["specialist"]["exclude_slide_notes"] is True


def test_a_hidden_slide_that_is_left_out_is_not_read(handler):
    buffer = io.BytesIO()
    deck = new_deck()
    hidden_with_notes(blank(deck))
    visible_with_notes(blank(deck))
    deck.save(buffer)
    _, everything = handler._read_deck(buffer.getvalue())
    assert everything[0].hidden and everything[0].objects and "SECRET" in everything[0].text and everything[1].notes
    _, left_out = handler._read_deck(buffer.getvalue(), {"exclude_hidden_slides": True, "exclude_slide_notes": True})
    assert left_out[0].hidden and left_out[0].excluded and left_out[0].objects == [] and left_out[0].notes == ""
    assert not left_out[1].excluded and left_out[1].notes == "" and left_out[1].objects


def test_the_plan_leaves_hidden_slides_and_notes_out_everywhere_and_counts_them(planner, monkeypatch):
    monkeypatch.setattr(planner.handler, "_processing_settings",
                        lambda: {"exclude_hidden_slides": True, "exclude_slide_notes": True})
    plan = planner.handler._plan(deck_bytes(visible_with_notes, hidden_with_notes, visible_with_notes),
                                 "s3://in/d.pptx", "sess", "job", "doc", "pptx_processor")
    assert [s["slide_number"] for s in plan["slides"]] == [1, 3] and plan["page_count"] == 2
    assert plan["deck"] == {"slide_count": 3, "included_slides": 2, "hidden_slides": 1, "hidden_slide_numbers": [2],
                            "hidden_excluded": True, "notes_excluded": True}
    assert plan["hidden_slides"]["excluded"] is True and plan["hidden_slides"]["excluded_slide_numbers"] == [2]
    assert plan["hidden_slides"]["previews"] == {} and plan["hidden_slides"]["worth_a_look"] == []
    root = fromstring(planner.find("/slide_001.xml"))
    namespace = planner.handler.PPTX_EVIDENCE_NS
    evidence = root.find(f".//{{{namespace}}}slide_evidence")
    assert evidence is not None
    assert evidence.get("notes_excluded") == "true" and evidence.find(f"{{{namespace}}}speaker_notes") is None
    assert evidence.get("hidden_slide_numbers") == "2" and evidence.get("hidden_slides_excluded") == "true"
    assert evidence.get("slides") == "3"
    everything = b"".join(planner.stored.values()) + json.dumps(plan).encode()
    assert b"SECRET" not in everything  # not in a spine, the plan or the analysis
    with pytest.raises(ValueError, match="hidden"):
        planner.handler._render_selected(deck_bytes(visible_with_notes, hidden_with_notes), [2], "sess")


def test_with_the_settings_off_hidden_slides_and_notes_are_kept(planner):
    plan = planner.handler._plan(deck_bytes(visible_with_notes, hidden_with_notes), "s3://in/d.pptx", "sess", "job", "doc", "pptx_processor")
    assert [s["slide_number"] for s in plan["slides"]] == [1, 2] and plan["deck"]["notes_excluded"] is False
    assert "SECRET speaker note" in planner.find("/slide_001.xml").decode()


def test_a_picture_vision_could_not_describe_is_still_stored_with_its_reason(planner, monkeypatch):
    def fail(**kwargs):
        raise vision.PictureVisionError("model refused", code="ValidationException")

    monkeypatch.setattr(planner.handler.pptx_vision, "invoke", fail)
    planner.handler._plan(deck_bytes(picture_slide), "s3://in/d.pptx", "sess", "job", "doc", "pptx_processor")
    analysis = json.loads(planner.find("/pptx-analysis.json"))
    entry = analysis["pictures"][0]
    assert entry["status"] == "not_analyzed" and "model refused" in entry["reason"] and entry["picture_uri"].endswith(".png")
    assert analysis["analyzed_keys"] == [] and entry["occurrences"][0]["element_id"].endswith("_picture")
    assert analysis["deck"]["slide_count"] == 1 and "template_text" in analysis
