"""Few-shot examples: declared in the manifest, framed by a script, loaded from the config tree."""

from __future__ import annotations

import base64
import io
import json
import logging
import sys
from pathlib import Path

import pytest

from deployment.config_stager import ConfigurationStagingError, validate_examples

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
S3_FILES = DEPLOYMENT_DIR / "s3_files"
PROMPTS = S3_FILES / "prompts"
FOUNDATION_DIR = DEPLOYMENT_DIR / "badgers-foundation"
if str(FOUNDATION_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATION_DIR))

from foundation.message_chain_builder import (  # noqa: E402
    MessageChainBuilder,
    MessageChainError,
    parse_conversation_script,
)
from foundation.prompt_keys import (  # noqa: E402
    MAX_EXAMPLES_PER_CALL,
    PromptReferenceError,
    manifest_example_entries,
    manifest_examples,
)

SCRIPT = """<!-- framing -->
<conversation_example>
    <step><user>The following images are EXAMPLES.</user><assistant>Understood.</assistant></step>
    <step><user><example_images><example_image>[x]</example_image></example_images></user>
          <assistant>Received.</assistant></step>
    <step><user><image_to_analyze>[x]</image_to_analyze></user>
          <assistant>Is this the only image?</assistant></step>
    <step><user>Correct. Proceed.</user><assistant>Understood, proceeding.</assistant></step>
</conversation_example>
"""


def _manifests() -> dict[str, dict]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8")).get("specialist", {})
        for path in sorted((S3_FILES / "manifests").glob("*.json"))
    }


# --- the manifest block ---


def test_the_limit_is_two_examples_per_call() -> None:
    assert MAX_EXAMPLES_PER_CALL == 2


@pytest.mark.parametrize(
    "block",
    [
        "x",
        {"max": 3, "images": []},
        {"max": -1, "images": []},
        {"max": True, "images": []},
        {"images": []},
        {"max": 2, "images": "a.png"},
        {"max": 2, "images": [1]},
        {"max": 2, "images": ["a.png"]},
        {"max": 2, "conversation": 5, "images": []},
        {"max": 2, "images": [], "unknown": 1},
    ],
    ids=["not-object", "over-cap", "negative", "bool", "no-max", "images-string", "image-int",
         "images-without-script", "script-int", "unknown-field"],
)
def test_a_malformed_examples_block_is_rejected(block) -> None:
    with pytest.raises(PromptReferenceError):
        manifest_examples({"examples": block})


def test_a_valid_examples_block() -> None:
    parsed = manifest_examples(
        {"examples": {"max": 2, "conversation": "c.xml", "images": ["a.png", "b.png"]}}
    )
    assert parsed == {"max": 2, "conversation": "c.xml", "images": ["a.png", "b.png"]}
    assert manifest_examples({"examples": {"max": 2, "images": []}}) == {
        "max": 2, "conversation": None, "images": []
    }
    assert manifest_examples({}) is None
    assert manifest_example_entries(
        {"examples": {"max": 2, "conversation": "c.xml", "images": ["a.png"]}}
    ) == ["a.png", "c.xml"]


def test_no_manifest_still_uses_the_old_example_fields() -> None:
    for name, body in _manifests().items():
        assert "examples_path" not in body, name
        assert "max_examples" not in body, name


def test_every_vision_specialist_declares_its_examples_block() -> None:
    declared = {name for name, body in _manifests().items() if "examples" in body}
    assert {"charts_specialist", "full_text_specialist", "table_specialist", "war_map_specialist"} <= declared
    for name in declared:
        examples = manifest_examples(_manifests()[name])
        assert examples is not None and examples["max"] <= MAX_EXAMPLES_PER_CALL


def test_examples_are_enabled_where_real_files_exist_and_empty_elsewhere() -> None:
    enabled = {
        name
        for name, body in _manifests().items()
        if (manifest_examples(body) or {}).get("images")
    }
    assert enabled == {
        "charts_specialist", "code_block_specialist", "decision_tree_specialist",
        "diagram_specialist", "general_visual_analysis_specialist", "handwriting_specialist",
        "scientific_specialist", "table_specialist",
    }


def test_the_shipped_examples_validate() -> None:
    validate_examples(S3_FILES, sorted(_manifests()))


def test_every_shipped_example_image_converts(real_foundation) -> None:
    processor = real_foundation("foundation.image_processor").ImageProcessor()
    checked = 0
    for name, body in _manifests().items():
        for entry in (manifest_examples(body) or {}).get("images", []):
            raw = (PROMPTS / name / entry).read_bytes()
            assert processor.image_to_base64(raw), f"{name}/{entry} did not convert"
            checked += 1
    assert checked >= 20


# --- the conversation script ---


def test_a_script_parses_into_ordered_turns_and_ignores_comments() -> None:
    turns = parse_conversation_script(SCRIPT)
    assert [(t["role"], t["kind"]) for t in turns] == [
        ("user", "text"), ("assistant", "text"),
        ("user", "examples"), ("assistant", "text"),
        ("user", "target"), ("assistant", "text"),
        ("user", "text"), ("assistant", "text"),
    ]
    assert turns[0]["text"] == "The following images are EXAMPLES."


@pytest.mark.parametrize(
    ("script", "message"),
    [
        ("<a/>", "no <step>"),
        ("<a><step><assistant>x</assistant></step></a>", "no <user>"),
        ("<a><step><user>  </user></step></a>", "empty user"),
        ("<a><step><user>x</user><assistant> </assistant></step></a>", "empty assistant"),
        ("<a><step><user><image_to_analyze/></user></step></a>", "exactly one"),
        ("<a><step><user><example_images/></user></step></a>", "exactly one"),
        ("<a><step><user><example_images/></user></step><step><user><example_images/></user></step>"
         "<step><user><image_to_analyze/></user></step></a>", "exactly one"),
        ("<a>", "not valid XML"),
        ('<!DOCTYPE a [<!ENTITY x "y">]><a><step><user>&x;</user></step></a>', "not valid XML"),
    ],
)
def test_a_bad_script_is_rejected(script: str, message: str) -> None:
    with pytest.raises(MessageChainError, match=message):
        parse_conversation_script(script)


def test_the_chain_puts_the_real_images_in_place_and_ends_on_a_user_turn() -> None:
    builder = MessageChainBuilder()
    messages = builder.create_message_chain("TARGET", ["EX1", "EX2"], "table content", SCRIPT)
    roles = [m["role"] for m in messages]
    assert roles[-1] == "user" and roles == ["user", "assistant", "user", "assistant", "user", "assistant", "user"]
    images = [
        block["source"]["data"]
        for message in messages
        for block in message["content"]
        if block["type"] == "image"
    ]
    assert images == ["EX1", "EX2", "TARGET"]
    target_turn = messages[4]["content"]
    assert target_turn[0]["source"]["data"] == "TARGET"
    assert "table content" in target_turn[1]["text"]


def test_without_examples_the_chain_is_the_single_target_message() -> None:
    messages = MessageChainBuilder().create_message_chain("TARGET", [], "full text", None)
    assert len(messages) == 1 and messages[0]["role"] == "user"
    assert messages[0]["content"][0]["source"]["data"] == "TARGET"


def test_examples_without_a_script_are_an_error() -> None:
    with pytest.raises(MessageChainError, match="conversation script"):
        MessageChainBuilder().create_message_chain("TARGET", ["EX1"], "x", None)


def test_every_shipped_script_builds_a_valid_chain() -> None:
    scripts = {
        (name, examples["conversation"])
        for name, body in _manifests().items()
        if (examples := manifest_examples(body)) and examples["conversation"]
    }
    assert len(scripts) >= 8
    for name, entry in scripts:
        key = entry if entry.startswith("shared/") else f"{name}/{entry}"
        text = (PROMPTS / key).read_text(encoding="utf-8")
        messages = MessageChainBuilder().create_message_chain("T", ["E1", "E2"], "x", text)
        assert messages[-1]["role"] == "user", key


# --- loading ---


def test_local_loading_takes_the_first_max_images_and_the_script(real_foundation) -> None:
    prompt_loader = real_foundation("foundation.prompt_loader")
    loader = prompt_loader.PromptLoader(config_source="local", specialist_name="charts_specialist")
    body = _manifests()["charts_specialist"]
    assets = loader.load_examples(body)
    assert len(assets.images) == 2
    first = (PROMPTS / "charts_specialist" / body["examples"]["images"][0]).read_bytes()
    assert assets.images[0] == first
    assert "EXAMPLES" in assets.script


def test_a_specialist_without_images_loads_no_examples(real_foundation) -> None:
    prompt_loader = real_foundation("foundation.prompt_loader")
    loader = prompt_loader.PromptLoader(config_source="local", specialist_name="full_text_specialist")
    assets = loader.load_examples(_manifests()["full_text_specialist"])
    assert assets.images == [] and assets.script is None
    assert loader.load_examples({}).images == []


def test_local_loading_fails_when_a_listed_file_is_missing(real_foundation) -> None:
    prompt_loader = real_foundation("foundation.prompt_loader")
    loader = prompt_loader.PromptLoader(config_source="local", specialist_name="charts_specialist")
    body = json.loads(json.dumps(_manifests()["charts_specialist"]))
    body["examples"]["images"][0] = "few-shot-images/gone.png"
    with pytest.raises(prompt_loader.PromptLoadError, match="few-shot examples"):
        loader.load_examples(body)
    body["examples"] = {"max": 5, "images": []}
    with pytest.raises(prompt_loader.PromptLoadError, match="examples.max"):
        loader.load_examples(body)


def test_s3_loading_reads_the_script_and_only_the_selected_images(
    real_foundation, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt_loader = real_foundation("foundation.prompt_loader")
    loader_module = real_foundation("foundation.s3_config_loader")
    requested: list[str] = []

    def fake_script(bucket, specialist, entry, defaults=(), custom=False):
        requested.append(f"script:{specialist}/{entry}")
        return SCRIPT

    def fake_image(bucket, specialist, entry, custom=False):
        requested.append(f"image:{specialist}/{entry}")
        return b"bytes"

    monkeypatch.setattr(loader_module, "load_prompt_with_default", fake_script)
    monkeypatch.setattr(loader_module, "load_example_bytes_from_s3", fake_image)
    loader = prompt_loader.PromptLoader(config_source="s3", s3_bucket="bucket", specialist_name="demo")
    body = {"examples": {"max": 2, "conversation": "shared/c.xml", "images": ["a.png", "b.png", "c.png"]}}
    assets = loader.load_examples(body)
    assert assets.images == [b"bytes", b"bytes"]
    assert requested == ["script:demo/shared/c.xml", "image:demo/a.png", "image:demo/b.png"]


def test_s3_loading_fails_loudly_and_never_drops_an_example(
    real_foundation, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt_loader = real_foundation("foundation.prompt_loader")
    loader_module = real_foundation("foundation.s3_config_loader")

    def missing_image(bucket, specialist, entry, custom=False):
        raise loader_module.S3ConfigError("not found")

    monkeypatch.setattr(loader_module, "load_prompt_with_default", lambda *a, **k: SCRIPT)
    monkeypatch.setattr(loader_module, "load_example_bytes_from_s3", missing_image)
    loader = prompt_loader.PromptLoader(config_source="s3", s3_bucket="bucket", specialist_name="demo")
    with pytest.raises(prompt_loader.PromptLoadError, match="could not load few-shot examples"):
        loader.load_examples({"examples": {"max": 1, "conversation": "c.xml", "images": ["a.png"]}})


def test_the_example_image_loader_builds_release_pinned_keys(
    real_foundation, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader_module = real_foundation("foundation.s3_config_loader")
    seen: list[str] = []

    class Body:
        def read(self) -> bytes:
            return b"\x89PNG"

    class Client:
        def get_object(self, Bucket: str, Key: str) -> dict:
            seen.append(Key)
            return {"Body": Body()}

    monkeypatch.setattr(loader_module.boto3, "client", lambda *_a, **_k: Client(), raising=False)
    monkeypatch.setenv("CONFIG_PREFIX", "releases/r1")
    loader_module.clear_s3_cache()
    loader_module.load_example_bytes_from_s3("bucket", "charts_specialist", "few-shot-images/a.png")
    loader_module.load_example_bytes_from_s3("bucket", "charts_specialist", "shared/b.png")
    assert seen == [
        "releases/r1/prompts/charts_specialist/few-shot-images/a.png",
        "releases/r1/prompts/shared/b.png",
    ]
    loader_module.clear_s3_cache()


# --- the model sees the examples ---


def test_the_foundation_builds_the_framed_chain_for_a_real_specialist(real_foundation) -> None:
    prompt_loader = real_foundation("foundation.prompt_loader")
    image_processor = real_foundation("foundation.image_processor")
    chain = real_foundation("foundation.message_chain_builder")
    foundation = real_foundation("foundation.specialist_foundation")

    body = _manifests()["charts_specialist"]
    specialist = object.__new__(foundation.SpecialistFoundation)
    specialist.logger = logging.getLogger("test")
    specialist.config = body
    specialist.prompt_loader = prompt_loader.PromptLoader(
        config_source="local", specialist_name="charts_specialist"
    )
    specialist.image_processor = image_processor.ImageProcessor()
    specialist.message_builder = chain.MessageChainBuilder()

    script, examples = specialist._load_examples()
    assert len(examples) == 2
    messages = specialist._build_message_chain("VEFSR0VU", examples, script)
    images = [b["source"]["data"] for m in messages for b in m["content"] if b["type"] == "image"]
    assert images[:2] == examples and images[-1] == "VEFSR0VU"
    assert messages[-1]["role"] == "user"
    assert "EXAMPLES" in messages[0]["content"][0]["text"]


# --- the staging check ---


def _tree(tmp_path: Path, examples: dict, files: dict[str, bytes]) -> Path:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "demo.json").write_text(
        json.dumps({"specialist": {"name": "demo", "examples": examples}}), encoding="utf-8"
    )
    for relative, content in files.items():
        target = tmp_path / "prompts" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return tmp_path


def test_staging_accepts_valid_examples_and_an_empty_list(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {"max": 2, "conversation": "c.xml", "images": ["a.png"]},
        {"demo/a.png": b"x", "demo/c.xml": SCRIPT.encode()},
    )
    validate_examples(root, ["demo"])
    (root / "manifests" / "demo.json").write_text(
        json.dumps({"specialist": {"examples": {"max": 2, "images": []}}}), encoding="utf-8"
    )
    validate_examples(root, ["demo"])


def test_staging_names_every_unusable_example(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {"max": 2, "conversation": "c.xml", "images": ["missing.png", "empty.png", "../x.png"]},
        {"demo/empty.png": b"", "demo/c.xml": b"<a><step><user>x</user></step></a>"},
    )
    with pytest.raises(ConfigurationStagingError) as error:
        validate_examples(root, ["demo"])
    message = str(error.value)
    assert "missing.png" in message and "empty.png" in message and "../x.png" in message
    assert "exactly one" in message


def test_staging_rejects_a_malformed_block_and_a_missing_script(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"max": 9, "images": []}, {})
    with pytest.raises(ConfigurationStagingError, match="examples.max"):
        validate_examples(root, ["demo"])
    (root / "manifests" / "demo.json").write_text(
        json.dumps({"specialist": {"examples": {"max": 1, "conversation": "gone.xml", "images": []}}}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationStagingError, match="gone.xml"):
        validate_examples(root, ["demo"])
