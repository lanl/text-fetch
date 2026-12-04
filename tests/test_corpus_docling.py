"""Unit tests for IBM Granite-Docling backend, offline HF cache, and GROBID corpus-source."""

from __future__ import annotations

import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
from click.testing import CliRunner
from text_fetch import corpus_docling
from text_fetch.cli import cli
from text_fetch.corpus_docling import (
    DEFAULT_DOCLING_MLX_MODEL,
    DEFAULT_DOCLING_MODEL,
    DoclingPageError,
    DoclingUnavailableError,
    MLXDoclingBackend,
    TransformersDoclingBackend,
    default_prompt_for_model,
    extract_pdf_with_docling,
    find_cached_hf_snapshot,
    hf_cache_root,
    is_docling_ready_for_auto,
    is_offline_mode,
    normalize_docling_device,
    normalize_docling_runtime,
    normalize_pdf_backend,
    resolve_docling_backend,
)
from text_fetch.grobid import GROBIDClient, get_default_xslt_path
from text_fetch.pmc import JATSValidator, ValidationStatus

PDFS = Path(__file__).parent / "fixtures" / "corpus"


def _make_fake_hf_snapshot(
    hf_home: Path,
    model_id: str,
    *,
    commit: str = "abc1234",
    ref_name: str = "main",
    safetensors: bool = True,
    bin_weights: bool = False,
) -> Path:
    safe_name = "models--" + model_id.replace("/", "--")
    repo_dir = hf_home / "hub" / safe_name
    snap = repo_dir / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type": "idefics3"}', encoding="utf-8")
    if safetensors:
        (snap / "model.safetensors").write_bytes(b"fake-safetensors")
    if bin_weights:
        (snap / "pytorch_model.bin").write_bytes(b"fake-bin")
    refs_dir = repo_dir / "refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / ref_name).write_text(commit + "\n", encoding="utf-8")
    return snap


def test_offline_env_and_hf_cache_snapshot_resolution(tmp_path: Path) -> None:
    assert is_offline_mode({}) is False
    assert is_offline_mode({"HF_HUB_OFFLINE": "1"}) is True
    assert is_offline_mode({"TRANSFORMERS_OFFLINE": "true"}) is True
    assert is_offline_mode({"HF_HUB_OFFLINE": "0"}) is False

    hf_home = tmp_path / "hf_cache"
    assert hf_cache_root({"HF_HOME": str(hf_home)}) == hf_home / "hub"
    hub_dir = tmp_path / "custom_hub"
    assert (
        hf_cache_root({"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(hf_home)})
        == hub_dir
    )

    snap = _make_fake_hf_snapshot(hf_home, DEFAULT_DOCLING_MODEL, commit="rev999")
    found = find_cached_hf_snapshot(
        DEFAULT_DOCLING_MODEL, env={"HF_HOME": str(hf_home)}
    )
    assert found == snap
    assert (
        find_cached_hf_snapshot(
            DEFAULT_DOCLING_MODEL, revision="rev999", env={"HF_HOME": str(hf_home)}
        )
        == snap
    )
    assert (
        find_cached_hf_snapshot(
            DEFAULT_DOCLING_MODEL, revision="missing_rev", env={"HF_HOME": str(hf_home)}
        )
        is None
    )

    # Local directory model path works directly
    local_dir = tmp_path / "local_granite"
    local_dir.mkdir()
    (local_dir / "config.json").write_text("{}", encoding="utf-8")
    assert find_cached_hf_snapshot(str(local_dir), env={}) == local_dir


def test_option_normalizers_and_prompt_selection() -> None:
    assert normalize_pdf_backend("DOCLING") == "docling"
    assert normalize_docling_runtime("MLX") == "mlx"
    assert normalize_docling_device("CUDA") == "cuda"
    assert (
        default_prompt_for_model(DEFAULT_DOCLING_MODEL)
        == "Convert this page to docling."
    )
    assert (
        default_prompt_for_model("ibm-granite/granite-docling-v2-500M") == "<doclang>"
    )

    with pytest.raises(ValueError, match="Invalid --pdf-backend"):
        normalize_pdf_backend("paddle")
    with pytest.raises(ValueError, match="Invalid docling runtime"):
        normalize_docling_runtime("onnx")
    with pytest.raises(ValueError, match="Invalid docling device"):
        normalize_docling_device("tpu")


def _install_mock_transformers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_available: bool = False,
    bf16_supported: bool = False,
    mps_available: bool = False,
    torch_version: str = "2.6.0",
    decoded_output: str = "<doctag><text>Mocked page text.</text></doctag>",
) -> dict[str, object]:
    calls: dict[str, object] = {}

    class FakeTensor:
        def __init__(self, cols: int) -> None:
            self.shape = (1, cols)

        def __getitem__(self, slc):
            return ("trimmed", slc)

    class FakeInputs(dict):
        def to(self, device: str):
            calls["inputs_device"] = device
            return self

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, target: str, **kwargs):
            calls["processor_target"] = target
            calls["processor_kwargs"] = kwargs
            return cls()

        def apply_chat_template(self, messages, *, add_generation_prompt: bool):
            calls["messages"] = messages
            calls["add_generation_prompt"] = add_generation_prompt
            return "<chat_prompt>"

        def __call__(self, *, text: str, images: list[object], return_tensors: str):
            calls["processor_call"] = (text, len(images), return_tensors)
            return FakeInputs({"input_ids": FakeTensor(5)})

        def batch_decode(self, ids, *, skip_special_tokens: bool):
            calls["skip_special_tokens"] = skip_special_tokens
            return [decoded_output]

    class FakeModel:
        @classmethod
        def from_pretrained(cls, target: str, **kwargs):
            calls["model_target"] = target
            calls["model_kwargs"] = kwargs
            return cls()

        def to(self, device: str):
            calls["model_device"] = device
            return self

        def eval(self):
            calls["eval_called"] = True
            return self

        def generate(self, **kwargs):
            calls["generate_kwargs"] = kwargs
            return FakeTensor(12)

    from contextlib import nullcontext

    fake_torch = SimpleNamespace(
        __version__=torch_version,
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        no_grad=nullcontext,
        cuda=SimpleNamespace(
            is_available=lambda: cuda_available,
            is_bf16_supported=lambda: bf16_supported,
        ),
        backends=SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: mps_available)
        ),
    )
    fake_transformers = SimpleNamespace(
        AutoProcessor=FakeProcessor,
        Idefics3ForConditionalGeneration=FakeModel,
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return calls


def test_torch_26_mac_falls_back_before_starting_native_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_fake_hf_snapshot(tmp_path, DEFAULT_DOCLING_MODEL)
    _install_mock_transformers(monkeypatch, mps_available=True)
    assert TransformersDoclingBackend(model_id=str(snapshot)).device == "cpu"
    with pytest.raises(DoclingUnavailableError, match="PyTorch 2.6"):
        TransformersDoclingBackend(model_id=str(snapshot), device="mps")

    _install_mock_transformers(monkeypatch, mps_available=True, torch_version="2.8.0")
    assert TransformersDoclingBackend(model_id=str(snapshot)).device == "mps"


def test_transformers_docling_offline_safetensors_and_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hf_home = tmp_path / "hf_home"
    snap = _make_fake_hf_snapshot(hf_home, DEFAULT_DOCLING_MODEL, commit="c0ffee")
    calls = _install_mock_transformers(
        monkeypatch,
        cuda_available=True,
        bf16_supported=True,
        decoded_output="  <doctag><formula>E = mc^2</formula></doctag>",
    )

    env = {
        "HF_HOME": str(hf_home),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TRANSFORMERS_USE_SAFE_TENSORS": "1",
    }
    backend = TransformersDoclingBackend(env=env)
    assert backend.device == "cuda"
    assert calls["processor_target"] == str(snap)
    assert calls["model_target"] == str(snap)
    assert calls["processor_kwargs"] == {"local_files_only": True}
    assert calls["model_kwargs"] == {
        "torch_dtype": "bf16",
        "use_safetensors": True,
        "local_files_only": True,
    }
    assert calls["eval_called"] is True

    class DummyImg:
        def convert(self, mode: str):
            assert mode == "RGB"
            return self

    out = backend.convert_image(DummyImg())
    assert out == "<doctag><formula>E = mc^2</formula></doctag>"
    assert calls["skip_special_tokens"] is False
    assert calls["generate_kwargs"]["do_sample"] is False  # type: ignore[index]
    assert calls["generate_kwargs"]["use_cache"] is True  # type: ignore[index]

    # Missing offline snapshot reports exact expected HF_HOME cache path
    empty_hf = tmp_path / "empty_hf"
    with pytest.raises(DoclingUnavailableError) as exc_info:
        TransformersDoclingBackend(
            env={"HF_HOME": str(empty_hf), "HF_HUB_OFFLINE": "1"}
        )
    assert str(empty_hf / "hub") in str(exc_info.value)

    # Pickle-only .bin snapshot is rejected under SafeTensors policy
    bin_hf = tmp_path / "bin_hf"
    _make_fake_hf_snapshot(
        bin_hf, DEFAULT_DOCLING_MODEL, safetensors=False, bin_weights=True
    )
    with pytest.raises(DoclingUnavailableError, match="SafeTensors"):
        TransformersDoclingBackend(
            env={
                "HF_HOME": str(bin_hf),
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_USE_SAFE_TENSORS": "1",
            }
        )


def test_mlx_docling_backend_offline_and_platform_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Off Apple Silicon -> rejected
    monkeypatch.setattr(corpus_docling, "is_apple_silicon", lambda: False)
    with pytest.raises(DoclingUnavailableError, match="Apple Silicon"):
        MLXDoclingBackend()

    # On Apple Silicon with mocked mlx_vlm 0.3+ (temperature=) and cached offline snapshot
    monkeypatch.setattr(corpus_docling, "is_apple_silicon", lambda: True)
    hf_home = tmp_path / "hf_mlx"
    snap = _make_fake_hf_snapshot(hf_home, DEFAULT_DOCLING_MLX_MODEL)
    calls: dict[str, object] = {}

    def fake_load(target, **kw):
        calls["load_target"] = target
        return SimpleNamespace(config={"m": 1}), SimpleNamespace(name="proc")

    def fake_generate_v3(model, proc, prompt, *, image, max_tokens, temperature=0.0):
        calls["temperature"] = temperature
        return SimpleNamespace(text="<doctag><text>MLX page output.</text></doctag>")

    fake_mlx_vlm = SimpleNamespace(load=fake_load, generate=fake_generate_v3)
    fake_prompt_utils = SimpleNamespace(
        apply_chat_template=lambda proc,
        cfg,
        prompt,
        *,
        num_images: f"FMT:{prompt}:{num_images}"
    )
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_mlx_vlm)
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", fake_prompt_utils)

    backend = MLXDoclingBackend(env={"HF_HOME": str(hf_home), "HF_HUB_OFFLINE": "1"})
    assert calls["load_target"] == str(snap)
    assert (
        backend.convert_image(object())
        == "<doctag><text>MLX page output.</text></doctag>"
    )
    assert calls["temperature"] == 0.0

    # Also verify legacy mlx-vlm 0.1.x signature (temp= + tuple return + load_config)
    calls.clear()

    def fake_load_legacy(target, **kw):
        calls["load_target"] = target
        return SimpleNamespace(), SimpleNamespace(name="proc")

    def fake_generate_v1(model, proc, prompt, *, image, max_tokens, temp=0.0):
        calls["temp"] = temp
        return ("<doctag><text>Legacy MLX output.</text></doctag>", {"tokens": 5})

    monkeypatch.setitem(
        sys.modules,
        "mlx_vlm",
        SimpleNamespace(load=fake_load_legacy, generate=fake_generate_v1),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx_vlm.utils",
        SimpleNamespace(load_config=lambda path: {"loaded_from": path}),
    )
    legacy_backend = MLXDoclingBackend(
        env={"HF_HOME": str(hf_home), "HF_HUB_OFFLINE": "1"}
    )
    assert (
        legacy_backend.convert_image(object())
        == "<doctag><text>Legacy MLX output.</text></doctag>"
    )
    assert calls["temp"] == 0.0


def test_tilde_local_model_path_expands_in_online_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    model_dir = fake_home / "models" / "granite"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        '{"model_type": "idefics3"}', encoding="utf-8"
    )
    (model_dir / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))

    calls = _install_mock_transformers(monkeypatch)
    TransformersDoclingBackend(model_id="~/models/granite", env={})
    assert calls["processor_target"] == str(model_dir)
    assert calls["model_target"] == str(model_dir)
    assert calls["model_kwargs"]["local_files_only"] is True  # type: ignore[index]


def test_is_docling_ready_for_auto_requires_runtime_and_cached_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from text_fetch.corpus_docling import resolve_cached_docling_for_auto

    hf_home = tmp_path / "hf_auto"
    monkeypatch.setattr(corpus_docling, "is_mlx_docling_available", lambda: False)
    monkeypatch.setattr(
        corpus_docling, "is_transformers_docling_available", lambda: True
    )

    # Runtime installed but no cached snapshot -> auto stays on fast backend
    assert is_docling_ready_for_auto(env={"HF_HOME": str(hf_home)}) is False

    # Partial snapshot with config.json only (no .safetensors) -> NOT ready for auto
    partial_hf = tmp_path / "hf_partial"
    _make_fake_hf_snapshot(partial_hf, DEFAULT_DOCLING_MODEL, safetensors=False)
    assert is_docling_ready_for_auto(env={"HF_HOME": str(partial_hf)}) is False

    # Once prefetched locally with SafeTensors -> auto selects exact runtime + snapshot
    snap = _make_fake_hf_snapshot(hf_home, DEFAULT_DOCLING_MODEL)
    assert resolve_cached_docling_for_auto(env={"HF_HOME": str(hf_home)}) == (
        "transformers",
        snap,
    )

    # On Apple Silicon with BOTH mlx and transformers installed, if only the
    # transformers model is cached, auto picks transformers (never downloads -mlx!)
    monkeypatch.setattr(corpus_docling, "is_mlx_docling_available", lambda: True)
    assert resolve_cached_docling_for_auto(env={"HF_HOME": str(hf_home)}) == (
        "transformers",
        snap,
    )

    # If only mlx is installed + cached, device="cpu" must NOT pick mlx
    mlx_hf = tmp_path / "hf_mlx_only"
    _make_fake_hf_snapshot(mlx_hf, DEFAULT_DOCLING_MLX_MODEL)
    monkeypatch.setattr(
        corpus_docling, "is_transformers_docling_available", lambda: False
    )
    assert (
        resolve_cached_docling_for_auto(device="cpu", env={"HF_HOME": str(mlx_hf)})
        is None
    )


def test_pdf_backend_auto_honors_explicit_ocr_flags_over_cached_docling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "digital.pdf"
    pdf.write_bytes((PDFS / "two-column.pdf").read_bytes())

    # Simulate a machine where Granite-Docling IS installed and cached
    monkeypatch.setattr(
        corpus_docling,
        "resolve_cached_docling_for_auto",
        lambda **kw: ("transformers", tmp_path / "fake_snap"),
    )

    def fail_if_docling_called(**kw):
        raise AssertionError("auto should stay on fast backend when --ocr is explicit")

    monkeypatch.setattr(
        corpus_docling, "resolve_docling_backend", fail_if_docling_called
    )

    out_xml = tmp_path / "digital.xml"
    result = CliRunner().invoke(
        cli,
        ["corpus", "import", str(pdf), "--out", str(out_xml), "--ocr", "off"],
    )
    assert result.exit_code == 0, result.output
    assert "1 digital, 0 with OCR" in result.output


def test_resolve_docling_backend_runtime_selection_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(corpus_docling, "is_rasterizer_available", lambda: True)

    class DummyMLX:
        runtime = "mlx"
        model_id = DEFAULT_DOCLING_MLX_MODEL

        def __init__(self, **kw) -> None:
            self.kw = kw

        def convert_image(self, image: object) -> str:
            return ""

    class DummyTransformers:
        runtime = "transformers"
        model_id = DEFAULT_DOCLING_MODEL

        def __init__(self, **kw) -> None:
            self.kw = kw

        def convert_image(self, image: object) -> str:
            return ""

    monkeypatch.setattr(corpus_docling, "MLXDoclingBackend", DummyMLX)
    monkeypatch.setattr(corpus_docling, "TransformersDoclingBackend", DummyTransformers)
    monkeypatch.setattr(corpus_docling, "is_mlx_docling_available", lambda: True)
    monkeypatch.setattr(
        corpus_docling, "is_transformers_docling_available", lambda: True
    )

    # auto on Apple Silicon prefers mlx-vlm
    assert resolve_docling_backend(runtime="auto").runtime == "mlx"
    # explicit cuda device bypasses mlx and selects transformers
    assert (
        resolve_docling_backend(runtime="auto", device="cuda").runtime == "transformers"
    )
    # explicit runtime="transformers" selects transformers
    assert resolve_docling_backend(runtime="transformers").runtime == "transformers"

    # If mlx init fails in auto mode, falls back cleanly to transformers
    class FailingMLX:
        def __init__(self, **kw) -> None:
            raise DoclingUnavailableError("mlx init failed")

    monkeypatch.setattr(corpus_docling, "MLXDoclingBackend", FailingMLX)
    assert resolve_docling_backend(runtime="auto").runtime == "transformers"


def test_corpus_import_with_pdf_backend_docling_and_fault_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    good_pdf = docs / "paper.pdf"
    good_pdf.write_bytes((PDFS / "two-column.pdf").read_bytes())
    (docs / "corrupt.pdf").write_bytes(b"not a pdf")
    (docs / "note.md").write_text("# Note\n\nPlain markdown body.", encoding="utf-8")

    class StubDoclingConverter:
        runtime = "transformers"
        model_id = DEFAULT_DOCLING_MODEL

        def __init__(self) -> None:
            self.calls = 0

        def convert_image(self, image: object) -> str:
            self.calls += 1
            if self.calls == 1:
                return (
                    "<doctag><title>Cedar Grove Physics</title>"
                    "<text>Abstract: Field measurements of $\\Delta P$.</text>"
                    "<formula>\\Delta P = \\rho g h</formula></doctag>"
                )
            return (
                "<doctag><otsl><ched/>Station<ched/>Value<nl/>"
                "<fcel/>West<fcel/>17 mm<nl/></otsl></doctag>"
            )

    converter = StubDoclingConverter()
    monkeypatch.setattr(
        corpus_docling, "resolve_docling_backend", lambda **kw: converter
    )
    monkeypatch.setattr(
        corpus_docling,
        "render_pdf_pages",
        lambda path, page_indices, dpi=200: (
            (idx, f"PNG:{idx}".encode("ascii")) for idx in page_indices
        ),
    )
    # Bypass PIL.Image.open in base dev venv without pillow
    orig_extract = corpus_docling.extract_pdf_with_docling
    monkeypatch.setattr(
        corpus_docling,
        "extract_pdf_with_docling",
        lambda path, relative, **kw: orig_extract(
            path, relative, image_loader=lambda b: b, **kw
        ),
    )

    out_tar = tmp_path / "docling.tar"
    result = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(docs),
            "--out",
            str(out_tar),
            "--pdf-backend",
            "docling",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Imported 2 documents" in result.output
    assert "PDFs: 1 via docling" in result.output
    assert "corrupt.pdf" in result.output
    assert "corrupt PDF" in result.output

    with tarfile.open(out_tar, "r:") as archive:
        assert set(archive.getnames()) == {"paper.pdf.xml", "note.md.xml"}
        member = archive.extractfile("paper.pdf.xml")
        assert member is not None
        xml = member.read()
    assert JATSValidator().validate(xml).status == ValidationStatus.VALID
    root = ET.fromstring(xml)
    assert root.findtext(".//article-title") == "Cedar Grove Physics"
    assert root.findtext(".//disp-formula/tex-math") == r"$$\Delta P = \rho g h$$"
    assert root.findtext(".//table-wrap/table/tbody/tr/td[2]") == "17 mm"
    assert [p.get("id") for p in root.findall("./body/sec[@sec-type='page']")] == [
        "page-1",
        "page-2",
    ]


def test_docling_page_error_and_unavailable_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes((PDFS / "scan.pdf").read_bytes())

    # DoclingPageError inside converter becomes per-file CorpusFileError
    class FailingConverter:
        runtime = "transformers"
        model_id = DEFAULT_DOCLING_MODEL

        def convert_image(self, image: object) -> str:
            raise DoclingPageError("OOM on page 1")

    with pytest.raises(Exception, match="docling conversion failed"):
        extract_pdf_with_docling(
            pdf,
            Path("scan.pdf"),
            converter=FailingConverter(),
            render_pages=lambda p, idxs, dpi: ((idx, b"PNG") for idx in idxs),
            image_loader=lambda b: b,
        )

    # Explicit --pdf-backend docling fails cleanly on CLI when runtime not installed
    monkeypatch.setattr(corpus_docling, "is_rasterizer_available", lambda: False)
    res = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(pdf),
            "--out",
            str(tmp_path / "out.xml"),
            "--pdf-backend",
            "docling",
        ],
    )
    assert res.exit_code != 0
    assert "text-fetch[docling" in res.output

    # Pure Markdown folder still succeeds even when [pdf] backend = "docling" is configured
    md_dir = tmp_path / "md_only"
    md_dir.mkdir()
    (md_dir / "a.md").write_text("# Title\n\nBody text.", encoding="utf-8")
    res_md = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(md_dir),
            "--out",
            str(tmp_path / "md.tar"),
            "--pdf-backend",
            "docling",
        ],
    )
    assert res_md.exit_code == 0, res_md.output


def test_grobid_tei_to_jats_and_pdf_batch_corpus_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_tei = """<?xml version="1.0" encoding="UTF-8"?>
    <TEI xmlns="http://www.tei-c.org/ns/1.0">
      <teiHeader>
        <fileDesc>
          <titleStmt><title>Quantum Transport Study</title></titleStmt>
        </fileDesc>
        <profileDesc>
          <abstract><p>Summary of quantum transport results.</p></abstract>
        </profileDesc>
      </teiHeader>
      <text><body><div><head>Introduction</head><p>Body paragraph text.</p></div></body></text>
    </TEI>"""

    client = GROBIDClient("http://localhost:8070")
    xslt = get_default_xslt_path()

    # Without corpus_source: no corpus-source element emitted
    plain_jats = client.tei_to_jats(sample_tei, xslt)
    assert plain_jats is not None
    assert "corpus-source" not in plain_jats
    assert JATSValidator().validate(plain_jats).status == ValidationStatus.VALID

    # With corpus_source (including quotes/apostrophes): attached cleanly
    rel = 'sub/o\'reilly "2026".pdf'
    tagged_jats = client.tei_to_jats(sample_tei, xslt, corpus_source=rel)
    assert tagged_jats is not None
    assert JATSValidator().validate(tagged_jats).status == ValidationStatus.VALID
    root = ET.fromstring(tagged_jats)
    ns = {"j": "http://jats.nlm.nih.gov"}
    assert (
        root.findtext(
            ".//j:article-id[@pub-id-type='publisher-id'][@specific-use='corpus-source']",
            namespaces=ns,
        )
        == rel
    )

    # End-to-end `text-fetch pdf batch --corpus-source`
    pdf_dir = tmp_path / "pdfs"
    (pdf_dir / "nested").mkdir(parents=True)
    (pdf_dir / "nested" / "study.pdf").write_bytes(
        (PDFS / "two-column.pdf").read_bytes()
    )
    out_dir = tmp_path / "out"

    monkeypatch.setattr(GROBIDClient, "process_pdf", lambda self, *a, **kw: sample_tei)
    result = CliRunner().invoke(
        cli,
        [
            "pdf",
            "batch",
            "--dir",
            str(pdf_dir),
            "--out",
            str(out_dir),
            "--corpus-source",
        ],
    )
    assert result.exit_code == 0, result.output
    saved_xmls = list((out_dir / "valid").glob("*.xml"))
    assert len(saved_xmls) == 1
    saved_root = ET.parse(saved_xmls[0]).getroot()
    assert (
        saved_root.findtext(
            ".//j:article-id[@pub-id-type='publisher-id'][@specific-use='corpus-source']",
            namespaces=ns,
        )
        == "nested/study.pdf"
    )

    # Also test `corpus import --pdf-backend grobid`
    monkeypatch.setattr(GROBIDClient, "is_available", lambda self: True)
    tar_out = tmp_path / "grobid.tar"
    r_corpus = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(pdf_dir),
            "--out",
            str(tar_out),
            "--pdf-backend",
            "grobid",
        ],
    )
    assert r_corpus.exit_code == 0, r_corpus.output
    assert "1 via grobid" in r_corpus.output
    with tarfile.open(tar_out, "r:") as archive:
        member = archive.extractfile("nested/study.pdf.xml")
        assert member is not None
        member_root = ET.fromstring(member.read())
    assert (
        member_root.findtext(
            ".//j:article-id[@pub-id-type='publisher-id'][@specific-use='corpus-source']",
            namespaces=ns,
        )
        == "nested/study.pdf"
    )

    # Unreachable GROBID fails cleanly with actionable message
    monkeypatch.setattr(GROBIDClient, "is_available", lambda self: False)
    r_unreachable = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(pdf_dir),
            "--out",
            str(tmp_path / "unreachable.tar"),
            "--pdf-backend",
            "grobid",
        ],
    )
    assert r_unreachable.exit_code != 0
    assert "GROBID server is not reachable" in r_unreachable.output

    # Empty TEI from GROBID is skipped as no extractable text instead of saving empty JATS
    empty_tei = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader/><text><body/></text></TEI>'
    )
    monkeypatch.setattr(GROBIDClient, "is_available", lambda self: True)
    monkeypatch.setattr(GROBIDClient, "process_pdf", lambda self, *a, **kw: empty_tei)
    r_empty = CliRunner().invoke(
        cli,
        [
            "corpus",
            "import",
            str(pdf_dir / "nested" / "study.pdf"),
            "--out",
            str(tmp_path / "empty.xml"),
            "--pdf-backend",
            "grobid",
        ],
    )
    assert r_empty.exit_code != 0
    assert "no extractable text" in r_empty.output.lower()


def test_config_command_displays_pdf_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = tmp_path / "cfg_proj"
    proj.mkdir()
    (proj / "text-fetch.toml").write_text(
        '[pdf]\nbackend = "docling"\ndocling_model = "ibm-granite/granite-docling-258M"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    res = CliRunner().invoke(cli, ["config", "--show"])
    assert res.exit_code == 0, res.output
    assert "[pdf]" in res.output
    assert "backend: docling" in res.output
    assert "docling_model: ibm-granite/granite-docling-258M" in res.output


@pytest.mark.parametrize(
    ("tops", "boxes", "expected"),
    [
        ([50], [(47, 105), (113, 155), (163, 205), (213, 255)], 1),
        ([20, 56], [(60, 122), (180, 253)], 2),
        ([20, 34], [(71, 121), (121, 172)], 2),
    ],
    ids=["single", "two-lines", "touching-lines"],
)
def test_repeated_granite_rows_require_raster_evidence(tops, boxes, expected):
    Image = pytest.importorskip("PIL.Image")
    from lxml import etree
    from text_fetch.corpus_docling import extract_pdf_with_docling

    sentence = "Calibration factor: seventeen volts."
    # Model boxes from #79 point at different rows even for phantom copies.
    tags = (
        "<doctag>"
        + "".join(
            f"<text><loc_6><loc_{top}><loc_493><loc_{bottom}>{sentence}</text>"
            for top, bottom in boxes
        )
        + "</doctag>"
    )

    class Converter:
        runtime = "transformers"
        model_id = "fixture"

        def convert_image(self, image):
            return tags

    def raster(_):
        page = Image.new("L", (550, 140), 255)
        for top in tops:
            for x in range(12, 500, 8):
                page.paste(0, (x, top, x + 5, top + 14))
        return page

    sample = Path(__file__).parent / "fixtures" / "corpus" / "scan.pdf"
    result = extract_pdf_with_docling(
        sample,
        Path("scan.pdf"),
        converter=Converter(),
        render_pages=lambda *_: iter([(0, b"")]),
        image_loader=raster,
    )
    root = etree.fromstring(result.jats_bytes)
    assert root.xpath("//body//p/text()") == [sentence] * expected
    assert "".join(root.xpath("//abstract//text()")).count(sentence) == expected


def test_issue_79_calibration_scan():
    pytest.importorskip("PIL")
    pytest.importorskip("pypdfium2")
    from lxml import etree
    from text_fetch.corpus_docling import extract_pdf_with_docling

    sentence = "Calibration factor: seventeen volts."

    class Converter:
        runtime = "transformers"
        model_id = "regression"

        def convert_image(self, img):
            return (
                "<doctag>"
                + "".join(
                    f"<text><loc_6><loc_{top}><loc_493><loc_{end}>{sentence}</text>"
                    for top, end in [
                        (47, 105),
                        (113, 155),
                        (163, 205),
                        (213, 255),
                        (263, 305),
                        (313, 355),
                        (363, 405),
                        (413, 455),
                    ]
                )
                + "</doctag>"
            )

    source = Path(__file__).parent / "fixtures" / "docling" / "calibration.pdf"
    result = extract_pdf_with_docling(source, Path(source.name), converter=Converter())
    article = etree.fromstring(result.jats_bytes)
    assert article.xpath("//body//p/text()") == [sentence]
    assert "".join(article.xpath("//abstract//text()")).count(sentence) == 1
