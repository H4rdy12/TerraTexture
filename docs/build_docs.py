#!/usr/bin/env python3
"""
Build TerraTexture's API docs with pdoc, using the branded template in
docs_template/ (light theme, brand blue/green sampled from the logo,
dimgrey topographic-contour background generated from the package's own
synthetic demo DEM -- see generate_contour_bg.py).

Usage:
    uv run python docs/build_docs.py
    # or, from the repo root with the venv active:
    python docs/build_docs.py
    # with the example images (a folder or the release zip from
    # examples/gallery.py; defaults to docs/examples/build/ if present):
    uv run python docs/build_docs.py --examples docs/examples/docs-examples.zip

Output goes to docs/site/ :
    docs/site/index.html        -- branded landing page (the actual entry point)
    docs/site/logo.jpg          -- project logo
    docs/site/site.css          -- styles shared by the hand-written pages
    docs/site/datasets.html     -- every elevation dataset (table from docs/build_datasets.py)
    docs/site/examples.html     -- scene picker (docs/examples/scenes.json + images)
    docs/site/examples/*.webp   -- example images, from --examples
    docs/site/api/*.html        -- pdoc-generated module docs

Open docs/site/index.html directly in a browser, or serve it:
    python -m http.server --directory docs/site 8000
"""

import argparse
import datetime
import html as html_lib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = REPO_ROOT / "docs" / "docs_template"
OUTPUT_DIR = REPO_ROOT / "docs" / "site"
API_OUTPUT_DIR = OUTPUT_DIR / "api"

# Rust crate: rustdoc names its output folder after the crate, so the
# landing page's Rust card links to rust/terra_texture_rs/index.html.
RUST_DIR = REPO_ROOT / "rust"
RUST_CRATE = "terra_texture_rs"
RUST_OUTPUT_DIR = OUTPUT_DIR / "rust"
 
# `version = "x.y.z"` inside Cargo.toml's [package] table. Regex rather
# than tomllib because tomllib only exists from Python 3.11 and this
# package supports 3.10.
_CARGO_PACKAGE_RE = re.compile(r"^\[package\]\s*$(.*?)(?=^\[|\Z)", re.M | re.S)
_CARGO_VERSION_RE = re.compile(r'^version\s*=\s*"([^"]+)"', re.M)


def get_version():
    try:
        import importlib.metadata

        return importlib.metadata.version("terratexture")
    except Exception:
        return "0.0.0"


def get_rust_version(cargo_toml: Path = RUST_DIR / "Cargo.toml") -> str:
    """
    Read the Rust crate's version from its Cargo.toml.
 
    Only the ``[package]`` table is searched, so dependency versions like
    ``pyo3 = { version = "0.29" }`` can't be picked up by mistake.
 
    Args:
        cargo_toml (Path): Path to the crate's ``Cargo.toml``.
 
    Returns:
        str: The package version, e.g. ``"0.1.0"``, or ``"0.0.0"`` if the
            file is missing or has no ``[package]`` version.
    """
    try:
        text = cargo_toml.read_text(encoding="utf-8")
    except OSError:
        return "0.0.0"
 
    package = _CARGO_PACKAGE_RE.search(text)
    if package is None:
        return "0.0.0"
 
    version = _CARGO_VERSION_RE.search(package.group(1))
    return version.group(1) if version else "0.0.0"
 
 
def build_rust_docs() -> None:
    """
    Build the Rust API docs with rustdoc and copy them into the site.
 
    Runs ``cargo doc --no-deps`` in ``rust/``, which applies the branded
    theme via ``rust/.cargo/config.toml``, then copies ``target/doc/``
    (the crate folder plus rustdoc's shared static files and search
    index, which the pages need) to ``docs/site/rust/``.
 
    Raises:
        subprocess.CalledProcessError: If ``cargo doc`` fails.
        FileNotFoundError: If ``cargo`` isn't installed.
    """
    subprocess.run(["cargo", "doc", "--no-deps"], check=True, cwd=RUST_DIR)
    shutil.copytree(RUST_DIR / "target" / "doc", RUST_OUTPUT_DIR)


EXAMPLES_DIR = REPO_ROOT / "docs" / "examples"
EXAMPLES_BUILD = EXAMPLES_DIR / "build"


def install_examples(source: Path | None) -> dict:
    """
    Copy the example images into docs/site/examples/ and return their
    manifest (``{slug: {width, height, ...}}``).

    ``source`` is the folder ``examples/gallery.py`` writes, or the zip it
    packs for a GitHub Release. ``None`` falls back to docs/examples/build/.
    Missing images are not an error: those scenes render as "pending", so
    the docs still build without the release download.
    """
    out = OUTPUT_DIR / "examples"
    out.mkdir(parents=True, exist_ok=True)
    if source is None:
        source = EXAMPLES_BUILD if EXAMPLES_BUILD.exists() else None
    if source is None or not source.exists():
        print("No example images found (pass --examples); scenes will show as pending.")
        return {}

    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            for name in zf.namelist():
                if Path(name).name == name and name.endswith((".webp", ".json")):  # flat files only
                    (out / name).write_bytes(zf.read(name))
    else:
        for path in source.iterdir():
            if path.suffix in (".webp", ".json"):
                shutil.copy(path, out / path.name)

    manifest_path = out / "manifest.json"
    if not manifest_path.exists():
        print(f"{source} has no manifest.json; scenes will show as pending.")
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")).get("scenes", {})
    manifest_path.unlink()  # build input, not part of the site
    return {slug: entry for slug, entry in manifest.items() if (out / f"{slug}_relief.webp").exists()}


def examples_payload(manifest: dict) -> list[dict]:
    """Scenes for examples.html: scenes.json's page text plus image sizes."""
    scenes = json.loads((EXAMPLES_DIR / "scenes.json").read_text(encoding="utf-8"))["scenes"]
    payload = []
    for scene in scenes:
        entry = manifest.get(scene["slug"])
        payload.append({
            "slug": scene["slug"],
            **scene["page"],
            "rendered": entry is not None,
            "width": entry["width"] if entry else None,
            "height": entry["height"] if entry else None,
            "hi": bool(entry and entry.get("hi_width")),
            "credit": entry.get("credit") if entry else None,
        })
    return payload


def example_thumbs_html(payload: list[dict], limit: int = 6) -> str:
    """The landing page's Examples card thumbnail strip (rendered scenes only)."""
    imgs = [
        f'<img src="examples/{s["slug"]}_thumb.webp" alt="{html_lib.escape(s["name"])}" loading="lazy" />'
        for s in payload if s["rendered"]
    ][:limit]
    return '<div class="card-thumbs">' + "".join(imgs) + "</div>" if imgs else ""


# ---------------------------------------------------------------------------
# Landing page content generated from the repo, so it can't drift
# ---------------------------------------------------------------------------

def _first_sentence(text: str) -> str:
    """First sentence of a comment, keeping "e.g." intact."""
    protected = text.replace("e.g.", "e\u2024g\u2024")
    head = re.split(r"\.\s+", protected, maxsplit=1)[0].rstrip(".")
    return head.replace("e\u2024g\u2024", "e.g.")


def extras_rows_html(pyproject: Path = REPO_ROOT / "pyproject.toml") -> str:
    """
    Table rows for the landing page's install extras, from pyproject.toml.

    Each extra's packages come from [project.optional-dependencies]; its
    description is the comment block directly above it. The first row is
    the core install ([project] dependencies).
    """
    import tomllib

    text = pyproject.read_text(encoding="utf-8")
    project = tomllib.loads(text)["project"]

    def deps(names: list[str]) -> str:
        return ", ".join(re.split(r"[<>=!~; ]", d, maxsplit=1)[0] for d in names)

    # Comment block immediately above each `name = [` line in the extras table.
    section = text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
    notes: dict[str, str] = {}
    comment: list[str] = []
    for line in section.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            comment.append(stripped.lstrip("# ").strip())
        elif re.match(r"^[A-Za-z0-9_-]+\s*=", stripped):
            name = stripped.split("=", 1)[0].strip()
            notes[name] = _first_sentence(" ".join(comment)) if comment else ""
            comment = []
        elif not stripped:
            comment = []

    rows = [
        '<tr><td><span class="muted">(core)</span></td>'
        f"<td>{html_lib.escape(deps(project.get('dependencies', [])))}</td>"
        "<td>Curvature, hillshade, blending and plots on arrays or the built-in demo DEM</td></tr>"
    ]
    for name, packages in project.get("optional-dependencies", {}).items():
        rows.append(
            f"<tr><td><code>{html_lib.escape(name)}</code></td>"
            f"<td>{html_lib.escape(deps(packages))}</td>"
            f"<td>{re.sub(r'`([^`]+)`', r'<code>\1</code>', html_lib.escape(notes.get(name, '')))}</td></tr>"
        )
    return "\n".join(rows)


def python_requires(pyproject: Path = REPO_ROOT / "pyproject.toml") -> str:
    """``requires-python`` as shown on the page, e.g. ``"Python ≥ 3.11"``."""
    import tomllib

    spec = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"].get("requires-python", "")
    return "Python " + spec.replace(">=", "\u2265 ") if spec else "Python 3"


def citation(cff: Path = REPO_ROOT / "CITATION.cff", version: str | None = None) -> dict[str, str]:
    """
    APA and BibTeX strings from CITATION.cff (read with simple patterns, so
    building the docs needs no YAML library). ``version`` overrides the
    file's, so the citation always matches the package being documented.
    """
    text = cff.read_text(encoding="utf-8")

    def field(key: str) -> str:
        m = re.search(rf'^{key}:\s*"?([^"\n]+)"?\s*$', text, re.M)
        return m.group(1).strip() if m else ""

    families = re.findall(r'family-names:\s*"?([^"\n]+)"?', text)
    givens = re.findall(r'given-names:\s*"?([^"\n]+)"?', text)
    title, url, license_ = field("title"), field("repository-code"), field("license")
    cff_version = field("version")
    version = version or cff_version
    if cff_version and version != cff_version:
        print(f"Note: CITATION.cff says version {cff_version} but the package is {version}; update CITATION.cff.")
    year = field("date-released")[:4] or str(datetime.date.today().year)

    apa_authors = ", ".join(f"{f}, {g[0]}." for f, g in zip(families, givens))
    bib_authors = " and ".join(f"{f}, {g}" for f, g in zip(families, givens))
    key = f"{families[0].lower() if families else 'anon'}_{title.lower()}_{year}"
    apa = f"{apa_authors} ({year}). {title} (Version {version}) [Computer software]. {url}"
    bibtex = (
        f"@software{{{key},\n"
        f"  author  = {{{bib_authors}}},\n"
        f"  title   = {{{title}}},\n"
        f"  version = {{{version}}},\n"
        f"  year    = {{{year}}},\n"
        f"  url     = {{{url}}},\n"
        f"  license = {{{license_}}}\n"
        "}"
    )
    return {"apa": apa, "bibtex": bibtex}


BENCHMARK_RESULTS = REPO_ROOT / "benchmarks" / "results.json"


def parallel_threshold(common_rs: Path = RUST_DIR / "src" / "common.rs") -> int:
    """The Rust kernels' serial/parallel switch-over, read from the source."""
    try:
        m = re.search(r"PARALLEL_THRESHOLD:\s*usize\s*=\s*([0-9_]+)", common_rs.read_text(encoding="utf-8"))
    except OSError:
        m = None
    return int(m.group(1).replace("_", "")) if m else 65_536


def main():
    parser = argparse.ArgumentParser(description="Build TerraTexture's docs site.")
    parser.add_argument(
        "--rust",
        action="store_true",
        help="also build the Rust API docs into docs/site/rust/ (needs cargo)",
    )
    parser.add_argument(
        "--examples",
        type=Path,
        default=None,
        help="example images: the folder or release zip from examples/gallery.py "
             "(default: docs/examples/build/ if it exists)",
    )
    args = parser.parse_args()

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    # -- pdoc-generated module docs, into docs/site/api/ --
    subprocess.run(
        [
            sys.executable, "-m", "pdoc",
            "TerraTexture",
            "--template-directory", str(TEMPLATE_DIR),
            "--docformat", "numpy",  # this codebase uses NumPy-style "Parameters\n----------" docstrings, not Google-style
            "--no-include-undocumented",
            "--math",
            "--mermaid",
            # logo is NOT passed via --logo/--logo-link here -- those apply
            # one fixed path to every page regardless of nesting depth,
            # which breaks for submodule pages. See module.html.jinja2's
            # nav_title block override instead, which computes the
            # correct relative path per page.
            "-o", str(API_OUTPUT_DIR),
        ],
        check=True,
        cwd=REPO_ROOT,
    )

    # -- logo and shared stylesheet, alongside the landing page --
    shutil.copy(TEMPLATE_DIR / "logo.jpg", OUTPUT_DIR / "logo.jpg")
    shutil.copy(TEMPLATE_DIR / "site.css", OUTPUT_DIR / "site.css")

    # -- landing + datasets pages, with placeholders filled in --
    placeholders = {
        "{{VERSION}}": get_version(),
        "{{RUST_VERSION}}": get_rust_version(),
        "{{BUILD_DATE}}": datetime.date.today().isoformat(),
    }
    # datasets.json (docs/build_datasets.py) is inlined so the page works
    # from file://; "</" is escaped so the JSON can't close its <script>.
    placeholders["{{DATASETS_JSON}}"] = (
        (TEMPLATE_DIR / "datasets.json").read_text(encoding="utf-8").replace("</", "<\\/")
    )

    # -- example scenes: images from --examples, text from scenes.json --
    payload = examples_payload(install_examples(args.examples))
    placeholders["{{EXAMPLES_JSON}}"] = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    placeholders["{{EXAMPLE_THUMBS}}"] = example_thumbs_html(payload)
    placeholders["{{EXAMPLE_COUNT}}"] = str(len(payload))

    # -- landing page: extras table, citation, counts --
    datasets = json.loads((TEMPLATE_DIR / "datasets.json").read_text(encoding="utf-8"))
    placeholders["{{DATASET_COUNT}}"] = str(sum(1 for d in datasets if d.get("status") != "blocked"))
    placeholders["{{EXTRAS_ROWS}}"] = extras_rows_html()
    placeholders["{{PYTHON_REQUIRES}}"] = html_lib.escape(python_requires())
    cite = citation(version=placeholders["{{VERSION}}"])
    placeholders["{{CITATION_APA}}"] = html_lib.escape(cite["apa"])
    placeholders["{{CITATION_BIBTEX}}"] = html_lib.escape(cite["bibtex"])

    # -- landing page: Rust benchmarks (benchmarks/results.json) --
    threshold = parallel_threshold()
    placeholders["{{PARALLEL_THRESHOLD_RAW}}"] = str(threshold)
    placeholders["{{PARALLEL_THRESHOLD}}"] = f"{threshold:,}"
    placeholders["{{PARALLEL_SIDE}}"] = str(round(threshold ** 0.5))
    if BENCHMARK_RESULTS.exists():
        bench = BENCHMARK_RESULTS.read_text(encoding="utf-8")
        json.loads(bench)  # fail the build on a broken file rather than ship a broken page
    else:
        print("No benchmarks/results.json; the landing page's benchmark charts will be hidden.")
        bench = "null"
    placeholders["{{BENCHMARKS_JSON}}"] = bench.replace("</", "<\\/")
    print(f"Examples: {sum(s['rendered'] for s in payload)} of {len(payload)} scenes have images")

    pages = [
        ("landing.html", "index.html"),
        ("examples.html", "examples.html"),
        ("datasets.html", "datasets.html"),
    ]
    for template, output in pages:
        html = (TEMPLATE_DIR / template).read_text(encoding="utf-8")
        for key, value in placeholders.items():
            html = html.replace(key, value)
        (OUTPUT_DIR / output).write_text(html, encoding="utf-8")

    # -- optional: Rust API docs, into docs/site/rust/ --
    if args.rust:
        build_rust_docs()
        print(f"Rust docs built at {RUST_OUTPUT_DIR / RUST_CRATE}")

    print(f"Docs built at {OUTPUT_DIR}")
    print(f"Open: file://{(OUTPUT_DIR / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
