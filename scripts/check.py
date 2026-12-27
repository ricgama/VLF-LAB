"""Repository consistency checks for VLF-LAB.

Usage::

    uv run python scripts/check.py              # fast, offline checks
    uv run python scripts/check.py --execute    # also run every notebook (in memory)
    uv run python scripts/check.py --online     # also verify DOIs and URLs
    uv run python scripts/check.py --stamp wiki/03-telecommunications/page-pt.md

English is the primary language, Portuguese the secondary one. ``page.md`` pairs
with ``page-pt.md`` and ``notebooks/en/LabNN`` pairs with ``notebooks/pt/LabNN``.

The exit code is 1 if there is any error. Warnings do not change it.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import unquote

import nbformat
import yaml

ROOT = Path(__file__).resolve().parent.parent

# Figure palettes are part of the project identity. Change these values only when
# the maintainer asks for a new palette.
PALETTES = {
    "colormap_vlf_standard": "baaeaf67d204",
    "colormap_vlf_high_res": "0ed540cded20",
}
ALLOWED_CMAPS = {"YlGnBu_r"}

MEDIA_SUFFIXES = (".wav", ".flac", ".png", ".jpg", ".jpeg", ".svg")
MAX_MB_WARN, MAX_MB_ERROR = 50, 100
RESERVED = {"index.md", "log.md"}

LINK_RE = re.compile(r"(!?)\[[^\]]*\]\(\s*((?:[^()]|\([^()]*\))+?)\s*\)")
FOOTNOTE_RE = re.compile(r"\[\^([^\]]+)\](:?)")
HEADING_RE = re.compile(r"^(#{1,6})\s", re.M)
FIGURE_LANGUAGE_RE = re.compile(r"_(en|pt)(?=\.[a-z0-9]+$)")
CHECKBOX_RE = re.compile(r"^\s*- \[([ xX])\]", re.M)
FENCE_RE = re.compile(r"^(```|~~~).*?^\1[ \t]*$", re.M | re.S)


class Report:
    """Collects and prints problems."""

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, path: Path, message: str) -> None:
        self.errors.append(f"{_rel(path)}: {message}")

    def warn(self, path: Path, message: str) -> None:
        self.warnings.append(f"{_rel(path)}: {message}")

    def show(self) -> int:
        for label, items in (("WARNING", self.warnings), ("ERROR", self.errors)):
            for item in items:
                print(f"{label}  {item}")
        print(f"\n{len(self.errors)} error(s), {len(self.warnings)} warning(s)")
        return 1 if self.errors else 0


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def split_frontmatter(text: str) -> tuple[str | None, str]:
    """Split a Markdown document into (frontmatter source, body)."""
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not match:
        return None, text
    return match.group(1), text[match.end() :]


def body_hash(text: str) -> str:
    """Short hash of a Markdown body, used to detect outdated translations."""
    body = split_frontmatter(text)[1].strip()
    return hashlib.sha256(body.encode()).hexdigest()[:12]


def prose(body: str) -> str:
    """Body without fenced and inline code."""
    return re.sub(r"`[^`\n]*`", "", FENCE_RE.sub("", body))


def heading_levels(body: str) -> list[int]:
    return [len(h) for h in HEADING_RE.findall(FENCE_RE.sub("", body))]


# --- notebooks ----------------------------------------------------------------


def load_notebook(path: Path, report: Report):
    try:
        notebook = nbformat.reads(path.read_text(encoding="utf-8"), as_version=4)
        nbformat.validate(notebook)
    except Exception as exc:  # any parse or schema failure means a broken file
        report.error(path, f"not a valid notebook: {str(exc).splitlines()[0][:120]}")
        return None
    return notebook


def code_tree(source: str) -> ast.AST | None:
    lines = [ln for ln in source.splitlines() if not ln.lstrip().startswith(("%", "!"))]
    try:
        return ast.parse("\n".join(lines))
    except SyntaxError:
        return None


def check_notebook(path: Path, notebook, report: Report) -> None:
    kernel = notebook.metadata.get("kernelspec", {}).get("name")
    if kernel != "python3":
        report.error(path, f"kernelspec is {kernel!r}, expected 'python3'")

    references: set[str] = set()
    for number, cell in enumerate(notebook.cells, 1):
        if cell.cell_type == "markdown":
            references.update(t for _, t in LINK_RE.findall(cell.source))
            references.update(re.findall(r'<img[^>]+src="([^"]+)"', cell.source))
            continue
        if cell.cell_type != "code":
            continue
        tree = code_tree(cell.source)
        if tree is None:
            report.error(path, f"cell {number}: Python syntax error")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "media/" in node.value and node.value.lower().endswith(MEDIA_SUFFIXES):
                    references.add(node.value)
            if isinstance(node, ast.keyword) and node.arg == "cmap":
                value = node.value
                if isinstance(value, ast.Constant) and value.value not in ALLOWED_CMAPS:
                    report.error(
                        path, f"cell {number}: cmap {value.value!r} is not a project palette"
                    )

    for target in sorted(references):
        if re.match(r"[a-z]+:|#", target):
            continue
        if not (path.parent / unquote(target.split("#")[0])).exists():
            report.error(path, f"missing file: {target}")


def check_notebooks(report: Report) -> list[Path]:
    base = ROOT / "labs" / "notebooks"
    labs: dict[str, dict[str, tuple[Path, object]]] = {}
    paths = sorted(base.glob("*/*.ipynb"))
    for path in paths:
        notebook = load_notebook(path, report)
        if notebook is None:
            continue
        check_notebook(path, notebook, report)
        labs.setdefault(path.name.split()[0], {})[path.parent.name] = (path, notebook)

    for lab, versions in sorted(labs.items()):
        if set(versions) != {"en", "pt"}:
            if len(list(base.glob(f"*/{lab} *.ipynb"))) != 2:
                report.error(base, f"{lab} does not exist in both en and pt")
            continue
        (en_path, en), (pt_path, pt) = versions["en"], versions["pt"]
        shapes = []
        for notebook in (en, pt):
            kinds = "".join(c.cell_type[0] for c in notebook.cells)
            markdown = "\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
            shapes.append((kinds, heading_levels(markdown)))
        if shapes[0][0] != shapes[1][0]:
            left, right = shapes[0][0], shapes[1][0]
            first = next(
                (n for n, (a, b) in enumerate(zip(left, right, strict=False), 1) if a != b),
                min(len(left), len(right)) + 1,
            )
            report.error(
                pt_path,
                f"cells differ from {en_path.name} from cell {first} on "
                f"(en has {len(left)}, pt has {len(right)})",
            )
        elif shapes[0][1] != shapes[1][1]:
            report.error(pt_path, f"heading structure differs from {en_path.name}")
    return paths


def execute_notebooks(paths: list[Path], report: Report) -> None:
    from nbclient import NotebookClient

    for path in paths:
        notebook = load_notebook(path, Report())
        if notebook is None:
            continue
        print(f"running {_rel(path)} ...", flush=True)
        client = NotebookClient(
            notebook,
            timeout=300,
            allow_errors=True,
            kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
        )
        # Do not simulate the output area of the sliders: nbclient stops there until the
        # timeout when the output is large (a sound), and it hides the errors of the slider
        # functions. Without it, their output and errors stay in the cell.
        client.comm_open_handlers.clear()
        try:
            client.execute()
        except Exception as exc:
            report.error(path, f"execution aborted: {type(exc).__name__}: {exc}"[:200])
            continue
        failures = [
            (number, out["ename"], out["evalue"])
            for number, cell in enumerate(notebook.cells, 1)
            if cell.cell_type == "code"
            for out in cell.get("outputs", [])
            if out["output_type"] == "error"
        ]
        if failures:
            number, name, value = failures[0]
            report.error(
                path,
                f"{len(failures)} cell(s) fail; first is cell {number}: {name}: {value}"[:220],
            )


def check_palettes(report: Report) -> None:
    path = ROOT / "labs" / "utils.py"
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name in PALETTES:
            for item in ast.walk(node):
                if isinstance(item, ast.Assign) and getattr(item.targets[0], "id", "") == "cdict":
                    cdict = json.dumps(ast.literal_eval(item.value), sort_keys=True)
                    found[node.name] = hashlib.sha256(cdict.encode()).hexdigest()[:12]
    for name, expected in PALETTES.items():
        if found.get(name) != expected:
            report.error(path, f"palette {name} changed or was removed")


# --- wiki (OKF v0.3) ----------------------------------------------------------


def check_page(path: Path, wiki: Path, report: Report) -> dict | None:
    """Check one Markdown file and return its frontmatter, if any."""
    text = path.read_text(encoding="utf-8")
    source, body = split_frontmatter(text)
    meta = None
    if source is not None:
        try:
            meta = yaml.safe_load(source)
        except yaml.YAMLError as exc:
            report.error(path, f"frontmatter does not parse: {str(exc).splitlines()[0]}")
            return None
        if not isinstance(meta, dict):
            report.error(path, "frontmatter is not a mapping")
            return None

    name = path.name.replace("-pt.md", ".md")
    if name == "log.md" and meta is not None:
        report.error(path, "OKF: log.md must not have frontmatter")
    elif name == "index.md" and meta is not None and path.parent != wiki:
        report.error(path, "OKF: a subdirectory index.md must not have frontmatter")
    elif name not in RESERVED:
        if not meta or not meta.get("type"):
            report.error(path, "OKF: concept needs frontmatter with a non-empty 'type'")

    check_links(path, wiki, body, report)

    if meta and name not in RESERVED:
        sources = meta.get("sources") or []
        ids = {s.get("id") for s in sources if isinstance(s, dict)}
        for entry in sources:
            if not (isinstance(entry, dict) and entry.get("resource")):
                report.error(path, "OKF: every source needs 'resource'")
        marks = FOOTNOTE_RE.findall(prose(body))
        defined = {label for label, colon in marks if colon}
        used = {label for label, colon in marks if not colon}
        for label in sorted(used - ids):
            report.error(path, f"footnote [^{label}] has no matching sources[].id")
        for label in sorted(used - defined):
            report.warn(path, f"footnote [^{label}] has no definition (breaks in the PDF)")

        generated = (meta.get("generated") or {}).get("at")
        verified = meta.get("verified") or []
        verified = [verified] if isinstance(verified, dict) else verified
        if any(v.get("at") == generated for v in verified if generated):
            report.warn(path, "'verified' has the same time as 'generated': not a real review")

    if re.search(r"</?(div|span|img|br|table|details|a)\b", prose(body), re.I):
        report.warn(path, "raw HTML does not carry over to the PDF book")
    return meta


def check_links(path: Path, root: Path, body: str, report: Report) -> None:
    for image, target in LINK_RE.findall(prose(body)):
        if re.match(r"[a-z]+:|#", target):
            continue
        if " " in target:
            report.error(path, f"OKF: encode spaces as %20 in link: {target}")
            continue
        clean = unquote(target.split("#")[0])
        resolved = root / clean.lstrip("/") if clean.startswith("/") else path.parent / clean
        if not resolved.exists():
            (report.error if image else report.warn)(path, f"broken link: {target}")


def check_translation(en: Path, pt: Path, report: Report) -> None:
    texts = [p.read_text(encoding="utf-8") for p in (en, pt)]
    metas_and_bodies = [split_frontmatter(t) for t in texts]
    bodies = [body for _, body in metas_and_bodies]
    if heading_levels(bodies[0]) != heading_levels(bodies[1]):
        report.error(pt, f"heading structure differs from {en.name}")
    for label, pattern in (("footnotes", FOOTNOTE_RE), ("table rows", re.compile(r"^\|", re.M))):
        left, right = (sorted(map(str, pattern.findall(prose(b)))) for b in bodies)
        if left != right:
            report.error(pt, f"{label} differ from {en.name}")
    # Figures with text have one file per language: name_en.svg and name_pt.svg
    images = [
        sorted(FIGURE_LANGUAGE_RE.sub("", t) for bang, t in LINK_RE.findall(b) if bang)
        for b in bodies
    ]
    if images[0] != images[1]:
        report.error(pt, f"figures differ from {en.name}")

    if metas_and_bodies[1][0] is None:
        return
    meta = yaml.safe_load(metas_and_bodies[1][0]) or {}
    if not meta.get("x-translation-of"):
        report.error(pt, "missing 'x-translation-of'")
    stamp = meta.get("x-source-hash")
    if not stamp:
        report.warn(pt, "no 'x-source-hash': review the translation, then use --stamp")
    elif stamp != body_hash(texts[0]):
        report.error(pt, f"outdated: {en.name} changed after this translation")


def check_wiki(report: Report) -> None:
    wiki = ROOT / "wiki"
    if not wiki.exists():
        return
    pages = sorted(wiki.rglob("*.md"))
    for path in pages:
        if path.name != "AGENTS.md":
            check_page(path, wiki, report)

    for path in pages:
        if path.name == "AGENTS.md":
            continue
        if path.name.endswith("-pt.md"):
            if not path.with_name(path.name[:-6] + ".md").exists():
                report.error(path, "Portuguese page without an English source")
            continue
        pt = path.with_name(path.stem + "-pt.md")
        if pt.exists():
            check_translation(path, pt, report)
        elif path.name != "log.md":
            report.error(path, f"no Portuguese version ({pt.name})")
        index = path.parent / "index.md"
        if path.name not in RESERVED and index.exists():
            if f"({path.name})" not in index.read_text(encoding="utf-8"):
                report.warn(path, "not listed in index.md (would be missing from the book)")


def check_docs(report: Report) -> None:
    for path in sorted([ROOT / "README.md", *(ROOT / "docs").glob("*.md")]):
        body = path.read_text(encoding="utf-8")
        check_links(path, ROOT, body, report)
        pt = path.with_name(path.stem + "-pt.md")
        if not pt.exists():
            continue
        other = pt.read_text(encoding="utf-8")
        if CHECKBOX_RE.findall(body) != CHECKBOX_RE.findall(other):
            report.error(pt, f"checklist state differs from {path.name}")
        if heading_levels(body) != heading_levels(other):
            report.error(pt, f"heading structure differs from {path.name}")


def check_media_names(report: Report) -> None:
    for path in sorted((ROOT / "labs" / "media").rglob("*")):
        if path.is_file() and not re.fullmatch(
            r"README(-pt)?\.md|[a-z0-9_]+\.[a-z0-9]+", path.name
        ):
            report.error(path, "media names use lower case, digits and '_' only")


def check_sizes(report: Report) -> None:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    for name in filter(None, result.stdout.split("\0")):
        path = ROOT / name
        if not path.is_file():
            continue
        size = path.stat().st_size / 1_000_000
        if size > MAX_MB_ERROR:
            report.error(path, f"{size:.0f} MB: GitHub rejects files over {MAX_MB_ERROR} MB")
        elif size > MAX_MB_WARN:
            report.warn(path, f"{size:.0f} MB: large file for a git repository")


# --- online -------------------------------------------------------------------


def fetch(url: str) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": "link-checker/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, response.read(200_000)
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return 0, b""


def title_overlap(cited: str, real: str) -> float:
    """Share of the cited title's long words found in the registered title."""
    words = [set(re.findall(r"\w{4,}", t.lower())) for t in (cited, real)]
    return len(words[0] & words[1]) / len(words[0]) if words[0] else 1.0


def check_doi(doi: str, cited_title: str, path: Path, report: Report) -> None:
    status, data = fetch(f"https://doi.org/api/handles/{doi}")
    if status == 0:
        report.warn(path, f"could not check DOI {doi}")
        return
    if status == 404 or json.loads(data or b"{}").get("responseCode") != 1:
        report.error(path, f"DOI does not exist: {doi}")
        return
    status, data = fetch(f"https://api.crossref.org/works/{doi}")
    if status == 200 and cited_title:
        try:
            real = json.loads(data)["message"]["title"][0]
        except (ValueError, KeyError, IndexError):
            return
        if title_overlap(cited_title, real) < 0.5:
            report.error(path, f"DOI {doi} is '{real[:60]}', cited as '{cited_title[:60]}'")


# an image in Markdown, ![alt](url), or in HTML, <img src="url">, as in the notebook JSON
IMAGE_URL_RE = re.compile(r'!\[[^\]]*\]\((https?://[^)\s]+)\)|<img[^>]+src=\\?"(https?://[^"\\]+)')


def trim_url(url: str) -> str:
    """Remove the punctuation of the sentence around an address, as in ``(see [x](url)).``."""
    while url[-1] in ".,;:*" or (url[-1] == ")" and url.count("(") < url.count(")")):
        url = url[:-1]
    return url


def check_online(report: Report) -> None:
    found: dict[str, tuple[Path, str]] = {}
    images: set[str] = set()
    files = [*ROOT.glob("wiki/**/*.md"), *ROOT.glob("docs/*.md"), ROOT / "README.md"]
    files += ROOT.glob("labs/notebooks/*/*.ipynb")
    for path in files:
        text = path.read_text(encoding="utf-8")
        titles = {}
        source = split_frontmatter(text)[0]
        if source:
            try:
                for entry in (yaml.safe_load(source) or {}).get("sources") or []:
                    titles[entry.get("resource")] = entry.get("title", "")
            except (yaml.YAMLError, AttributeError):
                pass
        images.update(url for pair in IMAGE_URL_RE.findall(text) for url in pair if url)
        for url in re.findall(r"https?://[^\s\"'<>\]`\\]+", text):
            url = trim_url(url)
            if url not in found or titles.get(url):
                found[url] = (path, titles.get(url, ""))

    for url, (path, title) in sorted(found.items()):
        if "doi.org/" in url:
            check_doi(url.split("doi.org/")[1], title, path, report)
            continue
        status = fetch(url)[0]
        if status in (404, 410):
            report.error(path, f"dead link ({status}): {url}")
        elif url in images and status == 400:  # e.g. a thumbnail size Wikimedia no longer serves
            report.error(path, f"image does not load ({status}): {url}")
        elif status != 200:
            report.warn(path, f"could not check ({status}): {url}")


# --- command line -------------------------------------------------------------


def stamp(pt: Path) -> None:
    """Record that a translation matches the current English source."""
    en = pt.with_name(pt.name.replace("-pt.md", ".md"))
    if not pt.name.endswith("-pt.md") or not en.exists():
        sys.exit("--stamp needs a '-pt.md' file that has an English source")
    text = pt.read_text(encoding="utf-8")
    source = split_frontmatter(text)[0]
    if source is None:
        sys.exit(f"{pt} has no frontmatter")
    line = f'x-source-hash: "{body_hash(en.read_text(encoding="utf-8"))}"'
    if re.search(r"^x-source-hash:.*$", source, re.M):
        updated = re.sub(r"^x-source-hash:.*$", line, source, flags=re.M)
    else:
        updated = f"{source}\n{line}"
    pt.write_text(text.replace(source, updated, 1), encoding="utf-8")
    print(f"stamped {pt}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--execute", action="store_true", help="run every notebook")
    parser.add_argument("--online", action="store_true", help="verify DOIs and URLs")
    parser.add_argument("--stamp", type=Path, nargs="+", help="mark translations as up to date")
    args = parser.parse_args()

    if args.stamp:
        for path in args.stamp:
            stamp(path.resolve())
        return 0

    report = Report()
    notebooks = check_notebooks(report)
    check_palettes(report)
    check_wiki(report)
    check_docs(report)
    check_media_names(report)
    check_sizes(report)
    if args.execute:
        execute_notebooks(notebooks, report)
    if args.online:
        check_online(report)
    return report.show()


if __name__ == "__main__":
    sys.exit(main())
