"""pyproject.toml declares the dependencies; requirements*.txt pin them.

`pip install -e .` must install a working package, and the pinned lock
files must stay consistent with the ranges declared in pyproject.toml.
"""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _pins(filename: str) -> dict[str, str]:
    pins = {}
    for line in (ROOT / filename).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):  # -r / --extra-index-url
            continue
        name, version = line.split("==")
        pins[canonicalize_name(name)] = version
    return pins


def _check(declared: list[str], pins: dict[str, str]) -> None:
    reqs = {canonicalize_name(Requirement(r).name): Requirement(r) for r in declared}
    assert set(reqs) <= set(pins), f"not pinned: {sorted(set(reqs) - set(pins))}"
    for name, req in reqs.items():
        assert req.specifier.contains(pins[name], prereleases=True), (
            f"{name}=={pins[name]} does not satisfy {req}"
        )


def test_runtime_dependencies_are_declared_and_pinned():
    project = _pyproject()["project"]
    assert project.get("dependencies"), "pyproject.toml declares no dependencies"
    _check(project["dependencies"], _pins("requirements.txt"))


def test_pytest_is_a_dev_dependency_not_a_runtime_one():
    project = _pyproject()["project"]
    runtime = {canonicalize_name(Requirement(r).name) for r in project["dependencies"]}
    assert "pytest" not in runtime
    _check(project["optional-dependencies"]["dev"], _pins("requirements-dev.txt"))
    dev_file = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in dev_file


def test_lock_is_closed_under_dependencies():
    """requirements.txt is a full lock: every dependency of a pinned package
    (as installed here) is pinned too."""
    from importlib.metadata import PackageNotFoundError, distribution

    pins = _pins("requirements.txt")
    missing = set()
    for name in pins:
        try:
            requires = distribution(name).requires or []
        except PackageNotFoundError:
            continue
        for spec in requires:
            req = Requirement(spec)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                if canonicalize_name(req.name) not in pins:
                    missing.add(f"{name} -> {req.name}")
    assert not missing, sorted(missing)


def test_ci_model_cache_key_names_the_pinned_revision():
    from rag_kb.config import DEFAULT_MODEL_REVISION

    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert f"MiniLM-L12-v2-{DEFAULT_MODEL_REVISION}" in workflow
