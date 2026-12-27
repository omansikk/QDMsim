"""Provenance for derived maps: what made this array, with which settings.

Every derived map (a stitched field, a current reconstruction, a z-map) can
be produced through ``run``, which returns the result together with a
record of:

* the function (module.qualname) and the package version,
* the git commit of the source tree, and whether it had uncommitted changes,
* every argument: scalars as values, arrays as sha256/shape/dtype,
  dataclasses (``Problem``, ``Layout``, ...) field by field,
* scalars the method chose itself (e.g. the Fourier cutoff, the GCV lambda),
* the library versions and a UTC timestamp.

``DerivedMap.save`` writes the array and its record into one ``.npz``, so the
two cannot be separated. ``replay`` re-runs a record against the same inputs
and checks that it reproduces the stored result.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import importlib
import inspect
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent


def array_digest(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    return {"sha256": hashlib.sha256(a.tobytes()).hexdigest()[:16], "shape": list(a.shape),
            "dtype": str(a.dtype)}


def describe(x):
    """JSON-able description of an argument."""
    if isinstance(x, np.ndarray):
        return {"array": array_digest(x)}

    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {"type": type(x).__name__, **{f.name: describe(getattr(x, f.name)) for f in dataclasses.fields(x)}}

    if isinstance(x, (np.floating, np.integer)):
        return x.item()

    if isinstance(x, (str, int, float, bool)) or x is None:
        return x

    if isinstance(x, (list, tuple)):
        return [describe(v) for v in x]

    if isinstance(x, dict):
        return {str(k): describe(v) for k, v in x.items()}

    if callable(x):
        return f"{getattr(x, '__module__', '?')}.{getattr(x, '__qualname__', repr(x))}"

    return repr(x)


def git_state() -> dict:
    try:
        root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=_PKG_DIR,
                              capture_output=True, text=True, timeout=5).stdout.strip()
        if not root:
            return {"commit": None}

        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, timeout=5).stdout.strip()

        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=root,
                               capture_output=True, text=True, timeout=5).stdout.strip() != ""
        return {"commit": commit or None, "dirty": dirty}

    except (OSError, subprocess.SubprocessError):
        return {"commit": None}


def environment() -> dict:
    import scipy
    from . import __version__
    return {"qdmsim": __version__, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, **git_state()}


def run(fn, *args, **kwargs):
    """Call ``fn`` and return (result, record)."""
    sig = inspect.signature(fn)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    result = fn(*args, **kwargs)
    chosen = {}
    if isinstance(result, tuple):
        for i, r in enumerate(result[1:], start=1):
            if not isinstance(r, np.ndarray) or r.size <= 4:
                chosen[f"return[{i}]"] = describe(np.asarray(r).tolist() if isinstance(r, np.ndarray) else r)

    record = {
        "method": f"{fn.__module__}.{fn.__qualname__}",
        "params": {k: describe(v) for k, v in bound.arguments.items()},
        "chosen": chosen,
        "env": environment(),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }

    main = result[0] if isinstance(result, tuple) else result
    if isinstance(main, np.ndarray):
        record["output"] = array_digest(main)

    return result, record


@dataclasses.dataclass
class DerivedMap:
    data: np.ndarray
    record: dict

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, data=self.data, record=np.array(json.dumps(self.record)))

        return path if path.suffix == ".npz" else path.with_suffix(path.suffix + ".npz")

    @classmethod
    def load(cls, path) -> "DerivedMap":
        with np.load(path, allow_pickle=False) as f:
            return cls(f["data"], json.loads(str(f["record"])))


def resolve(method: str):
    mod, _, name = method.rpartition(".")
    obj = importlib.import_module(mod)
    for part in name.split("."):
        obj = getattr(obj, part)

    return obj


def replay(record: dict, *args, **overrides):
    """Re-run a record's method on the given inputs, using its recorded scalar settings.

    Array and dataclass inputs cannot be rebuilt from hashes, so pass them
    positionally (or by name in ``overrides``). Their digests are checked
    against the record. Returns (result, matches) where ``matches`` says
    whether the main output's digest equals the recorded one.
    """
    fn = resolve(record["method"])
    sig = inspect.signature(fn)
    names = list(sig.parameters)
    kwargs = {}
    for i, a in enumerate(args):
        kwargs[names[i]] = a

    kwargs.update(overrides)
    for k, v in record["params"].items():
        if k in kwargs:
            if describe(kwargs[k]) != v:
                raise ValueError(f"input {k!r} does not match the record")

            continue

        if isinstance(v, (dict, list)) and not (isinstance(v, list) and all(
                isinstance(e, (int, float, str, bool)) or e is None for e in v)):
            raise ValueError(f"input {k!r} must be supplied (recorded as {str(v)[:60]})")

        kwargs[k] = v
    result = fn(**kwargs)
    main = result[0] if isinstance(result, tuple) else result

    return result, array_digest(main) == record.get("output")
