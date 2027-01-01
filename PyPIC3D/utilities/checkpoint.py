"""Graceful single-process cancellation and restart from NPZ checkpoints."""

from hashlib import sha256
from importlib import metadata
import json
import math
import mmap
import os
from pathlib import Path
import signal
from tempfile import NamedTemporaryFile
import threading
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

from PyPIC3D import initialization
from PyPIC3D.boundary_conditions.ghost_cells import make_field_mesh
from PyPIC3D.diagnostics.gr_work_energy_theorem import EnergySample, WorkEnergyTracker
from PyPIC3D.particles.particle_class import SpeciesConfig, TiledParticles
from PyPIC3D.relativity.core import Metric, YeeMetric
from PyPIC3D.utilities.parameters import DynamicParameters, GridParameters, StaticParameters
from PyPIC3D.utilities.toml_helpers import update_parameters_from_toml


class CheckpointSteps:
    """Yield complete timesteps independently of tqdm's display refresh rate."""

    def __init__(self, start, stop, *, enabled=True):
        self.next_step = start
        self.stop = stop
        self.enabled = enabled
        self.signum = None
        self.cancelled = False
        self.previous = {}

    def request(self, signum, frame):
        if self.signum is None:
            self.signum = signum
        else:
            # A second interrupt forces termination, even if the signal changed.
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)

    def __enter__(self):
        if self.enabled and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                self.previous[sig] = signal.signal(sig, self.request)
        return self

    def __exit__(self, *exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)

    def __iter__(self):
        while self.next_step < self.stop and self.signum is None:
            yield self.next_step
            # Diagnostics precede the update. Advance only after the whole
            # body returns, including overflow checks and the GR baseline.
            self.next_step += 1

        # Also catch a request during the last update. The diagnostic-only
        # GR endpoint breaks out of the loop and cannot be replayed.
        self.cancelled = self.signum is not None


def checkpoint_path(config, *, restart):
    """Apply the same output directory precedence as fresh initialization."""
    plotting, static, dynamic = initialization.default_parameters()
    update_parameters_from_toml(config or {}, static, dynamic, plotting)
    path = Path(static["output_dir"]) / "checkpoint.npz"
    if not restart and path.exists():
        raise FileExistsError(f"Checkpoint already exists at {path}. "
                              "Use --restart or choose another output directory.")
    return path


def _diagnostic_files(directory):
    """Detect appended, replaced, missing or newly created diagnostic series."""
    files = {}
    for path in directory.iterdir():
        if path.name in ("fields.h5", "particles.h5") or path.suffix == ".txt":
            stat = path.stat()
            files[path.name] = [stat.st_size, stat.st_mtime_ns]
    return files


def _versions(solver):
    packages = ["PyPIC3D", "jax", "jaxlib", "numpy"]
    if solver == "dynamic_metric":
        packages.append("JAX_BSSN")
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def _record_types(solver):
    # Only construct known simulation records. The two BSSNParameters types
    # carry different data and need distinct names in the archive.
    records = {cls.__name__: cls for cls in (
        StaticParameters, DynamicParameters, GridParameters, TiledParticles, SpeciesConfig,
        Metric, YeeMetric, EnergySample, WorkEnergyTracker,
    )}
    if solver == "dynamic_metric":
        from PyPIC3D.relativity.bssn_parameters import BSSNParameters, BSSNEvolutionParameters, BSSNVariables
        records.update(BSSNParameters=BSSNParameters, BSSNEvolutionParameters=BSSNEvolutionParameters,
                       BSSNVariables=BSSNVariables)
    return records


def _encode(value, name, archive, records):
    """Stream each numerical leaf to its own NPY member and return its JSON description."""
    if isinstance(value, (jax.Array, np.ndarray)):
        node = {"__type__": "array", "array": name}
        if isinstance(value, jax.Array):
            if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
                node["key_impl"] = str(jax.random.key_impl(value))
                value = jax.random.key_data(value)
            node["weak_type"] = value.weak_type
            if isinstance(value.sharding, NamedSharding):
                node["spec"] = tuple(value.sharding.spec)
            elif value.committed:
                node["device"] = jax.devices().index(value.device)
            value = jax.device_get(value)

        node.update(shape=value.shape, dtype=str(value.dtype))
        with archive.open(name + ".npy", "w", force_zip64=True) as member:
            np.save(member, value, allow_pickle=False)
        return node

    if isinstance(value, tuple) and hasattr(value, "_fields"):
        if type(value) not in records:
            raise TypeError(f"Unsupported checkpoint record at {name}: {type(value)}")
        fields = {k: _encode(v, f"{name}.{k}", archive, records) for k, v in value._asdict().items()}
        return {"__type__": records[type(value)], **fields}
    if isinstance(value, dict):
        items = {k: _encode(v, f"{name}.{k}", archive, records) for k, v in value.items()}
        return {"__type__": "dict", "items": items} if "__type__" in items else items
    if isinstance(value, (tuple, list)):
        items = [_encode(v, f"{name}.{i}", archive, records) for i, v in enumerate(value)]
        return {"__type__": "tuple", "items": items} if isinstance(value, tuple) else items
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return {"__type__": "float", "value": str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported checkpoint value at {name}: {type(value)}")


def _decode(node, archive, records, mesh):
    """Rebuild the original Python containers and JAX placement without initialization."""
    if isinstance(node, list):
        return [_decode(v, archive, records, mesh) for v in node]
    if not isinstance(node, dict):
        return node

    kind = node.get("__type__")
    if kind is None or kind == "dict":
        items = node if kind is None else node["items"]
        return {k: _decode(v, archive, records, mesh) for k, v in items.items()}
    if kind == "tuple":
        return tuple(_decode(v, archive, records, mesh) for v in node["items"])
    if kind == "float":
        return float(node["value"])
    if kind in records:
        record = records[kind]
        if set(node) != {"__type__", *record._fields}:
            raise ValueError(f"Incompatible fields for checkpoint record {kind}")
        return record(**{k: _decode(node[k], archive, records, mesh) for k in record._fields})
    if kind != "array":
        raise ValueError(f"Unknown checkpoint record {kind}")

    value = archive[node["array"]]
    # NPY stores JAX bfloat16 as two raw bytes per element.
    if value.dtype == "V2" and node["dtype"] == "bfloat16":
        value = value.view(jnp.bfloat16)
    if value.shape != tuple(node["shape"]) or str(value.dtype) != node["dtype"]:
        raise ValueError(f"Checkpoint shape or dtype mismatch for {node['array']}")
    if "weak_type" not in node:
        return value

    # A replicated P() array and an uncommitted scalar are distinct to jit.
    device = None
    if "spec" in node:
        spec = PartitionSpec(*(tuple(x) if isinstance(x, list) else x for x in node["spec"]))
        device = NamedSharding(mesh, spec)
    elif "device" in node:
        device = jax.devices()[node["device"]]

    if node["weak_type"]:
        # NumPy drops weak typing. A Python scalar seeds a weak JAX array.
        if value.ndim == 0:
            value = value.item()
        else:
            value = jnp.full(value.shape, value.dtype.type(0).item()).at[...].set(value)
    value = jax.device_put(value, device)
    if "key_impl" in node:
        value = jax.random.wrap_key_data(value, impl=node["key_impl"])
    return value


def save_checkpoint(path, config, next_step, initial_energy, state, elapsed):
    """Atomically save the driver return tuple before diagnostics for next_step."""
    static, dynamic, plotting, plasma, particles, fields, species = state
    print(f"Cancellation requested. Saving checkpoint at step {next_step}/{static.Nt}...", flush=True)
    plotting = {k: v for k, v in plotting.items() if k != "field_map"}
    state = dict(static=static._replace(field_mesh=None), dynamic=dynamic, plotting=plotting,
                 plasma=plasma, particles=particles, fields=fields, species=species,
                 initial_energy=initial_energy)
    records = {cls: name for name, cls in _record_types(static.solver).items()}
    header = dict(
        versions=_versions(static.solver), solver=static.solver,
        next_step=next_step, elapsed=elapsed, mesh_shape=static.field_mesh.devices.shape,
        x64=jax.config.x64_enabled, diagnostics=_diagnostic_files(path.parent / "data"),
    )
    temporary = NamedTemporaryFile(dir=path.parent, prefix="checkpoint.", delete=False)
    try:
        with temporary:
            with ZipFile(temporary, "w") as archive:
                header["config"] = _encode(config, "config", archive, records)
                header["state"] = {k: _encode(v, k, archive, records) for k, v in state.items()}
                archive.writestr("header.json", json.dumps(header, allow_nan=False, indent=2))
            temporary.flush()
            # Include array bytes in the checksum without copying the whole file.
            with mmap.mmap(temporary.fileno(), 0, access=mmap.ACCESS_READ) as data:
                temporary.write(sha256(data).digest())
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    print(f"Checkpoint saved to {path}", flush=True)


def load_checkpoint(path, config):
    """Restore the initialization tuple, next step, energy baseline and elapsed seconds."""
    if not path.is_file():
        raise FileNotFoundError(f"No restart checkpoint found at {path}")
    try:
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            size = sha256().digest_size
            with memoryview(data)[:-size] as payload:
                if sha256(payload).digest() != data[-size:]:
                    raise ValueError("checkpoint checksum mismatch")
            with np.load(stream, allow_pickle=False) as archive:
                header = json.loads(archive["header.json"])
                if header["x64"] != jax.config.x64_enabled:
                    raise ValueError("JAX precision differs from the original run")
                if header["diagnostics"] != _diagnostic_files(path.parent / "data"):
                    raise ValueError("stale checkpoint: diagnostic files have changed")

                solver = header["solver"]
                records = _record_types(solver)
                mesh = make_field_mesh(header["mesh_shape"])
                if _decode(header["config"], archive, records, mesh) != config:
                    raise ValueError("configuration differs from the original run")
                state = {k: _decode(v, archive, records, mesh) for k, v in header["state"].items()}

        next_step = header["next_step"]
        static = state["static"]._replace(field_mesh=mesh)
        if (static.solver != solver or not 0 <= next_step <= static.Nt
                or Path(static.output_dir).resolve() != path.parent.resolve()):
            raise ValueError("invalid checkpoint solver, timestep or output directory")
        if static.solver == "dynamic_metric":
            from PyPIC3D.solvers.GR_yee.time_loop_dynamical_relativity import time_loop_dynamical_relativity
            loop = time_loop_dynamical_relativity
        else:
            loop = {
                "electrodynamic_yee": initialization.time_loop_electrodynamic,
                "electrostatic": initialization.time_loop_electrostatic,
                "static_metric": initialization.time_loop_static_metric,
                "dark_matter_yee": initialization.time_loop_dark_photon,
            }[static.solver]
        runtime = (loop, state["particles"], state["fields"], static, state["dynamic"],
                   state["plotting"], state["plasma"], state["species"])
        print(f"Resuming simulation at step {next_step}/{static.Nt}")
        return runtime, next_step, state["initial_energy"], header["elapsed"]
    except Exception as error:
        raise ValueError(f"Cannot restart from checkpoint {path}: {error}") from error
