"""Graceful single-process cancellation and restart from trusted checkpoints."""

from hashlib import sha256
import mmap
import os
from pathlib import Path
import pickle
import signal
from tempfile import NamedTemporaryFile
import threading

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from PyPIC3D import initialization
from PyPIC3D.boundary_conditions.ghost_cells import make_field_mesh
from PyPIC3D.utilities.toml_helpers import update_parameters_from_toml


CHECKPOINT_VERSION = 1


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
    path = Path(static["output_dir"]) / "checkpoint.pkl"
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
            files[path.name] = (stat.st_size, stat.st_mtime_ns)
    return files


def save_checkpoint(path, config, next_step, initial_energy, state, elapsed):
    """Atomically save the driver return tuple before diagnostics for next_step."""
    static, dynamic, plotting, plasma, particles, fields, species = state
    print(f"Cancellation requested. Saving checkpoint at step {next_step}/{static.Nt}...", flush=True)
    mesh = static.field_mesh
    plotting = {k: v for k, v in plotting.items() if k != "field_map"}
    state = (static._replace(field_mesh=None), dynamic, plotting, plasma, particles, fields, species)

    # Replicated P() arrays and uncommitted single-device scalars must stay
    # distinct when the state is passed back to a multi-device jit.
    leaves, tree = jax.tree.flatten((initial_energy, state))
    placement = {}
    for i, value in enumerate(leaves):
        if not isinstance(value, jax.Array):
            continue
        key_impl = None
        if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
            key_impl = str(jax.random.key_impl(value))
            value = jax.random.key_data(value)
        spec = device = None
        if isinstance(value.sharding, NamedSharding):
            spec = tuple(value.sharding.spec)
        elif value.committed:
            device = jax.devices().index(value.device)
        placement[i] = (spec, device, value.weak_type, key_impl)
        leaves[i] = jax.device_get(value)

    checkpoint = dict(
        version=CHECKPOINT_VERSION, config=config, next_step=next_step, elapsed=elapsed,
        mesh_shape=mesh.devices.shape, x64=jax.config.x64_enabled,
        placement=placement, state=tree.unflatten(leaves),
        diagnostics=_diagnostic_files(path.parent / "data"),
    )
    temporary = NamedTemporaryFile(dir=path.parent, prefix="checkpoint.", delete=False)
    try:
        with temporary:
            pickle.dump(checkpoint, temporary, protocol=pickle.HIGHEST_PROTOCOL)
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
            checkpoint = pickle.load(stream)

        if checkpoint["version"] != CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version")
        if checkpoint["config"] != config:
            raise ValueError("configuration differs from the original run")
        if checkpoint["x64"] != jax.config.x64_enabled:
            raise ValueError("JAX precision differs from the original run")
        if checkpoint["diagnostics"] != _diagnostic_files(path.parent / "data"):
            raise ValueError("stale checkpoint: diagnostic files have changed")

        next_step = checkpoint["next_step"]
        static = checkpoint["state"][1][0]
        if not 0 <= next_step <= static.Nt or Path(static.output_dir).resolve() != path.parent.resolve():
            raise ValueError("invalid checkpoint timestep or output directory")
        mesh = make_field_mesh(checkpoint["mesh_shape"])
        leaves, tree = jax.tree.flatten(checkpoint["state"])
        for i, (spec, device, weak, key_impl) in checkpoint["placement"].items():
            value = leaves[i]
            if weak and value.ndim == 0:
                value = jnp.asarray(value.item())
            if spec is not None:
                value = jax.device_put(value, NamedSharding(mesh, PartitionSpec(*spec)))
            elif device is not None:
                value = jax.device_put(value, jax.devices()[device])
            else:
                value = jnp.asarray(value)
            if key_impl is not None:
                value = jax.random.wrap_key_data(value, impl=key_impl)
            leaves[i] = value

        initial_energy, state = tree.unflatten(leaves)
        static, dynamic, plotting, plasma, particles, fields, species = state
        static = static._replace(field_mesh=mesh)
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
        runtime = (loop, particles, fields, static, dynamic, plotting, plasma, species)
        print(f"Resuming simulation at step {next_step}/{static.Nt}")
        return runtime, next_step, initial_energy, checkpoint["elapsed"]
    except Exception as error:
        raise ValueError(f"Cannot restart from checkpoint {path}: {error}") from error
