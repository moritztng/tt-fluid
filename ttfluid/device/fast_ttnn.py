"""Fast direct loader for the ttnn._ttnn C++ extension without importing torch.

Importing top-level ``ttnn`` pulls in ``torch`` and registers hundreds of Python
op wrappers (~850-950 ms per process). The resident VM host path
(``run_mesh.py`` and ``image_dev.py``) only uses the C++ ``ttnn._ttnn`` bindings
and native numpy tensor transfers, which load in ~30 ms.

Set ``CFD_FULL_TTNN=1`` to force the standard ``import ttnn`` path. If ``ttnn``
is already imported or ``_ttnn`` is unavailable, ``load()`` falls back cleanly
to ``import ttnn``.
"""
import glob
import importlib.util
import json
import os
import pathlib
import sys
import types

import numpy as np

_CACHED = None

_REQUIRED = (
    "_ttnn",
    "BufferType", "CBDescriptor", "CBFormatDescriptor", "ComputeConfigDescriptor",
    "ConcatMeshToTensor", "CoreCoord", "CoreRange", "CoreRangeSet",
    "DRAM_MEMORY_CONFIG", "DataMovementConfigDescriptor", "DataMovementProcessor",
    "FabricConfig", "KernelDescriptor", "MathFidelity", "MeshCoordinate",
    "MeshCoordinateRange", "MeshProgramDescriptor", "MeshShape", "NOC",
    "ProgramDescriptor", "QueueId", "ROW_MAJOR_LAYOUT", "RuntimeArgs",
    "SemaphoreDescriptor", "Shape", "ShardTensorToMesh", "TensorAccessorArgs",
    "UnpackToDestMode", "allocate_tensor_on_device", "bfloat16", "clone",
    "close_mesh_device", "copy", "copy_host_to_device_tensor", "deallocate",
    "float32", "from_device", "from_numpy", "generic_op", "get_device_tensors",
    "int32", "open_mesh_device", "record_event", "reshape", "set_fabric_config",
    "setup_fabric_connection", "slice", "synchronize_device", "to_numpy",
    "uint32", "wait_for_event",
)


def _apply_config(cfg):
    path = os.environ.get("TTNN_CONFIG_PATH")
    if path and os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            for k, v in data.items():
                if hasattr(cfg, k):
                    cur = getattr(cfg, k)
                    setattr(cfg, k, type(cur)(v) if cur is not None else v)
        except Exception:
            pass
    overrides = os.environ.get("TTNN_CONFIG_OVERRIDES")
    if overrides:
        for k, v in json.loads(overrides).items():
            if hasattr(cfg, k):
                cur = getattr(cfg, k)
                setattr(cfg, k, type(cur)(v) if cur is not None else v)


def _default_dispatch_core_config(_ttnn):
    dev = _ttnn.device
    eth_clusters = (
        _ttnn.cluster.ClusterType.N300,
        _ttnn.cluster.ClusterType.T3K,
        _ttnn.cluster.ClusterType.N300_2x2,
    )
    ctype = (
        dev.DispatchCoreType.ETH
        if _ttnn.cluster.get_cluster_type() in eth_clusters
        else dev.DispatchCoreType.WORKER
    )
    arch = dev.get_arch_name()
    axis = dev.DispatchCoreAxis.COL if "blackhole" in arch else dev.DispatchCoreAxis.ROW
    return dev.DispatchCoreConfig(ctype, axis)


def _build_namespace(_ttnn):
    ns = types.SimpleNamespace()
    ns._ttnn = _ttnn
    ns._fast = True

    t = _ttnn.tensor
    ty = _ttnn.types
    pd = _ttnn.program_descriptor
    md = _ttnn.multi_device
    fb = _ttnn.fabric
    dv = _ttnn.device
    ev = _ttnn.events
    oc = _ttnn.operations.core
    og = _ttnn.operations.generic
    dm = _ttnn.operations.data_movement

    # Types & enums
    ns.BufferType = t.BufferType
    ns.CoreCoord = t.CoreCoord
    ns.CoreRange = t.CoreRange
    ns.CoreRangeSet = t.CoreRangeSet
    ns.MathFidelity = t.MathFidelity
    ns.Tensor = t.Tensor
    ns.StorageType = t.StorageType
    ns.uint32 = t.DataType.UINT32
    ns.int32 = t.DataType.INT32
    ns.float32 = t.DataType.FLOAT32
    ns.bfloat16 = t.DataType.BFLOAT16
    ns.ROW_MAJOR_LAYOUT = t.Layout.ROW_MAJOR

    ns.DRAM_MEMORY_CONFIG = ty.DRAM_MEMORY_CONFIG
    ns.DataMovementProcessor = ty.DataMovementProcessor
    ns.NOC = ty.NOC
    ns.QueueId = ty.QueueId
    ns.Shape = ty.Shape

    # Program descriptors
    ns.CBDescriptor = pd.CBDescriptor
    ns.CBFormatDescriptor = pd.CBFormatDescriptor
    ns.ComputeConfigDescriptor = pd.ComputeConfigDescriptor
    ns.DataMovementConfigDescriptor = pd.DataMovementConfigDescriptor
    ns.KernelDescriptor = pd.KernelDescriptor
    ns.MeshProgramDescriptor = pd.MeshProgramDescriptor
    ns.ProgramDescriptor = pd.ProgramDescriptor
    ns.RuntimeArgs = pd.RuntimeArgs
    ns.SemaphoreDescriptor = pd.SemaphoreDescriptor
    ns.UnpackToDestMode = pd.UnpackToDestMode
    ns.TensorAccessorArgs = _ttnn.tensor_accessor_args.TensorAccessorArgs

    # Mesh & fabric
    ns.MeshCoordinate = md.MeshCoordinate
    ns.MeshCoordinateRange = md.MeshCoordinateRange
    ns.MeshShape = md.MeshShape
    ns.close_mesh_device = md.close_mesh_device
    ns.get_device_tensors = md.get_device_tensors
    ns.ShardTensorToMesh = md.shard_tensor_to_mesh_mapper
    ns.ConcatMeshToTensor = md.concat_mesh_to_tensor_composer

    def open_mesh_device(
        mesh_shape=None,
        l1_small_size=dv.DEFAULT_L1_SMALL_SIZE,
        trace_region_size=dv.DEFAULT_TRACE_REGION_SIZE,
        num_command_queues=1,
        dispatch_core_config=None,
        offset=None,
        physical_device_ids=(),
        worker_l1_size=dv.DEFAULT_WORKER_L1_SIZE,
    ):
        return md.open_mesh_device(
            l1_small_size=l1_small_size,
            trace_region_size=trace_region_size,
            num_command_queues=num_command_queues,
            dispatch_core_config=dispatch_core_config or _default_dispatch_core_config(_ttnn),
            mesh_shape=mesh_shape,
            offset=offset,
            physical_device_ids=list(physical_device_ids),
            worker_l1_size=worker_l1_size,
        )

    ns.open_mesh_device = open_mesh_device
    ns.FabricConfig = fb.FabricConfig
    ns.set_fabric_config = fb.set_fabric_config
    ns.setup_fabric_connection = fb.setup_fabric_connection

    # Device, events & core ops
    ns.synchronize_device = dv.synchronize_device
    ns.record_event = ev.record_event
    ns.wait_for_event = ev.wait_for_event
    ns.allocate_tensor_on_device = oc.allocate_tensor_on_device
    ns.copy_host_to_device_tensor = oc.copy_host_to_device_tensor
    ns.deallocate = oc.deallocate
    ns.from_device = oc.from_device
    ns.generic_op = og.generic_op
    ns.clone = dm.clone
    ns.copy = dm.copy
    ns.reshape = dm.reshape
    ns.slice = dm.slice

    def from_numpy(arr, dtype=None, *, layout=None, device=None, memory_config=None, mesh_mapper=None):
        return t.Tensor(
            tensor=np.ascontiguousarray(arr),
            data_type=dtype,
            device=device,
            layout=layout,
            mem_config=memory_config,
            mesh_mapper=mesh_mapper,
        )

    def to_numpy(tensor, *, mesh_composer=None, cq_id=None):
        if tensor.storage_type() == t.StorageType.DEVICE:
            tensor = oc.from_device(tensor, queue_id=cq_id)
        return tensor.to_numpy(mesh_composer=mesh_composer)

    ns.from_numpy = from_numpy
    ns.to_numpy = to_numpy

    for name in _REQUIRED:
        getattr(ns, name)
    return ns


def _load_direct():
    spec = importlib.util.find_spec("ttnn")
    if spec is None or not spec.origin:
        raise ImportError("ttnn package not found")
    pkg_dir = pathlib.Path(spec.origin).resolve().parent
    sos = sorted(glob.glob(str(pkg_dir / "_ttnn*.so")))
    if not sos:
        raise ImportError(f"no _ttnn shared library in {pkg_dir}")
    so_spec = importlib.util.spec_from_file_location("ttnn._ttnn", sos[0])
    if so_spec is None or so_spec.loader is None:
        raise ImportError(f"cannot create spec for {sos[0]}")
    mod = importlib.util.module_from_spec(so_spec)
    so_spec.loader.exec_module(mod)
    _apply_config(mod.CONFIG)
    if "TT_METAL_RUNTIME_ROOT" not in os.environ:
        is_editable = "site-packages" not in str(pkg_dir) and "dist-packages" not in str(pkg_dir)
        root_dir = pkg_dir.parent.parent if is_editable else pkg_dir
        mod.device.SetRootDir(str(root_dir))
    return _build_namespace(mod)


def _wrap_full_ttnn():
    import ttnn as full

    if not hasattr(full, "from_numpy"):
        def from_numpy(arr, dtype=None, *, layout=None, device=None, memory_config=None, mesh_mapper=None):
            return full._ttnn.tensor.Tensor(
                tensor=np.ascontiguousarray(arr),
                data_type=dtype,
                device=device,
                layout=layout,
                mem_config=memory_config,
                mesh_mapper=mesh_mapper,
            )

        def to_numpy(tensor, *, mesh_composer=None, cq_id=None):
            if tensor.storage_type() == full._ttnn.tensor.StorageType.DEVICE:
                tensor = full.from_device(tensor, queue_id=cq_id)
            return tensor.to_numpy(mesh_composer=mesh_composer)

        full.from_numpy = from_numpy
        full.to_numpy = to_numpy
    return full


def load():
    """Return the cached fast _ttnn namespace (or full ttnn if already loaded / forced)."""
    global _CACHED
    if _CACHED is not None:
        return _CACHED
    if os.environ.get("CFD_FULL_TTNN") == "1" or "ttnn" in sys.modules:
        _CACHED = _wrap_full_ttnn()
        return _CACHED
    try:
        _CACHED = _load_direct()
    except Exception:
        _CACHED = _wrap_full_ttnn()
    return _CACHED


_PROGRAMS = {}   # id(mesh device) -> {kind: signature of the program of that kind now in its program cache}


def program_cache_for(ttnn, md, kind, sig):
    """Call before launching a program of this kind (a kernel source, a ttnn op) whose compiled content is sig.

    ttnn 0.68.0 keys its program cache on a 64-bit hash (boost hash_combine over identity-hashed ints) with no
    equality check behind it (tt-metal #45821, fixed in ttnn 0.74.0): two programs of one kind that differ in a few
    integers (a compile-time arg, a CB size, a slice range) can share a key, and the second then runs the first's
    binary with only its runtime args refreshed. So a cache holds one signature per kind: when a kind's signature
    changes, the device is synchronized (queued work may still use the programs) and the cache cleared. A repeat of one
    signature stays warm, and so does every program while no kind changes. Returns True when it cleared."""
    seen = _PROGRAMS.setdefault(id(md), {})
    if seen.get(kind, sig) == sig:
        seen[kind] = sig
        return False
    ttnn.synchronize_device(md)
    md.clear_program_cache()
    _PROGRAMS[id(md)] = {kind: sig}
    return True


def forget_programs(md):
    """The device is closing: its program cache goes with it."""
    _PROGRAMS.pop(id(md), None)
