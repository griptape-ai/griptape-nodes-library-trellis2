import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from griptape_nodes.node_library.advanced_node_library import AdvancedNodeLibrary
from griptape_nodes.node_library.library_registry import Library, LibrarySchema
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

logger = logging.getLogger("trellis2_library")


class Trellis2LibraryAdvanced(AdvancedNodeLibrary):
    def before_library_nodes_loaded(self, library_data: LibrarySchema, library: Library) -> None:
        logger.info(f"Loading '{library_data.name}' library...")
        if not GriptapeNodes.LibraryManager().is_worker:
            # The submodule and the six CUDA extensions built against .venv-exec are only used by
            # the worker, and the build needs a system CUDA toolkit. An orchestrator that merely
            # edits the workflow is not required to have nvcc, so building here would fail library
            # load on machines that can legitimately edit these nodes.
            logger.info("Edit-time load: the execution environment is built in the worker")
            return
        # opencv-python-headless ships its OpenEXR codec disabled by default (CVE-2017-9129
        # mitigation); the pipeline's bundled HDRI assets (assets/hdri/*.exr) are unreadable
        # without this. Set only in this library's worker so the orchestrator, which every
        # library shares, keeps the default.
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        submodule_path = self._init_submodule()
        if not self._is_installed(submodule_path):
            self._install_from_requirements(submodule_path)
            self._write_installed_sentinel(submodule_path)
        else:
            logger.info("Dependencies already installed, skipping install steps")
        # sys.path injection must happen every engine start
        self._install_package(submodule_path)

    def after_library_nodes_loaded(self, library_data: LibrarySchema, library: Library) -> None:
        logger.info(f"Finished loading '{library_data.name}' library")

    def _get_library_root(self) -> Path:
        return Path(__file__).parent

    def _get_venv_python_path(self) -> Path:
        """Python of the execution environment, where the heavy dependencies live.

        The CUDA extensions built below link against that environment's torch and are imported
        from it by the worker, so the build cannot target the edit-time venv.
        """
        root = self._get_library_root()
        venv = root / ".venv-exec"
        if sys.platform == "win32":
            return venv / "Scripts" / "python.exe"
        return venv / "bin" / "python"

    def _init_submodules_from_gitmodules(self, gitmodules_path: Path) -> None:
        """Run git submodule update --init --recursive from the repo root."""
        repo_root = gitmodules_path.parent
        logger.info(f"Running git submodule update --init --recursive from {repo_root}")
        subprocess.run(
            ["git", "-C", str(repo_root), "submodule", "update", "--init", "--recursive"],
            check=True,
            capture_output=True,
            text=True,
        )

    def _clone_submodule_from_library_json(self, submodule_dir: Path) -> None:
        """Clone submodule directly using metadata in griptape-nodes-library.json."""
        json_path = self._get_library_root() / "griptape-nodes-library.json"
        with json_path.open(encoding="utf-8") as f:
            data = json.load(f)

        submodule_info = data["metadata"]["submodule_info"]
        url = submodule_info["url"]
        commit = submodule_info.get("commit")

        logger.info(f"Cloning TRELLIS.2 submodule from {url} (commit: {commit})")
        submodule_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", url, str(submodule_dir)], check=True, capture_output=True, text=True)
        if commit:
            subprocess.run(
                ["git", "-C", str(submodule_dir), "checkout", commit],
                check=True,
                capture_output=True,
                text=True,
            )

    def _init_submodule(self) -> Path:
        library_root = self._get_library_root()
        submodule_dir = library_root / "trellis2"
        if submodule_dir.exists() and any(submodule_dir.iterdir()):
            logger.info("Submodule already initialized")
            return submodule_dir

        # Walk up to find .gitmodules (same strategy as the SAM 3D Objects library).
        current = library_root.resolve()
        while current != current.parent:
            gitmodules_path = current / ".gitmodules"
            if gitmodules_path.exists():
                logger.info(f"Found .gitmodules at {gitmodules_path}")
                self._init_submodules_from_gitmodules(gitmodules_path)
                break
            current = current.parent
        else:
            logger.info("No .gitmodules found, falling back to griptape-nodes-library.json")
            self._clone_submodule_from_library_json(submodule_dir)

        if not submodule_dir.exists() or not any(submodule_dir.iterdir()):
            raise RuntimeError(f"Submodule init failed: {submodule_dir}")
        logger.info("Submodule initialized successfully")
        return submodule_dir

    def _ensure_pip(self) -> None:
        venv_python = self._get_venv_python_path()
        result = subprocess.run([str(venv_python), "-m", "pip", "--version"], capture_output=True)
        if result.returncode == 0:
            return
        subprocess.check_call([str(venv_python), "-m", "ensurepip", "--upgrade"])

    def _get_cuda_home(self) -> str:
        """Return a usable CUDA toolkit path with nvcc for building extensions.

        Searches for a system CUDA toolkit (>= 12.x) since the pip nvidia-cuda-nvcc
        package doesn't include a full nvcc binary.
        """
        # Prefer CUDA_HOME if already set
        env_home = os.environ.get("CUDA_HOME")
        if env_home and Path(env_home, "bin", "nvcc").exists():
            return env_home
        # Search common system locations
        for candidate in sorted(Path("/usr/local").glob("cuda-12.*"), reverse=True):
            if (candidate / "bin" / "nvcc").exists():
                return str(candidate)
        if Path("/usr/local/cuda/bin/nvcc").exists():
            return "/usr/local/cuda"
        raise RuntimeError(
            "No usable CUDA toolkit found. Install the CUDA toolkit (>=12.x) "
            "or set CUDA_HOME to a directory containing bin/nvcc."
        )

    def _get_submodule_commit(self, submodule_path: Path) -> str:
        """Return the HEAD commit SHA of the submodule (the version pinned by the library author)."""
        # The git CLI rather than pygit2: the engine dropped pygit2 (its bundled TLS trust
        # store breaks on some platforms) and requires git on PATH, so it is the one tool
        # guaranteed to be here.
        return subprocess.check_output(["git", "-C", str(submodule_path), "rev-parse", "HEAD"], text=True).strip()

    def _get_installed_sentinel(self) -> Path:
        return self._get_library_root() / ".installed_commit"

    def _write_installed_sentinel(self, submodule_path: Path) -> None:
        self._get_installed_sentinel().write_text(self._get_submodule_commit(submodule_path), encoding="utf-8")

    def _is_installed(self, submodule_path: Path) -> bool:
        """Return True only if deps are installed AND match the currently-pinned submodule commit.

        This ensures that when a new library version ships with a different submodule commit,
        the package is reinstalled rather than reusing a stale installation.
        """
        sentinel = self._get_installed_sentinel()
        if not sentinel.exists():
            return False
        if sentinel.read_text(encoding="utf-8").strip() != self._get_submodule_commit(submodule_path):
            return False
        # Verify one of the built CUDA extensions is actually importable in the venv
        venv_python = self._get_venv_python_path()
        result = subprocess.run(
            [str(venv_python), "-c", "import o_voxel"],
            capture_output=True,
        )
        return result.returncode == 0

    def _install_from_requirements(self, submodule_path: Path) -> None:
        """Install the inference dependencies that cannot be declared in the manifest.

        Everything installable as a plain wheel is declared under pip_dependencies_exec and is
        already present in the execution environment by the time this runs. What is left needs
        either a specific git ref or a from-source CUDA extension build, mirroring setup.sh:
          - utils3d: pinned to the git commit setup.sh installs, --no-deps.
          - flash-attn, nvdiffrast, nvdiffrec, CuMesh, FlexGEMM, o-voxel: CUDA extensions built
            with --no-build-isolation against the torch already in the execution environment.
            --no-deps because every runtime dependency they need is already declared under
            pip_dependencies_exec.
        """
        venv_python = self._get_venv_python_path()
        self._ensure_pip()

        cuda_home = self._get_cuda_home()
        env = os.environ.copy()
        env["CUDA_HOME"] = cuda_home
        env["FORCE_CUDA"] = "1"
        logger.info(f"Using CUDA_HOME={cuda_home}")

        def _pip(args: list[str]) -> None:
            subprocess.check_call([str(venv_python), "-m", "pip", "install", *args], env=env)

        logger.info("Installing utils3d...")
        _pip(
            [
                "--no-deps",
                "--no-build-isolation",
                "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8",
            ]
        )

        logger.info("Building flash-attn from source...")
        _pip(["--no-build-isolation", "--no-deps", "flash-attn==2.7.3"])

        # nvdiffrast, nvdiffrec, CuMesh, and FlexGEMM aren't vendored in the trellis2 submodule,
        # so they're cloned the same way setup.sh does, each pinned to an immutable ref so the
        # commit sentinel means a reproducible install. CuMesh and FlexGEMM carry their own
        # submodules and need `submodule update` after checkout.
        extensions = [
            ("nvdiffrast", "https://github.com/NVlabs/nvdiffrast.git", "v0.4.0", False),
            (
                "nvdiffrec",
                "https://github.com/JeffreyXiang/nvdiffrec.git",
                "b296927cc7fd01c2ac1087c8065c4d7248f72da4",
                False,
            ),
            ("CuMesh", "https://github.com/JeffreyXiang/CuMesh.git", "12289e1062f0603f2f0d0771b02e1395d247f26f", True),
            (
                "FlexGEMM",
                "https://github.com/JeffreyXiang/FlexGEMM.git",
                "6dd94a859c26ee8246888502eada3dd8ad85532e",
                True,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, url, ref, recursive in extensions:
                clone_dir = Path(tmp) / name
                logger.info(f"Cloning {name}...")
                subprocess.check_call(["git", "clone", url, str(clone_dir)])
                subprocess.check_call(["git", "-C", str(clone_dir), "checkout", ref])
                if recursive:
                    subprocess.check_call(["git", "-C", str(clone_dir), "submodule", "update", "--init", "--recursive"])
                logger.info(f"Building {name} from source...")
                _pip(["--no-build-isolation", "--no-deps", str(clone_dir)])

        # o-voxel is bundled in the trellis2 submodule itself and needs its own
        # o-voxel/third_party/eigen submodule, already populated by _init_submodule.
        logger.info("Building o-voxel from source...")
        _pip(["--no-build-isolation", "--no-deps", str(submodule_path / "o-voxel")])

        logger.info("Inference dependencies installed successfully")

    def _install_package(self, submodule_path: Path) -> None:
        if str(submodule_path) not in sys.path:
            sys.path.insert(0, str(submodule_path))
        logger.info(f"Added {submodule_path} to sys.path")
