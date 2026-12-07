import io
import logging
import tempfile
from pathlib import Path
from typing import Any

from griptape.artifacts import ImageArtifact, ImageUrlArtifact, UrlArtifact
from griptape_nodes.exe_types.core_types import NodeError, Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, SuccessFailureNode
from griptape_nodes.exe_types.param_components.huggingface.huggingface_repo_parameter import HuggingFaceRepoParameter
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_components.seed_parameter import SeedParameter
from griptape_nodes.files.file import File
from griptape_nodes.traits.options import Options
from PIL import Image

logger = logging.getLogger("trellis2_library")

MODEL_REPO_IDS = ["microsoft/TRELLIS.2-4B"]

RESOLUTION_CHOICES = ["512", "1024"]


def _release_pipeline(pipeline: Any) -> None:
    """Move the pipeline's models off the GPU and free its VRAM when the cache drops it."""
    import torch  # pyright: ignore[reportMissingImports]

    pipeline.cpu()
    torch.cuda.empty_cache()


class Trellis2TexturingNode(SuccessFailureNode):
    """Generates PBR textures for an existing 3D mesh, conditioned on a reference image, using TRELLIS.2."""

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata=metadata)

        # after_value_set can fire while parameters below are being added, so the seed
        # component must exist before any add_parameter call runs.
        self._seed_param = SeedParameter(self)

        self.add_parameter(
            Parameter(
                name="mesh",
                input_types=["UrlArtifact"],
                type="UrlArtifact",
                tooltip="The untextured (or re-texture target) 3D mesh file, e.g. a GLB/PLY/OBJ readable by trimesh.",
            )
        )

        self.add_parameter(
            Parameter(
                name="image",
                input_types=["ImageUrlArtifact", "ImageArtifact"],
                type="ImageUrlArtifact",
                tooltip="Reference image describing the desired texture/appearance.",
            )
        )

        self._model_param = HuggingFaceRepoParameter(
            self,
            repo_ids=MODEL_REPO_IDS,
            parameter_name="model",
        )
        self._model_param.add_input_parameters()

        self.add_parameter(
            Parameter(
                name="resolution",
                input_types=["str"],
                type="str",
                default_value="1024",
                tooltip="Internal voxel resolution used to encode the mesh and sample textures.",
                traits={Options(choices=RESOLUTION_CHOICES)},
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )

        self.add_parameter(
            Parameter(
                name="texture_size",
                input_types=["int"],
                type="int",
                default_value=2048,
                tooltip="Texel resolution of the output texture maps.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )

        self._seed_param.add_input_parameters()

        self.add_parameter(
            Parameter(
                name="preprocess_image",
                input_types=["bool"],
                type="bool",
                default_value=True,
                tooltip="Whether to auto-crop and remove the background from the reference image before generation.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )

        self.add_parameter(
            Parameter(
                name="textured_mesh",
                output_type="UrlArtifact",
                tooltip="The input mesh re-exported as a GLB with generated PBR textures applied.",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )

        self._create_status_parameters(
            result_details_tooltip="Details about the TRELLIS.2 texturing result",
            result_details_placeholder="Texturing results will appear here.",
        )

        self._mesh_file = ProjectFileParameter(node=self, name="mesh_file", default_filename="textured_mesh.glb")
        self._mesh_file.add_parameter()

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        self._seed_param.after_value_set(parameter, value)

    def validate_before_node_run(self) -> list[Exception] | None:
        errors: list[Exception] = []

        model_errors = self._model_param.validate_before_node_run()
        if model_errors:
            errors.extend(model_errors)

        mesh = self.get_parameter_value("mesh")
        if not isinstance(mesh, UrlArtifact):
            errors.append(NodeError("Connect a mesh file to 'Mesh'."))

        image = self.get_parameter_value("image")
        if not isinstance(image, (ImageArtifact, ImageUrlArtifact)):
            errors.append(NodeError("Connect a reference image to 'Image'."))

        return errors if errors else None

    def process(self) -> AsyncResult[None]:
        self._clear_execution_status()
        yield lambda: self._run_inference()

    def _run_inference(self) -> None:
        try:
            mesh_artifact = self.get_parameter_value("mesh")
            if not isinstance(mesh_artifact, UrlArtifact):
                raise NodeError("Connect a mesh file to 'Mesh'.")

            image_artifact = self.get_parameter_value("image")
            if not isinstance(image_artifact, (ImageArtifact, ImageUrlArtifact)):
                raise NodeError("Connect a reference image to 'Image'.")

            model_repo_id, _ = self._model_param.get_repo_revision()
            resolution = self.get_parameter_value("resolution")
            texture_size = self.get_parameter_value("texture_size")
            preprocess_image = self.get_parameter_value("preprocess_image")

            self._seed_param.preprocess()
            seed = self._seed_param.get_seed()

            # The engine answers this without importing a framework. TRELLIS.2 has no CPU or MPS
            # code path (its postprocessing calls `.cuda()` directly), so cuda is the only device
            # that can work; check before paying for any deferred import below.
            device = self.execution_device
            if device != "cuda":
                msg = (
                    "TRELLIS.2 requires an NVIDIA GPU with CUDA, and none is available on this "
                    "worker. Run this node on a machine with a CUDA-capable GPU."
                )
                raise NodeError(msg)

            image = self._artifact_to_pil(image_artifact)

            import trimesh  # pyright: ignore[reportMissingImports]
            from trellis2.pipelines import Trellis2TexturingPipeline  # pyright: ignore[reportMissingImports]

            mesh = self._artifact_to_trimesh(mesh_artifact, trimesh)
            pipeline = self._load_pipeline(model_repo_id, device, Trellis2TexturingPipeline)

            out_mesh = pipeline.run(
                mesh,
                image,
                seed=seed,
                preprocess_image=preprocess_image,
                resolution=int(resolution),
                texture_size=texture_size,
            )

            with tempfile.TemporaryDirectory() as tmp_dir:
                out_path = Path(tmp_dir) / "textured_mesh.glb"
                out_mesh.export(str(out_path), extension_webp=True)
                mesh_bytes = out_path.read_bytes()

            saved_mesh = self._mesh_file.build_file().write_bytes(mesh_bytes)
            self.parameter_output_values["textured_mesh"] = UrlArtifact(saved_mesh.location)

            self._set_status_results(
                was_successful=True,
                result_details=f"Generated PBR textures for the input mesh at resolution={resolution!r}.",
            )
        except Exception as e:
            self._set_status_results(was_successful=False, result_details=str(e))
            self._handle_failure_exception(e)

    def _artifact_to_pil(self, artifact: ImageArtifact | ImageUrlArtifact) -> Image.Image:
        if isinstance(artifact, ImageUrlArtifact):
            image_bytes = File(artifact.value).read_bytes()
        else:
            image_bytes = artifact.value
        return Image.open(io.BytesIO(image_bytes))

    def _artifact_to_trimesh(self, artifact: UrlArtifact, trimesh_module: Any) -> Any:
        mesh_bytes = File(artifact.value).read_bytes()
        suffix = Path(artifact.value).suffix or ".glb"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / f"mesh{suffix}"
            tmp_path.write_bytes(mesh_bytes)
            return trimesh_module.load(tmp_path)

    def _load_pipeline(self, model_repo_id: str, device: str, pipeline_cls: type) -> Any:
        """Load the pipeline, or reuse the one this worker already holds for this model.

        Cached in the process-local object store, not on `self`: the worker builds a fresh node
        for every execute, so an instance attribute would reload the multi-gigabyte pipeline on
        every run. The store survives across executes because it lives on the worker, not the node.
        """
        cache_key_suffix = f"texturing_pipeline/{model_repo_id}"
        cache_key = self.local_objects.key_for(cache_key_suffix)
        pipeline = self.local_objects.get(cache_key)
        if pipeline is not None:
            return pipeline

        logger.info("Loading TRELLIS.2 texturing pipeline from %s...", model_repo_id)
        pipeline = pipeline_cls.from_pretrained(model_repo_id, config_file="texturing_pipeline.json")
        pipeline.to(device)
        self.local_objects.put(pipeline, key=cache_key_suffix, on_drop=_release_pipeline)
        logger.info("Pipeline loaded successfully")
        return pipeline
