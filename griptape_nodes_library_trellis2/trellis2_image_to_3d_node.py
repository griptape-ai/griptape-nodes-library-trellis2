import io
import logging
import tempfile
from pathlib import Path
from typing import Any

from griptape.artifacts import ImageArtifact, ImageUrlArtifact, UrlArtifact, VideoUrlArtifact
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

PIPELINE_TYPE_CHOICES = ["512", "1024", "1024_cascade", "1536_cascade"]

# nvdiffrast's hard limit on vertex count. Every generated mesh must be simplified to it
# before it can be rendered or exported to GLB.
NVDIFFRAST_MAX_VERTICES = 16777216


def _release_pipeline(pipeline: Any) -> None:
    """Move the pipeline's models off the GPU and free its VRAM when the cache drops it."""
    import torch  # pyright: ignore[reportMissingImports]

    pipeline.cpu()
    torch.cuda.empty_cache()


class Trellis2ImageTo3DNode(SuccessFailureNode):
    """Generates a textured 3D mesh with PBR materials from a single input image, using TRELLIS.2."""

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata=metadata)

        # after_value_set can fire while parameters below are being added, so the seed
        # component must exist before any add_parameter call runs.
        self._seed_param = SeedParameter(self)

        self.add_parameter(
            Parameter(
                name="image",
                input_types=["ImageUrlArtifact", "ImageArtifact"],
                type="ImageUrlArtifact",
                tooltip=(
                    "The input image to convert into a 3D asset. If it has no useful alpha "
                    "channel, background is removed automatically."
                ),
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
                name="pipeline_type",
                input_types=["str"],
                type="str",
                default_value="1024_cascade",
                tooltip="Target generation resolution/quality tier. Higher tiers take longer and use more VRAM.",
                traits={Options(choices=PIPELINE_TYPE_CHOICES)},
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )

        self.add_parameter(
            Parameter(
                name="num_samples",
                input_types=["int"],
                type="int",
                default_value=1,
                tooltip="Number of 3D asset variations to sample in one run.",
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
                tooltip="Whether to auto-crop and remove the background from the input image before generation.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )

        self.add_parameter(
            Parameter(
                name="max_num_tokens",
                input_types=["int"],
                type="int",
                default_value=49152,
                tooltip=(
                    "Cap on sparse-structure tokens used when upsampling in cascade modes; "
                    "lower this if generation runs out of VRAM."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )

        self.add_parameter(
            Parameter(
                name="texture_size",
                input_types=["int"],
                type="int",
                default_value=4096,
                tooltip="Texel resolution of the exported GLB's texture maps.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )

        self.add_parameter(
            Parameter(
                name="decimation_target",
                input_types=["int"],
                type="int",
                default_value=1000000,
                tooltip="Target triangle count for mesh decimation during GLB export.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
        )

        self.add_parameter(
            Parameter(
                name="model_glb",
                output_type="UrlArtifact",
                tooltip="The generated, PBR-textured 3D asset exported as a GLB file.",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )

        self.add_parameter(
            Parameter(
                name="preview_video",
                output_type="VideoUrlArtifact",
                tooltip="A short orbit-render preview (MP4) of the generated asset under a bundled studio environment map.",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )

        self._create_status_parameters(
            result_details_tooltip="Details about the TRELLIS.2 generation result",
            result_details_placeholder="Generation results will appear here.",
        )

        self._glb_file = ProjectFileParameter(node=self, name="glb_file", default_filename="model.glb")
        self._glb_file.add_parameter()

        self._video_file = ProjectFileParameter(node=self, name="video_file", default_filename="preview.mp4")
        self._video_file.add_parameter()

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        self._seed_param.after_value_set(parameter, value)

    def validate_before_node_run(self) -> list[Exception] | None:
        errors: list[Exception] = []

        model_errors = self._model_param.validate_before_node_run()
        if model_errors:
            errors.extend(model_errors)

        image = self.get_parameter_value("image")
        if not isinstance(image, (ImageArtifact, ImageUrlArtifact)):
            errors.append(NodeError("Connect an image to 'Image'."))

        return errors if errors else None

    def process(self) -> AsyncResult[None]:
        self._clear_execution_status()
        yield lambda: self._run_inference()

    def _run_inference(self) -> None:
        try:
            image_artifact = self.get_parameter_value("image")
            if not isinstance(image_artifact, (ImageArtifact, ImageUrlArtifact)):
                raise NodeError("Connect an image to 'Image'.")

            model_repo_id, _ = self._model_param.get_repo_revision()
            pipeline_type = self.get_parameter_value("pipeline_type")
            num_samples = self.get_parameter_value("num_samples")
            preprocess_image = self.get_parameter_value("preprocess_image")
            max_num_tokens = self.get_parameter_value("max_num_tokens")
            texture_size = self.get_parameter_value("texture_size")
            decimation_target = self.get_parameter_value("decimation_target")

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

            import cv2  # pyright: ignore[reportMissingImports]
            import imageio  # pyright: ignore[reportMissingImports]
            import o_voxel  # pyright: ignore[reportMissingImports]
            import torch  # pyright: ignore[reportMissingImports]
            from trellis2.pipelines import Trellis2ImageTo3DPipeline  # pyright: ignore[reportMissingImports]
            from trellis2.renderers import EnvMap  # pyright: ignore[reportMissingImports]
            from trellis2.utils import render_utils  # pyright: ignore[reportMissingImports]

            pipeline = self._load_pipeline(model_repo_id, device, Trellis2ImageTo3DPipeline)

            hdri_path = self._get_submodule_root() / "assets" / "hdri" / "forest.exr"
            hdri = cv2.imread(str(hdri_path), cv2.IMREAD_UNCHANGED)
            envmap = EnvMap(torch.tensor(cv2.cvtColor(hdri, cv2.COLOR_BGR2RGB), dtype=torch.float32, device=device))

            meshes = pipeline.run(
                image,
                num_samples=num_samples,
                seed=seed,
                preprocess_image=preprocess_image,
                pipeline_type=pipeline_type,
                max_num_tokens=max_num_tokens,
            )
            mesh = meshes[0]
            mesh.simplify(NVDIFFRAST_MAX_VERTICES)

            with tempfile.TemporaryDirectory() as tmp_dir:
                video_path = Path(tmp_dir) / "preview.mp4"
                frames = render_utils.make_pbr_vis_frames(render_utils.render_video(mesh, envmap=envmap))
                imageio.mimsave(str(video_path), frames, fps=15)
                video_bytes = video_path.read_bytes()

                glb_path = Path(tmp_dir) / "model.glb"
                glb = o_voxel.postprocess.to_glb(
                    vertices=mesh.vertices,
                    faces=mesh.faces,
                    attr_volume=mesh.attrs,
                    coords=mesh.coords,
                    attr_layout=mesh.layout,
                    voxel_size=mesh.voxel_size,
                    aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                    decimation_target=decimation_target,
                    texture_size=texture_size,
                    remesh=True,
                    remesh_band=1,
                    remesh_project=0,
                )
                glb.export(str(glb_path), extension_webp=True)
                glb_bytes = glb_path.read_bytes()

            saved_video = self._video_file.build_file().write_bytes(video_bytes)
            saved_glb = self._glb_file.build_file().write_bytes(glb_bytes)

            self.parameter_output_values["preview_video"] = VideoUrlArtifact(saved_video.location)
            self.parameter_output_values["model_glb"] = UrlArtifact(saved_glb.location)

            self._set_status_results(
                was_successful=True,
                result_details=f"Generated a 3D asset from the input image using pipeline_type={pipeline_type!r}.",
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

    def _get_submodule_root(self) -> Path:
        assert __file__ is not None
        return Path(__file__).parent / "trellis2"

    def _load_pipeline(self, model_repo_id: str, device: str, pipeline_cls: type) -> Any:
        """Load the pipeline, or reuse the one this worker already holds for this model.

        Cached in the process-local object store, not on `self`: the worker builds a fresh node
        for every execute, so an instance attribute would reload the multi-gigabyte pipeline on
        every run. The store survives across executes because it lives on the worker, not the node.
        """
        cache_key_suffix = f"image_to_3d_pipeline/{model_repo_id}"
        cache_key = self.local_objects.key_for(cache_key_suffix)
        pipeline = self.local_objects.get(cache_key)
        if pipeline is not None:
            return pipeline

        logger.info("Loading TRELLIS.2 image-to-3D pipeline from %s...", model_repo_id)
        pipeline = pipeline_cls.from_pretrained(model_repo_id)
        pipeline.to(device)
        self.local_objects.put(pipeline, key=cache_key_suffix, on_drop=_release_pipeline)
        logger.info("Pipeline loaded successfully")
        return pipeline
