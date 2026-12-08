# Griptape Nodes TRELLIS.2 Library

A [Griptape Nodes](https://www.griptapenodes.com/) library for generating and texturing 3D assets
from images using [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), Microsoft Research's
4B-parameter image-to-3D generative model.

## Overview

TRELLIS.2 generates high-resolution, fully textured 3D assets (up to 1536³ effective voxel
resolution) with full PBR materials (base color, roughness, metallic, alpha) from a single input
image, using a "field-free" sparse voxel representation called O-Voxel that natively handles open
surfaces, non-manifold geometry, and internal structures. It also ships a separate texturing
pipeline that generates PBR textures for an existing mesh given a reference image.

This library wraps both pipelines as two Griptape Nodes: one that turns an image into a
PBR-textured GLB (with an orbit-render preview video), and one that textures an existing mesh from
a reference image.

## Requirements

- **GPU**: CUDA (NVIDIA) required, Linux only. TRELLIS.2 has no CPU or MPS code path; Microsoft's
  README specifies an NVIDIA GPU with at least 24GB VRAM, verified on A100/H100.
  Blackwell GPUs (RTX 50-series and Blackwell workstation and datacenter cards) are not supported:
  the pinned torch 2.6.0 has no kernels for them.
- **Griptape Nodes Engine**: Version 0.115.0 or later

## Nodes

### TRELLIS.2 Image to 3D

Generates a textured 3D mesh with PBR materials from a single input image.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `image` | ImageUrlArtifact | The input image to convert into a 3D asset. If it has no useful alpha channel, background is removed automatically. |
| `model` | HuggingFace model | The pretrained TRELLIS.2 pipeline weights to load from Hugging Face. |
| `pipeline_type` | str | Target generation resolution/quality tier: `512`, `1024`, `1024_cascade`, or `1536_cascade`. Higher tiers take longer and use more VRAM. |
| `num_samples` | int | Number of 3D asset variations to sample in one run. |
| `randomize_seed` / `seed` | bool / int | Random seed for generation. |
| `preprocess_image` | bool | Whether to auto-crop and remove the background from the input image before generation. |
| `max_num_tokens` | int | Cap on sparse-structure tokens used when upsampling in cascade modes; lower this if generation runs out of VRAM. |
| `texture_size` | int | Texel resolution of the exported GLB's texture maps. |
| `decimation_target` | int | Target triangle count for mesh decimation during GLB export. |
| `model_glb` (output) | UrlArtifact | The generated, PBR-textured 3D asset exported as a GLB file. |
| `preview_video` (output) | VideoUrlArtifact | A short orbit-render preview (MP4) of the generated asset under a bundled studio environment map. |
| `was_successful` (output) | bool | Whether generation completed successfully. |

### TRELLIS.2 PBR Texturing

Generates PBR textures (base color, roughness, metallic, alpha) for an existing 3D mesh,
conditioned on a reference image.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `mesh` | UrlArtifact | The untextured (or re-texture target) 3D mesh file, e.g. a GLB/PLY/OBJ readable by trimesh. |
| `image` | ImageUrlArtifact | Reference image describing the desired texture/appearance. |
| `model` | HuggingFace model | The pretrained TRELLIS.2 pipeline weights to load from Hugging Face (texturing config). |
| `resolution` | str | Internal voxel resolution used to encode the mesh and sample textures: `512` or `1024`. |
| `texture_size` | int | Texel resolution of the output texture maps. |
| `randomize_seed` / `seed` | bool / int | Random seed for generation. |
| `preprocess_image` | bool | Whether to auto-crop and remove the background from the reference image before generation. |
| `textured_mesh` (output) | UrlArtifact | The input mesh re-exported as a GLB with generated PBR textures applied. |
| `was_successful` (output) | bool | Whether texturing completed successfully. |

## Available Models

The following model is available from HuggingFace:

| Model | Description |
|-------|-------------|
| `microsoft/TRELLIS.2-4B` | The main 4B-parameter pretrained weights. Serves both the image-to-3D and texturing pipelines. |

Models are downloaded automatically on first use and cached for subsequent runs.

Both pipelines also load two models that `microsoft/TRELLIS.2-4B` names in its pipeline config.
Both are **gated** on Hugging Face:

| Model | Used for | Access |
|-------|----------|--------|
| `facebook/dinov3-vitl16-pretrain-lvd1689m` | Image features that condition generation | Request access on the model page; Meta approves requests manually |
| `briaai/RMBG-2.0` | Background removal | Accept the terms on the model page; approved automatically |

Request access to both while signed in to Hugging Face. Then create a token with *Read* access at
https://huggingface.co/settings/tokens and add it as `HF_TOKEN` under Settings -> API Keys & Secrets.

## Installation

### Prerequisites

- [Griptape Nodes](https://github.com/griptape-ai/griptape-nodes) installed and running
- A CUDA-capable NVIDIA GPU with at least 24GB VRAM, running Linux
- A system CUDA 12 Toolkit (12.4 recommended) at `CUDA_HOME`, `/usr/local/cuda-12.*`, or
  `/usr/local/cuda`, so the worker can build TRELLIS.2's CUDA extensions (`o-voxel`, `flash-attn`, `nvdiffrast`, `nvdiffrec`,
  CuMesh, FlexGEMM) on first use

### Install the Library

1. **Clone the repository** to your Griptape Nodes workspace directory:

   ```bash
   cd `gtn config show workspace_directory`
   git clone --recurse-submodules https://github.com/griptape-ai/griptape-nodes-library-trellis2.git
   ```

2. **Add the library** in the Griptape Nodes Editor:

   - Open the Settings menu and navigate to the *Libraries* settings
   - Click on *+ Add Library* at the bottom of the settings panel
   - Enter the path to the library JSON file:
     ```
     <workspace_directory>/griptape-nodes-library-trellis2/griptape_nodes_library_trellis2/griptape-nodes-library.json
     ```
   - You can check your workspace directory with `gtn config show workspace_directory`
   - Close the Settings Panel
   - Click on *Refresh Libraries*

3. **Verify installation** by checking that the nodes appear in the node palette under the
   "3D Generation" category.

## Usage

### TRELLIS.2 Image to 3D

1. Add a **TRELLIS.2 Image to 3D** node to your workflow
2. Connect an image to the **Image** input
3. Choose a `model` (downloading `microsoft/TRELLIS.2-4B` if you haven't already) and, optionally,
   a `pipeline_type` tier
4. Connect **model_glb** to a 3D viewer or export node, and **preview_video** to a video display

### TRELLIS.2 PBR Texturing

1. Add a **TRELLIS.2 PBR Texturing** node to your workflow
2. Connect an existing mesh to the **Mesh** input and a reference image to the **Image** input
3. Choose a `model` and, optionally, adjust `resolution` and `texture_size`
4. Connect **textured_mesh** to a 3D viewer or export node

## Troubleshooting

### Library Not Loading

- Ensure the git submodule is initialized. If you cloned without `--recurse-submodules`, run:
  ```bash
  git submodule update --init --recursive
  ```

### CUDA Not Available / Extension Build Failures

- TRELLIS.2 has no CPU or MPS fallback; both nodes require a CUDA-capable NVIDIA GPU
- Verify your GPU drivers and a matching CUDA Toolkit (12.4 recommended) are installed
- The worker looks for `bin/nvcc` under `CUDA_HOME`, then `/usr/local/cuda-12.*`, then
  `/usr/local/cuda`; set `CUDA_HOME` if your toolkit is installed elsewhere

### 401 or 403 Errors from Hugging Face

- Your account hasn't been granted access to `facebook/dinov3-vitl16-pretrain-lvd1689m` or
  `briaai/RMBG-2.0` yet, or `HF_TOKEN` isn't set. Check both model pages while signed in; see
  [Available Models](#available-models)

### Out of Memory Errors

- Lower `pipeline_type` to a smaller tier (e.g. `512` or `1024` instead of `1536_cascade`)
- Lower `max_num_tokens`
- Close other GPU-intensive applications

## Additional Resources

- [TRELLIS.2 GitHub](https://github.com/microsoft/TRELLIS.2)
- [Griptape Nodes Documentation](https://docs.griptapenodes.com/)
- [Griptape Discord](https://discord.com/invite/rpWWNmgGv9)

## License

This library is provided under the Apache License 2.0. The bundled TRELLIS.2 submodule (repo and
model weights) is MIT licensed. Its `nvdiffrast` and `nvdiffrec` runtime dependencies are governed
by their own separate licenses (the NVIDIA Source Code License family), not MIT.

The two models the pipelines load at runtime carry their own licenses. `briaai/RMBG-2.0` is
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which does not permit commercial
use. `facebook/dinov3-vitl16-pretrain-lvd1689m` is under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license).
