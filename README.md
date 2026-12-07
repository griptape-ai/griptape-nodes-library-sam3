# Griptape Nodes: SAM3/SAM3.1 Library

Segment anything in images and videos using Meta's SAM3 and SAM3.1 (Segment Anything with Concepts) within Griptape Nodes. Use natural language text prompts to identify and segment specific objects with state-of-the-art AI segmentation.

## Features

- **Text-Based Segmentation**: Describe what you want to segment using natural language (e.g., "person", "car", "dog")
- **Image Segmentation**: Segment objects in single images with high precision
- **Video Segmentation**: Track and segment objects across video frames automatically
- **SAM3.1 Object Multiplex**: ~7x faster multi-object tracking with shared memory architecture
- **Multi-Object Support**: Segment multiple objects of the same type in a single pass
- **Colored Mask Overlays**: Visualize segmentation results with customizable colored overlays
- **Confidence Filtering**: Filter results by confidence score threshold
- **HuggingFace Integration**: Automatic model downloading from HuggingFace Hub
- **GPU Acceleration**: CUDA support with TF32 optimization for Ampere+ GPUs
- **torch.compile Support**: Optional compilation for ~31 FPS on H100 (SAM3.1)

## Installation

### Prerequisites

- [Griptape Nodes](https://github.com/griptape-ai/griptape-nodes) installed and running
- Python 3.12 or higher
- CUDA-compatible GPU with sufficient VRAM (8GB+ recommended)
- HuggingFace account with access to SAM3 model

### Windows: NVIDIA Driver

Update your [NVIDIA driver](https://www.nvidia.com/Download/index.aspx).


### Install the Library

1. **Download the library files** to your Griptape Nodes libraries directory:
   ```bash
   # Navigate to your Griptape Nodes libraries directory
   cd `gtn config show workspace_directory`

   # Clone the library
   git clone https://github.com/griptape-ai/griptape-nodes-library-sam3.git
   ```

2. **Add the library** in the Griptape Nodes Editor:
   * Open the Settings menu and navigate to the *Libraries* settings
   * Click on *+ Add Library* at the bottom of the settings panel
   * Enter the path to the library JSON file: **your Griptape Nodes Workspace directory**`/griptape-nodes-library-sam3/griptape_nodes_sam3_library/griptape-nodes-library.json`
   * You can check your workspace directory with `gtn config show workspace_directory`
   * Close the Settings Panel
   * Click on *Refresh Libraries*

3. **Verify installation** by checking that the "SAM3 Segment Image", "SAM3 Segment Video", and "SAM3.1 Multiplex Video" nodes appear in your Griptape Nodes interface in the "SAM3" category.

## HuggingFace Token Setup

SAM3/SAM3.1 requires access to the gated models on HuggingFace:

1. **Request access** to the SAM3 models:
   - [facebook/sam3](https://huggingface.co/facebook/sam3) - Base SAM3 model
   - [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) - SAM3.1 with Object Multiplex (recommended)
2. **Get your HuggingFace token** from [HuggingFace Settings](https://huggingface.co/settings/tokens)
3. **Configure the token** in Griptape Nodes:
   * Open the *Settings* menu and navigate to *Model Management*
   * Set your `HF_TOKEN` in the HuggingFace section
   * Alternatively, set it as an environment variable:
     ```bash
     export HF_TOKEN="your-huggingface-token-here"
     ```

## Usage

### Image Segmentation

1. **Add the "SAM3 Segment Image" node** to your workflow
2. **Connect an image** to the `input_image` input
3. **Enter a text prompt** describing what to segment (e.g., "person", "cat", "bicycle")
4. **Configure optional settings**:
   - `max_masks`: Maximum number of masks to return
   - `score_threshold`: Minimum confidence score (0.0-1.0)
5. **Run the node** to generate segmentation masks

**Outputs:**
- `output_masks`: List of individual mask images
- `output_composite`: Original image with colored mask overlays
- `num_masks_found`: Number of objects segmented

### Video Segmentation

1. **Add the "SAM3 Segment Video" node** to your workflow
2. **Connect a video** to the `input_video` input
3. **Enter a text prompt** describing what to segment
4. **Configure optional settings**:
   - `prompt_frame`: Frame index to apply the initial prompt (default: 0)
   - `mask_opacity`: Opacity of mask overlays (0.0-1.0)
5. **Run the node** to generate a video with segmentation masks

**Outputs:**
- `output_video`: Video with colored mask overlays
- `num_frames_processed`: Total frames processed
- `num_objects_found`: Number of objects tracked

### SAM3.1 Multiplex Video Segmentation (NEW)

The SAM3.1 Multiplex Video node uses Object Multiplex for ~7x faster multi-object tracking:

1. **Add the "SAM3.1 Multiplex Video" node** to your workflow
2. **Connect a video** to the `input_video` input
3. **Enter text prompts** for multiple objects (comma-separated, e.g., "person, car, dog")
4. **Configure optional settings**:
   - `prompt_frame`: Frame index to apply the initial prompts (default: 0)
   - `mask_opacity`: Opacity of mask overlays (0.0-1.0)
   - `use_torch_compile`: Enable for ~31 FPS on H100 (requires initial compilation time)
5. **Run the node** to generate a video with segmentation masks

**Outputs:**
- `output_masks`: List of individual mask videos (one per object)
- `output_composite`: Video with all colored mask overlays
- `num_frames_processed`: Total frames processed
- `num_objects_found`: Number of objects tracked

### Selective Matte (Labs)

Click a subject, track it through a video with SAM3.1, and render its matte. Ported from [Griptape Selective Matte](https://github.com/Amaru-Zeas/griptape-nodes-library-selective-matte) by Amaru Zeas-Sigüenza. The click picker is the PointPicker widget from the Griptape Nodes Point Select library, which installs automatically with this library.

```text
Load Video ─────────────────────→ Source
Any whole-frame matte (optional) → Alpha
                                  Selective Matte
                                    Plate ──→ Frame Compare / Plate
                                    Mask ───→ Frame Compare / Mask
```

1. Connect a video. Optionally connect a grayscale whole-frame matte of the same clip to **Alpha**, from any matting model (an LTX-2.5 Alpha-Gen render, for example). Its fine edge detail, like hair, is kept inside the selection.
2. Click the subject; add exclude points on anything it should not include. Points can go on any frame.
3. **Preview mask** shows SAM3.1's mask on the current frame. **Track subject** propagates it through the clip in both directions. **Render alpha** tracks if needed, refines edges with ViTMatte, and blends in the connected **Alpha**. Without one, the Mask is the refined selection.

**Plate** is the source resized to the processing resolution shown in the picker header, and **Mask** is the finished alpha video at the same size. **Custom resize** fits the plate inside a smaller box for test renders.

| Component | Model |
| --- | --- |
| Selection and tracking | [SAM3.1](https://huggingface.co/facebook/sam3.1) multiplex checkpoint |
| Edge refinement | [ViTMatte Base](https://huggingface.co/hustvl/vitmatte-base-composition-1k) |
| Whole-frame alpha (optional) | Whatever produced the connected **Alpha** video; it needs the Source's framing and frame count |

SAM3.1 runs in this library's execution environment. To use a separate SAM3.1 install instead, set **Processing settings → sam_python** to that environment's Python. SAM is unloaded before ViTMatte runs so the two never share GPU memory.

`tests/smoke_sam31.py` runs one frame through the real SAM3.1 backend on a GPU (`--help` for arguments).

## Node Parameters

### SAM3 Segment Image

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `input_image` | ImageArtifact | Input image to segment | Required |
| `text_prompt` | String | Description of objects to segment | Required |
| `max_masks` | Integer | Maximum masks to return (1-100) | 10 |
| `score_threshold` | Float | Minimum confidence score (0.0-1.0) | 0.5 |

### SAM3 Segment Video

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `input_video` | VideoUrlArtifact | Input video to segment | Required |
| `text_prompt` | String | Description of objects to segment | Required |
| `prompt_frame` | Integer | Frame index for initial prompt | 0 |
| `mask_opacity` | Float | Mask overlay opacity (0.0-1.0) | 0.4 |

### SAM3.1 Multiplex Video (NEW)

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `input_video` | VideoUrlArtifact | Input video to segment | Required |
| `text_prompts` | String | Comma-separated list of objects to segment | Required |
| `prompt_frame` | Integer | Frame index for initial prompts | 0 |
| `mask_opacity` | Float | Mask overlay opacity (0.0-1.0) | 0.4 |
| `use_torch_compile` | Boolean | Enable torch.compile for faster inference | false |

## Use Cases

### Object Isolation
Extract specific objects from images for compositing, editing, or analysis.

### Video Object Tracking
Track and segment objects across video frames for visual effects or analysis.

### Content Creation
Create masked overlays for presentations, thumbnails, or social media content.

### Data Annotation
Generate segmentation masks for machine learning dataset preparation.

### Visual Analysis
Identify and highlight specific objects in images or video footage.

## Technical Details

### Dependencies

The library includes the following ML dependencies:
- PyTorch 2.7.0+ with CUDA support
- TorchVision 0.22.0+ for image processing
- SAM3 from Meta's official repository
- OpenCV for video processing
- Triton for GPU kernel optimization

### Model Architecture

SAM3 (Segment Anything with Concepts) extends the original SAM architecture with:
- Text-based prompt understanding via integrated language model
- Concept-aware segmentation for natural language queries
- Video propagation for temporal consistency across frames
- Multi-GPU support for efficient inference

SAM3.1 adds Object Multiplex architecture:
- Shared-memory approach for joint multi-object tracking
- ~7x speedup at 128 objects on a single H100 GPU
- Batches objects into fixed-capacity buckets (16 objects per bucket)
- Flash Attention 3 and torch.compile support (~31 FPS compiled)

### Performance Optimization

- **TF32 Enabled**: Automatic TF32 precision for Ampere+ GPUs
- **GPU Memory Management**: Efficient VRAM usage with model caching
- **Video Processing**: Frame extraction and encoding optimized for throughput

## Troubleshooting

### Common Issues

#### "SAM3 library not installed"
**Solution**: The library auto-installs on first load. Check the console logs for installation progress or errors. Ensure you have internet connectivity for downloading dependencies.

#### "Access denied" or "Model not found"
**Solution**:
- Request access to the SAM3 model at [facebook/sam3](https://huggingface.co/facebook/sam3)
- Verify your HF_TOKEN is set correctly in Model Management settings

#### "CUDA out of memory"
**Solutions**:
- Close other GPU-intensive applications
- Reduce input image/video resolution
- Ensure no other models are loaded in memory

#### Video output not playing
**Solution**: The output video uses H.264 encoding for broad compatibility. If playback issues occur, try opening with VLC or another media player that supports MP4.

#### Slow performance
**Solutions**:
- Ensure CUDA is available (check logs for GPU detection)
- For video, shorter clips process faster
- First run downloads model weights (~2GB), subsequent runs are faster

### Debug Mode

Check the node's `logs` output for detailed information including:
- Model loading status
- Segmentation progress
- Number of objects detected
- Processing time per frame

## Support

- **Issues**: [GitHub Issues](https://github.com/griptape-ai/griptape-nodes-library-sam3/issues)
- **Griptape Community**: [Griptape Discord](https://discord.com/invite/rpWWNmgGv9)
- **Documentation**: [Griptape Nodes Docs](https://github.com/griptape-ai/griptape-nodes)

## Related Projects

- [Griptape Framework](https://github.com/griptape-ai/griptape)
- [Griptape Nodes](https://github.com/griptape-ai/griptape-nodes)
- [SAM3 by Meta](https://github.com/facebookresearch/sam3)

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

---

Made with love for the Griptape community
