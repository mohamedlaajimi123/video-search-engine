# Video Search Engine

A powerful video search engine that extracts frames from videos and enables natural language searching using AI-powered semantic understanding.

## Project Overview

This video search engine allows you to:
- Extract frames from video files automatically
- Index extracted frames using AI embeddings
- Search for specific content in videos using natural language queries
- Find relevant video segments based on semantic meaning rather than just text matching

The engine uses OpenAI's CLIP model to understand both images and text in the same semantic space, enabling intuitive searching across video content.

## Features

- **Video Frame Extraction**: Automatically extract frames from video files at configurable intervals using OpenCV
- **AI-Powered Indexing**: Generate embeddings for extracted frames using the CLIP model for semantic understanding
- **Natural Language Search**: Search video frames using natural language queries (e.g., "a person running" or "sunset over mountains")
- **Fast Similarity Search**: Leverage FAISS for efficient indexing and retrieval of similar frames
- **Metadata Extraction**: Extract and process frame data for comprehensive video analysis

## Tech Stack

- **Python**: Core programming language
- **OpenCV (cv2)**: Video processing and frame extraction
- **PyTorch**: Deep learning framework
- **Transformers**: Hugging Face transformers library for CLIP model
- **CLIP (Vision-Language Model)**: OpenAI's CLIP model for image-text embeddings
- **FAISS**: Facebook AI Similarity Search for efficient vector indexing
- **Pillow (PIL)**: Image processing
- **NumPy**: Numerical computing

## Installation

### Prerequisites
- Python 3.8 or higher
- FFmpeg or similar video processing tools (for advanced video handling)
- CUDA-compatible GPU (optional, but recommended for faster processing)

### Steps

1. **Clone or navigate to the project directory:**
   ```bash
   cd video-search-engine
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   The key packages that will be installed:
   - torch
   - torchvision
   - torchaudio
   - transformers
   - pillow
   - faiss-cpu (or faiss-gpu for GPU acceleration)
   - numpy

## Usage

### 1. Extract Frames from a Video

Use `extract_frames.py` to extract frames from your video files:

```bash
python extract_frames.py
```

**Configuration:**
- Place your video file (e.g., `test_video.mov`) in the project root directory
- Edit the `extract_frames.py` script to change:
  - `video_path`: Path to your input video file
  - `output_folder`: Folder where extracted frames will be saved (default: `frames/`)
  - `step`: Frame interval (default: 30 means 1 frame every 30 frames, approximately 1 frame per second)

**Example:**
```python
extract_frames("your_video.mp4", "frames", step=30)
```

### 2. Search Extracted Frames

Use `final_search.py` to index frames and perform semantic searches:

```bash
python final_search.py
```

This script:
1. Loads the pre-trained CLIP model from OpenAI
2. Generates embeddings for all extracted frames in the `frames/` folder
3. Creates a FAISS index for fast similarity search
4. Allows you to search using natural language queries

**Example searches:**
- "a person walking"
- "sunset over water"
- "people talking in an office"
- "text on a screen"

## Workflow

1. **Extract Frames**: Run `extract_frames.py` with your video file
2. **Index Frames**: Run `final_search.py` to generate embeddings and create the search index
3. **Search**: Use natural language queries to find relevant frames in your video

## License

MIT License

This project is open source and available under the MIT License. See the LICENSE file for details.
