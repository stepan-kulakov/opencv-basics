# opencv-basics

A small Computer Vision project in Python. It takes an image and applies basic OpenCV operations: grayscale conversion, Gaussian blur, edge detection with the Canny algorithm and face detection with a Haar cascade.

## What it does

- Loads an image and scales it down to a maximum width of 1000 pixels
- Converts it to grayscale and blurs it to reduce noise
- Finds edges with the Canny algorithm
- Finds frontal faces and draws green boxes around them
- Saves all four results as PNG files

## Results

Input photo with people (`images/people.jpg`):

```
> python process.py images\people.jpg -o output\people
Image size: 1000x666
Faces found: 3
```

| Grayscale | Edges | Faces |
|---|---|---|
| ![Grayscale](output/people/gray.png) | ![Edges](output/people/edges.png) | ![Faces](output/people/faces.png) |

Landscape photo (`images/landscape.jpg`):

```
> python process.py images\landscape.jpg -o output\landscape
Image size: 1000x1500
Faces found: 0
```

| Grayscale | Edges |
|---|---|
| ![Grayscale](output/landscape/gray.png) | ![Edges](output/landscape/edges.png) |

Sample photos are from Pexels, which allows free use.

I tuned `FACE_MIN_NEIGHBORS` to 8. With the default value of 5 the model marked 2 false faces on the landscape photo. A higher value removes false detections, but too high a value can miss real faces.

## Requirements

- Python 3.10 or newer
- `opencv-python` version 4 (listed in `requirements.txt`). Version 5 does not include the face detection model.

## How to run (Windows, PowerShell)

```
git clone https://github.com/stepan-kulakov/opencv-basics.git
cd opencv-basics
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python process.py images\people.jpg
```

Use `-o` to choose the output folder, for example `python process.py images\landscape.jpg -o output\landscape`. Use a file path with Latin letters only, because OpenCV cannot read other characters in paths on Windows.

## How it works

1. `cv2.imread` loads the image as an array of pixels. OpenCV stores colors in BGR order.
2. `cv2.cvtColor` converts it to grayscale, and `cv2.GaussianBlur` smooths it so that small noise is not detected as edges.
3. `cv2.Canny` finds places where brightness changes sharply. Two thresholds decide which edges are kept.
4. `cv2.CascadeClassifier` runs a pre-trained Haar cascade model. It slides a window of different sizes over the image and looks for facial features. `scaleFactor` controls the window size steps and `minNeighbors` removes weak detections.

## Limitations

The Haar cascade finds only faces that look straight into the camera. It can miss turned or small faces and can sometimes mark objects that are not faces. Modern deep learning detectors are more accurate, and trying one is my next step.

## Project structure

| File | Purpose |
|---|---|
| `process.py` | The whole program: loading, processing, face detection, saving |
| `images/` | Input photos |
| `output/` | Results generated for the sample photos |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Keeps `.venv/` and `__pycache__/` out of Git |

## What I learned

- How an image is stored as an array of pixels
- Basic image processing with OpenCV: grayscale, blur, edges
- Face detection with a pre-trained Haar cascade and its limits
- Reading command-line arguments with `argparse`
- Working with Git and GitHub