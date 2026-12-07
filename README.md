# AI Shot Evaluation

**Developer:** Evan Wright

## Abstract

Young lacrosse players model their shooting form after professionals, but have no
objective way to see how close they are. This project compares a video of a
player's shot to a professional's. A pretrained pose estimator turns each video
frame into body measurements. Machine learning models trained on those
measurements find the stages of the shot (load, step, release, follow-through).
Uniform-cost search then lines up the player's shot with the pro's, and the
matched frames are compared stage by stage to grade the shot and show where
it differs most from the pro's.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# pretrained pose model (~30 MB)
mkdir -p data/models
curl -L -o data/models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

You will also need to make a `data/raw` directory and add the three videos to it, named exactly like this:

- `baum.mp4`: Peter Baum, [youtube.com/watch?v=Z1PEbo-Y8P4](https://www.youtube.com/watch?v=Z1PEbo-Y8P4)
- `harrison.mp4`: Kyle Harrison, [youtube.com/watch?v=Isx_91Uu4p4](https://www.youtube.com/watch?v=Isx_91Uu4p4)
- `okeef.mov`: Mac O'Keefe

The shots used from each video are listed in `data/manifest.csv`.

## Run

```bash
.venv/bin/python code/pose.py         # pose model on every frame (slow, run once)
.venv/bin/python code/preprocess.py   # fill gaps, normalize, handedness
.venv/bin/python code/features.py     # per-frame shot measurements
.venv/bin/python code/overlay.py      # skeleton videos to check tracking by eye
.venv/bin/python code/label.py <shot_id>   # mark where each shot stage starts
.venv/bin/python code/eda.py          # stage counts + feature plots -> resources/eda
.venv/bin/python code/train.py        # train + test stage models -> resources/results
.venv/bin/python code/compare.py okeef_back harrison_back   # UCS + per-stage grade vs the pro
```
