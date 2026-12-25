# Football 3D: players and ball from six fixed cameras

[Paper (PDF)](paper/touch_or_bounce.pdf) · [Kaggle notebook](notebooks/football_3d_issia_kaggle.ipynb) · [How it works](#how-it-works) · [Results](#results) · [Run it](#run-it)

![3D reconstruction of a real match, rendered from a virtual camera](docs/demo.gif)

*A real match, reconstructed in 3D and rendered from a virtual camera. Every pose, every position and the ball path come from the videos.*

Six synchronised Full-HD cameras film a football match. This project turns them into:

- **3D players**: a full body for every player and official, in every frame;
- **a 3D ball** that follows physics: it flies, rolls, bounces, and changes direction only when something touches it;
- **touches and bounces**, with times between two frames;
- **match statistics**: distances, speeds, passes, possession.

It uses pretrained detectors only and runs on a free GPU. It works offline and is not real time.

## Why it is difficult

Players are about 95 pixels tall and the ball about 11 pixels wide. Most of the pitch is seen by only two cameras. A ball that flies past a player often looks like a touch, and a small calibration error makes players jump when they pass from one camera pair to the next.

## How it works

| Stage | Idea | Code |
|---|---|---|
| 1. Detection | YOLO26 for people and ball, RTMPose for joints and feet, motion for small balls | [`detect.py`](football3d/stages/detect.py) |
| 2. **Camera correction** | painted lines, players and the ground correct all cameras together | [`camera_correction.py`](football3d/stages/camera_correction.py) |
| 3. Matching and tracking | one identity per person over all cameras and frames | [`matching.py`](football3d/stages/matching.py), [`tracking.py`](football3d/stages/tracking.py) |
| 4. **Ball** | dynamic programming finds the events; gravity explains the path in between | [`ball.py`](football3d/stages/ball.py) |
| 5. **Body** | 30 joint parameters per player; the skin must meet the ball at a touch and avoid it otherwise | [`body_fit.py`](football3d/stages/body_fit.py) |
| 6. Output | statistics, match report, videos | [`statistics.py`](football3d/stages/statistics.py), [`render.py`](football3d/stages/render.py) |

![Height and speed of the ball](docs/ball.png)

## Results

Measured on a public 10-second clip (ISSIA, frames 1000 to 1249). There is no motion capture for this match, so the poses are tested in **hidden views**: one camera of a player is removed before any processing, and the result is compared with what that camera saw.

| | published cameras | corrected cameras |
|---|---|---|
| people tracked (true number: 25) | 28 | **25** |
| error in hidden views, median | 13.0 cm | **8.9 cm** |
| error in hidden views, 90th percentile | 40.3 cm | **21.7 cm** |

| 3D ball against annotations | smoothing filter | this method |
|---|---|---|
| median | 6.7 cm | 6.4 cm |
| 90th percentile near kicks and bounces | 22.5 cm | **12.7 cm** |

| synthetic match, exact references | free joints | body model |
|---|---|---|
| mean joint error | 10.6 cm | **8.4 cm** |
| touches found | | **5 of 5**, no false touch, at most 0.04 s off |

**What helped less.** On the real hidden views, the body model is hardly better than free joints (8.9 against 9.1 cm); its clear benefit there is plausible motion (planted feet slide at 12.0 instead of 67.7 cm/s). Physics leaves the *median* ball error almost unchanged. The camera correction makes two of the camera pairs slightly worse. The [paper](paper/touch_or_bounce.pdf) gives all numbers with confidence intervals.

## Run it

**Without a GPU of your own:** open the [notebook](notebooks/football_3d_issia_kaggle.ipynb) on Kaggle, choose *GPU T4 x2*, switch *Internet* on, and run all cells. It needs about 30 minutes.

**On your machine** (Python 3.10 or newer, `ffmpeg` and `gcc`):

```bash
pip install -e ".[gpu]"          # without a GPU: pip install -e . onnxruntime
python -m football3d --config configs/issia.yaml
```

The first run downloads the videos (about 300 MB) and the models. Detection is saved in chunks, so an interrupted run continues where it stopped. The results are in `outputs/issia`:

| File | Content |
|---|---|
| `football_3d_proof.mp4` | real camera and 3D scene side by side, through the same camera |
| `football_3d.mp4`, `football_3d_clean.mp4` | the 3D scene with and without statistics |
| `match_report.png`, `stats_*.csv`, `events.csv` | statistics |
| `reconstruction.npz`, `player_model.npz` | 3D joints, ball, body parameters |

**Your own cameras** need a calibration in the format of [SoccerNet-v3D](https://github.com/mguti97/SoccerNet-v3D). This has not been tested on other stadiums.

## Repeat the experiments

```bash
python experiments/full_run.py outputs/issia                         # reference
python experiments/full_run.py outputs/issia --ablation published    # published cameras
python experiments/hidden_views.py outputs/issia --seed 0            # hidden views, seeds 0 to 2
python experiments/calibration_ball.py                               # ball annotations outside the clip
python experiments/calibration_split.py outputs/issia                # cameras solved on the first half only
python experiments/ball_error.py                                     # ball error near events
pytest                                                               # unit tests
```

The ablations are `published`, `nooffset`, `nolock` and `nocontact`. All values of the paper are in [`paper/numbers.json`](paper/numbers.json). The synthetic match of the paper is not part of this repository. `calibration_split.py` solves the cameras again: on some images the solver stops in a poor solution (see the limitations in the paper), which is why the pipeline uses a stored correction.

## About the code

The project started as a notebook. The files in `football3d/stages` contain the same code, one stage per file, and share one namespace; [`pipeline.py`](football3d/pipeline.py) runs them in order. The package reproduces the notebook exactly.

## Limits

- Tested on **one** short clip of one match.
- Fast or hidden arms and legs can be wrong by 20 cm or more.
- All players share one body mesh, without faces, shirt numbers or stripes.
- Contacts of hands and arms with the ball are not modelled.

## Data, licences and citation

- **Videos:** ISSIA / FIGC-CNR sequences, for **non-commercial research only**. They are not included here. Please cite T. D'Orazio, M. Leo, N. Mosca, P. Spagnolo, P. L. Mazzeo, *A Semi-Automatic System for Ground Truth Generation of Soccer Video Sequences*, AVSS 2009.
- **Calibration and ball annotations:** M. Gutiérrez-Pérez, A. Agudo, *SoccerNet-v3D*, CVPR Workshops 2025.
- **Body mesh:** MakeHuman, CC0.
- **Code:** AGPL-3.0, because it uses [Ultralytics](https://github.com/ultralytics/ultralytics), which has this licence.

```bibtex
@misc{belkhir2026touch,
  author = {Belkhir, Djoud El Hak},
  title  = {Touch or Bounce? Physics-Constrained 3D Reconstruction of Football Players and Ball from Six Fixed Cameras},
  year   = {2026}
}
```

An AI assistant (Claude, Anthropic) was used extensively for the code, the experiments and the text.
