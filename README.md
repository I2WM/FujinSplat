<a id="top"></a>

<div align="center">

<h1>FujinSplat: Seeing Through Smoke with RAW-Domain Novel-View Synthesis</h1>

<img src="assets/readme/cover.jpg" alt="FujinSplat: Seeing Through Smoke with RAW-Domain Novel-View Synthesis, over the cover illustration of Fujin" width="100%">

<p>
  <a href="https://github.com/ppg94">Gengjia Chang</a><sup>1</sup>,
  <a href="https://cuiziteng.github.io/">Ziteng Cui</a><sup>2</sup>, and
  <a href="https://shuhongll.github.io/">Shuhong Liu</a><sup>2</sup>
</p>

<p>
  <sup>1</sup>Hefei University of Technology &nbsp;
  <sup>2</sup>The University of Tokyo
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.06017"><img src="assets/readme/badge-paper.png" height="36" alt="Paper on arXiv"></a>
  <a href="https://i2wm.github.io/FujinSplat/"><img src="assets/readme/badge-project.png" height="36" alt="Project page"></a>
  <a href="https://i2wm.github.io/FujinSplat/#video"><img src="assets/readme/badge-video.png" height="36" alt="Video"></a>
</p>

</div>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#resources">Resources</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#usage">Usage</a>
  <br>
  <a href="#code-and-paper">Code and paper</a> &nbsp;·&nbsp;
  <a href="#license">License</a> &nbsp;·&nbsp;
  <a href="#acknowledgments">Acknowledgments</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<a id="overview"></a>

## <img src="assets/readme/emblem.png" alt="FujinSplat emblem" width="28" height="28"> Overview

Indoor smoke is lit by the room. In linear RAW, each view is attenuated by one transmission and receives a veil of
a single color that follows the light sources, and the light ratio sets how much light must be removed. FujinSplat
therefore removes smoke by rescaling what the camera recorded: for each RAW view, a small network predicts a
low-resolution gain field and one transmission, fixed ISP-style operators apply them, and 3D Gaussian splatting
fuses the corrected views in linear RAW. The corrected views contain no generated content.

<p align="center">
  <img src="assets/readme/overview.jpg" alt="Overview of FujinSplat: simulated training pairs in camera RAW, the per-view removal with a base gain and a detail gain, and 3D Gaussian splatting of the corrected views in linear RAW" width="100%">
</p>

This repository contains the code of the main experiments of the paper: the network and the operator, training on
simulated pairs, correction of the RealX3D smoke scenes, reconstruction with Gaussian splatting in linear RAW, and
the evaluation protocol.

<a id="resources"></a>

## 📂 Resources

| Resource | Contents | Link |
| --- | --- | --- |
| Project page | Fly-throughs, findings, the method step by step, the methods at the same novel views | [Explore FujinSplat](https://i2wm.github.io/FujinSplat/) |
| Paper | arXiv:2609.06017 | [Read the paper](https://arxiv.org/abs/2609.06017) |
| Video | Narrated overview of the paper | [Watch the video](https://i2wm.github.io/FujinSplat/#video) |
| Smoke simulation scripts | Light-aware smoke synthesis in camera RAW | [Source](simulation/) · [Commands](#generate-simulated-pairs) |

<a id="installation"></a>

## 📦 Installation

```bash
conda create -n fujinsplat python=3.9 -y
conda activate fujinsplat
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
```

Reconstruction also needs the rasterizer and the k-nearest-neighbour extension of the reference implementation of
3D Gaussian splatting. The rasterizer must be a version with the antialiasing setting (October 2024 or later):

```bash
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting
pip install gaussian-splatting/submodules/diff-gaussian-rasterization gaussian-splatting/submodules/simple-knn
```

Then check the environment:

```bash
python scripts/check_env.py            # add --lpips to also build the LPIPS network of the evaluation
```

Verified stack: Python 3.9, PyTorch 2.0.1 + CUDA 11.8, NumPy 1.26, on NVIDIA V100 and RTX 8000 GPUs.
`requirements.txt` pins the versions the code was run with; `pyproject.toml` declares looser bounds.

<a id="usage"></a>

## 🚀 Usage

### Generate simulated pairs

The [simulation scripts](simulation/) contain the generation code for the eight folds. Running them requires
the original simulator helpers `am_lib` and `conv_srgb` on `PYTHONPATH`, with the helper paths configured for
your experiment workspace. That workspace supplies the calibrated `real_bank.json`, fold content and validation
lists, and preprocessed RAW images, HDRI crops, and depth maps.

```bash
export PYTHONPATH="/absolute/path/to/simulator_helpers${PYTHONPATH:+:$PYTHONPATH}"
python simulation/gen_tied.py --mode fold --fold Hinoki --n 1500 --out "$PWD/runs/simulation/Hinoki"
python simulation/gen_f8.py --mode fold --fold Akikaze --n 1500 --out "$PWD/runs/simulation/Akikaze"
```

Use `gen_f8.py` for Akikaze, Futaba, Koharu, Midori, Natsume, Shirohana, and Tsubaki. Each command writes
per-pair images, RAW labels, and metadata. The training script takes a packed fold in the format described
in [simdata.py](fujinsplat/simdata.py).

### Train, reconstruct, and evaluate

A scene goes through five steps. Training is cross-validated by scene: the network that corrects a scene is trained
on the simulated pairs of the fold in which that scene is held out.

| Step | Script | Needs |
| --- | --- | --- |
| 1. Train the network of one fold | `scripts/train.py` | the simulated pairs of the fold (coming soon) |
| 2. Correct the hazy RAW training views | `scripts/correct.py` | RealX3D and the checkpoint of the fold |
| 3. Reconstruct with Gaussian splatting in linear RAW and render the novel views | `scripts/reconstruct.py` | the corrected views |
| 4. Fit the per-scene ISP that develops the renderings | `scripts/fit_isp.py` | RealX3D |
| 5. Evaluate against the clean novel views | `scripts/evaluate.py` | the renderings and the per-scene ISPs |

<details>
<summary><strong>🏋️ Commands for one scene</strong></summary>

**1. Train the network of one fold** on its simulated pairs (10,000 iterations, 20 to 40 minutes on one V100):

```bash
python scripts/train.py --fold-dir <simulated pairs of the fold> --fold Hinoki --out runs/train/Hinoki
```

The checkpoint with the lowest image loss on the noisy simulated validation pairs is written to
`runs/train/Hinoki/result.json`. The format of a fold directory is described in `fujinsplat/simdata.py`.

**2. Correct the hazy RAW training views** of the scene:

```bash
python scripts/correct.py --realx3d <RealX3D> --scene Hinoki --ckpt <checkpoint> --out runs/corrected/Hinoki
```

**3. Reconstruct the scene** with Gaussian splatting in linear RAW and render its novel views (we use the seeds
190087, 2 and 3):

```bash
python scripts/reconstruct.py --realx3d <RealX3D> --scene Hinoki --images runs/corrected/Hinoki \
    --out runs/gs/Hinoki_190087 --seed 190087
```

**4. Fit the per-scene ISP** that develops the linear RAW renderings; it maps the hazy RAW training captures of
the scene to its hazy camera JPEGs:

```bash
python scripts/fit_isp.py --realx3d <RealX3D> --scene Hinoki --out runs/isp/Hinoki_isp.pt
```

**5. Evaluate** PSNR, SSIM and LPIPS against the clean novel views:

```bash
python scripts/evaluate.py --realx3d <RealX3D> --isp-dir runs/isp \
    --renders "runs/gs/{scene}_{seed}/it18000/test" --scenes Hinoki --seeds 190087 2 3 --out runs/scores.json
```

</details>

<a id="code-and-paper"></a>

## 🔗 Code and paper

| Paper | Code |
| --- | --- |
| Operator, Eq. (4): block means, base gain, detail gain | `fujinsplat/removal.py` (`forward`) |
| Band weights w_b, rules next to light sources | `fujinsplat/removal.py` (`compose`, `correct`) |
| Predictor (U-Net, 1.8M parameters) | `fujinsplat/network.py` |
| RAW normalization, input encoding, clipping | `fujinsplat/common.py` |
| Display encoding Gamma of Eq. (5) | `fujinsplat/display.py` |
| Training objective, Eq. (5), and schedule | `scripts/train.py` |
| Noise model and known noise | `fujinsplat/noise.py`, `fujinsplat/assets/noise_fits.json` |
| Simulated pairs: augmentation and noise | `fujinsplat/simdata.py` |
| Reconstruction in linear RAW | `fujinsplat/reconstruct.py` |
| Per-scene ISP and metrics of the evaluation | `fujinsplat/isp.py`, `fujinsplat/metrics.py` |

<a id="license"></a>

## 📜 License

| Part | License |
| --- | --- |
| The code of this repository | MIT (`LICENSE`) |
| `fujinsplat/gs/`, taken from the [reference implementation of 3D Gaussian splatting](https://github.com/graphdeco-inria/gaussian-splatting) with only its imports changed | Gaussian-Splatting License, for non-commercial research and evaluation use (`fujinsplat/gs/LICENSE.md`) |

<a id="acknowledgments"></a>

## 🙏 Acknowledgments

This work was partially supported by JST Moonshot R&D Grant Number JPMJPS2011 and by the New Energy and Industrial
Technology Development Organization (NEDO) under project JPNP26007. Ziteng Cui was supported by JSPS KAKENHI Grant
Number JP26K21296. Shuhong Liu was supported by JST BOOST, Japan Grant Number JPMJBS2418.

The encoder of the predictor follows [ConvIR](https://github.com/c-yn/ConvIR), and the reconstruction builds on the
[reference implementation of 3D Gaussian splatting](https://github.com/graphdeco-inria/gaussian-splatting). We
evaluate on RealX3D.

<a id="citation"></a>

## 📚 Citation

If you find this work useful, please cite:

```bibtex
@misc{chang2026fujinsplat,
  title         = {{FujinSplat: Seeing Through Smoke with RAW-Domain Novel-View Synthesis}},
  author        = {Chang, Gengjia and Cui, Ziteng and Liu, Shuhong},
  year          = {2026},
  eprint        = {2609.06017},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2609.06017}
}
```

---

<p align="center">
  <strong>Seeing through smoke.</strong><br>
  <a href="https://i2wm.github.io/FujinSplat/">Explore the project</a> &nbsp;·&nbsp;
  <a href="#top">Back to top ↑</a>
</p>
