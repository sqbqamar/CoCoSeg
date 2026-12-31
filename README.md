# CoCoSeg: joint conformal prediction for segmentation and clinical measurements

Code and data for the paper

> **CoCoSeg: Joint Conformal Prediction for Medical Image Segmentation and Derived Clinical Measurements**
> Saqib Qamar¹, Parvez Ahmad², Ziyang Wang³
> Manuscript submitted to the IEEE Journal of Biomedical and Health Informatics.

¹ Department of Intelligent Systems, KTH Royal Institute of Technology, Stockholm, Sweden  
² Auckland Bioengineering Institute, University of Auckland, Auckland, New Zealand  
³ School of Computer Science and Digital Technologies, Aston University, Birmingham, UK  
Contact: sqama@kth.se

![The construction on one echocardiography patient](docs/overview.png)

A segmentation network draws a contour; clinicians read numbers from it. CoCoSeg returns, for every case,
an inner and an outer contour **and** a region for the clinical measurements, and guarantees with one
calibrated threshold that the reference contour lies between the two contours and the true measurements lie in
the region, together, with a chosen probability. The band between the contours is the sublevel set of a score
that is convex in the mask, so its shape can be learned, and it is joined with the input-convex measurement
score of [CoCoNet](https://arxiv.org/abs/2610.24246). Any segmentation network can be used.

## Supplementary material

[`Supplementary_Material.pdf`](Supplementary_Material.pdf) is the Supplementary Material of the paper: further
statements with proofs, all settings, further results and cases, and a record of which analyses were planned and which
were added later. The paper cites its sections, tables and figures as S1, S2, ...

## Results at 90 % target coverage

Mean width of the band over 200 calibration/test splits of the held-out cases, against the narrowest fixed
construction; 95 % paired bootstrap interval of the reduction. Generated from `CoCoSeg/results/conformal/*/tables.json`.

| Data | Learned band (px) | Best fixed band (px) | Narrower by | Coverage of ours |
|---|---|---|---|---|
| Colonoscopy (PraNet benchmark) | 40.4 | 66.9 (scaled margin) | 39.6 % [26.4, 46.9] | 90.0 % |
| Dermoscopy (ISIC 2018) | 49.9 | 81.6 (mixed) | 38.9 % [33.0, 42.6] | 90.1 % |
| Echocardiography (CAMUS) | 31.8 | 34.6 (margin) | 8.0 % [-6.3, 25.5] | 90.4 % |
| Fundus (REFUGE) | 25.1 | 27.3 (margin) | 8.1 % [4.4, 13.0] | 89.8 % |

The paper reports where learning the shape pays and where it does not (echocardiography), the measurement
regions, the joint reports, coverage within groups and under a change of population.

![Bands of a fixed margin (top) and of the learned score (bottom)](docs/bands.png)

## Contents

| Path | What it is |
|---|---|
| `Supplementary_Material.pdf` | the Supplementary Material of the paper (sections, tables and figures S1, S2, ...) |
| `CoCoSeg/cocoseg/` | the method: `band.py` (band score), `regions.py` (measurement scores), `run_conformal.py` (learning and tabulation), `evaluate.py` (calibration and test), `segnet.py`, `train_seg.py`, `run_seg.py` (segmentation), `prepare.py`, `measures.py`, `accuracy.py`, `diagnose.py`, `ef_variant.py`; added before submission: `certify.py` (certified ranges of measurements and indices), `verify_cert.py` (independent check of these ranges), `budget.py` (tuned split of the error rate between two calibrations), `dupcheck.py` (near-duplicate audit of the polyp images, needs the images) |
| `CoCoSeg/results/` | stored scores, tabulated set sizes and result files of every data set |
| `CoCoSeg/scripts/` | download, training and evaluation in one go; `checks/` holds separately written code that recomputes scores, coverage and sizes |
| `units/<data>.csv` | every case: role (development fold or held-out), reference and predicted measurements, score under every method |
| `units/check_coverage.py` | recomputes the coverage of every method from these files alone (needs numpy only) |
| `paper/` | scripts that write the tables and figures of the paper, and the plotted values (`figures/source_data`) |
| `WEIGHTS.md` | the trained networks: where to get them and their checksums |

## Recompute the conformal results (no graphics card, no images)

    git clone https://github.com/sqbqamar/CoCoSeg.git
    cd CoCoSeg                                 # the repository
    pip install -r requirements.txt
    cd CoCoSeg                                 # the code folder inside it
    python -m cocoseg.evaluate polyp           # or isic, camus, refuge
    python -m cocoseg.ef_variant               # echo with the EF as a fifth coordinate
    python ../paper/make_tables.py
    python ../units/check_coverage.py          # coverage from the CSV files alone

`evaluate` repeats the 200 calibration/test splits and the paired bootstrap from the stored scores and the stored
certified ranges (`certified.npz`). The row of the empirical copula is the one exception: it needs the code of CoCoNet
and the full run below, as do `python -m cocoseg.certify <data>`, which recomputes the certified ranges, and
`python -m cocoseg.verify_cert <data>`, which checks them with separately written code.

## Run everything from the images

1. Get the code released with CoCoNet (Moradi et al., ICLR 2027, [arXiv:2610.24246](https://arxiv.org/abs/2610.24246))
   and put it in a folder `CoCoNet-code` next to `CoCoSeg`; the baselines and the input-convex network come from it.
2. Create a Python environment `.venv` next to `CoCoSeg` and install `requirements.txt`.
3. On Windows with a graphics card of 8 GB:

       CoCoSeg/scripts/download_data.ps1
       CoCoSeg/scripts/train_all.ps1           # or place the trained networks, see WEIGHTS.md
       CoCoSeg/scripts/run_all_conformal.ps1
       python -m cocoseg.ef_variant            # from CoCoSeg/
       python paper/make_figures.py

   Every stage is cached and can be interrupted. On other systems call the modules directly:
   `python -m cocoseg.prepare`, `run_seg`, `accuracy`, `run_conformal`, `budget`, `certify`, `verify_cert`, `evaluate`, `diagnose`.

## Data

The images and annotations are not part of this repository; they remain under the licences of their providers:
the PraNet polyp benchmark (Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, CVC-300, ETIS-LaribPolypDB), ISIC 2018 Task 1,
CAMUS and REFUGE. `CoCoSeg/scripts/download_data.ps1` holds the addresses they were taken from. The ISIC 2018
training images were taken from the ISIC 2019 release, which contains them under the same identifiers. The
files in `units/` and `CoCoSeg/results/` hold values derived from them (identifiers, measurements, scores).

## Citation

    @misc{qamar2026cocoseg,
      title  = {CoCoSeg: Joint Conformal Prediction for Medical Image Segmentation and Derived Clinical Measurements},
      author = {Qamar, Saqib and Ahmad, Parvez and Wang, Ziyang},
      note   = {Manuscript submitted to the IEEE Journal of Biomedical and Health Informatics},
      url    = {https://github.com/sqbqamar/CoCoSeg},
      year   = {2026}
    }

Please also cite CoCoNet (see its repository) and the data sets you use.

## Licence

MIT, see `LICENSE`. The code of CoCoNet is not included and keeps its own licence.

## Use of AI

An AI system (Claude, Anthropic) wrote the code, ran the experiments, produced the figures and tables and
drafted the paper; see the Acknowledgment of the paper.
