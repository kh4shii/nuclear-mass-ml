# Machine learning corrections to nuclear masses

The liquid-drop formula gets nuclear binding energies wrong by about 3 MeV, and that error has a clear pattern. A model trained on known nuclei can learn it. The open question is what happens for nuclei far from the training set, because those are the ones we want to predict.

I tested this in two ways. First I measured how the error grows with distance from the training nuclei. Then I checked whether the corrected masses are good enough to give proton separation energies near the drip line, which matter for proton radioactivity, the subject of my MSc.

## Data and models

The data are the measured masses in AME2016 (2408 nuclei) and AME2020 (2457 nuclei), with Z and N of at least 8. Values marked `#` in the tables are estimates, so I left them out.

The baseline is a five-term liquid-drop formula fitted to the training nuclei. Ridge regression and boosted trees then learn what is left over. Their inputs are Z, N, the distance to the nearest magic numbers and whether Z and N are odd or even. I fixed the settings before running the tests.

## Results

RMS error in the binding energy, in MeV:

| Test | liquid drop | + ridge | + trees |
|---|---|---|---|
| Random 5-fold | 3.10 | 0.70 | 0.41 |
| 5-fold, 10x10 blocks in (Z, N) | 3.31 | 1.26 | 1.16 |
| 71 nuclei new in AME2020 | 3.12 | 0.90 | 0.59 |
| 437 nuclei with Z >= 84, held out | 8.13 | 5.69 | 5.00 |

The random split looks best because almost every test nucleus has a neighbour in the training set. When whole blocks are held out, the tree error is nearly three times larger.

![Error against distance](figures/distance.png)

For this plot I removed the eight outermost isotopes on each side of every chain and walked outwards from the core. The trees go from 0.52 MeV at the first step to 4.00 MeV at the eighth, where the liquid drop alone has 5.32 MeV. From the seventh step on, ridge is worse than no correction at all: its cubic terms run away outside the data.

### Proton separation energies

Here I took every nucleus with S_p below 1 MeV out of the training set and predicted the 53 proton-unbound nuclei with Z >= 50. The RMS error is 0.49 MeV for the liquid drop, 0.34 for ridge and 0.38 for the trees.

That is too large to be useful. The measured values only spread by 0.36 MeV. For the 15 nuclei with Q above 0.8 MeV, a simple barrier estimate says that 100 keV changes the half-life by a factor of about 30, and neither ML model gets any of the 15 within a factor of 10.

## What to keep in mind

Many people have worked on this problem, and models that start from a better mass formula do much better than mine. I give the magic numbers to the model, so it did not find them. Most nuclei that are new in AME2020 sit right next to known ones, which makes that test easier than it sounds. The worst misses among them, up to 1.8 MeV, are around Z = 20 to 22 and N = 35 to 38. The half-life estimate uses a point-Coulomb barrier with l = 0 and only gives the size of the effect.

## Running it

```
pip install -r requirements.txt
python get_data.py
python run.py
```

This takes less than a minute and writes all numbers to `results.json`.

## Data source

W.J. Huang et al., Chinese Physics C 45, 030002 (2021) and M. Wang et al., Chinese Physics C 45, 030003 (2021) for AME2020; Chinese Physics C 41, 030002 and 030003 (2017) for AME2016. I found no licence for the tables, only a request to cite the papers, so `get_data.py` downloads them (from the copies in the [OpenMC](https://github.com/openmc-dev/openmc) repository) and they are not stored here. The code is under the MIT licence.
