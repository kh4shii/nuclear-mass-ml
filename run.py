"""Run every test, print the numbers, save results.json and the figures."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from masses import MODELS, SEED, fit_drop, read_ame, rmse

old = read_ame("data/ame2016.txt", 2016)
new = read_ame("data/ame2020.txt", 2020)
results = {"n_2016": len(old), "n_2020": len(new)}
COLOR = {"liquid drop": "#257de0", "+ ridge": "#f47230", "+ boosted trees": "#00b894"}


def score(train, test):
    return {k: rmse(make().fit(train).predict(test), test.BE)
            for k, make in MODELS.items()}


def show(title, row):
    print(f"{title:48s}", "  ".join(f"{k}: {v:.2f}" for k, v in row.items()))


# --- 1. random split against block split -----------------------------------
# In a random split a test nucleus has its neighbours in the training set.
# Blocks of 10x10 in (Z, N) keep most neighbours together.
def cross_val(splitter, groups=None):
    pred = {k: np.zeros(len(old)) for k in MODELS}
    for tr, te in splitter.split(old, groups=groups):
        for k, make in MODELS.items():
            pred[k][te] = make().fit(old.iloc[tr]).predict(old.iloc[te])
    return {k: rmse(p, old.BE) for k, p in pred.items()}

print("RMS error of the binding energy, MeV")
results["random_cv"] = cross_val(KFold(5, shuffle=True, random_state=SEED))
show("1a. random 5-fold", results["random_cv"])
blocks = (old.Z // 10) * 100 + old.N // 10
results["block_cv"] = cross_val(GroupKFold(5), blocks)
show("1b. 5-fold with 10x10 blocks", results["block_cv"])

# --- 2. nuclei that were measured only after AME2016 -----------------------
seen = set(zip(old.Z, old.N))
is_new = np.array([(z, n) not in seen for z, n in zip(new.Z, new.N)])
later = new[is_new]
results["n_new"] = len(later)
results["new_in_2020"] = score(old, later)
show(f"2.  {len(later)} nuclei new in AME2020", results["new_in_2020"])

# --- 3. whole heavy region held out ----------------------------------------
heavy = new.Z >= 84
results["n_heavy"] = int(heavy.sum())
results["heavy"] = score(new[~heavy], new[heavy])
show(f"3.  {heavy.sum()} nuclei with Z >= 84 held out", results["heavy"])

# --- 4. error against distance from the training nuclei --------------------
# Remove the 8 outer isotopes on each side of every chain, then walk outwards.
EDGE = 8
n_chain = new.groupby("Z").N.transform("size")
long = new[n_chain >= 2 * EDGE + 5].sort_values(["Z", "N"]).copy()
from_left = long.groupby("Z").cumcount()
from_right = long.groupby("Z").cumcount(ascending=False)
long["step"] = np.maximum(EDGE - np.minimum(from_left, from_right), 0)
core = long[long.step == 0]
fits = {k: make().fit(core) for k, make in MODELS.items()}
curve = pd.DataFrame({k: {s: rmse(m.predict(g), g.BE)
                          for s, g in long[long.step > 0].groupby("step")}
                      for k, m in fits.items()})
results["n_core"] = len(core)
results["distance"] = {k: [round(v, 3) for v in curve[k]] for k in curve}
print(f"\n4.  error against steps outside the core ({len(core)} training nuclei)")
print(curve.round(2).to_string())

# --- 5. proton separation energies of proton-unbound nuclei ----------------
be = {(z, n): b for z, n, b in zip(new.Z, new.N, new.BE)}
sp = np.array([be[z, n] - be.get((z - 1, n), np.nan) for z, n in zip(new.Z, new.N)])
hide = sp < 1.0                                   # keep these out of training
unbound = new[(sp < 0) & (new.Z >= 50)]
parent = unbound.assign(Z=unbound.Z - 1, A=unbound.A - 1)
true_sp = sp[(sp < 0) & (new.Z >= 50)]
train = new[~hide]
sp_pred = {k: (m := make().fit(train)).predict(unbound) - m.predict(parent)
           for k, make in MODELS.items()}
results["n_unbound"] = len(unbound)
results["sp_unbound"] = {k: rmse(p, true_sp) for k, p in sp_pred.items()}
results["sp_unbound_mean_error"] = {k: float(np.mean(p - true_sp)) for k, p in sp_pred.items()}
print()
show(f"5.  S_p of {len(unbound)} proton-unbound nuclei, Z >= 50", results["sp_unbound"])
show("    mean error (sign kept)", results["sp_unbound_mean_error"])


def log10_barrier(Z_daughter, A_daughter, q):
    """Exponent of the tunnelling factor, point-Coulomb barrier, l = 0."""
    mu = 938.272 * A_daughter / (A_daughter + 1)
    r_in = 1.2 * (A_daughter ** (1/3) + 1)
    x = r_in * q / (1.44 * Z_daughter)
    k = np.sqrt(2 * mu * q) / 197.327
    r_out = 1.44 * Z_daughter / q
    return 2 * k * r_out * (np.arccos(np.sqrt(x)) - np.sqrt(x * (1 - x))) / np.log(10)

# what an energy error means for the half-life, for each unbound nucleus
q = -true_sp
slope = np.array([(log10_barrier(z-1, a-1, e*0.99) - log10_barrier(z-1, a-1, e*1.01)) / (0.02*e)
                  for z, a, e in zip(unbound.Z, unbound.A, q)])
results["spread_of_true_sp"] = float(np.std(true_sp))
strong = q > 0.8            # the energies of the usual proton emitters
results["n_strong"] = int(strong.sum())
results["strong_decades_per_100keV"] = float(np.median(slope[strong]) / 10)
results["strong_share_within_factor_10"] = {
    k: float(np.mean(np.abs(p - true_sp)[strong] * slope[strong] < 1)) for k, p in sp_pred.items()}
print(f"    spread of the true values: {np.std(true_sp):.2f} MeV")
print(f"    {strong.sum()} nuclei with Q > 0.8 MeV: 100 keV is about "
      f"10^{np.median(slope[strong])/10:.1f} in half-life")
show("    their share inside a factor of 10", results["strong_share_within_factor_10"])
results["decades_per_100keV"] = float(np.median(slope) / 10)
results["keV_for_factor_10"] = float(np.median(1000 / slope))
print(f"    100 keV changes the half-life by about 10^{np.median(slope)/10:.1f}"
      f"; factor 10 needs {np.median(1000/slope):.0f} keV")
for k, p in sp_pred.items():
    ok = float(np.mean(np.abs(p - true_sp) * slope < 1))
    results.setdefault("share_within_factor_10", {})[k] = ok
show("    share inside a factor of 10", results["share_within_factor_10"])

# --- 6. where does it fail? -------------------------------------------------
m = MODELS["+ boosted trees"]().fit(old)
worst = later.assign(error=m.predict(later) - later.BE)
worst = worst.reindex(worst.error.abs().sort_values(ascending=False).index).head(6)
results["worst_new"] = worst[["Z", "N", "A", "error"]].round(2).to_dict("records")
print("\n6.  largest errors of the trees on the new nuclei (MeV)")
print(worst[["Z", "N", "A", "error"]].round(2).to_string(index=False))
results["drop_coefficients"] = [round(float(c), 3) for c in fit_drop(new)]
json.dump(results, open("results.json", "w"), indent=1)

# --- figures ----------------------------------------------------------------
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "axes.axisbelow": True,
                     "font.size": 11, "savefig.dpi": 160})
fig, ax = plt.subplots(figsize=(7, 4.2))
for k in curve:
    ax.plot(curve.index, curve[k], color=COLOR[k], lw=2, marker="o", label=k)
ax.set(xlabel="isotopes outside the training core", ylabel="RMS error (MeV)",
       title="The ML correction fades with distance", ylim=0)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/distance.png")

fig, ax = plt.subplots(figsize=(7, 4.2))
lim = [min(true_sp.min(), *(p.min() for p in sp_pred.values())) - .2,
       max(p.max() for p in sp_pred.values()) + .2]
ax.plot(lim, lim, color="#8a8a85", lw=1)
for k, mark in zip(sp_pred, "osD"):
    ax.scatter(true_sp, sp_pred[k], s=36, marker=mark, color=COLOR[k], label=k,
               edgecolor="white", lw=.6)
ax.set(xlabel="measured S_p (MeV)", ylabel="predicted S_p (MeV)",
       title="Proton-unbound nuclei, none used in training")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/sp_unbound.png")
