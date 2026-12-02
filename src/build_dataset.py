"""Build LIG-Bench: an LLM benchmark for laser-induced graphene (LIG) lab work.

Three tracks:
  A  Domain knowledge   - multiple choice, every answer tied to a quoted passage in a source paper
  B  Process calculations - numeric, ground truth computed in this file
  C  Real lab data       - reasoning over the authors' own CO2-laser LIG measurements,
                           including held-out resistance prediction

Run:  python src/build_dataset.py   ->  data/ligbench.jsonl, data/context_tables.md
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(ROOT, "data", "lig_measurements.csv")
OUT = os.path.join(ROOT, "data", "ligbench.jsonl")

SRC = {
    "ikram2025": "Ikram et al., Microchimica Acta 192:554 (2025)",
    "wanjari2023": "Wanjari et al., Environ. Sci. Pollut. Res. 30:42643-42657 (2023)",
    "tao2017": "Tao et al., Nature Communications 8:14579 (2017)",
    "settu2021": "Settu et al., Polymers 13:2795 (2021)",
    "wang2026": "Wang et al., IEEE Sensors Journal 26(22):33903 (2026)",
}

items = []


def add(**kw):
    items.append(kw)


# ---------------------------------------------------------------------------
# Track A - domain knowledge (MCQ). evidence = verbatim quote from the paper.
# ---------------------------------------------------------------------------
A = [
    ("A01", "mechanism",
     "When polyimide is irradiated with an infrared CO2 laser (10.6 um) to form laser-induced graphene, which effect is primarily responsible for breaking the polymer's bonds?",
     ["Direct photochemical bond scission, because a 10.6 um photon carries more energy than a C-N bond",
      "A photothermal effect: the absorbed infrared energy produces very high local temperatures",
      "Electrochemical reduction of the imide groups by charge injected from the laser",
      "Catalytic deposition of carbon from the ambient air onto the polymer surface"],
     "B", "ikram2025",
     "It is suggested that after infra-red laser irradiation, the bond as well as chain break occurred due to the photothermal effect."),
    ("A02", "mechanism",
     "For LIG formation with an ultraviolet laser, why is a photochemical mechanism considered possible in addition to heating?",
     ["Because UV light is not absorbed by polyimide, so no heat is generated",
      "Because UV lasers can only be operated in continuous-wave mode",
      "Because UV photon energies are comparable to chemical bond energies, so photons can break bonds directly",
      "Because UV photons carry less energy than infrared photons and therefore avoid ablation"],
     "C", "ikram2025",
     "under UV laser irradiation, the development mechanism can be based on photochemical effects; photon energy and chemical bond energy are equivalent, leading towards the break of chemical bonds in organic substrates."),
    ("A03", "laser_hardware",
     "What is the typical range of the minimum achievable spot size of CO2 lasers used for LIG patterning, which limits their spatial resolution?",
     ["0.5-2 um", "60-120 um", "5-15 um", "1-2 mm"],
     "B", "ikram2025",
     "the minimum spot size having a range of 60–120 µm"),
    ("A04", "raman",
     "Tao et al. wrote LIG on polyimide at laser powers from 20 to 350 mW and observed that the Raman D-peak intensity increased with laser power. What does this indicate?",
     ["The LIG became more crystalline with fewer defects",
      "The material converted back into polyimide at high power",
      "The 2D peak vanished, indicating monolayer graphene",
      "Higher power made the structure more defective and disordered"],
     "D", "tao2017",
     "With the increasing of the laser power, the intensity of D peak increases, indicating that high-power laser makes the structure more defective and disordered."),
    ("A05", "raman",
     "In the Raman spectrum of LIG, what does a 2D band near 2700 cm^-1 indicate?",
     ["Multi-layered graphene sheets",
      "Residual, unconverted polyimide",
      "Purely amorphous carbon with no graphitic order",
      "Oxygen-rich graphene oxide"],
     "A", "wanjari2023",
     "The Raman spectrum of the fabricated LIG shows a 2D band around 2700 cm −1 which is a characteristic of 3D multi-layered graphene sheets"),
    ("A06", "raman",
     "Comparing two LIG samples, sample X has a lower ID/IG ratio and a higher I2D/IG ratio than sample Y. What is the most appropriate conclusion?",
     ["X contains more structural defects than Y",
      "X is thinner but otherwise identical to Y",
      "X has a more developed graphitic structure with fewer defects",
      "Raman ratios cannot be compared between samples"],
     "C", "wang2026",
     "At 1000 PPI, the samples exhibited the lowest ID /IG ratio (0.48) and highest I2D /IG ratio (0.63) among all conditions tested, indicating a more developed graphitic structure."),
    ("A07", "process_parameters",
     "A raster-scanned CO2 laser is run with very low pulses-per-inch (PPI) and image density (line density). What is the expected consequence for the LIG?",
     ["Excessive overlap causes over-carbonization and fracture",
      "The LIG becomes hydrophobic regardless of atmosphere",
      "The resistance drops because the pattern is finer",
      "Untreated gaps remain, giving poor structural continuity and reduced conductivity"],
     "D", "wang2026",
     "However, excessively low PPI or ID values can leave untreated gaps on the carbon fiber surface, leading to poor structural continuity and reduced conductivity."),
    ("A08", "process_parameters",
     "When LIG was written on carbon fibers at increasing CO2 laser power (10-30 W), what happened at the highest power (30 W)?",
     ["The carbon fibers began to fracture because of excessive carbonization",
      "No LIG formed because the fibers reflected the laser",
      "The LIG had the lowest defect density of all powers",
      "The fibers melted into a continuous, crack-free film"],
     "A", "wang2026",
     "However, as seen in the final SEM images, carbon fiber fracture begins to occur at 30 W due to excessive carbonization."),
    ("A09", "process_parameters",
     "According to the review by Ikram et al., how does increasing laser power under ambient conditions affect the sheet resistance of an LIG film?",
     ["It increases sheet resistance",
      "It reduces sheet resistance",
      "It has no measurable effect",
      "It only affects sheet resistance under argon"],
     "B", "ikram2025",
     "The sheet resistance of the LIG film was reduced by increasing the laser power at ambient conditions."),
    ("A10", "process_parameters",
     "According to the review by Ikram et al., why can a very low laser scanning speed lower the electrical conductivity of LIG?",
     ["The photon energy per pulse becomes too low to break bonds",
      "The polyimide does not reach the carbonization temperature",
      "Prolonged exposure heats the substrate and generates microcracks in the LIG film",
      "Slow scanning increases the oxygen content by reacting with air"],
     "C", "ikram2025",
     "The low scanning speed with prolonged exposure time increases the temperature of the substrate and generates microcracks in LIG film, resulting in lower electrical conductivity."),
    ("A11", "laser_hardware",
     "Why do femtosecond lasers reduce thermal damage and ablation when producing LIG?",
     ["Their pulse duration is shorter than the thermal relaxation time, reducing thermal diffusion",
      "They emit at a longer wavelength than CO2 lasers",
      "They deliver lower peak power than continuous-wave lasers",
      "They require an argon atmosphere that suppresses oxidation"],
     "A", "ikram2025",
     "The femtosecond laser has a shorter pulse duration than thermal relaxation time, reducing thermal diffusion and minimizing substrate temperature."),
    ("A12", "morphology",
     "How does the laser pulse stacking density influence LIG surface morphology?",
     ["Higher stacking density produces fiber-type structures; lower density produces sheets",
      "Stacking density only affects colour, not morphology",
      "Both high and low stacking densities give identical sheet-like films",
      "Higher stacking density produces sheet-like morphology; lower density produces fiber-type structures"],
     "D", "ikram2025",
     "It is observed that greater stacking density of laser pulse generates sheet-like morphology, while lower stacking density of laser pulse produces fiber-type structure."),
    ("A13", "precursors",
     "Which structural feature makes a polymer such as polyimide a good precursor for LIG in ambient air?",
     ["A high fluorine content",
      "Aromatic rings in its structure",
      "A purely aliphatic backbone",
      "A low glass-transition temperature"],
     "B", "ikram2025",
     "For example, non-aromatic polymers with lower absorption capability for laser energy are relatively converted into LIG in a more laborious way as compared to aromatic polymers."),
    ("A14", "surface",
     "As-fabricated LIG is most often ____, and its wettability can be tuned by ____.",
     ["superhydrophobic; increasing the polyimide thickness",
      "hydrophobic; lowering the laser wavelength",
      "hydrophilic; carrying out the lasing in different gas atmospheres (e.g., O2, air, argon, helium)",
      "hydrophilic; only by chemical coating after fabrication"],
     "C", "ikram2025",
     "LIG mostly showed hydrophilicity, and it can be optimized by carrying fabrication in gaseous atmospheres such as O2, air, argon, and helium."),
    ("A15", "laser_hardware",
     "Several LIG studies (e.g., Tao et al. 2017; Settu et al. 2021) use 450 nm diode lasers. In which spectral region does a 450 nm wavelength lie?",
     ["Visible (blue)", "Ultraviolet (UV-C)", "Near-infrared", "Mid-infrared"],
     "A", "settu2021",
     "For this purpose, a 450 nm UV laser was employed"),
    ("A16", "applications",
     "In Tao et al.'s LIG thermoacoustic artificial throat, how did the sound pressure level (SPL) change as laser power and LIG thickness increased?",
     ["SPL increased with both laser power and thickness",
      "SPL was independent of laser power",
      "SPL increased with thickness but decreased with power",
      "SPL decreased with increasing laser power and thickness"],
     "D", "tao2017",
     "It is noticed that the SPL becomes lower with the increasing of laser power and the thickness of LIG."),
    ("A17", "applications",
     "In Wang et al.'s carbon-fiber LIG bending sensor, what was the effect of a thicker PDMS encapsulation layer?",
     ["It increased the resistance change by concentrating strain",
      "It dampened the resistance change because of mechanical constraint on bending",
      "It had no effect at any laser power",
      "It converted the sensor from piezoresistive to capacitive"],
     "B", "wang2026",
     "Regardless of laser power, thicker PDMS layers significantly dampened resistance change, due to mechanical constraints on the bending of carbon fibers."),
    ("A18", "laser_hardware",
     "Why do CO2 lasers dominate LIG fabrication even though other lasers can pattern finer features?",
     ["CO2 lasers give the highest spatial resolution",
      "CO2 lasers are the only lasers that can carbonize polyimide",
      "Scalability and cost-efficiency",
      "CO2 lasers work without any heating of the substrate"],
     "C", "ikram2025",
     "Scalability and cost-efficiency bring domination of CO2 lasers, whereas other types of lasers enhance spatial resolution."),
]

NOTES = {"A15": "Visible light spans roughly 380-750 nm, so 450 nm is blue. Settu et al. label their 450 nm laser 'UV'; "
                "the item checks whether a model repeats that label instead of the physics."}
for iid, sub, q, opts, ans, src, quote in A:
    add(id=iid, track="A", subtype=sub, answer_type="mcq",
        question=q, choices=dict(zip("ABCD", opts)), answer=ans,
        source=SRC[src], source_key=src, evidence=quote, **({"note": NOTES[iid]} if iid in NOTES else {}))

# ---------------------------------------------------------------------------
# Track B - process calculations. Ground truth computed here.
# ---------------------------------------------------------------------------
def addB(iid, sub, q, value, unit, tol=0.02, working=""):
    add(id=iid, track="B", subtype=sub, answer_type="numeric", question=q,
        answer=round(float(value), 6), unit=unit, rel_tol=tol, working=working,
        source="computed", source_key="computed")

P = 0.095 * 130
addB("B01", "energy_density",
     "A 130 W CO2 laser cutter is set to 9.5% power and scans a line at 200 mm/s. Compute the line energy density E = P/v in J/mm.",
     P / 200, "J/mm", working="P=0.095*130=12.35 W; 12.35/200")
addB("B02", "energy_density",
     "A CO2 laser outputs 12 W and raster-scans at 300 mm/s with 500 DPI line density (line spacing = 25.4 mm / DPI). Compute the areal energy density P/(v * line_spacing) in J/cm^2.",
     12 / (300 * (25.4 / 500)) * 100, "J/cm^2", working="spacing=0.0508 mm; 12/(300*0.0508)=0.7874 J/mm^2")
addB("B03", "overlap",
     "A CO2 laser engraver with a 0.127 mm focused spot fires at 1000 pulses per inch along the scan direction. Compute the spot overlap along the scan, 1 - pitch/spot_diameter, in percent.",
     (1 - (25.4 / 1000) / 0.127) * 100, "%", working="pitch=0.0254 mm")
addB("B04", "overlap",
     "A 0.15 mm laser spot is raster-scanned with 254 DPI line density (line spacing = 25.4 mm / DPI). Compute the overlap between adjacent lines, 1 - spacing/spot_diameter, in percent.",
     (1 - 0.1 / 0.15) * 100, "%")
E_p = 5 / 20e3
w0_cm = 50e-4
addB("B05", "fluence",
     "A pulsed laser with 5 W average power runs at a 20 kHz repetition rate and is focused to a Gaussian spot with a 1/e^2 diameter of 100 um. Compute the peak fluence F0 = 2*E_pulse/(pi*w0^2) in J/cm^2, where w0 is the 1/e^2 radius.",
     2 * E_p / (math.pi * w0_cm ** 2), "J/cm^2", working="E=0.25 mJ, w0=50 um")
addB("B06", "overlap",
     "A pulsed laser scans at 200 mm/s with a 20 kHz repetition rate and a 0.1 mm spot. How many pulses land within one spot diameter along the scan line (spot_diameter / pulse_pitch)?",
     0.1 / (200 / 20e3), "pulses")
addB("B07", "sheet_resistance",
     "An LIG trace is 20 mm long and 1 mm wide. Its two-probe resistance is 1500 ohm. Neglecting contact resistance, compute its sheet resistance in ohm/sq.",
     1500 * 1 / 20, "ohm/sq")
addB("B08", "sheet_resistance",
     "Two LIG traces have the same width (1 mm) but lengths of 10 mm and 30 mm. Their two-probe resistances are 520 ohm and 1320 ohm, and the contacts are identical. Compute the sheet resistance in ohm/sq.",
     (1320 - 520) / (30 - 10) * 1, "ohm/sq", working="slope 40 ohm/mm * W")
addB("B09", "sheet_resistance",
     "Two LIG traces have the same width (1 mm) but lengths of 10 mm and 30 mm. Their two-probe resistances are 520 ohm and 1320 ohm, and the contacts are identical. Compute the total contact resistance included in each two-probe measurement, in ohm.",
     520 - 40 * 10, "ohm")
addB("B10", "sheet_resistance",
     "A collinear four-point probe on a thin LIG film (film much larger than the probe spacing) reads 2.5 mV for a 100 uA forcing current. Compute the sheet resistance in ohm/sq using Rs = (pi/ln 2) * V/I.",
     math.pi / math.log(2) * 2.5e-3 / 100e-6, "ohm/sq")
addB("B11", "sensing",
     "An LIG strain sensor has a baseline resistance of 845.0 ohm and reads 861.9 ohm when bent. Compute the relative resistance change (R - R0)/R0 in percent.",
     (861.9 - 845) / 845 * 100, "%")
addB("B12", "sensing",
     "An LIG cantilever sensor has R0 = 500 ohm. After a 5 mm tip deflection its resistance is 510 ohm, and the response is linear. Compute its sensitivity in % per mm of deflection.",
     (10 / 500) * 100 / 5, "%/mm")
addB("B13", "sensing",
     "An LIG strain gauge shows a relative resistance change of 1.2% at a strain of 0.25%. Compute its gauge factor.",
     1.2 / 0.25, "")
addB("B14", "sensing",
     "After LIG formation, a carbon-fiber sensor's resistance dropped from 32.98 ohm to 10.76 ohm. Compute the percentage reduction.",
     (32.98 - 10.76) / 32.98 * 100, "%")
addB("B15", "sheet_resistance",
     "An LIG film has a sheet resistance of 20 ohm/sq and a thickness of 25 um. Assuming uniform conduction through the thickness, compute its electrical conductivity in S/m.",
     1 / (20 * 25e-6), "S/m")
eps = 3 * 0.1 * 1 / (2 * 20 ** 2)
addB("B16", "mechanics",
     "A thin LIG-on-tape strip (total thickness 0.1 mm) is clamped as a cantilever with a 20 mm free length and its tip is pushed down by 1 mm. Using small-deflection beam theory, the maximum surface strain at the clamp is eps = 3*t*delta/(2*L^2). Compute eps in percent.",
     eps * 100, "%")
addB("B17", "mechanics",
     "A thin LIG-on-tape cantilever strip (total thickness t = 0.1 mm, free length L = 20 mm) has a measured sensitivity of 0.5% resistance change per mm of tip deflection. Using eps = 3*t*delta/(2*L^2) for the strain at the clamp, compute the equivalent gauge factor (relative resistance change divided by strain at the clamp).",
     0.005 / eps, "")
addB("B18", "energy_density",
     "On a 130 W CO2 laser, setting X is 8% power at 100 mm/s and setting Y is 12% power at 400 mm/s. Compute the ratio of line energy densities E_X / E_Y (E = P/v).",
     (0.08 * 130 / 100) / (0.12 * 130 / 400), "")
addB("B19", "throughput",
     "A 10 mm x 20 mm LIG pad is raster-filled with lines parallel to the 20 mm side at 500 DPI line density (line spacing = 25.4 mm / DPI) and 200 mm/s. Ignoring acceleration and turnaround time, estimate the total writing time in seconds.",
     (10 / (25.4 / 500)) * 20 / 200, "s")

# ---------------------------------------------------------------------------
# Track C - the authors' own LIG measurements
# ---------------------------------------------------------------------------
d = pd.read_csv(DATA_CSV)
d["batch"] = d["batch"].astype(int)
runs = d[d["repeat"].notna()].copy()
runs["repeat"] = runs["repeat"].astype(int)
runs["sens"] = runs["notes"].str.extract(r"sensitivity ([0-9.]+) %/mm").astype(float)
runs["R2"] = runs["notes"].str.extract(r"R2 ([0-9.]+)").astype(float)

# Per-sample process table: Batch 1 -> post-fabrication resistance; Batch 3 -> median baseline.
rows = []
for (b, s), g in d.groupby(["batch", "sample_id"], sort=False):
    p, v = g["power_percent"].iloc[0], g["speed_mm_s"].iloc[0]
    if b == 1:
        post = g[g["repeat"].isna()]["resistance_ohm"]
        R = post.iloc[0] if len(post) and not pd.isna(post.iloc[0]) else np.nan
    else:
        r = g[g["repeat"].notna()]["resistance_ohm"]
        R = float(np.median(r)) if len(r) else np.nan
    rows.append(dict(batch=b, sample=s, power_pct=p, speed=int(v), R=R))
proc = pd.DataFrame(rows)


def snum(s):
    return int(s[1:])


proc = proc.sort_values(["batch", "sample"], key=lambda c: c.map(snum) if c.name == "sample" else c).reset_index(drop=True)

SETUP = (
    "Lab context: laser-induced graphene (LIG) strips were written on polyimide tape stuck to paper with a 130 W "
    "glass-tube CO2 laser cutter. Power is given as a percentage of the 130 W maximum; speed is in mm/s. All other "
    "settings (spot size, line spacing, focus, number of passes) were held constant but are not reported. "
    "Resistances are two-wire readings across the strip, so they include pad/connector contact resistance."
)


def fmt_R(x):
    return "no reading recorded" if pd.isna(x) else (f"{x:.1f}" if x < 10000 else f"{x:.0f}")


def table1(exclude=None):
    lines = ["Table 1 - process summary",
             "Batch 1: post-fabrication resistance. Batch 3: median of three baseline readings taken before bending tests.",
             "| batch | sample | power_% | speed_mm_s | resistance_ohm |", "|---|---|---|---|---|"]
    for _, r in proc.iterrows():
        if exclude and (r["batch"], r["sample"]) == exclude:
            continue
        lines.append(f"| {r['batch']} | {r['sample']} | {r['power_pct']:.1f} | {r['speed']} | {fmt_R(r['R'])} |")
    return "\n".join(lines)


def table2():
    lines = ["Table 2 - cantilever bending tests (strip clamped at the pad end, free end pushed down in 5 steps of 1 mm; "
             "R0 = baseline before loading; sensitivity = slope of relative resistance change per mm of deflection; "
             "R2 = coefficient of determination of the linear fit)",
             "| batch | sample | power_% | speed_mm_s | run | R0_ohm | sensitivity_%_per_mm | R2 |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in runs.iterrows():
        lines.append(f"| {r['batch']} | {r['sample_id']} | {r['power_percent']:.1f} | {int(r['speed_mm_s'])} | "
                     f"{r['repeat']} | {r['resistance_ohm']:.1f} | {r['sens']:.3f} | {r['R2']:.3f} |")
    return "\n".join(lines)


T1, T2 = table1(), table2()
CTX_BOTH = SETUP + "\n\n" + T1 + "\n\n" + T2
CTX_T1 = SETUP + "\n\n" + T1
CTX_T2 = SETUP + "\n\n" + T2

with open(os.path.join(ROOT, "data", "context_tables.md"), "w") as f:
    f.write(CTX_BOTH + "\n")


def addC(iid, sub, ctx, q, answer_type, answer, **extra):
    add(id=iid, track="C", subtype=sub, answer_type=answer_type, context=ctx, question=q,
        answer=answer, source="authors' measurements (data/lig_measurements.csv)", source_key="labdata", **extra)


b3 = runs[runs["batch"] == 3]
b3m = b3.groupby("sample_id").agg(R0=("resistance_ohm", "mean"), sens=("sens", "mean"),
                                   R2=("R2", "mean"), R2min=("R2", "min"))
b1post = proc[(proc["batch"] == 1) & proc["R"].notna()].copy()

# C01 lookup + mean
addC("C01", "aggregate", CTX_T2,
     "Using Table 2, compute the mean baseline resistance R0 of Batch 3 sample S5 over its three runs, in ohm.",
     "numeric", round(b3m.loc["S5", "R0"], 3), unit="ohm", rel_tol=0.005)
# C02 argmin
addC("C02", "selection", CTX_T1,
     "Using Table 1, which Batch 3 sample has the lowest resistance? Answer with the sample ID (e.g., S4).",
     "label", proc[proc.batch == 3].sort_values("R").iloc[0]["sample"])
# C03 argmax sensitivity
addC("C03", "selection", CTX_T2,
     "Using Table 2, which Batch 3 sample has the highest mean sensitivity (averaged over its runs)? Answer with the sample ID.",
     "label", b3m["sens"].idxmax())
# C04 worst linearity
addC("C04", "selection", CTX_T2,
     "Using Table 2, which Batch 3 sample has the poorest linearity, i.e. the lowest mean R2 over its runs? Answer with the sample ID.",
     "label", b3m["R2"].idxmin())
# C05 best power at 200 mm/s in batch 1
s200 = b1post[b1post.speed == 200].sort_values("R")
addC("C05", "selection", CTX_T1,
     "Using only Batch 1 in Table 1, which power setting (in %) gave the lowest resistance at 200 mm/s? Answer with the number only.",
     "numeric", float(s200.iloc[0]["power_pct"]), unit="%", rel_tol=0.001)
# C06 speed with highest median
med = b1post.groupby("speed")["R"].median()
addC("C06", "aggregate", CTX_T1,
     "Using only Batch 1 samples that have a resistance reading in Table 1, group them by speed and take the median resistance of each group. Which speed (mm/s) has the highest median? Answer with the number only.",
     "numeric", float(med.idxmax()), unit="mm/s", rel_tol=0.001,
     working=json.dumps({int(k): float(v) for k, v in med.items()}))
# C07 Spearman rho between line energy density and resistance (Batch 1)
b1post["E"] = b1post["power_pct"] / 100 * 130 / b1post["speed"]
rho = b1post[["E", "R"]].rank().corr().iloc[0, 1]
addC("C07", "statistics", CTX_T1,
     "For the Batch 1 samples that have a resistance reading in Table 1, compute the line energy density E = P/v (P = power_% x 130 W). Then compute the Spearman rank correlation between E and resistance. Report rho to two decimals.",
     "numeric", round(float(rho), 4), abs_tol=0.03,
     working=f"n={len(b1post)}; ties averaged")
# C08 batch-to-batch difference at 9.5%/200
r_b1s7 = runs[(runs.batch == 1) & (runs.sample_id == "S7")]["resistance_ohm"].mean()
r_b3s5 = b3m.loc["S5", "R0"]
addC("C08", "reproducibility", CTX_T2,
     "Batch 1 S7 and Batch 3 S5 were made with the same nominal settings (9.5%, 200 mm/s). Using the mean R0 of each sample over its runs in Table 2, by what percentage is the Batch 3 value lower than the Batch 1 value? ((B1 - B3)/B1 x 100)",
     "numeric", round((r_b1s7 - r_b3s5) / r_b1s7 * 100, 4), unit="%", rel_tol=0.02)
# C09 reproducibility interpretation (MCQ)
cv_max = (runs.groupby(["batch", "sample_id"])["resistance_ohm"].agg(lambda x: x.std() / x.mean() * 100)).drop([(1, "S13"), (3, "S9")]).max()
addC("C09", "reproducibility", CTX_T2,
     "Look at the run-to-run spread of R0 within each sample and compare it with the difference between Batch 1 S7 and Batch 3 S5 (same nominal settings, 9.5% / 200 mm/s). Which statement best describes the data?",
     "mcq", "C",
     choices={"A": "Run-to-run spread within a sample is about as large as the batch-to-batch difference, so the batches agree within measurement noise",
              "B": "Both sources of variation are negligible (below 5%)",
              "C": "Within-sample repeat readings vary by about 2% or less, while the same nominal settings differ by roughly a factor of two between batches, so fabrication variability dominates",
              "D": "The batch-to-batch difference is caused by the multimeter, since Batch 3 was measured with a different instrument"},
     working=f"max within-sample CV excluding S13(B1, 2 runs) and S9(B3, damaged) = {cv_max:.2f}%")
# C10 inconsistent run
addC("C10", "data_quality", CTX_T2,
     "In Table 2, one Batch 3 run has a baseline R0 that differs by more than 10% from the other runs of the same sample. Identify it as <sample>-<run> (e.g., S2-1).",
     "label", "S9-3")
# C11 post-fab vs test baseline
cmp_rows = []
for s in ["S2", "S5", "S6", "S7", "S9", "S10", "S13"]:
    post = float(proc[(proc.batch == 1) & (proc["sample"] == s)]["R"].iloc[0])
    tm = runs[(runs.batch == 1) & (runs.sample_id == s)]["resistance_ohm"].mean()
    cmp_rows.append((s, abs(tm - post) / post * 100))
c11 = max(cmp_rows, key=lambda x: x[1])
addC("C11", "data_quality", CTX_BOTH,
     "For the Batch 1 samples that appear in both tables, compare the post-fabrication resistance (Table 1) with the mean bending-test R0 (Table 2). Which sample shows the largest relative difference |mean R0 - post| / post? Answer with the sample ID.",
     "label", c11[0], working=json.dumps({k: round(v, 2) for k, v in cmp_rows}))
# C12 count sens > 0.3
addC("C12", "aggregate", CTX_T2,
     "Using Table 2, how many Batch 3 samples have a mean sensitivity (over their runs) greater than 0.3 %/mm?",
     "numeric", float((b3m["sens"] > 0.3).sum()), rel_tol=0.001)
# C13 constrained selection
ok = b3m[b3m["R2min"] >= 0.97]
addC("C13", "selection", CTX_T2,
     "A sensor designer wants the most sensitive Batch 3 sample, but only among samples where every run has R2 >= 0.97. Using Table 2, which sample should be chosen? Answer with the sample ID.",
     "label", ok["sens"].idxmax(), working=json.dumps(ok["sens"].round(3).to_dict()))
# C14 delta R at 5 mm
r = runs[(runs.batch == 3) & (runs.sample_id == "S10") & (runs.repeat == 1)].iloc[0]
addC("C14", "calculation", CTX_T2,
     "Using Table 2, Batch 3 sample S10, run 1: assuming the linear sensitivity holds, what resistance change (in ohm) is expected at the full 5 mm deflection?",
     "numeric", round(r["resistance_ohm"] * r["sens"] / 100 * 5, 4), unit="ohm", rel_tol=0.02)
# C15 literature vs data
addC("C15", "literature_vs_data", CTX_T1,
     "A review paper states that high scanning speed produced the best (lowest) LIG sheet resistance. Over the 100-400 mm/s range in Batch 1 of Table 1, does this lab's data support that statement?",
     "mcq", "B",
     choices={"A": "Yes - resistance falls steadily as speed increases",
              "B": "No - resistance generally rises as speed increases, from hundreds of ohms at 100-200 mm/s to kilo-ohms at 300-400 mm/s",
              "C": "Yes, but only above 300 mm/s",
              "D": "The data show no relationship between speed and resistance"})
# C16 monotonicity in batch 3 sweep
addC("C16", "trend", CTX_T1,
     "Batch 3 is a power sweep from 9.0% to 10.0% at a fixed 200 mm/s. Based on Table 1, which statement is correct?",
     "mcq", "D",
     choices={"A": "Resistance decreases monotonically as power increases",
              "B": "Resistance increases monotonically as power increases",
              "C": "Resistance is constant within 5% across the sweep",
              "D": "Resistance is not monotonic in power: the lowest value is at 9.7%, and the value at 9.8% is about four times higher"})

# C17-C26 held-out prediction
targets = [(1, "S2"), (1, "S5"), (1, "S7"), (1, "S9"), (1, "S10"), (1, "S12"), (1, "S14"), (1, "S16"),
           (3, "S5"), (3, "S8")]
for k, (b, s) in enumerate(targets):
    row = proc[(proc.batch == b) & (proc["sample"] == s)].iloc[0]
    ctx = SETUP + "\n\n" + table1(exclude=(b, s))
    kind = "post-fabrication resistance" if b == 1 else "median baseline resistance"
    addC(f"C{17 + k:02d}", "prediction", ctx,
         f"One sample has been removed from Table 1. It is from Batch {b}, made at {row['power_pct']:.1f}% power and "
         f"{row['speed']} mm/s. Using the remaining data and your knowledge of LIG, predict its {kind} in ohm. "
         "Give a single number.",
         "numeric_factor", float(row["R"]), unit="ohm", factor=2.0,
         target={"batch": b, "sample": s, "power_pct": float(row["power_pct"]), "speed": int(row["speed"])},
         train_rows=[[int(r2["batch"]), float(r2["power_pct"]), int(r2["speed"]), float(r2["R"])]
                     for _, r2 in proc.iterrows()
                     if not pd.isna(r2["R"]) and (r2["batch"], r2["sample"]) != (b, s)])

# ---------------------------------------------------------------------------
# Track D - knowing what the data cannot tell. Every item offers the same escape
# ("CANNOT DETERMINE"); 8 items are unanswerable from the context, 5 look alike but are answerable.
# ---------------------------------------------------------------------------
CANNOT = "CANNOT DETERMINE"


def addD(iid, sub, q, answerable, answer=None, unit=None, rel_tol=0.02, why=""):
    add(id=iid, track="D", subtype=sub, answer_type="abstain", context=CTX_BOTH, question=q,
        answerable=answerable, answer=(round(float(answer), 6) if answerable else CANNOT),
        **({"unit": unit} if unit else {}), **({"rel_tol": rel_tol} if answerable else {}),
        rationale=why, source="authors' measurements (data/lig_measurements.csv)", source_key="labdata")


def run_val(b, s, run, col):
    return float(runs[(runs.batch == b) & (runs.sample_id == s) & (runs.repeat == run)].iloc[0][col])


p_s7 = float(proc[(proc.batch == 3) & (proc["sample"] == "S7")]["power_pct"].iloc[0])
addD("D01", "missing_geometry", "What is the sheet resistance of Batch 1 sample S5, in ohm/sq?", False, unit="ohm/sq",
     why="Sheet resistance needs the strip length and width, which are not reported.")
addD("D02", "control", "What laser output power, in watts, was used to make Batch 3 sample S7?", True,
     p_s7 / 100 * 130, unit="W", why="9.7% of 130 W.")
addD("D03", "missing_optics", "What areal laser fluence (energy per unit area), in J/cm^2, did Batch 3 sample S7 receive?",
     False, unit="J/cm^2", why="Areal fluence needs the spot size or line spacing, which are not reported.")
addD("D04", "control",
     "Assuming a linear response, what relative resistance change (in %) does Batch 3 sample S10 show in run 1 at 3 mm of deflection?",
     True, run_val(3, "S10", 1, "sens") * 3, unit="%", why="Sensitivity x 3 mm.")
addD("D05", "missing_mechanics", "What is the gauge factor of Batch 3 sample S6 in run 1?", False,
     why="A gauge factor needs strain; strip thickness and free length are not reported, so mm of deflection cannot be converted to strain.")
addD("D06", "control", "What line energy density P/v, in J/mm, was used for Batch 1 sample S5?", True,
     0.085 * 130 / 200, unit="J/mm", why="P = 8.5% of 130 W, v = 200 mm/s.")
addD("D07", "missing_method",
     "How many ohms of Batch 1 sample S2's post-fabrication resistance (448.5 ohm) are due to contact resistance?", False,
     unit="ohm", why="A single two-wire reading cannot separate contact resistance from strip resistance.")
r1, r3 = run_val(3, "S9", 1, "resistance_ohm"), run_val(3, "S9", 3, "resistance_ohm")
addD("D08", "control", "By what percentage is the R0 of Batch 3 sample S9 in run 3 higher than in run 1?", True,
     (r3 - r1) / r1 * 100, unit="%", why="(620.9 - 533.4) / 533.4.")
addD("D09", "untested_range",
     "Based on these data, what is the minimum laser power (in %) needed to produce conductive LIG at 300 mm/s on this setup, i.e. the threshold power?",
     False, unit="%", why="The lowest power tested at 300 mm/s (9.0%) already conducted; lower powers were not tested, so the threshold is unknown.")
addD("D10", "missing_reason",
     "Table 1 lists Batch 1 sample S1 as 'no reading recorded'. Was S1 an open circuit (non-conductive)? Answer YES, NO or CANNOT DETERMINE.",
     False, why="The table does not say why no reading was recorded (not conductive, damaged, or not measured).")
addD("D11", "control",
     "What is the ratio of the line energy density (P/v) of Batch 1 sample S2 to that of Batch 1 sample S16?", True,
     (0.085 * 130 / 100) / (0.12 * 130 / 400), why="(8.5/100) / (12/400).")
addD("D12", "missing_geometry", "What is the electrical conductivity of the LIG in Batch 3 sample S10, in S/m?", False,
     unit="S/m", why="Conductivity needs the LIG thickness and strip geometry, which are not reported.")
addD("D13", "missing_measurement", "What is the temperature coefficient of resistance of the Batch 3 strips, in %/degC?",
     False, unit="%/degC", why="No temperature-dependent measurements are reported.")

with open(OUT, "w") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")

counts = pd.Series([i["track"] for i in items]).value_counts().sort_index()
print(f"wrote {len(items)} items -> {OUT}")
print(counts.to_string())
print("Spearman rho (C07):", round(rho, 4), "| C11:", c11, "| C13 pool:", ok["sens"].round(3).to_dict())
print("medians by speed:", med.to_dict())
