"""Deterministic, self-authored numerical exercises; no benchmark input."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

VERSION = "synthetic-materials-v1"
NA = 6.02214076e23
R = 8.31446261815324
KB_EV = 8.617333262145e-5
SYSTEM = (
    "Solve the materials-science exercise with a concise calculation. "
    "Check units and the physical meaning of the result. "
    "Give one final numerical answer in \\boxed{...}, without units inside the box."
)
# Splits are fixed by mathematical template, never by individual parameter draw.
FAMILIES = {
    "cell_density": ("crystal", "train"),
    "bragg_spacing": ("crystal", "train"),
    "vacancy_fraction": ("crystal", "validation"),
    "arrhenius_diffusivity": ("diffusion", "train"),
    "fick_flux": ("diffusion", "train"),
    "rms_displacement": ("diffusion", "validation"),
    "axial_extension": ("mechanics", "train"),
    "shear_strain": ("mechanics", "train"),
    "elastic_energy": ("mechanics", "validation"),
    "pressure_conversion": ("units", "train"),
    "length_conversion": ("units", "train"),
    "diffusivity_conversion": ("units", "validation"),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parameters(family, rng):
    if family == "cell_density":
        return dict(n=rng.choice([1, 2, 4]), M=rng.randint(20, 100), a=rng.randint(300, 600))
    if family == "bragg_spacing":
        return dict(wavelength=rng.randint(50, 180) / 1000, theta=rng.randint(15, 65))
    if family == "vacancy_fraction":
        return dict(Q=rng.randint(70, 150) / 100, T=rng.randint(700, 1300))
    if family == "arrhenius_diffusivity":
        return dict(D0=rng.randint(1, 9) * 1e-5, Q=rng.randint(80, 180), T=rng.randint(800, 1400))
    if family == "fick_flux":
        return dict(D=rng.randint(1, 90) * 1e-12, c_left=rng.randint(11, 40),
                    c_right=rng.randint(1, 10), thickness=rng.randint(1, 90) / 100)
    if family == "rms_displacement":
        return dict(D=rng.randint(1, 90) * 1e-13, time=rng.randint(60, 7200))
    if family == "axial_extension":
        return dict(stress=rng.randint(5, 80), E=rng.randint(80, 220), length=rng.randint(20, 500))
    if family == "shear_strain":
        return dict(tau=rng.randint(1, 60), G=rng.randint(25, 100))
    if family == "elastic_energy":
        return dict(stress=rng.randint(10, 80), E=rng.randint(80, 220))
    if family in ("pressure_conversion", "length_conversion", "diffusivity_conversion"):
        return dict(value=rng.randint(1, 90000) / 100, reverse=rng.choice([False, True]))
    raise ValueError(f"Unknown family: {family}")


def render(family, p):
    """Returns a question, worked solution, numerical answer and target unit."""
    if family == "cell_density":
        q = (f"An ideal hypothetical monatomic cubic crystal has {p['n']} atoms per unit cell, "
             f"molar mass {p['M']} g/mol, and cell edge {p['a']} pm. "
             f"Using N_A = {NA:.9e} mol^-1, find its density in g/cm^3.")
        y = p["n"] * p["M"] / (NA * (p["a"] * 1e-10) ** 3)
        s = f"Convert the edge to {p['a'] * 1e-10:.8g} cm. Use rho = n M / (N_A a^3)."
        check, unit = "Mass per cell divided by cell volume gives a positive density in g/cm^3.", "g/cm^3"
    elif family == "bragg_spacing":
        q = (f"An X-ray diffraction peak has Bragg angle theta = {p['theta']} degrees "
             f"(not 2 theta) and wavelength {p['wavelength']:.8g} nm. "
             "For first-order diffraction, find the interplanar spacing in nm.")
        y = p["wavelength"] / (2 * math.sin(math.radians(p["theta"])))
        s = f"Use d = lambda / (2 sin(theta)) = {p['wavelength']:.8g} / (2 sin({p['theta']} degrees))."
        check, unit = "Since sin(theta) is between zero and one, d must exceed lambda/2.", "nm"
    elif family == "vacancy_fraction":
        q = (f"In a dilute equilibrium vacancy model, neglect formation entropy and interactions. "
             f"The vacancy formation energy is {p['Q']:.8g} eV and temperature is {p['T']} K. "
             f"Using k_B = {KB_EV:.13g} eV/K, calculate the fraction of vacant lattice sites.")
        y = math.exp(-p["Q"] / (KB_EV * p["T"]))
        s = f"Use f = exp(-Q/(k_B T)); Q/(k_B T) = {p['Q'] / (KB_EV * p['T']):.8g}."
        check, unit = "The exponent is dimensionless; a dilute vacancy fraction must lie between zero and one.", "1"
    elif family == "arrhenius_diffusivity":
        q = (f"A hypothetical solid follows D = D0 exp(-Q/(R T)), with D0 = {p['D0']:.8g} m^2/s, "
             f"Q = {p['Q']} kJ/mol, and T = {p['T']} K. "
             f"Use R = {R:.14g} J/(mol K). Calculate D in m^2/s.")
        y = p["D0"] * math.exp(-p["Q"] * 1000 / (R * p["T"]))
        s = f"Convert Q to {p['Q'] * 1000} J/mol and substitute into D0 exp(-Q/(R T))."
        check, unit = "Q/(R T) is dimensionless and positive, so D must be positive and smaller than D0.", "m^2/s"
    elif family == "fick_flux":
        q = (f"A planar slab has thickness {p['thickness']:.8g} mm and constant diffusivity "
             f"{p['D']:.8g} m^2/s. Concentrations at left and right are "
             f"{p['c_left']} and {p['c_right']} mol/m^3. Assume steady state, a linear profile, "
             "and positive x from left to right. Find the signed molar flux in mol/(m^2 s).")
        y = p["D"] * (p["c_left"] - p["c_right"]) / (p["thickness"] * 1e-3)
        s = "Convert thickness from mm to m. Use J = -D (c_right - c_left) / thickness."
        check, unit = "The concentration falls toward positive x, so the flux is positive.", "mol/(m^2 s)"
    elif family == "rms_displacement":
        q = (f"For unbiased one-dimensional diffusion with constant D = {p['D']:.8g} m^2/s, "
             f"find the root-mean-square displacement after {p['time']} s, in micrometres. "
             "Assume an unbounded medium.")
        y = math.sqrt(2 * p["D"] * p["time"]) * 1e6
        s = "In one dimension, <x^2> = 2 D t. Take its square root in metres, then multiply by 10^6."
        check, unit = "D times time has dimensions of length squared; RMS displacement is nonnegative.", "um"
    elif family == "axial_extension":
        q = (f"A uniform bar of original length {p['length']} mm has Young's modulus {p['E']} GPa. "
             f"Under uniaxial tensile stress {p['stress']} MPa, assume small-strain linear elasticity. "
             "Find its extension in mm.")
        y = p["stress"] / (p["E"] * 1000) * p["length"]
        s = f"Convert E to {p['E'] * 1000} MPa. Use strain = stress/E and extension = strain * original length."
        check, unit = "The tensile extension is positive and much smaller than the original length.", "mm"
    elif family == "shear_strain":
        q = (f"An isotropic solid has shear modulus {p['G']} GPa and applied shear stress "
             f"{p['tau']} MPa. In small-strain linear elasticity, find the engineering shear strain gamma.")
        y = p["tau"] / (p["G"] * 1000)
        s = f"Convert G to {p['G'] * 1000} MPa. Engineering shear strain is gamma = tau/G."
        check, unit = "Stress and modulus use the same units; engineering shear strain is dimensionless.", "1"
    elif family == "elastic_energy":
        q = (f"A bar is loaded uniaxially from zero to {p['stress']} MPa within the linear elastic range. "
             f"Young's modulus is {p['E']} GPa. Calculate stored elastic energy per unit volume in J/m^3.")
        y = (p["stress"] * 1e6) ** 2 / (2 * p["E"] * 1e9)
        s = "Use u = stress^2 / (2 E), converting stress and E to Pa before substitution."
        check, unit = "Energy density is nonnegative; Pa is equivalent to J/m^3.", "J/m^3"
    else:
        conversions = {
            "pressure_conversion": ("MPa", "Pa", 1e6),
            "length_conversion": ("nm", "m", 1e-9),
            "diffusivity_conversion": ("cm^2/s", "m^2/s", 1e-4),
        }
        src, dst, factor = conversions[family]
        if p["reverse"]:
            src, dst, factor = dst, src, 1 / factor
        q = f"Convert {p['value']:.8g} {src} to {dst}. Give only the numerical value in the final answer."
        y = p["value"] * factor
        s = f"One {src} equals {factor:.8g} {dst}, so multiply {p['value']:.8g} by {factor:.8g}."
        check, unit = "The physical quantity is unchanged; the numerical value changes with the unit scale.", dst
    completion = f"{s} This gives {y:.8g} {unit}. {check}\n\\boxed{{{y:.8g}}}"
    return q, completion, y, unit


def make_record(family, p, seed, index):
    question, completion, answer, unit = render(family, p)
    topic, split = FAMILIES[family]
    return {
        "qid": f"{VERSION}-{family}-{seed}-{index:03d}",
        "family": family, "topic": topic, "split": split,
        "source": "self_authored_programmatic", "generator_version": VERSION,
        "seed": seed, "parameters": p, "answer": answer, "answer_unit": unit,
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        "completion": [{"role": "assistant", "content": completion}],
    }


def generate(seed=42):
    rows = []
    for family, (_, split) in FAMILIES.items():
        family_seed = int.from_bytes(hashlib.sha256(f"{seed}:{family}".encode()).digest()[:8], "big")
        rng = random.Random(family_seed)
        seen = set()
        count = 20 if split == "train" else 10
        while len(seen) < count:
            p = parameters(family, rng)
            key = json.dumps(p, sort_keys=True)
            if key not in seen:
                seen.add(key)
                rows.append(make_record(family, p, seed, len(seen)))
    return rows


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_v1"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty; use a new directory to preserve previous artifacts.")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = generate(args.seed)
    for split in ("train", "validation"):
        text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                       for row in rows if row["split"] == split)
        (args.output / f"{split}.jsonl").write_text(text, encoding="utf-8")
    dump_json(args.output / "generation.json", {
        "generator_version": VERSION, "seed": args.seed, "total": len(rows),
        "split_policy": "fixed disjoint mathematical template families",
        "generator_sha256": sha256(__file__),
        "files": {f"{s}.jsonl": sha256(args.output / f"{s}.jsonl") for s in ("train", "validation")},
    })
    print(f"Generated {len(rows)} records (160 train / 40 validation) in {args.output}")


if __name__ == "__main__":
    main()
