"""
Build the P10 ionization-fraction tables (and copy the stopping tables) from the raw
SRIM-2013 outputs in C:\\SRIM\\batch.

    python build_p10_tables.py                      # batch = C:\\SRIM\\batch, out = C:\\SRIM\\P10_tables_rebuilt
    python build_p10_tables.py --batch D:\\SRIM\\batch --out D:\\tables
    python build_p10_tables.py --sets 12 13            # sets made by make_trim_batch.py

Needs Python 3.8+, numpy, pandas, scipy.

Inputs (all under --batch):
  resultsN\\<job>\\IONIZ.txt     TRIM ionization profile (ion and recoil columns, eV/(A ion))
  resultsN\\<job>\\TRIMOUT.txt   backscattered / sputtered / transmitted atoms (sets 5, 6, 8, 9, 10)
  inputsN\\<job>.IN              TRIM.IN used for the job (ion count read from line 3, field 5)
  stopping\\, stopping2\\, stopping3\\   SR Module outputs (copied unchanged; later folders win)
Job names are <mode>_<ion>_<E>keV, mode F = full cascade, Q = Quick (Kinchin-Pease).
Run sets: results2/3 Quick (10k ions, no escape files); results5 full cascade <= 100 keV and
Quick reruns with escape files; results6 reruns of 7 full-cascade points; results8 125-500 keV and
results9 350/750/1000 keV full cascade; results10 the 220Rn-chain recoils; results7 the 10Be test;
results11 1H, 3H and 4He above 2 MeV (Quick, P10 at 2000 Torr, up to a range > 500 mm at 2000 Torr), with
D_ jobs repeating 4 MeV at 860 Torr to check that the fraction does not depend on gas density.

With --sets N ..., each set N made by make_trim_batch.py is built instead, using setN_settings.json
(ions, energies, cascade, smoothing) and resultsN; its tables and stopping_setN tables go to --out.

Method:
  raw fraction    f_raw = sum over depth bins of (ion + recoil ionization) * bin width / E0
  escaped energy  f_esc = (sum of energies of backscattered, sputtered and transmitted atoms in
                  TRIMOUT.txt) / (E0 * N)
  value used      f_dep = f_raw / (1 - f_esc), i.e. the fraction of the energy deposited in the gas
                  (raw value where no escape file exists)
  heavy ions      full cascade up to 1000 keV (latest run set wins), Quick at 2000 keV
  smoothing       per ion, full-cascade points only: cubic UnivariateSpline of logit(f) vs ln(E),
                  weights f*sqrt(N)/c2, s = number of points; noise model sigma_f = c2 (1 - f)/sqrt(N),
                  c2 = median over the ion group of the scatter of logit(f) about a quartic in ln(E).
                  Quick points and light ions are copied unchanged into the smoothed column.
"""
import argparse
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.special import expit, logit

HEAVY = ["60Zn", "59Cu", "57Cu", "56Ni", "20Ne", "19Ne", "17F", "16F", "16O", "15O"]
RN_CHAIN = ["216Po", "212Pb", "208Tl", "208Pb"]
GRID_HEAVY = sorted([2000, 1000, 750, 500, 350, 250, 200, 160, 125, 100, 80, 62, 50, 40, 31, 25,
                     20, 15, 12, 10, 8, 6, 5, 4, 3, 2, 1.5, 1], reverse=True)
GRID_4HE = [2000, 1000, 500, 250, 200, 160, 125, 100, 80, 62, 50, 40, 31, 25, 20, 15, 12, 10,
            8, 6, 5, 4, 3, 2, 1.5, 1]
GRID_LIGHT = [2000, 1000, 500, 250, 125, 62, 31, 15, 8, 4]
FULL_MAX_KEV = 1000
# run sets whose jobs wrote TRIMOUT.txt with backscattered/sputtered atoms (escape correction)
ESCAPE_SETS = ["results5", "results6", "results8", "results9", "results10", "results11"]
FULL_PRIORITY = ["results9", "results8", "results6", "results5", "results2", "results3"]
QUICK_PRIORITY = ["results5", "results2", "results3", "results11"]  # results11 only adds energies > 2 MeV
JOB_RE = re.compile(r"^([FQD])_(\w+?)_([\d.]+)keV$")  # D_: density check run


def read_3col(path):
    rows = []
    with open(path, errors="replace") as fh:
        for line in fh:
            p = line.split()
            if len(p) == 3:
                try:
                    rows.append([float(x) for x in p])
                except ValueError:
                    pass
    return np.array(rows)


def ioniz_fractions(path, E_keV):
    """Fractions of E0 that go to ionization by the ion and by recoils."""
    a = read_3col(path)
    dx = np.diff(np.concatenate([[0.0], a[:, 0]]))
    E0 = E_keV * 1e3
    return (a[:, 1] * dx).sum() / E0, (a[:, 2] * dx).sum() / E0


def escaped_energy(path):
    """Summed energy (eV) of backscattered (B), sputtered (S) and transmitted (T) atoms."""
    esc = {"B": 0.0, "S": 0.0, "T": 0.0}
    with open(path, errors="replace") as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 4 and p[0] in esc and p[1].isdigit():
                esc[p[0]] += float(p[3])
    return esc


def ions_requested(in_path):
    return int(open(in_path, errors="replace").read().splitlines()[2].split()[4])


def ions_calculated(job_dir):
    td = os.path.join(job_dir, "TDATA.txt")
    if not os.path.exists(td):
        return None
    m = re.search(r"Total Ions calculated =\s*([\d.]+)", open(td, errors="replace").read())
    return float(m.group(1)) if m else None


def parse_set(batch, res, escape=None):
    """One row per job in batch/res."""
    if escape is None:
        escape = res in ESCAPE_SETS
    rdir = os.path.join(batch, res)
    idir = os.path.join(batch, "inputs" + res[len("results"):])
    rows = []
    if not os.path.isdir(rdir):
        print(f"  {res}: not found, skipped")
        return rows
    for job in sorted(os.listdir(rdir)):
        m = JOB_RE.match(job)
        jdir = os.path.join(rdir, job)
        if not m or not os.path.exists(os.path.join(jdir, "IONIZ.txt")):
            continue
        mode, ion, E = m.group(1), m.group(2), float(m.group(3))
        fi, fr = ioniz_fractions(os.path.join(jdir, "IONIZ.txt"), E)
        o = dict(ion=ion, E=E, mode=mode, src=res, f_ion=fi, f_rec=fr, f_raw=fi + fr)
        tout = os.path.join(jdir, "TRIMOUT.txt")
        inp = os.path.join(idir, job + ".IN")
        if escape and os.path.exists(tout) and os.path.exists(inp):
            N = ions_requested(inp)
            Nc = ions_calculated(jdir)
            if Nc is not None and abs(Nc - N) > 0.5:
                print(f"  warning: {res}\\{job}: TRIM.IN asks for {N} ions, TDATA says {Nc:g} were run")
            esc = escaped_energy(tout)
            E0 = E * 1e3 * N
            o.update(N=N, f_back=esc["B"] / E0, f_sput=esc["S"] / E0, f_trans=esc["T"] / E0,
                     f_esc=sum(esc.values()) / E0)
            o["f_dep"] = o["f_raw"] / (1.0 - o["f_esc"])
        rows.append(o)
    print(f"  {res}: {len(rows)} jobs")
    return rows


def pick(df, ion, E, mode, order):
    d = df[(df.ion == ion) & np.isclose(df.E, E) & (df["mode"] == mode)]
    for s in order:
        c = d[d.src == s]
        if len(c):
            if len(c) > 1:
                print(f"  warning: {len(c)} runs of {mode}_{ion}_{E:g}keV in {s}; using the first")
            return c.iloc[0]
    return None


def table_row(r, E, mode):
    corrected = pd.notna(r.get("f_dep", np.nan))
    N = r["N"] if pd.notna(r.get("N", np.nan)) else (10000 if mode == "Q" else 1000)
    return dict(E=E, frac=r["f_dep"] if corrected else r["f_raw"], raw=r["f_raw"], mode=mode,
                src=r["src"], corrected=corrected, N=N,
                f_esc=r.get("f_esc", np.nan), f_ion=r["f_ion"], f_rec=r["f_rec"])


def build_main(df):
    T = {}
    for ion in HEAVY + ["4He", "1H", "3H"]:
        grid = GRID_LIGHT if ion in ("1H", "3H") else (GRID_HEAVY if ion in HEAVY else GRID_4HE)
        if ion in ("1H", "3H", "4He"):  # extension above 2 MeV (results11)
            grid = sorted(set(grid) | set(df[(df.ion == ion) & (df.src == "results11") & (df["mode"] == "Q")
                                             & (df.E > 2000)].E), reverse=True)
        rows = []
        for E in grid:
            full = ion in HEAVY and E <= FULL_MAX_KEV
            mode = "F" if full else "Q"
            r = pick(df, ion, E, mode, FULL_PRIORITY if full else QUICK_PRIORITY)
            if r is None:
                print(f"  MISSING {mode}_{ion}_{E:g}keV")
                continue
            rows.append(table_row(r, E, mode))
        T[ion] = pd.DataFrame(rows).sort_values("E").reset_index(drop=True)
    return T


def build_rn_chain(df):
    T = {}
    for ion in RN_CHAIN:
        d = df[(df.ion == ion) & (df.src == "results10") & (df["mode"] == "F")]
        rows = [table_row(r, r.E, "F") for _, r in d.iterrows()]
        if rows:
            T[ion] = pd.DataFrame(rows).sort_values("E").reset_index(drop=True)
        else:
            print(f"  MISSING all runs of {ion}")
    return T


def noise_constant(T, ions, poly=4):
    c2s = []
    for ion in ions:
        f = T[ion][T[ion]["mode"] == "F"]
        x, y = np.log(f.E.values), f.frac.values
        z = logit(y)
        if len(f) < poly + 3:
            continue
        rf = (z - np.polyval(np.polyfit(x, z, poly), x)) * y * (1 - y)
        c2s.append(np.sqrt(np.sum((rf / (1 - y)) ** 2 * f.N.values) / (len(f) - poly - 1)))
    if not c2s:
        return None, {}
    return float(np.median(c2s)), dict(zip([i for i in ions if len(T[i][T[i]["mode"] == "F"]) >= poly + 3],
                                           [float(round(c, 3)) for c in c2s]))


def smooth(T, ions, c2, s_factor=1.0):
    for ion, t in T.items():
        t["smooth"] = t["frac"]
        t["sigma"] = np.nan
        if ion in ions and (t["mode"] == "F").sum() >= 4:
            m = t["mode"] == "F"
            f = t[m]
            x, y = np.log(f.E.values), f.frac.values
            s = UnivariateSpline(x, logit(y), w=y * np.sqrt(f.N.values) / c2, k=3, s=s_factor * len(x))
            t.loc[m, "smooth"] = expit(s(x))
            t.loc[m, "sigma"] = c2 * (1 - y) / np.sqrt(f.N.values)


def write_tables(T, outdir, sources_name, extra_cols=False, suffix=""):
    os.makedirs(outdir, exist_ok=True)
    for ion, t in T.items():
        tt = t.sort_values("E", ascending=False)
        with open(os.path.join(outdir, f"{ion}_in_P10{suffix}_ionization.csv"), "w", newline="") as fh:
            fh.write("Energy(keV), IonizationFraction, IonizationFraction_smoothed\n")
            for E, v, sm in zip(tt.E, tt.frac, tt.smooth):
                fh.write(f"{E:g}, {v:.4f}, {sm:.4f}\n")
        mono = bool(np.all(np.diff(t.smooth.values) > 0))
        dmax = np.abs(t.frac - t.smooth).max()
        print(f"  {ion:6s} {len(t):2d} points, max|raw-smoothed| {dmax:.4f}, smoothed rises with E: {mono}")
    s = pd.concat(T, names=["ion"]).reset_index(level=0)
    if extra_cols:
        s = s[["ion", "E", "frac", "smooth", "raw", "f_esc", "f_ion", "f_rec", "N", "sigma"]].rename(
            columns={"frac": "value_used", "smooth": "smoothed", "raw": "uncorrected",
                     "f_esc": "escaped_fraction", "f_ion": "from_ion", "f_rec": "from_recoils",
                     "sigma": "sigma_est"})
        s["N"] = s["N"].astype(int)
    else:
        s = s[["ion", "E", "frac", "smooth", "raw", "mode", "src", "N", "corrected", "sigma"]].rename(
            columns={"frac": "value_used", "raw": "uncorrected", "smooth": "smoothed", "sigma": "sigma_est"})
    s.round(5).to_csv(os.path.join(outdir, sources_name), index=False)


def be10_runs(batch, outdir):
    """Per-run summary of the 10Be 20 keV full-cascade vs Quick comparison (results7)."""
    rdir = os.path.join(batch, "results7")
    if not os.path.isdir(rdir):
        return
    recs = []
    for job in sorted(os.listdir(rdir)):
        if not re.match(r"^[FQ]_10Be_20keV_s\d+$", job):
            continue
        d = os.path.join(rdir, job)
        N = ions_calculated(d)
        if N is None:
            print(f"  {job}: no TDATA.txt, skipped")
            continue
        E0 = 20e3
        fi, fr = ioniz_fractions(os.path.join(d, "IONIZ.txt"), 20.0)
        esc = escaped_energy(os.path.join(d, "TRIMOUT.txt"))
        nb = sum(1 for line in open(os.path.join(d, "TRIMOUT.txt"), errors="replace")
                 if len(line.split()) >= 4 and line.split()[0] == "B" and line.split()[1].isdigit())
        fe = sum(esc.values()) / (E0 * N)
        recs.append(dict(job=job, mode=job[0], N=N, f_ion=fi, f_rec=fr, f_raw=fi + fr,
                         f_back=esc["B"] / (E0 * N), f_sput=esc["S"] / (E0 * N), n_back=nb,
                         f_esc=fe, f_dep=(fi + fr) / (1 - fe)))
    if recs:
        pd.DataFrame(recs).to_csv(os.path.join(outdir, "10Be_20keV_runs.csv"), index=False)
        print(f"  10Be: {len(recs)} runs")


def copy_stopping(batch, outdir):
    os.makedirs(outdir, exist_ok=True)
    n = 0
    for sub in ["stopping", "stopping2", "stopping3"]:  # later folders win (stopping3: 1H/3H/4He to 100 MeV)
        d = os.path.join(batch, sub)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith("_in_P10.txt") or f.endswith("Torr.txt"):  # skips *_in_P10-SRIMbuiltin.txt
                shutil.copy2(os.path.join(d, f), os.path.join(outdir, f))
                n += 1
    print(f"  copied {n} stopping tables")


def density_checks(df):
    """1H/3H/4He: the same energy at 860 and 2000 Torr (results11)."""
    pairs = []
    for ion in ("1H", "3H", "4He"):
        a = df[(df.ion == ion) & np.isclose(df.E, 2000) & (df["mode"] == "Q") & df.src.isin(["results5", "results2"])]
        a = a.sort_values("src", key=lambda c: c.map({"results5": 0, "results2": 1}))
        b = df[(df.ion == ion) & np.isclose(df.E, 2000) & (df["mode"] == "Q") & (df.src == "results11")]
        c = df[(df.ion == ion) & np.isclose(df.E, 4000) & (df["mode"] == "D") & (df.src == "results11")]
        d = df[(df.ion == ion) & np.isclose(df.E, 4000) & (df["mode"] == "Q") & (df.src == "results11")]
        for lo, hi, E in ((a, b, 2000), (c, d, 4000)):
            if len(lo) and len(hi):
                v860 = lo.iloc[0].get("f_dep", np.nan)
                v860 = lo.iloc[0].f_raw if pd.isna(v860) else v860
                pairs.append((ion, E, v860, hi.iloc[0].f_dep))
    if pairs:
        print("  density check (860 vs 2000 Torr): " + "; ".join(
            f"{i} {E:g} keV {x:.5f} vs {y:.5f}" for i, E, x, y in pairs))


def build_sets(batch, sets, out):
    """Tables for sets made by make_trim_batch.py, from setN_settings.json."""
    ion_out = os.path.join(out, "ionization")
    os.makedirs(ion_out, exist_ok=True)
    for N in sets:
        sp = os.path.join(batch, f"set{N}_settings.json")
        if not os.path.exists(sp):
            sys.exit(f"{sp} not found (sets made before make_trim_batch.py are built without --sets)")
        cfg = json.load(open(sp))
        print(f"Set {N}: {', '.join(cfg['isotopes'])} at {cfg['pressure_torr']:g} Torr")
        df = pd.DataFrame(parse_set(batch, f"results{N}", escape=True))
        if df.empty:
            print("  no finished runs yet")
            continue
        df.to_csv(os.path.join(ion_out, f"set{N}_runs.csv"), index=False)
        T = {}
        for ion, info in cfg["isotopes"].items():
            rows = []
            for E in info["energies_keV"]:
                r = None
                for mode in ("F", "Q"):  # full cascade preferred where both exist
                    if mode in info["modes"][f"{E:g}"]:
                        r = pick(df, ion, E, mode, [f"results{N}"])
                        if r is not None:
                            rows.append(table_row(r, E, mode))
                            break
                if r is None:
                    print(f"  MISSING {ion} {E:g} keV")
            if rows:
                T[ion] = pd.DataFrame(rows).sort_values("E").reset_index(drop=True)
        sm = cfg["smoothing"]
        if sm["method"] == "spline":
            if sm["c2"] == "auto":
                c2, per_ion = noise_constant(T, list(T), poly=sm["c2_poly"])
                if c2 is None:
                    c2 = 0.15
                    print(f"  too few full-cascade points to estimate c2; using {c2}")
                else:
                    print(f"  noise constant c2 = {c2:.3f} (per ion {per_ion})")
            else:
                c2 = float(sm["c2"])
            smooth(T, list(T), c2, sm["s_factor"])
        else:
            for t in T.values():
                t["smooth"], t["sigma"] = t["frac"], np.nan
        suffix = "" if cfg["pressure_torr"] == 860 else f"_{cfg['pressure_torr']:g}Torr"
        write_tables(T, ion_out, f"set{N}_sources.csv", extra_cols=True, suffix=suffix)
        sdir = os.path.join(batch, cfg.get("stopping_folder", f"stopping_set{N}"))
        if os.path.isdir(sdir):
            os.makedirs(os.path.join(out, "stopping"), exist_ok=True)
            for f in sorted(os.listdir(sdir)):
                shutil.copy2(os.path.join(sdir, f), os.path.join(out, "stopping", f))
            print(f"  copied {len(os.listdir(sdir))} stopping tables")
    print(f"Done: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", default=r"C:\SRIM\batch", help="folder with resultsN, inputsN, stopping*")
    ap.add_argument("--out", default=r"C:\SRIM\P10_tables_rebuilt", help="output folder")
    ap.add_argument("--sets", type=int, nargs="+", help="build only these sets made by make_trim_batch.py")
    a = ap.parse_args()
    if not os.path.isdir(a.batch):
        sys.exit(f"batch folder not found: {a.batch}")
    if a.sets:
        return build_sets(a.batch, a.sets, a.out)
    ion_out = os.path.join(a.out, "ionization")
    os.makedirs(ion_out, exist_ok=True)

    print("Parsing TRIM runs")
    rows = []
    for res in ["results2", "results3"] + ESCAPE_SETS:
        rows += parse_set(a.batch, res)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ion_out, "all_runs.csv"), index=False)

    print("Main tables (heavy ions, 4He, 1H, 3H)")
    T = build_main(df)
    c2, per_ion = noise_constant(T, HEAVY)
    print(f"  noise constant c2 = {c2:.3f} (per ion {per_ion})")
    smooth(T, HEAVY, c2)
    write_tables(T, ion_out, "ionization_fraction_sources.csv")
    density_checks(df)

    print("220Rn-chain recoil tables")
    R = build_rn_chain(df)
    if len(R) == len(RN_CHAIN):
        c2r, per_ion = noise_constant(R, RN_CHAIN)
        print(f"  noise constant c2 = {c2r:.3f} (per ion {per_ion})")
        smooth(R, RN_CHAIN, c2r)
        write_tables(R, ion_out, "Rn220_chain_recoils_sources.csv", extra_cols=True)

    be10_runs(a.batch, ion_out)
    print("Stopping tables")
    copy_stopping(a.batch, os.path.join(a.out, "stopping"))
    print(f"Done: {a.out}")


if __name__ == "__main__":
    main()
