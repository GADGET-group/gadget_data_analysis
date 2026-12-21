"""
Make a new set of SRIM-2013 batch files (TRIM.IN inputs, worker and launcher .bat files, SR Module
inputs) for ions in P10, with the settings used for the existing P10 tables as defaults.

    python make_trim_batch.py 22Mg 23Al
    python make_trim_batch.py 4He --extend-to-range 500 --range-pressure 2000
    python make_trim_batch.py 60Zn --cascade full --full-max 2000 --nions-full 100
    python make_trim_batch.py 7Be --energies 1 2 5 10 20 50 --smooth none

Then double-click run_parallelN.bat in the batch folder (it starts the TRIM workers and the SR
tables), and when the log says all workers finished, build the tables with
    python build_p10_tables.py --sets N
The smoothing options given here are saved in setN_settings.json and used by that step.

Needs only the Python standard library. The TRIM workers C:\\SRIM\\workers\\w1..w12 (each a copy of
the SRIM folder whose TRIM.cfg raises the cascade limit) must already exist, as for the earlier sets.

Defaults (the settings behind the existing tables):
  gas        P10 = 90 % Ar + 10 % CH4 by mole (atoms Ar:C:H = 0.9:0.1:0.4), 860 Torr, 293.15 K
  energies   Z >= 3: 1-2000 keV, 28 points; Z <= 2: 1-2000 keV, 26 points
  cascade    auto: full cascade up to 1000 keV for Z >= 3, Quick (Kinchin-Pease) above and for Z <= 2
  ions       full cascade 300 (<= 10 keV), 200 (<= 31 keV), 100 (<= 250 keV), 50 above; Quick 10000
  disk files backscattered, transmitted and sputtered atoms (needed for the escaped-energy correction)
  smoothing  logit-spline of the full-cascade points, s = 1.0 x number of points, noise constant
             c2 = median over this set's ions of the scatter about a quartic in ln E
  SR tables  1 keV to max(10 MeV, 2 x highest energy), MeV/(mg/cm2)
"""
import argparse
import json
import math
import os
import re
import sys

ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge "
            "As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm "
            "Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U "
            "Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()

# Masses (u) used for the existing tables; other isotopes need --mass or default to A.
MASSES = {"1H": 1.008, "3H": 3.016, "4He": 4.003, "10Be": 10.014, "15O": 15.003, "16O": 15.995,
          "16F": 16.011, "17F": 17.002, "19Ne": 19.002, "20Ne": 19.992, "56Ni": 55.943,
          "57Cu": 56.950, "59Cu": 58.940, "60Zn": 59.942, "208Pb": 207.977, "208Tl": 207.982,
          "212Pb": 211.992, "216Po": 216.002}

GRID_HEAVY = [2000, 1000, 750, 500, 350, 250, 200, 160, 125, 100, 80, 62, 50, 40, 31, 25, 20, 15,
              12, 10, 8, 6, 5, 4, 3, 2, 1.5, 1]
GRID_LIGHT = [2000, 1000, 500, 250, 200, 160, 125, 100, 80, 62, 50, 40, 31, 25, 20, 15, 12, 10,
              8, 6, 5, 4, 3, 2, 1.5, 1]
EXTENSION_KEV = [3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 14000, 16000, 18000,
                 20000, 25000, 30000, 35000, 40000, 45000, 50000, 60000, 70000, 80000, 90000, 100000]

# Proton projected range in P10 at 860 Torr (SRIM-2013 SR Module): (keV, mm)
PROTON_RANGE_860 = [(1, 0.02649), (2, 0.04897), (5, 0.1107), (10, 0.1993), (20, 0.3444), (50, 0.6805),
                    (100, 1.18), (200, 2.38), (500, 8.13), (1000, 23.02), (2000, 68.9), (3000, 133.7),
                    (5000, 313.9), (7000, 556.5), (10000, 1030), (15000, 2090), (20000, 3460),
                    (30000, 7100), (50000, 17590), (70000, 31970), (100000, 60010)]

TARGET = [  # symbol, Z, mass, stoichiometry, displacement, lattice, surface energies (eV)
    ("Ar", 18, 39.948, 0.9, 5.0, 1.0, 2.0),
    ("C", 6, 12.011, 0.1, 28.0, 3.0, 7.41),
    ("H", 1, 1.008, 0.4, 10.0, 3.0, 2.0),
]


def p10_density(torr, kelvin):
    """g/cm3 for an ideal gas of 90 % Ar + 10 % CH4 by mole."""
    M = 0.9 * 39.948 + 0.1 * 16.043
    return torr / 760 * 101325.0 * M / (8.314462 * kelvin) / 1e6


def parse_isotope(s, mass_override):
    m = re.fullmatch(r"(\d+)([A-Z][a-z]?)", s)
    if not m or m.group(2) not in ELEMENTS:
        sys.exit(f"cannot read isotope '{s}': give mass number then symbol, e.g. 60Zn")
    A, sym = int(m.group(1)), m.group(2)
    Z = ELEMENTS.index(sym) + 1
    if mass_override is not None:
        M = mass_override
    elif s in MASSES:
        M = MASSES[s]
    else:
        M = float(A)
        print(f"  note: no mass stored for {s}; using {M:g} u (give --mass for the exact value)")
    return dict(name=s, Z=Z, A=A, M=M)


def proton_range_mm(E_keV):
    t = PROTON_RANGE_860
    if E_keV <= t[0][0]:
        return t[0][1] * E_keV / t[0][0]
    for (e0, r0), (e1, r1) in zip(t, t[1:]):
        if E_keV <= e1:
            f = math.log(E_keV / e0) / math.log(e1 / e0)
            return math.exp(math.log(r0) + f * math.log(r1 / r0))
    return t[-1][1] * (E_keV / t[-1][0]) ** 1.75


def light_range_mm(ion, E_keV, density):
    """Approximate range (mm) of a Z <= 2 ion: proton range at equal velocity scaled by M/Z^2."""
    Ep = E_keV * 1.008 / ion["M"]
    return proton_range_mm(Ep) * (ion["M"] / 1.008) / ion["Z"] ** 2 * p10_density(860, 293.15) / density


def target_width_A(ion, E_keV, density):
    if ion["Z"] <= 2:
        mm = max(1.3 * light_range_mm(ion, E_keV, density), 5.0)
    else:  # the generous rule used for the heavy ions: 10 cm at 2 MeV and 860 Torr
        mm = 100.0 * (E_keV / 2000.0) ** 0.8 * p10_density(860, 293.15) / density
    return int(round(mm * 1e7, -3))


def n_full_default(E):
    return 300 if E <= 10 else 200 if E <= 31 else 100 if E <= 250 else 50


def trim_in(ion, E, seed, cascade, nions, density, torr):
    W = target_width_A(ion, E, density)
    title = f"{ion['name']} ({E:g} keV) into P10 {torr:g} Torr"
    s = ["==> SRIM-2013.00 This file controls TRIM Calculations.",
         "Ion: Z1 ,  M1,  Energy (keV), Angle,Number,Bragg Corr,AutoSave Number.",
         f"     {ion['Z']}   {ion['M']:.3f}   {E:g}   0   {nions}   0   {nions}",
         "Cascades(1=No;2=Full;3=Sputt;4-5=Ions;6-7=Neutrons), Random Number Seed, Reminders",
         f"                      {2 if cascade == 'F' else 1}                                   {seed}       0",
         "Diskfiles (0=no,1=yes): Ranges, Backscatt, Transmit, Sputtered, Collisions(1=Ion;2=Ion+Recoils), Special EXYZ.txt file",
         "                          0       1           1       1               0                               0",
         "Target material : Number of Elements & Layers",
         f'"{title[:36]:36s}"       {len(TARGET)}               1',
         "PlotType (0-5); Plot Depths: Xmin, Xmax(Ang.) [=0 0 for Viewing Full Target]",
         f"       5                         0            {W}",
         "Target Elements:    Z   Mass(amu)"]
    s += [f"Atom {i} = {sym} =      {z}  {m:.3f}" for i, (sym, z, m, *_) in enumerate(TARGET, 1)]
    s += ["Layer   Layer Name /               Width Density  " + "".join(f"  {sym}({z})" for sym, z, *_ in TARGET),
          "Numb.   Description                (Ang) (g/cm3)  " + "  Stoich" * len(TARGET),
          f' 1      "P10 gas"           {W}  {density:.5E}  ' + "".join(f"  {x[3]}" for x in TARGET),
          "0  Target layer phases (0=Solid, 1=Gas)", "1 ",
          "Target Compound Corrections (Bragg)", " 1  ",
          "Individual target atom displacement energies (eV)", "  " + "  ".join(f"{x[4]}" for x in TARGET),
          "Individual target atom lattice binding energies (eV)", "  " + "  ".join(f"{x[5]}" for x in TARGET),
          "Individual target atom surface binding energies (eV)", "  " + "  ".join(f"{x[6]}" for x in TARGET),
          "Stopping Power Version (1=2011, 0=2011)", " 0 "]
    return "\r\n".join(s) + "\r\n", W


def sr_in(ion, outname, density, emax):
    L = ["---Stopping/Range Input Data (Number-format: Period = Decimal Point)", "---Output File Name",
         f'"{outname}.txt"', "---Ion(Z), Ion Mass(u)", f"{ion['Z']}   {ion['M']:.3f}",
         "---Target Data: (Solid=0,Gas=1), Density(g/cm3), Compound Corr.", f"1    {density:.5E}    1",
         "---Number of Target Elements", " 3 ", "---Target Elements: (Z), Target name, Stoich, Target Mass(u)",
         '18   "Argon"   90   39.948', '6   "Carbon"   10   12.011', '1   "Hydrogen"   40   1.008',
         "---Output Stopping Units (1-8)", " 5", "---Ion Energy : E-Min(keV), E-Max(keV)", f" 1    {emax:g}"]
    return "\r\n".join(L) + "\r\n"


WORKER_BAT = r"""@echo off
rem Worker for cases_all{N}.txt ({DESC}).
setlocal enabledelayedexpansion
set B={BATCH}
set W={WORKERS}\w%1
set K=%1
title TRIM worker %1 set {N}
cd /d "%W%"
for /f "usebackq delims=" %%c in ("%B%\cases_all{N}.txt") do (
  if not exist "%B%\results{N}\%%c\IONIZ.txt" (
    mkdir "%B%\claims_set{N}\%%c" 2>nul && (
      echo [!date! !time!] w%K% start %%c >> "%B%\log_parallel.txt"
      copy /y "%B%\inputs{N}\%%c.IN" "%W%\TRIM.IN" >nul
      start "TRIM w%K% %%c" /min /wait /d "%W%" "%W%\TRIM.exe"
      call :collect %%c
    )
  )
)
echo [!date! !time!] w%K% set {N} finished >> "%B%\log_parallel.txt"
goto :eof

:collect
if not exist "%B%\results{N}\%1" mkdir "%B%\results{N}\%1"
if exist "%W%\IONIZ.txt" (
  move /y "%W%\*.txt" "%B%\results{N}\%1\" >nul
  if exist "%W%\SRIM Outputs\*.txt" move /y "%W%\SRIM Outputs\*.txt" "%B%\results{N}\%1\" >nul
  copy /y "%W%\SRIM Restore\TDATA.sav" "%B%\results{N}\%1\" >nul 2>nul
  copy /y "%B%\inputs{N}\%1.IN" "%B%\results{N}\%1\TRIM.IN" >nul
  echo [%date% %time%] w%K% collected %1 >> "%B%\log_parallel.txt"
) else (
  echo [%date% %time%] w%K% NO OUTPUT for %1 >> "%B%\log_parallel.txt"
)
goto :eof
"""

LAUNCH_BAT = r"""@echo off
rem Set {N}: {DESC}.
rem Starts up to {MAXW} TRIM workers on cases_all{N}.txt{SRNOTE}.
setlocal enabledelayedexpansion
set B={BATCH}
set /a N=%NUMBER_OF_PROCESSORS%-2
if %N% GTR {MAXW} set N={MAXW}
if %N% LSS 1 set N=1
if not exist "%B%\results{N}" mkdir "%B%\results{N}"
if not exist "%B%\claims_set{N}" mkdir "%B%\claims_set{N}"
echo ==== set {N} workers (%N%) queued %date% %time% >> "%B%\log_parallel.txt"
for /L %%k in (1,1,%N%) do (
  start "TRIM worker %%k set {N}" /min cmd /c "%B%\worker{N}.bat" %%k
  timeout /t 1 /nobreak >nul
)
{SRSTART}echo Queued %N% workers for set {N}.
timeout /t 5
"""

SR_BAT = r"""@echo off
rem Runs SRIM's SR Module once per case in cases_sr_set{N}.txt; tables go to {BATCH}\stopping_set{N}\
setlocal enabledelayedexpansion
set SRD={SRIM}\SR Module
set B={BATCH}
if not exist "%B%\stopping_set{N}" mkdir "%B%\stopping_set{N}"
if not exist "%B%\SR.IN.original" copy /y "%SRD%\SR.IN" "%B%\SR.IN.original" >nul
cd /d "%SRD%"
for /f "usebackq delims=" %%c in ("%B%\cases_sr_set{N}.txt") do (
  echo SR %%c
  copy /y "%B%\sr_inputs_set{N}\%%c.IN" "%SRD%\SR.IN" >nul
  start "SR %%c" /wait /d "%SRD%" "%SRD%\SRModule.exe"
  if exist "%SRD%\%%c.txt" (
    move /y "%SRD%\%%c.txt" "%B%\stopping_set{N}\%%c.txt" >nul
  ) else (
    echo   no output for %%c >> "%B%\log.txt"
  )
)
copy /y "%B%\SR.IN.original" "%SRD%\SR.IN" >nul
echo SR set {N} DONE >> "%B%\log.txt"
"""


def write(path, text):
    with open(path, "w", newline="") as fh:
        fh.write(text.replace("\r\n", "\n").replace("\n", "\r\n"))


def next_set_number(batch):
    used = [int(m.group(2)) for d in os.listdir(batch)
            for m in [re.fullmatch(r"(inputs|results|set)(\d+)(_settings\.json)?", d)] if m]
    return max(used + [11]) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("isotopes", nargs="+", help="e.g. 60Zn 4He 216Po")
    ap.add_argument("--mass", type=float, nargs="+", help="ion masses (u), one per isotope, overriding the stored ones")
    g = ap.add_argument_group("energies")
    g.add_argument("--energies", type=float, nargs="+", help="energies in keV (replaces the default grid)")
    g.add_argument("--emin", type=float, default=0, help="drop grid energies below this (keV)")
    g.add_argument("--emax", type=float, default=float("inf"), help="drop grid energies above this (keV)")
    g.add_argument("--extend-to-range", type=float, metavar="MM",
                   help="Z <= 2 only: add energies above 2 MeV until the range exceeds MM (approximate, from the proton range)")
    g.add_argument("--range-pressure", type=float, default=None, metavar="TORR",
                   help="pressure at which --extend-to-range applies (default --pressure)")
    g = ap.add_argument_group("TRIM settings")
    g.add_argument("--cascade", choices=["auto", "full", "quick", "both"], default="auto",
                   help="auto (default): full cascade up to --full-max for Z >= 3, Quick otherwise")
    g.add_argument("--full-max", type=float, default=1000, help="highest full-cascade energy in auto mode (keV, default 1000)")
    g.add_argument("--nions-full", type=int, help="ions per full-cascade run (default 300/200/100/50 by energy)")
    g.add_argument("--nions-quick", type=int, default=10000, help="ions per Quick run (default 10000)")
    g.add_argument("--pressure", type=float, default=860, help="P10 pressure in Torr (default 860)")
    g.add_argument("--temperature", type=float, default=293.15, help="gas temperature in K (default 293.15)")
    g.add_argument("--seed", type=int, help="first random seed (default 10000 x set + 1)")
    g = ap.add_argument_group("smoothing (saved for build_p10_tables.py --sets)")
    g.add_argument("--smooth", choices=["spline", "none"], default="spline",
                   help="spline (default): logit-spline of the full-cascade points; none: copy raw values")
    g.add_argument("--smooth-s", type=float, default=1.0, help="spline smoothing factor s = this x number of points (default 1.0)")
    g.add_argument("--smooth-c2", default="auto",
                   help="noise constant c2 in sigma_f = c2 (1 - f)/sqrt(N); auto (default) estimates it from the data")
    g.add_argument("--c2-poly", type=int, default=4, help="polynomial order in ln E for the auto c2 estimate (default 4)")
    g = ap.add_argument_group("files")
    g.add_argument("--set", type=int, help="set number N (default: next unused in the batch folder)")
    g.add_argument("--batch", default=r"C:\SRIM\batch", help=r"batch folder (default C:\SRIM\batch)")
    g.add_argument("--srim", default=r"C:\SRIM", help=r"SRIM folder (default C:\SRIM)")
    g.add_argument("--workers", default=r"C:\SRIM\workers", help=r"folder holding w1..wN TRIM copies")
    g.add_argument("--max-workers", type=int, default=12)
    g.add_argument("--no-sr", action="store_true", help="do not make SR Module stopping tables")
    a = ap.parse_args()

    if a.smooth_c2 != "auto":
        try:
            a.smooth_c2 = float(a.smooth_c2)
        except ValueError:
            sys.exit("--smooth-c2 takes auto or a number")
    if a.mass and len(a.mass) != len(a.isotopes):
        sys.exit("--mass needs one value per isotope")
    os.makedirs(a.batch, exist_ok=True)
    N = a.set if a.set is not None else next_set_number(a.batch)
    inp = os.path.join(a.batch, f"inputs{N}")
    if os.path.exists(inp) or os.path.exists(os.path.join(a.batch, f"results{N}")):
        sys.exit(f"set {N} already exists in {a.batch}; choose another --set")
    dens = p10_density(a.pressure, a.temperature)
    range_dens = p10_density(a.range_pressure or a.pressure, a.temperature)
    seed = a.seed if a.seed is not None else 10000 * N + 1
    os.makedirs(inp)

    ions, jobs, settings_ions = [], [], {}
    for k, s in enumerate(a.isotopes):
        ion = parse_isotope(s, a.mass[k] if a.mass else None)
        grid = sorted(a.energies) if a.energies else sorted(GRID_HEAVY if ion["Z"] >= 3 else GRID_LIGHT)
        grid = [E for E in grid if a.emin <= E <= a.emax]
        if a.extend_to_range:
            if ion["Z"] > 2:
                print(f"  note: --extend-to-range applies only to Z <= 2; skipped for {s}")
            else:
                for E in EXTENSION_KEV:
                    if E > max(grid):
                        grid.append(E)
                    if light_range_mm(ion, E, range_dens) > a.extend_to_range:
                        break
        modes = {}
        for E in grid:
            if a.cascade == "full":
                modes[E] = ["F"]
            elif a.cascade == "quick":
                modes[E] = ["Q"]
            elif a.cascade == "both":
                modes[E] = ["F", "Q"]
            else:
                modes[E] = ["F"] if (ion["Z"] >= 3 and E <= a.full_max) else ["Q"]
        for E in grid:
            for mode in modes[E]:
                n = (a.nions_full or n_full_default(E)) if mode == "F" else a.nions_quick
                job = f"{mode}_{s}_{E:g}keV"
                txt, W = trim_in(ion, E, seed, mode, n, dens, a.pressure)
                write(os.path.join(inp, job + ".IN"), txt)
                jobs.append((E * n * (30 if mode == "F" else 1), job))
                seed += 1
        ions.append(ion)
        settings_ions[s] = dict(Z=ion["Z"], mass=ion["M"], energies_keV=grid,
                                modes={f"{E:g}": modes[E] for E in grid})
        print(f"  {s}: Z={ion['Z']}, M={ion['M']:.3f} u, {len(grid)} energies {min(grid):g}-{max(grid):g} keV, "
              f"{sum(len(v) for v in modes.values())} runs")

    jobs.sort(reverse=True)  # longest first
    write(os.path.join(a.batch, f"cases_all{N}.txt"), "\n".join(j for _, j in jobs) + "\n")
    desc = f"{', '.join(a.isotopes)} in P10 at {a.pressure:g} Torr, cascade {a.cascade}"
    write(os.path.join(a.batch, f"worker{N}.bat"),
          WORKER_BAT.replace("{N}", str(N)).replace("{DESC}", desc).replace("{BATCH}", a.batch).replace("{WORKERS}", a.workers))

    sr_names = []
    if not a.no_sr:
        srd = os.path.join(a.batch, f"sr_inputs_set{N}")
        os.makedirs(srd, exist_ok=True)
        suffix = "" if a.pressure == 860 else f"_{a.pressure:g}Torr"
        for ion in ions:
            top = max(settings_ions[ion["name"]]["energies_keV"])
            emax = max(10000.0, 10 ** math.ceil(math.log10(2 * top)))
            name = f"{ion['name']}_in_P10{suffix}"
            write(os.path.join(srd, name + ".IN"), sr_in(ion, name, dens, emax))
            sr_names.append(name)
        write(os.path.join(a.batch, f"cases_sr_set{N}.txt"), "\n".join(sr_names) + "\n")
        write(os.path.join(a.batch, f"run_sr_set{N}.bat"),
              SR_BAT.replace("{N}", str(N)).replace("{BATCH}", a.batch).replace("{SRIM}", a.srim))
    write(os.path.join(a.batch, f"run_parallel{N}.bat"),
          LAUNCH_BAT.replace("{N}", str(N)).replace("{DESC}", desc).replace("{BATCH}", a.batch)
          .replace("{MAXW}", str(a.max_workers))
          .replace("{SRNOTE}", "" if a.no_sr else f" and the SR tables (run_sr_set{N}.bat)")
          .replace("{SRSTART}", "" if a.no_sr else f'start "SR tables" /min cmd /c "%B%\\run_sr_set{N}.bat"\n'))

    settings = dict(set=N, isotopes=settings_ions, pressure_torr=a.pressure, temperature_K=a.temperature,
                    density_g_cm3=dens, cascade=a.cascade, full_max_keV=a.full_max,
                    nions_full=a.nions_full or "300/200/100/50", nions_quick=a.nions_quick,
                    sr_tables=sr_names, stopping_folder=f"stopping_set{N}",
                    smoothing=dict(method=a.smooth, s_factor=a.smooth_s, c2=a.smooth_c2, c2_poly=a.c2_poly),
                    command=" ".join(sys.argv))
    with open(os.path.join(a.batch, f"set{N}_settings.json"), "w") as fh:
        json.dump(settings, fh, indent=1)
    print(f"Set {N}: {len(jobs)} TRIM runs in {inp}; P10 density {dens:.5E} g/cm3")
    print(f"Start it with {os.path.join(a.batch, f'run_parallel{N}.bat')}; "
          f"then: python build_p10_tables.py --sets {N}")


if __name__ == "__main__":
    main()
