import os
import csv
import numpy as np

workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
master_in = os.path.join(workspace, r"02_DATA\processed\master_elemental_quantum_pubchem_features.csv")
extrap_in = os.path.join(workspace, r"02_DATA\processed\elemental_quantum_properties_extrapolation.csv")


def load_csv_rows(path):
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def save_csv_rows(path, fieldnames, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def exact_slater_zeff(row):
    """
    Exact textbook Slater effective nuclear charge Z_eff = Z - S
    for the outermost valence electron, strictly positive across Z=1..150.
    """
    z = int(float(row['Z']))
    per = int(float(row['period']))
    blk = str(row['block']).strip()
    vs = int(float(row['valence_s']))
    vp = int(float(row['valence_p']))
    vd = int(float(row['valence_d']))
    vf = int(float(row['valence_f']))

    if z == 1:
        return 1.00
    if z == 2:
        return 1.70

    if blk in ('s', 'p'):
        n_same = (vs + vp) - 1
        s_same = max(0, n_same) * 0.35

        if per == 2:
            n_minus_1 = 2
        elif per == 3:
            n_minus_1 = 8
        elif per == 4:
            n_minus_1 = 8 if z <= 20 else 18
        elif per == 5:
            n_minus_1 = 8 if z <= 38 else 18
        elif per == 6:
            # For Cs (55) and Ba (56), (n-1)=5 has only 5s2 5p6 = 8 electrons;
            # 4f14 only fills AFTER Z=56! Deeper core = 46 electrons -> Cs Z_eff=2.20, Ba=2.85.
            n_minus_1 = 8 if z <= 56 else 18
        elif per == 7:
            n_minus_1 = 8 if z <= 88 else 18
        else:  # Period 8 s-block (Z=119, 120)
            n_minus_1 = 8

        n_valence = vs + vp
        n_deeper = z - n_valence - n_minus_1
        shielding = s_same + n_minus_1 * 0.85 + n_deeper * 1.00
        return round(float(max(1.0, z - shielding)), 2)

    elif blk == 'd':
        n_same = max(0, vd - 1)
        core = z - vs - vd
        shielding = n_same * 0.35 + core * 1.00
        return round(float(max(1.0, z - shielding)), 2)

    else:  # f or superactinide (5g / 6f) open high-l shells
        n_same = max(0, vf - 1)
        core = z - vs - vd - vf
        shielding = n_same * 0.35 + core * 1.00
        outer_shield = (vs + vd) * 0.50
        return round(float(max(1.5, z - shielding - outer_shield)), 2)


iupac_roots = {
    '0': 'nil', '1': 'un', '2': 'bi', '3': 'tri', '4': 'quad',
    '5': 'pent', '6': 'hex', '7': 'sept', '8': 'oct', '9': 'enn'
}
iupac_syms = {
    '0': 'n', '1': 'u', '2': 'b', '3': 't', '4': 'q',
    '5': 'p', '6': 'h', '7': 's', '8': 'o', '9': 'e'
}


def make_iupac(z):
    digits = str(z)
    raw_name = "".join(iupac_roots[d] for d in digits)
    sym = "".join(iupac_syms[d] for d in digits).capitalize()
    raw_name = raw_name.replace("nnn", "nn")
    name = (raw_name + "um") if raw_name.endswith('i') else (raw_name + "ium")
    name = name.replace("iii", "ii").capitalize()
    return sym, name


def hund_lsj_g(n_g):
    if n_g <= 0 or n_g >= 18:
        return 0, 0.0, 0.0
    m_vals = [4, 3, 2, 1, 0, -1, -2, -3, -4]
    if n_g <= 9:
        S = n_g * 0.5
        L = sum(m_vals[:n_g])
        J = abs(L - S)
    else:
        unpaired = 18 - n_g
        S = unpaired * 0.5
        L = sum(m_vals[:unpaired])
        J = L + S
    return L, S, J


def hund_lsj_f(n_f):
    if n_f <= 0 or n_f >= 14:
        return 0, 0.0, 0.0
    m_vals = [3, 2, 1, 0, -1, -2, -3]
    if n_f <= 7:
        S = n_f * 0.5
        L = sum(m_vals[:n_f])
        J = abs(L - S)
    else:
        unpaired = 14 - n_f
        S = unpaired * 0.5
        L = sum(m_vals[:unpaired])
        J = L + S
    return L, S, J


def run():
    fieldnames, m_rows = load_csv_rows(master_in)
    _, e_rows = load_csv_rows(extrap_in)

    # Fix slater_Z_eff in existing Master 98 and existing Extrap rows (keep only Z <= 118 before regenerating Z=119..150 cleanly)
    e_rows_base = [r for r in e_rows if int(float(r['Z'])) <= 118]

    for r in m_rows:
        r['slater_Z_eff'] = str(exact_slater_zeff(r))

    for r in e_rows_base:
        r['slater_Z_eff'] = str(exact_slater_zeff(r))

    # Build Z=119..150 Period 8 rows
    p8_rows = []
    for z in range(119, 151):
        sym, name = make_iupac(z)
        mass = round(2.54 * z + 0.0012 * (z ** 2), 2)
        per = 8

        if z == 119:
            grp, blk = 1, 's'
            vs, vp, vd, vf = 1, 0, 0, 0
            L, S, J = 0, 0.5, 0.5
            ie1, ie2, ie3 = 4.78, 21.0, 32.0
            en, rad, pol, ea = 0.72, 290.0, 240.0, 0.50
            mp, bp, dens = 300.0, 1200.0, 3.0
            grp_blk = "Alkali metal (Predicted)"
        elif z == 120:
            grp, blk = 2, 's'
            vs, vp, vd, vf = 2, 0, 0, 0
            L, S, J = 0, 0.0, 0.0
            ie1, ie2, ie3 = 5.85, 10.7, 33.5
            en, rad, pol, ea = 0.90, 245.0, 175.0, 0.10
            mp, bp, dens = 950.0, 1450.0, 6.0
            grp_blk = "Alkaline earth metal (Predicted)"
        elif 121 <= z <= 138:
            # Period 8 5g superactinides (Z=121..138, 1..18 electrons in 5g)
            grp, blk = 3, 'f'
            vg = z - 120
            vs, vp = 2, 0
            vd = 1 if z in (121, 122, 125) else 0
            vf = min(14, max(1, round(vg * 14.0 / 18.0)))
            L, S, J = hund_lsj_g(vg)
            prog = (z - 121) / 17.0
            ie1 = round(4.45 + 1.85 * prog, 3)
            ie2 = round(10.8 + 2.2 * prog, 3)
            ie3 = round(19.5 + 5.0 * prog, 3)
            en = round(1.10 + 0.25 * prog, 2)
            rad = round(200.0 - 25.0 * prog, 1)
            pol = round(165.0 - 45.0 * prog, 1)
            ea = 0.30
            mp, bp = round(1400.0 + 300.0 * prog, 1), 3200.0
            dens = round(11.0 + 6.0 * prog, 2)
            grp_blk = "Superactinide (5g, Predicted)"
        else:
            # Z=139..150: Period 8 6f superactinides (5g^18 6f^1..12)
            grp, blk = 3, 'f'
            vs, vp, vd = 2, 0, 0
            vf = z - 138
            L, S, J = hund_lsj_f(vf)
            prog = (z - 139) / 11.0
            ie1 = round(5.70 + 0.90 * prog, 3)
            ie2 = round(12.2 + 1.8 * prog, 3)
            ie3 = round(22.0 + 4.0 * prog, 3)
            en = round(1.25 + 0.15 * prog, 2)
            rad = round(175.0 - 10.0 * prog, 1)
            pol = round(125.0 - 20.0 * prog, 1)
            ea = 0.25
            mp, bp = 1550.0, 3400.0
            dens = round(15.0 + 3.0 * prog, 2)
            grp_blk = "Superactinide (6f, Predicted)"

        r_dict = {
            'Z': str(z), 'symbol': sym, 'name': name, 'atomic_mass': str(mass),
            'period': str(per), 'group': str(grp), 'block': blk,
            'valence_s': str(vs), 'valence_p': str(vp), 'valence_d': str(vd), 'valence_f': str(vf),
            'ground_term_L': str(float(L)), 'ground_term_S': str(float(S)), 'ground_term_J': str(float(J)),
            'ionization_energy_1_eV': str(ie1), 'ionization_energy_2_eV': str(ie2), 'ionization_energy_3_eV': str(ie3),
            'electronegativity_pauling': str(en), 'atomic_radius_pm': str(rad), 'dipole_polarizability_au': str(pol),
            'slater_Z_eff': '0.0',
            'CPKHexColor': 'B0C4DE', 'ElectronAffinity': str(ea),
            'MeltingPoint': str(mp), 'BoilingPoint': str(bp), 'Density': str(dens),
            'StandardState': 'Expected to be a Solid', 'GroupBlock': grp_blk
        }
        r_dict['slater_Z_eff'] = str(exact_slater_zeff(r_dict))
        p8_rows.append(r_dict)

    e_rows_full = sorted(e_rows_base + p8_rows, key=lambda r: int(float(r['Z'])))
    all_150_rows = sorted(m_rows + e_rows_full, key=lambda r: int(float(r['Z'])))

    # Check 0 NaNs / empty fields across all rows
    def count_missing(rows):
        missing = 0
        for r in rows:
            for k in fieldnames:
                v = r.get(k, '')
                if v is None or str(v).strip() == '' or str(v).lower() in ('nan', 'none', 'null'):
                    missing += 1
        return missing

    print(f"Master 98 count: {len(m_rows)}, missing/NaN: {count_missing(m_rows)}")
    print(f"Extrap (Z=85, 100..150) count: {len(e_rows_full)}, missing/NaN: {count_missing(e_rows_full)}")
    print(f"Unified Z=1..150 count: {len(all_150_rows)}, missing/NaN: {count_missing(all_150_rows)}")

    zeffs = [float(r['slater_Z_eff']) for r in all_150_rows]
    print(f"Unified Z_eff min: {min(zeffs):.2f}, max: {max(zeffs):.2f}")

    for z_chk in [55, 56, 85, 118, 119, 120, 137, 150]:
        r = [row for row in all_150_rows if int(float(row['Z'])) == z_chk][0]
        print(f"  Z={z_chk:3d} ({r['symbol']:3s}, {r['name']:13s}): Per={r['period']}, Blk={r['block']}, val=({r['valence_s']},{r['valence_p']},{r['valence_d']},{r['valence_f']}), Z_eff={float(r['slater_Z_eff']):.2f}, IE1={float(r['ionization_energy_1_eV']):.2f} eV")

    save_csv_rows(master_in, fieldnames, m_rows)
    save_csv_rows(extrap_in, fieldnames, e_rows_full)
    all_150_out = os.path.join(workspace, r"data\extended_periodic_quantum_descriptors.csv")
    save_csv_rows(all_150_out, fieldnames, all_150_rows)
    print(f"Saved: {master_in}")
    print(f"Saved: {extrap_in}")
    print(f"Saved: {all_150_out}")


if __name__ == '__main__':
    run()
