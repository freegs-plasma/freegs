#!/usr/bin/env python
#
# Grad-Shafranov solver example
# Free boundary spheromak (compact torus) held by external coils,
# with and without a line current along the symmetry axis
#
# A spheromak has no toroidal field outside the plasma: its poloidal current
# flows only inside the separatrix, so f = R*Bt is zero on the separatrix and
# the safety factor q falls to zero there.
#
# A current I_axis carried along the Z axis (R = 0), for example by a central
# rod or a plasma column, adds the vacuum toroidal field
# Bt = mu0 * I_axis / (2 pi R) everywhere. In FreeGS this is the vacuum f:
#
#     fvac = R * Bt = mu0 * I_axis / (2 pi)
#
# The coils, profiles and grid below are the same for both cases; only fvac
# changes. ConstrainPaxisIp fixes the toroidal current density, so the flux
# surfaces and coil currents come out the same in both cases, while f, Bt and
# q change.

import matplotlib.pyplot as plt
import numpy as np

import freegs
from freegs.machine import Coil, Machine

mu0 = 4e-7 * np.pi

Ip = 3e5  # Toroidal plasma current [A]
paxis = 2e3  # Plasma pressure on the magnetic axis [Pa]
I_axis = 1e5  # Current along the symmetry axis [A]


def spheromak_machine():
    """
    Two coils near the axis carry current in the same direction as the
    plasma and make the X-points above and below the ring. Two outer coils
    supply the vertical field that holds the ring against its hoop force.
    """
    coils = [
        ("XU", Coil(0.15, 0.75)),
        ("XL", Coil(0.15, -0.75)),
        ("VU", Coil(1.1, 0.6)),
        ("VL", Coil(1.1, -0.6)),
    ]
    return Machine(coils)


def solve_spheromak(fvac):
    """
    Solve the free boundary problem for a given vacuum f = R*Bt.
    Returns the equilibrium and the coil current constraints.
    """
    eq = freegs.Equilibrium(
        tokamak=spheromak_machine(),
        Rmin=0.02,
        Rmax=1.2,  # Radial domain, close to the axis
        Zmin=-1.0,
        Zmax=1.0,  # Height range
        nx=65,
        ny=65,  # Number of grid points
        boundary=freegs.boundary.freeBoundaryHagenow,
    )

    profiles = freegs.jtor.ConstrainPaxisIp(eq, paxis, Ip, fvac, Raxis=0.5)

    # X-points above and below the ring, and the outer midplane edge
    # on the same flux surface as the X-points
    xpoints = [(0.25, -0.55), (0.25, 0.55)]
    isoflux = [(0.25, 0.55, 0.85, 0.0), (0.25, -0.55, 0.85, 0.0)]
    constrain = freegs.control.constrain(xpoints=xpoints, isoflux=isoflux, gamma=1e-12)

    freegs.solve(eq, profiles, constrain, show=False)
    return eq, constrain


#########################################
# Plain spheromak: no axial current

eq_plain, _ = solve_spheromak(0.0)

#########################################
# Spheromak with a line current along the axis

fvac = mu0 * I_axis / (2 * np.pi)
eq, constrain = solve_spheromak(fvac)

print("Done!")

print(f"Plasma current: {eq.plasmaCurrent():e} Amps")
print(f"Axial line current: {I_axis:e} Amps, so fvac = R*Bt = {fvac:.4f} T m")
print(
    f"Magnetic axis: R = {eq.magneticAxis()[0]:.3f} m, Z = {eq.magneticAxis()[1]:.3f} m"
)
print(f"Poloidal beta: {eq.poloidalBeta():e}")

# Currents in the coils
eq.tokamak.printCurrents()

# Outside the plasma, Bt is the field of the line current alone
print("\nToroidal field outside the plasma:")
print("\t R [m] \t Z [m] \t Bt [T] \t mu0*I_axis/(2*pi*R) [T]")
for R, Z in [(0.08, 0.0), (0.05, 0.6), (1.0, 0.0)]:
    Bt = float(eq.Btor(R, Z))
    print(f"\t{R:.2f}\t{Z:.2f}\t{Bt:.5f}\t{mu0 * I_axis / (2 * np.pi * R):.5f}")

# Safety factor. Without the axial current q falls to zero at the separatrix;
# the axial current raises q towards the edge.
psinorm_plain, q_plain = eq_plain.q()
psinorm, q = eq.q()

print("\nSafety factor:\n\tpsi \t no axial current \t with axial current")
for i in [0, len(psinorm) // 2, len(psinorm) - 1]:
    print(f"\t{psinorm[i]:.2f}\t{q_plain[i]:.3f}\t\t\t{q[i]:.3f}")

##############################################
# Final plot of the equilibrium with the axial current

axis = eq.plot(show=False)
eq.tokamak.plot(axis=axis, show=False)
constrain.plot(axis=axis, show=True)

# Safety factor in both cases

plt.plot(psinorm_plain, q_plain, label="No axial current")
plt.plot(psinorm, q, label=f"Axial current {I_axis / 1e3:.0f} kA")
plt.xlabel(r"Normalised $\psi$")
plt.ylabel("Safety factor")
plt.legend()
plt.show()
