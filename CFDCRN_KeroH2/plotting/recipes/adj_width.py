from CFDCRN_KeroH2.util import logtools

if __name__ == "__main__":
    logtools.log("Determine appropriate width per figure to match height", override_prepend=True)
    w1 = float(input("Width for first figure (with y labels) [any unit]: "))
    w2 = float(input("Width for other figures (without y labels) [same unit!]: "))
    nother = int(input("Number of other figures (default: 1): ") or 1)
    tot_w = float(input("Total width available [fraction] (default: 1.0 - 0.01*nfig): ") or 0.99 - 0.01 * nother)

    rB = tot_w / (w1 / w2 + nother)
    rA = rB * w1 / w2

    logtools.log()
    logtools.log(f"Width (ratio) for first figure: {rA:.12f}", override_prepend=True)
    logtools.log(f"Width (ratio) for other figures: {rB:.12f}", override_prepend=True)
