#!/usr/bin/env python3
#
# LHE -> ROOT in NanoAOD GenPart-like format: every particle of the event
# (incoming, intermediate, final state), event weights, reweighting weights, Runs tree.
# No awkward / pylhe: lhe.py parses the LHE, nanoaod.py writes with PyROOT.
#
# Run:
#     python lhe2nano.py -i events.lhe.gz -o events.root
#     python lhe2nano.py -i run_01/events.lhe.gz run_02/events.lhe.gz -o merged.root
#     python lhe2nano.py -i events.lhe.gz -o events.root -n 1000 --status 1
#

import argparse

from lhe import LHEFile
from nanoaod import NanoWriter


def main():
    parser = argparse.ArgumentParser(description="LHE -> ROOT, NanoAOD GenPart-like format")
    parser.add_argument("-i", "--input", required=True, nargs="+", help="input LHE files (.lhe or .lhe.gz), merged in one output")
    parser.add_argument("-o", "--output", required=True, help="output ROOT file")
    parser.add_argument("-n", "--nevents", type=int, default=-1, help="maximum number of events per input file (-1 = all)")
    parser.add_argument("-s", "--status", type=int, nargs="+", default=None,
                        help="keep only particles with these LHE status (e.g. -1 1), mother indices remapped; default all")
    args = parser.parse_args()

    files = [LHEFile(path) for path in args.input]

    # the reweighting weights must be the same in all the files
    weightIds = files[0].init.weightIds()
    if not weightIds:
        # no <initrwgt> in the header: take the ids from the first event, if any
        first = next(iter(files[0]), None)
        weightIds = list(first.weights) if first is not None else []
    for lhe in files[1:]:
        ids = lhe.init.weightIds()
        if ids and ids != weightIds:
            raise RuntimeError(f"{lhe.path}: reweighting weights differ from {files[0].path}")

    writer = NanoWriter(args.output, weightIds)
    for lhe in files:
        init = lhe.init
        print(f"Reading LHE file: {lhe.path}")
        print(f"    beams {init.beamIds}, E = {init.beamEnergies} GeV, IDWTUP = {init.weightingStrategy}")
        print(f"    cross section in the header (pb): {init.xsec:.6g} +- {init.xsecErr:.3g}")
        count, sumw = writer.fill(lhe, args.nevents, args.status)
        if count == 0:
            print("    no events")
            continue
        print(f"    events: {count}, mean weight: {sumw / count:.6g}, sum of weights: {sumw:.6g}")
        #
        # weight normalisation: MadGraph event_norm = average (mean weight = xsec) or sum (sum = xsec)
        #
        xs = init.xsec
        if xs:
            if abs(sumw / count - xs) < 1e-3 * abs(xs):
                print("    -> mean weight = cross section (event_norm = average): yield = genWeight * L / N")
            elif abs(sumw - xs) < 1e-3 * abs(xs):
                print("    -> sum of weights = cross section (event_norm = sum): yield = genWeight * L")
            else:
                print("    -> weights do not match the header cross section (unit weights, partial file / -n, ...): check before using them")
    writer.close()
    print(f"events written: {writer.nEvents} -> {args.output}")
    if weightIds:
        print(f"reweighting weights: {len(weightIds)}")


if __name__ == "__main__":
    main()
