lhe2nano
====

LHE -> ROOT in NanoAOD GenPart-like format, pure python + PyROOT (no awkward, no pylhe).
Every particle of the event is written: incoming, intermediate and final state.

Where:

    lhe.py        LHE reader (plain or .gz): LHEFile, LHEInit (beams, processes, cross section, weight groups), LHEEvent, LHEParticle
    nanoaod.py    NanoWriter: trees Events and Runs, as NanoAOD
    lhe2nano.py   command line converter

Run:

    python lhe2nano.py -i events.lhe.gz -o events.root
    python lhe2nano.py -i run_01/events.lhe.gz run_02/events.lhe.gz -o merged.root
    python lhe2nano.py -i events.lhe.gz -o events.root -n 1000 --status -1 1

Where:

    -i/--input     one or more LHE files, merged in one output (one Runs entry per file)
    -n/--nevents   maximum number of events per file
    -s/--status    keep only these LHE status (-1 incoming, 1 final, 2 intermediate); mothers point to the closest kept ancestor

Events tree:

    nGenPart, GenPart_pt, _eta, _phi, _mass, _pdgId, _status, _genPartIdxMother (0-based, -1 = none),
    GenPart_genPartIdxMother2, _incomingpz, _spin, _color1, _color2
    genWeight, LHEWeight_originalXWGTUP, Generator_scalePDF, LHE_AlphaS, LHE_AlphaQED, LHE_processId, event
    nLHEReweightingWeight, LHEReweightingWeight (w_i / XWGTUP, as NanoAOD), only if the LHE has <rwgt> weights

Runs tree:

    run, genEventCount, genEventSumw, genEventSumw2, xsec, xsecErr (pb), IDWTUP, beamId1/2, beamEnergy1/2,
    nLHEReweightingSumw, LHEReweightingSumw

NB: GenPart_status is the LHE status, not the Pythia one of NanoAOD.
    GenPart_mass is the LHE mass column. Incoming beams have pt = 0 and eta = +-1e10 (as TVector3::Eta).
    Weight ids and groups are saved in the TNamed LHEReweightingWeight_ids and LHEReweightingWeight_groups, the LHE header in LHEHeader.
    The expected yield is genWeight * L / N only for MadGraph event_norm = average: the converter prints mean and sum of the weights vs the header cross section.

Python:

    import sys
    sys.path.append("FCCee-TreeProducer/lhe2nano")
    from lhe import LHEFile
    lhe = LHEFile("events.lhe.gz")
    print (lhe.init.xsec, lhe.init.weightIds())
    for event in lhe:
        for p in event.select(status=1):
            print (p.pdgId, p.pt, p.eta, [m.pdgId for m in event.mothers(p)])

Example, e+e- -> W+W- (undecayed W) at sqrt(s) = 164 GeV.
Generate with MadGraph5_aMC@NLO (e.g. v3.8.1), commands in ee_ww.mg5:

    import model sm
    generate e+ e- > w+ w-
    output ee_ww_164
    launch ee_ww_164
    shower=OFF
    madspin=OFF
    done
    set lpp1 0
    set lpp2 0
    set ebeam1 82
    set ebeam2 82
    set nevents 10000
    done

Run:

    python3 MG5_aMC_v3_8_1/bin/mg5_aMC ee_ww.mg5
    python lhe2nano.py -i ee_ww_164/Events/run_01/unweighted_events.lhe.gz -o ee_ww_164.root
    root -l ee_ww_164.root draw.cxx

Where draw.cxx plots mWW and the pT of W+ and W-, normalised to the cross section (pb).
NB: at LO without ISR and with on-shell W, mWW = sqrt(s) and pT has the endpoint |p_W| = sqrt(E_beam^2 - mW^2) (16 GeV here).
