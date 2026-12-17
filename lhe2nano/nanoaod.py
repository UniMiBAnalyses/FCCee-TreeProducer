#
# Write LHE events in a NanoAOD-like ROOT file (PyROOT, no awkward)
#
# Tree "Events", one entry per event:
#     nGenPart                    number of LHE particles in the event (all: incoming, intermediate, final)
#     GenPart_pt, _eta, _phi      from px, py, pz; pt = 0 (incoming beams) -> eta = +-1e10 (as TVector3::Eta)
#     GenPart_mass                the LHE mass column (not recomputed from E, p)
#     GenPart_pdgId
#     GenPart_status              LHE status: -1 incoming, 1 final state, 2 intermediate resonance (NOT the Pythia codes of NanoAOD)
#     GenPart_genPartIdxMother    0-based index of the first mother, -1 if none (as NanoAOD)
#     GenPart_genPartIdxMother2   0-based index of the second mother, -1 if none
#     GenPart_incomingpz          pz of the incoming particles, 0 for the others (as NanoAOD LHEPart)
#     GenPart_spin                LHE helicity (9 = not defined)
#     GenPart_color1, _color2     LHE colour lines
#     genWeight                   event weight XWGTUP
#     LHEWeight_originalXWGTUP    same as genWeight
#     Generator_scalePDF          event scale SCALUP [GeV]
#     LHE_AlphaS, LHE_AlphaQED    AQCDUP, AQEDUP
#     LHE_processId               IDPRUP
#     event                       event number (from 1, continuous over the input files)
#     nLHEReweightingWeight, LHEReweightingWeight
#                                 only if the files have <rwgt> weights: ratio w_i / XWGTUP (as NanoAOD)
#
# Tree "Runs", one entry per input file (as NanoAOD):
#     run, genEventCount, genEventSumw, genEventSumw2, xsec / xsecErr [pb] of the header,
#     IDWTUP, beam ids and energies, nLHEReweightingSumw / LHEReweightingSumw (sum of w_i, if any)
#
# TNamed: "LHEReweightingWeight_ids" (ids of the weights, in order, comma separated),
#         "LHEReweightingWeight_groups" (group: ids), "LHEHeader" (header of the first file)
#

from array import array

import ROOT

MAX_PARTICLES = 500
MAX_WEIGHTS = 5000


class NanoWriter:
    def __init__(self, path, weightIds=None):
        self.file = ROOT.TFile(path, "RECREATE")
        self.weightIds = list(weightIds) if weightIds else []
        if len(self.weightIds) > MAX_WEIGHTS:
            raise RuntimeError(f"too many reweighting weights: {len(self.weightIds)} > {MAX_WEIGHTS}")

        #
        # Events
        #
        self.events = ROOT.TTree("Events", "Events")
        self.b = {}
        # (array typecode, ROOT leaf type): "I"/i unsigned int (counters, as NanoAOD), "i"/I int, "f"/F float, "Q"/l ULong64
        self.add(self.events, "nGenPart", "I", "i", 1)
        for name in ["pt", "eta", "phi", "mass", "incomingpz", "spin"]:
            self.add(self.events, "GenPart_" + name, "f", "F", MAX_PARTICLES, "nGenPart")
        for name in ["pdgId", "status", "genPartIdxMother", "genPartIdxMother2", "color1", "color2"]:
            self.add(self.events, "GenPart_" + name, "i", "I", MAX_PARTICLES, "nGenPart")
        for name in ["genWeight", "LHEWeight_originalXWGTUP", "Generator_scalePDF", "LHE_AlphaS", "LHE_AlphaQED"]:
            self.add(self.events, name, "f", "F", 1)
        self.add(self.events, "LHE_processId", "i", "I", 1)
        self.add(self.events, "event", "Q", "l", 1)
        if self.weightIds:
            self.add(self.events, "nLHEReweightingWeight", "I", "i", 1)
            self.add(self.events, "LHEReweightingWeight", "f", "F", MAX_WEIGHTS, "nLHEReweightingWeight")

        #
        # Runs
        #
        self.runs = ROOT.TTree("Runs", "Runs")
        self.add(self.runs, "run", "I", "i", 1)
        self.add(self.runs, "genEventCount", "q", "L", 1)
        for name in ["genEventSumw", "genEventSumw2", "xsec", "xsecErr", "beamEnergy1", "beamEnergy2"]:
            self.add(self.runs, name, "d", "D", 1)
        for name in ["IDWTUP", "beamId1", "beamId2"]:
            self.add(self.runs, name, "i", "I", 1)
        if self.weightIds:
            self.add(self.runs, "nLHEReweightingSumw", "I", "i", 1)
            self.add(self.runs, "LHEReweightingSumw", "d", "D", MAX_WEIGHTS, "nLHEReweightingSumw")

        self.nEvents = 0
        self.nRuns = 0
        self.header = None
        self.groups = None

    def add(self, tree, name, typecode, leafType, size, counter=None):
        buf = array(typecode, [0] * size)
        leaf = f"{name}[{counter}]/{leafType}" if counter else f"{name}/{leafType}"
        tree.Branch(name, buf, leaf)
        self.b[name] = buf

    #
    # one input file: events + one entry of Runs
    #
    def fill(self, lhe, maxEvents=-1, statusToKeep=None):
        init = lhe.init
        if self.header is None:
            self.header = init.header
            self.groups = init.weightGroups
        b = self.b
        count = 0
        sumw = 0.
        sumw2 = 0.
        sumwRwgt = [0.] * len(self.weightIds)
        for event in lhe.events(maxEvents):
            self.fillEvent(event, statusToKeep)
            count += 1
            sumw += event.weight
            sumw2 += event.weight ** 2
            if self.weightIds:
                for i, wid in enumerate(self.weightIds):
                    sumwRwgt[i] += event.weights[wid]

        self.nRuns += 1
        b["run"][0] = self.nRuns
        b["genEventCount"][0] = count
        b["genEventSumw"][0] = sumw
        b["genEventSumw2"][0] = sumw2
        b["xsec"][0] = init.xsec
        b["xsecErr"][0] = init.xsecErr
        b["IDWTUP"][0] = init.weightingStrategy
        b["beamId1"][0], b["beamId2"][0] = init.beamIds
        b["beamEnergy1"][0], b["beamEnergy2"][0] = init.beamEnergies
        if self.weightIds:
            b["nLHEReweightingSumw"][0] = len(self.weightIds)
            for i, s in enumerate(sumwRwgt):
                b["LHEReweightingSumw"][i] = s
        self.runs.Fill()
        return count, sumw

    def fillEvent(self, event, statusToKeep=None):
        b = self.b
        particles = event.particles
        if statusToKeep is not None:
            # keep only some status, mother indices remapped to the closest kept ancestor
            kept = [p for p in particles if p.status in statusToKeep]
            newIndex = {p.index: i for i, p in enumerate(kept)}
        else:
            kept = particles
            newIndex = None
        n = len(kept)
        if n > MAX_PARTICLES:
            raise RuntimeError(f"{n} particles > MAX_PARTICLES = {MAX_PARTICLES}")
        b["nGenPart"][0] = n
        def keptAncestor(index):
            # as the NanoAOD GenPart pruning: closest kept ancestor (following the first mother), -1 if none
            while index >= 0 and index not in newIndex:
                index = particles[index].mother1 - 1
            return newIndex.get(index, -1)
        for i, p in enumerate(kept):
            m1 = p.mother1 - 1
            m2 = p.mother2 - 1
            if newIndex is not None:
                m1 = keptAncestor(m1)
                m2 = keptAncestor(m2)
            b["GenPart_pt"][i] = p.pt
            b["GenPart_eta"][i] = p.eta
            b["GenPart_phi"][i] = p.phi
            b["GenPart_mass"][i] = p.m
            b["GenPart_incomingpz"][i] = p.pz if p.status == -1 else 0.
            b["GenPart_spin"][i] = p.spin
            b["GenPart_pdgId"][i] = p.pdgId
            b["GenPart_status"][i] = p.status
            b["GenPart_genPartIdxMother"][i] = m1
            b["GenPart_genPartIdxMother2"][i] = m2
            b["GenPart_color1"][i] = p.color1
            b["GenPart_color2"][i] = p.color2
        b["genWeight"][0] = event.weight
        b["LHEWeight_originalXWGTUP"][0] = event.weight
        b["Generator_scalePDF"][0] = event.scale
        b["LHE_AlphaS"][0] = event.aqcd
        b["LHE_AlphaQED"][0] = event.aqed
        b["LHE_processId"][0] = event.processId
        self.nEvents += 1
        b["event"][0] = self.nEvents
        if self.weightIds:
            b["nLHEReweightingWeight"][0] = len(self.weightIds)
            for i, wid in enumerate(self.weightIds):
                if wid not in event.weights:
                    raise RuntimeError(f"event {self.nEvents}: reweighting weight {wid} missing")
                b["LHEReweightingWeight"][i] = event.weights[wid] / event.weight if event.weight != 0 else 0.
        self.events.Fill()

    def close(self):
        self.file.cd()
        self.events.Write()
        self.runs.Write()
        if self.weightIds:
            ROOT.TNamed("LHEReweightingWeight_ids", ",".join(self.weightIds)).Write()
        if self.groups:
            text = "\n".join(f"{g.name}: " + ",".join(wid for wid, _ in g.weights) for g in self.groups)
            ROOT.TNamed("LHEReweightingWeight_groups", text).Write()
        if self.header:
            ROOT.TNamed("LHEHeader", self.header).Write()
        self.file.Close()
