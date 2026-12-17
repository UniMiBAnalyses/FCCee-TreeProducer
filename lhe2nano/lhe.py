#
# LHE reader, pure python (no awkward / pylhe), plain or gzipped files.
# Classes as in pylhe: LHEFile -> init (beams, processes, weight groups) + events -> particles.
#
# Example:
#     from lhe import LHEFile      # with the lhe2nano folder in PYTHONPATH
#     lhe = LHEFile("events.lhe.gz")
#     print (lhe.init.xsec, lhe.init.weightIds())
#     for event in lhe:
#         for p in event.particles:
#             print (p.pdgId, p.status, p.pt, [m.pdgId for m in event.mothers(p)])
#

import gzip
import math
import re


def openLHE(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r")


def toFloat(text):
    # Fortran exponents (1.0D+02) too
    return float(text.replace("d", "e").replace("D", "e"))


re_attr = re.compile(r"""([\w:.-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")

def parseAttributes(tag):
    # <event npLO=" -1 " npNLO="1"> -> {"npLO": "-1", "npNLO": "1"}
    return {m.group(1): (m.group(2) if m.group(2) is not None else m.group(3)).strip() for m in re_attr.finditer(tag)}


#
# particle: one line of the event block
#
class LHEParticle:
    __slots__ = ("index", "pdgId", "status", "mother1", "mother2", "color1", "color2",
                 "px", "py", "pz", "e", "m", "lifetime", "spin")

    def __init__(self, index, line):
        # IDUP ISTUP MOTHUP1 MOTHUP2 ICOLUP1 ICOLUP2 px py pz E m VTIMUP SPINUP
        v = line.split()
        self.index = index                        # 0-based position in the event
        self.pdgId = int(v[0])
        self.status = int(v[1])                   # -1 incoming, 1 final state, 2 intermediate resonance, ...
        self.mother1 = int(v[2])                  # 1-based, 0 = none (LHE convention)
        self.mother2 = int(v[3])
        self.color1 = int(v[4])
        self.color2 = int(v[5])
        self.px = toFloat(v[6])
        self.py = toFloat(v[7])
        self.pz = toFloat(v[8])
        self.e = toFloat(v[9])
        self.m = toFloat(v[10])
        self.lifetime = toFloat(v[11])
        self.spin = toFloat(v[12])

    @property
    def pt(self):
        return math.hypot(self.px, self.py)

    @property
    def eta(self):
        # +-1e10 for pt = 0, as TVector3::Eta
        pt = self.pt
        return math.asinh(self.pz / pt) if pt > 0 else math.copysign(1e10, self.pz)

    @property
    def phi(self):
        return math.atan2(self.py, self.px)

    @property
    def p(self):
        return math.sqrt(self.px**2 + self.py**2 + self.pz**2)

    def motherIndices(self):
        # 0-based indices of the mothers: a range mother1..mother2 if both set and mother2 > mother1 (LHE convention)
        if self.mother1 <= 0:
            return []
        if self.mother2 <= 0 or self.mother2 == self.mother1:
            return [self.mother1 - 1]
        return list(range(self.mother1 - 1, self.mother2))

    def __repr__(self):
        return f"LHEParticle(index={self.index}, pdgId={self.pdgId}, status={self.status}, mothers={self.motherIndices()}, pt={self.pt:.4g}, eta={self.eta:.4g}, m={self.m:.4g})"


#
# event
#
class LHEEvent:
    __slots__ = ("nup", "processId", "weight", "scale", "aqed", "aqcd", "particles", "weights", "attributes", "extra")

    def __init__(self, tag, lines):
        self.attributes = parseAttributes(tag)
        body = [l for l in lines if l.strip() and not l.lstrip().startswith("#")]
        # NUP IDPRUP XWGTUP SCALUP AQEDUP AQCDUP
        head = body[0].split()
        self.nup = int(head[0])
        self.processId = int(head[1])
        self.weight = toFloat(head[2])
        self.scale = toFloat(head[3])
        self.aqed = toFloat(head[4])
        self.aqcd = toFloat(head[5])
        self.particles = [LHEParticle(i, l) for i, l in enumerate(body[1:1 + self.nup])]
        # everything after the particles: <rwgt>, <mgrwt>, <scales>, comments, ...
        self.extra = "".join(body[1 + self.nup:])
        # reweighting weights {id: value}, in the order of the file
        self.weights = {m.group(1): toFloat(m.group(2)) for m in re_wgt.finditer(self.extra)}

    def mothers(self, particle):
        return [self.particles[i] for i in particle.motherIndices()]

    def daughters(self, particle):
        return [p for p in self.particles if particle.index in p.motherIndices()]

    def select(self, status=None, pdgId=None):
        # particles with given status / |pdgId| (single value or list)
        def match(value, wanted):
            if wanted is None:
                return True
            return value in wanted if isinstance(wanted, (list, tuple, set)) else value == wanted
        return [p for p in self.particles if match(p.status, status) and match(abs(p.pdgId), pdgId)]

    def __repr__(self):
        return f"LHEEvent(nup={self.nup}, weight={self.weight:.6g}, scale={self.scale:.4g}, weights={len(self.weights)})"


re_wgt = re.compile(r"""<wgt\s+id\s*=\s*['"]([^'"]+)['"][^>]*>\s*([-+0-9.eEdD]+)\s*</wgt>""")


#
# header / init
#
class LHEWeightGroup:
    def __init__(self, attributes, weights):
        self.attributes = attributes              # e.g. {"type": "scale_variation", "combine": "envelope"} or {"name": ...}
        self.weights = weights                    # list of (id, description)

    @property
    def name(self):
        return self.attributes.get("name", self.attributes.get("type", ""))

    def __repr__(self):
        return f"LHEWeightGroup({self.name!r}, {len(self.weights)} weights)"


class LHEProcess:
    def __init__(self, line):
        # XSECUP XERRUP XMAXUP LPRUP
        v = line.split()
        self.xsec = toFloat(v[0])                 # pb
        self.xsecErr = toFloat(v[1])
        self.xmax = toFloat(v[2])
        self.processId = int(v[3])

    def __repr__(self):
        return f"LHEProcess(id={self.processId}, xsec={self.xsec:.6g} +- {self.xsecErr:.3g} pb)"


re_weightgroup = re.compile(r"<weightgroup([^>]*)>(.*?)</weightgroup>", re.S)
re_weight = re.compile(r"""<weight\s+id\s*=\s*['"]([^'"]+)['"][^>]*>(.*?)</weight>""", re.S)

class LHEInit:
    def __init__(self, header, initLines):
        self.header = header                      # text of <header> ... </header> (may be empty)
        lines = [l for l in initLines if l.strip() and not l.lstrip().startswith("<") and not l.lstrip().startswith("#")]
        # IDBMUP1 IDBMUP2 EBMUP1 EBMUP2 PDFGUP1 PDFGUP2 PDFSUP1 PDFSUP2 IDWTUP NPRUP
        v = lines[0].split()
        self.beamIds = (int(v[0]), int(v[1]))
        self.beamEnergies = (toFloat(v[2]), toFloat(v[3]))
        self.pdfGroups = (int(v[4]), int(v[5]))
        self.pdfSets = (int(v[6]), int(v[7]))
        self.weightingStrategy = int(v[8])        # IDWTUP
        nprup = int(v[9])
        self.processes = [LHEProcess(l) for l in lines[1:1 + nprup]]
        self.generators = [parseAttributes(l) for l in initLines if l.lstrip().startswith("<generator")]
        # <initrwgt> weight groups (weights outside a group go in a group with no attributes)
        self.weightGroups = []
        m = re.search(r"<initrwgt>(.*?)</initrwgt>", header, re.S)
        if m:
            text = m.group(1)
            for g in re_weightgroup.finditer(text):
                self.weightGroups.append(LHEWeightGroup(parseAttributes(g.group(1)),
                                                        [(w.group(1), w.group(2).strip()) for w in re_weight.finditer(g.group(2))]))
            loose = re_weightgroup.sub("", text)
            ws = [(w.group(1), w.group(2).strip()) for w in re_weight.finditer(loose)]
            if ws:
                self.weightGroups.append(LHEWeightGroup({}, ws))

    @property
    def sqrts(self):
        # GeV, for head-on beams
        return self.beamEnergies[0] + self.beamEnergies[1]

    @property
    def xsec(self):
        # pb, sum over the processes
        return sum(p.xsec for p in self.processes)

    @property
    def xsecErr(self):
        return math.sqrt(sum(p.xsecErr**2 for p in self.processes))

    def weightIds(self):
        return [wid for g in self.weightGroups for wid, _ in g.weights]

    def __repr__(self):
        return (f"LHEInit(beams={self.beamIds}, E={self.beamEnergies} GeV, IDWTUP={self.weightingStrategy}, "
                f"xsec={self.xsec:.6g} +- {self.xsecErr:.3g} pb, processes={len(self.processes)}, weightGroups={self.weightGroups})")


#
# file: header + init read at creation, events read lazily when iterating
#
class LHEFile:
    def __init__(self, path):
        self.path = path
        header = []
        initLines = []
        where = None
        with openLHE(path) as f:
            for line in f:
                s = line.lstrip()
                if where is None:
                    # exact tags: <initrwgt> must not match <init>
                    if re.match(r"<header(\s|>)", s):
                        where = "header"
                    elif re.match(r"<init(\s|>)", s):
                        where = "init"
                    elif s.startswith("<event"):
                        break
                    continue
                if where == "header":
                    if s.startswith("</header>"):
                        where = None
                    else:
                        header.append(line)
                elif where == "init":
                    if s.startswith("</init>"):
                        break
                    initLines.append(line)
        if not initLines:
            raise RuntimeError(f"{path}: no <init> block, not an LHE file?")
        self.init = LHEInit("".join(header), initLines)

    def __iter__(self):
        with openLHE(self.path) as f:
            tag = None
            block = None
            for line in f:
                s = line.lstrip()
                if block is None:
                    if s.startswith("<event"):
                        tag = s
                        block = []
                    continue
                if s.startswith("</event"):
                    yield LHEEvent(tag, block)
                    block = None
                    continue
                block.append(line)

    def events(self, maxEvents=-1):
        for iEvent, event in enumerate(self):
            if maxEvents >= 0 and iEvent >= maxEvents:
                return
            yield event

    def countEvents(self):
        n = 0
        with openLHE(self.path) as f:
            for line in f:
                if line.lstrip().startswith("</event"):
                    n += 1
        return n
