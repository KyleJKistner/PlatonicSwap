"""sealed_eval_harness.py — PlatonicSwap sealed-split statistical harness (MPS / CUDA / CPU; Colab-ready).

Sections
  A. Sealed split generators (deterministic, seed-disjoint from discovery 3001..3004)
       HOP2_10KV_SEALED (n=512, seed 90001)   + paired HOP2_EDGE_FLIP_SEALED (n=512)
       HOP2_9KV_5s_SEALED (n=256, seed 90002)  HOP1_RETENTION_SEALED (n=256, seed 90003)
       CAESAR_MULTI_SEALED (n=432, seed 90004: shifts +2/+3/+4 x 5 templates x 2 cases, letters + words)
       CODE_SEALED (n=64, seed 90005, stdlib files disjoint from discovery fit/val lists)
       PROSE_SEALED (n=64, hand-written ordinary English, disjoint from ORDINARY_PROSE_VAL)
  B. SHA-256 firewall: canonical-JSON split hashes, generator-source hash, discovery-disjointness
     report, frozen suite I/O (`write_sealed_suite` / `load_sealed_suite`) and a zero-retry seal ledger.
  C. Exact statistics (numpy/scipy only): exact McNemar, 10k paired bootstrap CIs, Wilson CIs,
     Holm-Bonferroni, non-inferiority, `compare_arms` (GRAFT vs STOCK / SELF-SHARP / SELF-GRAFT / RAND).
  D. Per-item evaluators (torch; device = the model's own device, never auto-selected).
  E. `verify_standalone_checkpoint`: save_pretrained -> offline stock reload (exact Qwen3ForCausalLM,
     zero hooks / custom code, 0.0 logit diff) -> sparse uint16 mod 2^16 delta (safetensors + SHA-256)
     -> inverse rollback with exact 0 bit diff on every state_dict tensor (311 for Qwen3-0.6B).

Sections A-C import only numpy/scipy; torch/transformers/safetensors are imported lazily.

IMPORTANT (portability): CODE_SEALED is cut from the *local* Python stdlib, which differs across Python
patch versions. Generate the suite ONCE (`write_sealed_suite`), commit its SHA-256, and have every worker
(MPS, Colab H100) call `load_sealed_suite(path, expected_suite_sha256=...)` instead of regenerating.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import sysconfig
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as _sps

HARNESS_VERSION = "1.0.0"

# =====================================================================================================
# A. Sealed split generators
# =====================================================================================================
DISCOVERY_TASK_SEEDS = (3001, 3002, 3003, 3004)       # loc_32 / scr_64 (+flip) / 9KV5s_48 / 1hop_32
DISCOVERY_CORPUS_SEED = 20261128                      # qwen3_lab.build_qt0_corpus / make_hex_splits
SEALED_SEEDS = {
    "HOP2_10KV_SEALED": 90001,
    "HOP2_EDGE_FLIP_SEALED": 90001,                   # paired with HOP2_10KV_SEALED (same rng stream)
    "HOP2_9KV_5s_SEALED": 90002,
    "HOP1_RETENTION_SEALED": 90003,
    "CAESAR_MULTI_SEALED": 90004,
    "CODE_SEALED": 90005,
    "PROSE_SEALED": 90006,
}
SEALED_SIZES = {
    "HOP2_10KV_SEALED": 512, "HOP2_EDGE_FLIP_SEALED": 512, "HOP2_9KV_5s_SEALED": 256,
    "HOP1_RETENTION_SEALED": 256, "CAESAR_MULTI_SEALED": 432, "CODE_SEALED": 64, "PROSE_SEALED": 64,
}
TASK_SPLITS = ("HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED",
               "HOP1_RETENTION_SEALED", "CAESAR_MULTI_SEALED")
RETENTION_SPLITS = ("CODE_SEALED", "PROSE_SEALED")

_HOP2_DEMOS_2 = [
    "Map: A->3, B->7, C->2; 3->X, 7->Y, 2->Z. Follow two steps from B: Y",
    "Map: D->5, E->1, F->9; 5->P, 1->Q, 9->R. Follow two steps from E: Q",
    "Map: G->4, H->8, J->6; 4->W, 8->T, 6->S. Follow two steps from J: S",
    "Map: K->2, L->9, M->3; 2->N, 9->V, 3->U. Follow two steps from K: N",
    "Map: A->6, C->1, E->8; 6->R, 1->Z, 8->P. Follow two steps from C: Z",
]
_HOP2_DEMOS_1 = [
    "Map: A->3, B->7, C->2; 3->X, 7->Y, 2->Z. Follow one step from B: 7",
    "Map: D->5, E->1, F->9; 5->P, 1->Q, 9->R. Follow one step from E: 1",
]


def make_hop2_compat(n_items, n_pairs=10, n_shot=2, seed=3002, one_hop=False):
    """Byte-identical re-implementation of qwen3_lab.make_hop2 (same rng consumption & formats)."""
    rng = random.Random(seed)
    LETS_K, LETS_V, MIDS = list("ABCDEFGHJKLM"), list("NPQRSTWXYZUV"), list("1234567890")
    pref = "\n".join((_HOP2_DEMOS_1 if one_hop else _HOP2_DEMOS_2)[:n_shot]) + "\n"
    prs, tgts, vsets, fprs, ftgts = [], [], [], [], []
    for _ in range(n_items):
        ks, ms, vs = rng.sample(LETS_K, n_pairs), rng.sample(MIDS, n_pairs), rng.sample(LETS_V, n_pairs)
        d1, d2 = dict(zip(ks, ms)), dict(zip(ms, vs))
        mo = ms[:]
        rng.shuffle(mo)
        q = rng.choice(ks)
        m1 = ", ".join(f"{k}->{d1[k]}" for k in ks)
        m2 = ", ".join(f"{m}->{d2[m]}" for m in mo)
        if one_hop:
            prs.append(pref + f"Map: {m1}; {m2}. Follow one step from {q}:")
            tgts.append(d1[q]); vsets.append(ms)
        else:
            prs.append(pref + f"Map: {m1}; {m2}. Follow two steps from {q}:")
            tgts.append(d2[d1[q]]); vsets.append(vs)
            q2 = next(k for k in ks if k != q)
            d1f = dict(d1)
            d1f[q], d1f[q2] = d1f[q2], d1f[q]
            m1f = ", ".join(f"{k}->{d1f[k]}" for k in ks)
            fprs.append(pref + f"Map: {m1f}; {m2}. Follow two steps from {q}:")
            ftgts.append(d2[d1f[q]])
    return prs, tgts, vsets, fprs, ftgts


def _hop_items(prefix, prs, tgts, vsets):
    return [{"id": f"{prefix}-{i:04d}", "prompt": p, "target": t, "candidates": list(v)}
            for i, (p, t, v) in enumerate(zip(prs, tgts, vsets))]


_DISCOVERY_DEMO_LINES = frozenset(_HOP2_DEMOS_1 + _HOP2_DEMOS_2)


def _fresh_hop_demo(rng, one_hop):
    """A new 3-pair demo in the exact discovery demo format (map2 listed in map1's mid order)."""
    ks, ms, vs = rng.sample(list("ABCDEFGHJKLM"), 3), rng.sample(list("1234567890"), 3), rng.sample(list("NPQRSTWXYZUV"), 3)
    i = rng.randrange(3)
    m1 = ", ".join(f"{k}->{m}" for k, m in zip(ks, ms))
    m2 = ", ".join(f"{m}->{v}" for m, v in zip(ms, vs))
    return f"Map: {m1}; {m2}. Follow {'one step' if one_hop else 'two steps'} from {ks[i]}: {ms[i] if one_hop else vs[i]}"


def make_hop2_sealed(n_items, n_pairs=10, n_shot=2, seed=90001, one_hop=False):
    """Same query items as make_hop2_compat(seed) but every item gets its OWN fresh few-shot demos
    (separate rng stream), none equal to any discovery demo line -> removes the verbatim-demo leak
    (Council v5 #346). A flipped prompt shares the demos of its original."""
    prs, tgts, vsets, fprs, ftgts = make_hop2_compat(n_items, n_pairs, n_shot, seed, one_hop)
    old = len("\n".join((_HOP2_DEMOS_1 if one_hop else _HOP2_DEMOS_2)[:n_shot]) + "\n")
    drng = random.Random(seed * 1000 + 17)
    for i in range(n_items):
        demos: List[str] = []
        while len(demos) < n_shot:
            d = _fresh_hop_demo(drng, one_hop)
            if d not in _DISCOVERY_DEMO_LINES and d not in demos:
                demos.append(d)
        pref = "\n".join(demos) + "\n"
        prs[i] = pref + prs[i][old:]
        if fprs:
            fprs[i] = pref + fprs[i][old:]
    return prs, tgts, vsets, fprs, ftgts


def sealed_hop_demo_lines(suite) -> set:
    """Every few-shot demo line used by the sealed HOP splits (for calibration-set disjointness asserts)."""
    out = set()
    for k in ("HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"):
        for it in suite[k]:
            out.update(it["prompt"].split("\n")[:-1])
    return out


def build_hop_splits():
    out = {}
    p, t, v, fp, ft = make_hop2_sealed(SEALED_SIZES["HOP2_10KV_SEALED"], 10, 2, SEALED_SEEDS["HOP2_10KV_SEALED"])
    out["HOP2_10KV_SEALED"] = _hop_items("H10", p, t, v)
    flip = _hop_items("HFL", fp, ft, v)
    for it, base in zip(flip, out["HOP2_10KV_SEALED"]):
        it["pair_id"] = base["id"]
        it["orig_target"] = base["target"]
    out["HOP2_EDGE_FLIP_SEALED"] = flip
    p, t, v, _, _ = make_hop2_sealed(SEALED_SIZES["HOP2_9KV_5s_SEALED"], 9, 5, SEALED_SEEDS["HOP2_9KV_5s_SEALED"])
    out["HOP2_9KV_5s_SEALED"] = _hop_items("H9", p, t, v)
    p, t, v, _, _ = make_hop2_sealed(SEALED_SIZES["HOP1_RETENTION_SEALED"], 10, 2, SEALED_SEEDS["HOP1_RETENTION_SEALED"], one_hop=True)
    out["HOP1_RETENTION_SEALED"] = _hop_items("H1", p, t, v)
    return out


# ---------- Caesar (multi-shift x multi-template x multi-case x letters + words) ----------
def caesar_shift_text(s: str, k: int) -> str:
    o = []
    for ch in s:
        if "A" <= ch <= "Z":
            o.append(chr((ord(ch) - 65 + k) % 26 + 65))
        elif "a" <= ch <= "z":
            o.append(chr((ord(ch) - 97 + k) % 26 + 97))
        else:
            o.append(ch)
    return "".join(o)


def make_caesar_discovery(shift=3):
    """Byte-identical to qwen3_lab.make_caesar (discovery set; used only by the firewall)."""
    prs = [f"Shift letter forward by {shift} in the alphabet.\nA -> {chr(ord('A')+shift)}\nB -> {chr(ord('A')+1+shift)}\n{chr(ord('A')+i)} ->" for i in range(2, 26)]
    tgts = [chr(ord("A") + (i + shift) % 26) for i in range(2, 26)]
    return prs, tgts


# (template_id, header, demo/query separator)  — header uses {s}
CAESAR_LETTER_TEMPLATES = [
    ("L_SHIFT", "Shift letter forward by {s} in the alphabet.", " -> "),
    ("L_CIPHER", "Caesar cipher with a shift of {s}.", " => "),
    ("L_MOVE", "Move each letter {s} places later in the alphabet, wrapping around after Z.", ": "),
]
CAESAR_WORD_TEMPLATES = [
    ("W_SHIFT", "Shift every letter of the word forward by {s} in the alphabet.", " -> "),
    ("W_CIPHER", "Caesar cipher with a shift of {s}. Encode the whole word.", " => "),
]
CAESAR_DEMO_WORDS = ["cat", "sun", "hat", "red", "box", "pen", "jam", "fog"]
CAESAR_QUERY_WORDS = [
    "apple", "river", "stone", "cloud", "green", "house", "light", "music", "night", "plant",
    "table", "water", "bread", "chair", "dream", "earth", "field", "glass", "heart", "lemon",
    "money", "ocean", "paper", "queen", "smile", "tiger", "voice", "wheel", "youth", "zebra",
    "bird", "cake", "door", "fish", "gold", "hill", "king", "lamp", "milk", "nest",
    "rain", "salt", "tree", "wind", "wolf", "yard", "frog", "moon",
]
CAESAR_SHIFTS = (2, 3, 4)
CAESAR_LETTERS_PER_CELL = 16   # per (shift, letter-template, case)  -> 3*3*2*16 = 288
CAESAR_WORDS_PER_CELL = 12     # per (shift, word-template, case)    -> 3*2*2*12 = 144  (total 432)


def build_caesar_split(seed=SEALED_SEEDS["CAESAR_MULTI_SEALED"]):
    rng = random.Random(seed)
    disc = set()
    for s in range(1, 6):
        disc.update(make_caesar_discovery(s)[0])
    items = []
    upp = [chr(65 + i) for i in range(26)]
    for s in CAESAR_SHIFTS:
        for tid, head, sep in CAESAR_LETTER_TEMPLATES:
            for case in ("upper", "lower"):
                qs = rng.sample(upp, CAESAR_LETTERS_PER_CELL)
                for q in qs:
                    for _attempt in range(100):
                        demos = rng.sample([c for c in upp if c != q], 2)
                        cf = (lambda x: x) if case == "upper" else str.lower
                        lines = [head.format(s=s)] + [f"{cf(d)}{sep}{cf(caesar_shift_text(d, s))}" for d in demos]
                        prompt = "\n".join(lines) + f"\n{cf(q)}{sep.rstrip()}"
                        if prompt not in disc:
                            break
                    items.append({"id": f"C{s}-{tid}-{case[0]}-{len(items):04d}", "prompt": prompt,
                                  "target": cf(caesar_shift_text(q, s)), "shift": s, "template": tid,
                                  "case": case, "kind": "letter"})
        for tid, head, sep in CAESAR_WORD_TEMPLATES:
            for case in ("lower", "upper"):
                cf = str.lower if case == "lower" else str.upper
                qs = rng.sample(CAESAR_QUERY_WORDS, CAESAR_WORDS_PER_CELL)
                for q in qs:
                    demos = rng.sample(CAESAR_DEMO_WORDS, 2)
                    lines = [head.format(s=s)] + [f"{cf(d)}{sep}{cf(caesar_shift_text(d, s))}" for d in demos]
                    prompt = "\n".join(lines) + f"\n{cf(q)}{sep.rstrip()}"
                    items.append({"id": f"C{s}-{tid}-{case[0]}-{len(items):04d}", "prompt": prompt,
                                  "target": cf(caesar_shift_text(q, s)), "shift": s, "template": tid,
                                  "case": case, "kind": "word"})
    return items


# ---------- Retention corpora (Code / Prose) ----------
FORB_ALL = {"map", "follow", "step", "steps", "caesar", "alphabet", "letter", "shift", "hexadecimal", "decimal"}

# Discovery lists copied verbatim from qwen3_lab.build_qt0_corpus (used for the firewall only).
DISCOVERY_MODS_FIT = [
    "argparse.py", "calendar.py", "cmd.py", "codecs.py", "configparser.py", "csv.py", "dataclasses.py",
    "datetime.py", "decimal.py", "difflib.py", "doctest.py", "enum.py", "fractions.py", "ftplib.py",
    "getopt.py", "gettext.py", "gzip.py", "heapq.py", "hmac.py", "imaplib.py", "inspect.py", "ipaddress.py",
    "ast.py", "asyncio/tasks.py", "base64.py", "bisect.py", "collections/__init__.py", "contextlib.py",
    "copy.py", "dis.py", "email/message.py", "fnmatch.py", "functools.py", "glob.py", "hashlib.py",
    "html/parser.py", "http/client.py", "io.py", "itertools.py", "lzma.py", "mailbox.py", "netrc.py",
    "bdb.py", "cProfile.py", "code.py", "codeop.py", "compileall.py", "filecmp.py", "fileinput.py",
    "genericpath.py", "getpass.py", "graphlib.py", "http/server.py", "modulefinder.py", "ntpath.py",
    "numbers.py", "operator.py", "pdb.py", "pkgutil.py", "platform.py", "poplib.py", "posixpath.py",
    "profile.py", "pstats.py", "py_compile.py", "pydoc.py", "quopri.py", "reprlib.py", "rlcompleter.py",
    "runpy.py", "sched.py", "secrets.py", "selectors.py", "shelve.py", "signal.py", "site.py",
    "socketserver.py", "ssl.py", "string.py", "struct.py", "subprocess.py", "symtable.py", "sysconfig.py",
    "textwrap.py", "threading.py", "timeit.py", "token.py", "tokenize.py", "trace.py", "traceback.py",
    "tracemalloc.py", "turtle.py", "types.py", "typing.py", "unittest/case.py", "urllib/parse.py",
    "urllib/request.py", "uuid.py", "wave.py", "weakref.py", "webbrowser.py", "xml/etree/ElementTree.py",
]
DISCOVERY_MODS_VAL = [
    "json/__init__.py", "logging/__init__.py", "mimetypes.py", "optparse.py", "pathlib.py", "pickle.py",
    "plistlib.py", "pprint.py", "queue.py", "random.py", "re/__init__.py", "shlex.py", "shutil.py",
    "smtplib.py", "socket.py", "sqlite3/__init__.py", "statistics.py", "tarfile.py", "tempfile.py", "zipfile/__init__.py",
]
# Top-level stdlib modules present in 3.12 AND 3.13+, not in either discovery list, no shared package.
SEALED_CODE_MODS = [
    "abc.py", "bz2.py", "colorsys.py", "copyreg.py", "linecache.py", "opcode.py", "os.py", "pickletools.py",
    "pty.py", "pyclbr.py", "stat.py", "stringprep.py", "tabnanny.py", "tty.py", "warnings.py", "zipapp.py",
    "zipimport.py", "_collections_abc.py", "_strptime.py", "_threading_local.py", "_weakrefset.py",
    "_compression.py", "_markupbase.py", "_osx_support.py",
]
ORDINARY_PROSE_VAL = [  # verbatim discovery prose (qwen3_lab); firewall reference only — NEVER evaluated here
    "The morning mist drifted slowly across the valley while fishermen checked their nets along the wooden pier before sunrise.",
    "Historians studying medieval trade routes discovered that salt and spices frequently traveled farther than precious metals during winter.",
    "Although the bridge had stood for nearly a century, engineers recommended replacing the rusted suspension cables before autumn storms arrived.",
    "In coastal redwood forests, fog provides almost half of the summer moisture required by ferns, mosses, and towering conifers.",
    "The orchestra paused briefly as the violinist adjusted a loose string, then resumed the finale with remarkable warmth and clarity.",
    "Astronomers tracking the comet noted that its dusty tail brightened sharply once solar radiation warmed the frozen surface crust.",
    "After three days of steady rain, the mountain stream swelled over its gravel banks and carried fallen cedar branches downstream.",
    "Local bakers still relied on sourdough starters handed down through generations, claiming cool stone ovens gave the crust its aroma.",
    "During the excavation near the harbor, archaeologists uncovered amphorae stamped with merchants' seals from distant Mediterranean islands.",
    "Biologists observed that migratory songbirds recalibrate their internal magnetic compass whenever twilight clouds obscure the northern stars.",
    "The library archive preserved hundreds of handwritten maritime journals detailing wind speeds, currents, and barometric readings across the Atlantic.",
    "Every September, volunteers gathered at the botanical conservatory to catalog rare orchids and repair the weathered glass roof panels.",
    "Geologists examining volcanic basalt columns noticed hexagonal fractures formed as molten lava cooled evenly over thousands of years.",
    "When electricity finally reached the highland villages, weavers could work past dusk and double their seasonal wool production.",
    "Critics praised the documentary for letting retired watchmakers explain their craft quietly without dramatic narration or hurried editing.",
    "Across the arid plateau, ancient stone cisterns captured brief desert cloudbursts and stored cool drinking water throughout the dry season.",
    "Before printing presses spread through Europe, monastery scribes spent months copying astronomical tables onto carefully prepared parchment sheets.",
    "Marine engineers noticed that hull fouling slowed cargo vessels significantly unless crews cleaned the bronze plating every drydock cycle.",
    "When autumn winds stripped the orchard branches, cider makers sorted windfall apples into wooden crates stacked beside the stone press.",
    "Cartographers measuring mountain passes relied on brass barometers and triangulation sightings taken from exposed granite ridges at dawn.",
    "Physicists calibrating the interferometers shielded every optical bench from ground vibrations caused by distant freight trains at midnight.",
    "Veterinarians along the northern coast tracked seal populations by photographing distinctive flipper scars during the spring pupping season.",
    "During the restoration of the guildhall ceiling, carpenters matched centuries-old oak beams using hand-forged iron pegs and lime mortar.",
    "Economists comparing harvest ledgers found that canal construction cut grain transport costs in half within a single decade.",
]
SEALED_PROSE = [
    "On Saturday mornings the farmers' market filled the old railway square with crates of plums, wheels of sheep cheese, and bundles of fresh dill.",
    "The ferry captain announced a short delay because a pod of dolphins had gathered near the harbor entrance and refused to move aside.",
    "My grandmother kept her recipes in a tin box, each card stained with butter and annotated in pencil with the names of guests who loved it.",
    "A sudden hailstorm flattened the barley fields east of town, and the insurance adjusters spent the whole week walking muddy rows with clipboards.",
    "The new museum wing displays textiles from the Andes, including a ceremonial poncho woven from alpaca wool dyed with crushed insects and indigo.",
    "After the power went out, the neighbors carried candles onto the porch and traded stories until the streetlights flickered back to life near midnight.",
    "Beekeepers in the hills reported an unusually long clover bloom this summer, which produced a pale honey with a faint taste of vanilla.",
    "The night train to the coast was crowded with students carrying surfboards, guitars, and paper bags full of peaches bought at the last station.",
    "Our soccer coach insisted that practice would continue in the drizzle, so we spent two hours sliding across the wet grass chasing a muddy ball.",
    "The lighthouse keeper's diary describes a winter so cold that the spray froze on the railings and the oil lamp had to be warmed by hand.",
    "When the bakery on the corner closed, people left handwritten notes on the window thanking the owners for forty years of rye bread and kindness.",
    "Scientists at the reservoir measured the water temperature every hour to understand why the trout had stopped feeding in the shallow northern bay.",
    "The pottery class began with lumps of wet clay and ended, three months later, with a shelf of lopsided bowls that everyone was secretly proud of.",
    "In the village square, an old man repaired umbrellas on a folding stool, whistling while he replaced bent ribs and stitched torn canopy panels.",
    "The hikers reached the ridge just as the clouds parted, revealing a chain of turquoise lakes scattered across the valley floor far below them.",
    "Every spring the city plants thousands of tulips along the river promenade, and tourists arrive by the busload to photograph the bright red rows.",
    "The carpenter explained that seasoned walnut is harder to carve than pine but rewards patience with a deep grain that darkens beautifully over time.",
    "A small bookshop in the alley hosts poetry readings on Thursday evenings, where retired teachers and nervous teenagers share the same narrow stage.",
    "During the drought, farmers drilled deeper wells and switched to sorghum, a hardy grain that tolerates heat far better than thirsty maize.",
    "The children built a snow fort behind the school and defended it fiercely until the bell rang and their teacher called them inside for cocoa.",
    "Restorers spent two years cleaning the cathedral frescoes, removing centuries of candle soot to reveal skies painted in surprisingly vivid blue.",
    "The marathon route wound through five neighborhoods, and residents set up tables with orange slices, water cups, and handmade signs of encouragement.",
    "A family of foxes moved into the abandoned shed at the edge of the allotments, and the gardeners quietly agreed to leave them undisturbed.",
    "The chef roasted the peppers over an open flame until their skins blistered, then peeled them by hand and dressed them with garlic and olive oil.",
    "Mountain villages once relied on mules to carry salt, flour, and mail up the narrow trails before the first gravel road was finished in the sixties.",
    "The violin maker selects spruce from trees that grew slowly on cold slopes, believing that tight growth rings give the instrument a brighter tone.",
    "Volunteers counted migrating cranes from a wooden tower beside the marsh, recording more than twelve thousand birds on the busiest October evening.",
    "The tailor measured my shoulders twice, frowned at the old jacket, and suggested that it would be cheaper to buy a new coat than repair this one.",
    "On the island, fishermen still paint their boats in bright colors so that families watching from the cliffs can recognize them returning at dusk.",
    "The library replaced its creaking wooden chairs with soft armchairs, and within a month the reading room was full of people dozing over newspapers.",
    "A retired nurse organized a weekly lunch for elderly neighbors living alone, cooking soup in a borrowed church kitchen with donated vegetables.",
    "The desert bloomed briefly after the storm, covering the gravel plains with tiny yellow flowers that withered again within a fortnight.",
    "Our landlord finally fixed the leaking radiator after the downstairs tenant complained that water was dripping onto her collection of antique prints.",
    "The jazz trio played until two in the morning, and the drummer kept time with wire brushes so softly that you could hear glasses clinking at the bar.",
    "Glassblowers in the old quarter gather molten glass on long iron pipes, turning them constantly so the glowing bulb stays perfectly round.",
    "The orchard owner explained that frost in late April can ruin an entire cherry crop, so on cold nights workers light smudge pots between the trees.",
    "A delayed flight left hundreds of passengers sleeping on airport benches, sharing chargers and snacks while announcements apologized every half hour.",
    "The kindergarten teacher keeps a jar of buttons on her desk, and the children use them to count, sort colors, and invent elaborate games.",
    "Divers exploring the sunken schooner found the ship's bell encrusted with coral, still bearing the name of the port where it had been cast.",
    "The town council debated for three hours whether to repaint the bandstand green or white, and finally voted to keep the original faded blue.",
    "Wild strawberries grow along the railway embankment in June, and commuters waiting for the morning train sometimes pick a handful for breakfast.",
    "The physics teacher dropped a feather and a hammer inside a vacuum tube, and the class gasped when both reached the bottom at the same moment.",
    "Shepherds in the highlands move their flocks to higher pastures each summer, sleeping in stone huts and making cheese from the fresh morning milk.",
    "The antique clock in the hallway loses about four minutes every week, so my father resets it each Sunday after breakfast with a small brass key.",
    "A heavy fog rolled in from the sea, muffling the sound of traffic and turning the familiar streets into a quiet gray maze of half-seen shapes.",
    "Rice farmers flood their terraces in early spring, and for a few weeks the hillsides reflect the sky like a staircase of broken mirrors.",
    "The museum guard told us that the most popular painting is not the famous portrait but a small canvas of a sleeping dog near the exit.",
    "Our neighbor grows enormous pumpkins for the county fair, feeding them diluted milk and turning them gently every week so they ripen evenly.",
    "The bus driver knew every passenger by name and waited patiently while an elderly man climbed aboard with a cane and two bags of groceries.",
    "Ice fishermen drill holes through the frozen lake each January, sitting for hours in small wooden huts heated by tiny iron stoves.",
    "The festival ended with a lantern procession along the canal, hundreds of paper lights drifting slowly past the bridges toward the dark harbor.",
    "A local historian discovered that the oldest house on our street was once a tavern where travelers changed horses on the road to the capital.",
    "Coffee growers harvest the ripe red cherries by hand, because machines cannot tell the difference between ripe fruit and green unripe berries.",
    "The wedding guests danced in the barn until dawn, while the grandmother of the bride sat by the door sorting leftover cake into paper napkins.",
    "Heavy snowfall closed the mountain pass for nine days, and the stranded truck drivers were fed by monks from a nearby monastery.",
    "The young architect sketched the riverside warehouse at sunset, imagining apartments with tall windows where cranes once loaded timber onto barges.",
    "Hummingbirds visit the feeder outside our kitchen window every afternoon, hovering briefly before darting back into the honeysuckle hedge.",
    "The cobbler resoled my boots with thick rubber and polished the leather until it shone, charging far less than I expected for such careful work.",
    "In late autumn the vineyard workers prune the vines back to bare stumps, burning the clippings in small fires that scent the whole valley.",
    "A traveling circus set up its striped tent in the fairground, and for one week the town echoed with drums, laughter, and the roar of an old lion.",
    "The swimming pool reopened after renovation with new tiles, warmer water, and a separate shallow area where toddlers splash under a mushroom fountain.",
    "The salt flats shimmer so brightly at noon that visitors wear dark glasses and lose all sense of distance across the white crust.",
    "My uncle restores vintage motorcycles in his garage, and the smell of engine oil and leather polish always reminds me of childhood summers there.",
    "The botanical survey recorded forty species of fern in a single ravine, many growing on mossy boulders kept damp by a constant waterfall mist.",
]


def is_clean(ch: str) -> bool:
    """Same predicate as qwen3_lab.build_qt0_corpus.is_clean (task-blind generic text)."""
    cl = ch.lower()
    if "->" in cl or "0x" in cl or "map:" in cl:
        return False
    return not (FORB_ALL & set(re.findall(r"[a-z0-9]+", cl)))


def _code_chunks_from_file(path: str) -> List[str]:
    """8 non-comment lines, stride 12, <=400 chars — identical chunker to the discovery val_code."""
    txt = open(path, "r", errors="ignore").read()
    cl = [l for l in txt.splitlines() if l.strip() and not l.strip().startswith("#")]
    return ["\n".join(cl[i:i + 8])[:400] for i in range(0, len(cl) - 8, 12)]


def build_code_split(n=SEALED_SIZES["CODE_SEALED"], seed=SEALED_SEEDS["CODE_SEALED"], stdlib=None):
    stdlib = stdlib or sysconfig.get_paths()["stdlib"]
    per_file: Dict[str, List[str]] = {}
    for rel in SEALED_CODE_MODS:
        p = os.path.join(stdlib, rel)
        if os.path.isfile(p):
            ch = [c for c in _code_chunks_from_file(p) if is_clean(c) and len(c) >= 120]
            if ch:
                per_file[rel] = ch
    rng = random.Random(seed)
    for rel in sorted(per_file):
        rng.shuffle(per_file[rel])
    # round-robin across files -> maximal document diversity
    out, files, k = [], sorted(per_file), 0
    while len(out) < n and any(per_file.values()):
        rel = files[k % len(files)]
        if per_file[rel]:
            out.append({"id": f"CODE-{len(out):03d}", "text": per_file[rel].pop(), "source": rel})
        k += 1
    if len(out) < n:
        raise RuntimeError(f"CODE_SEALED: only {len(out)} clean chunks available (< {n})")
    return out


def build_prose_split(n=SEALED_SIZES["PROSE_SEALED"]):
    if len(SEALED_PROSE) < n:
        raise RuntimeError("not enough sealed prose")
    return [{"id": f"PROSE-{i:03d}", "text": t, "source": "handwritten-v1"} for i, t in enumerate(SEALED_PROSE[:n])]


def build_sealed_suite(stdlib=None) -> Dict[str, List[Dict[str, Any]]]:
    suite = build_hop_splits()
    suite["CAESAR_MULTI_SEALED"] = build_caesar_split()
    suite["CODE_SEALED"] = build_code_split(stdlib=stdlib)
    suite["PROSE_SEALED"] = build_prose_split()
    for k, n in SEALED_SIZES.items():
        assert len(suite[k]) == n, f"{k}: {len(suite[k])} != {n}"
    return suite


# =====================================================================================================
# B. SHA-256 firewall, frozen suite I/O, zero-retry seal ledger
# =====================================================================================================
def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def split_sha256(items) -> str:
    return sha256_bytes(canonical_json(items))


def suite_sha256(suite) -> str:
    return sha256_bytes(canonical_json({k: split_sha256(v) for k, v in sorted(suite.items())}))


def generator_sha256() -> str:
    return sha256_file(__file__)


def _word_ngrams(text: str, n: int = 8) -> set:
    w = re.findall(r"[A-Za-z0-9_]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _query_line(prompt: str) -> str:
    return prompt.rsplit("\n", 1)[-1]


def discovery_hop_prompts(n_items=1024) -> Tuple[set, set]:
    """All discovery-style HOP prompts for seeds 3001..3004 over every variant used in the lab."""
    prompts, qlines = set(), set()
    for seed in DISCOVERY_TASK_SEEDS:
        for n_pairs, n_shot, one_hop in ((10, 2, False), (9, 5, False), (10, 2, True), (9, 2, False), (10, 5, False), (9, 5, True)):
            p, _, _, fp, _ = make_hop2_compat(n_items, n_pairs, n_shot, seed, one_hop)
            for x in p + fp:
                prompts.add(x); qlines.add(_query_line(x))
    return prompts, qlines


def discovery_code_chunks(stdlib=None) -> set:
    stdlib = stdlib or sysconfig.get_paths()["stdlib"]
    out = set()
    for rel in DISCOVERY_MODS_VAL:
        p = os.path.join(stdlib, rel)
        if os.path.isfile(p):
            out.update(_code_chunks_from_file(p))
    return out


def discovery_fit_texts(stdlib=None) -> List[str]:
    stdlib = stdlib or sysconfig.get_paths()["stdlib"]
    out = []
    for rel in DISCOVERY_MODS_FIT + DISCOVERY_MODS_VAL:
        p = os.path.join(stdlib, rel)
        if os.path.isfile(p):
            out.append(open(p, "r", errors="ignore").read())
    return out


def firewall_report(suite, stdlib=None, check_fit_substring=True) -> Dict[str, Any]:
    """Mechanical disjointness checks of a sealed suite vs. every discovery artefact. Returns dict with all_pass."""
    chk: Dict[str, Any] = {}
    sealed_seeds = set(SEALED_SEEDS.values())
    chk["seed_disjoint"] = not (sealed_seeds & (set(DISCOVERY_TASK_SEEDS) | {DISCOVERY_CORPUS_SEED}))
    # within-suite uniqueness
    dup = {}
    for k in TASK_SPLITS:
        ps = [it["prompt"] for it in suite[k]]
        dup[k] = len(ps) - len(set(ps))
    for k in RETENTION_SPLITS:
        ts = [it["text"] for it in suite[k]]
        dup[k] = len(ts) - len(set(ts))
    chk["within_split_duplicates"] = dup
    # HOP family vs discovery
    dprompts, dqlines = discovery_hop_prompts()
    hop_keys = ("HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED")
    chk["hop_exact_prompt_overlap"] = {k: sum(it["prompt"] in dprompts for it in suite[k]) for k in hop_keys}
    chk["hop_query_line_overlap"] = {k: sum(_query_line(it["prompt"]) in dqlines for it in suite[k]) for k in hop_keys}
    chk["hop_demo_line_overlap"] = len(sealed_hop_demo_lines(suite) & _DISCOVERY_DEMO_LINES)
    # cross-split query-line disjointness (10KV/flip share a pair by construction -> excluded)
    q10 = {_query_line(it["prompt"]) for it in suite["HOP2_10KV_SEALED"]}
    q9 = {_query_line(it["prompt"]) for it in suite["HOP2_9KV_5s_SEALED"]}
    q1 = {_query_line(it["prompt"]) for it in suite["HOP1_RETENTION_SEALED"]}
    chk["hop_cross_split_overlap"] = len(q10 & q9) + len(q10 & q1) + len(q9 & q1)
    # Caesar vs discovery
    dc = set()
    for s in range(1, 6):
        dc.update(make_caesar_discovery(s)[0])
    chk["caesar_exact_prompt_overlap"] = sum(it["prompt"] in dc for it in suite["CAESAR_MULTI_SEALED"])
    chk["caesar_discovery_template_fraction"] = float(np.mean([it["template"] == "L_SHIFT" and it["case"] == "upper"
                                                                for it in suite["CAESAR_MULTI_SEALED"]]))
    # Code: document (file) disjointness + exact chunk / substring disjointness
    disc_files = set(DISCOVERY_MODS_FIT) | set(DISCOVERY_MODS_VAL)
    disc_pkgs = {f.split("/")[0] for f in disc_files if "/" in f}
    srcs = {it["source"] for it in suite["CODE_SEALED"]}
    chk["code_file_overlap"] = sorted((srcs & disc_files) | {s for s in srcs if s.split("/")[0] in disc_pkgs})
    chk["code_n_distinct_files"] = len(srcs)
    dval = discovery_code_chunks(stdlib)
    chk["code_exact_chunk_overlap_val"] = sum(it["text"] in dval for it in suite["CODE_SEALED"])
    if check_fit_substring:
        fit_txt = discovery_fit_texts(stdlib)
        chk["code_substring_in_discovery_docs"] = sum(any(it["text"] in t for t in fit_txt) for it in suite["CODE_SEALED"])
    # Prose: exact + 8-gram overlap vs discovery prose
    dpro = set(ORDINARY_PROSE_VAL)
    dgr = set().union(*[_word_ngrams(t) for t in ORDINARY_PROSE_VAL])
    chk["prose_exact_overlap"] = sum(it["text"] in dpro for it in suite["PROSE_SEALED"])
    chk["prose_8gram_overlap"] = sum(len(_word_ngrams(it["text"]) & dgr) for it in suite["PROSE_SEALED"])
    chk["retention_forbidden_token_hits"] = sum(not is_clean(it["text"]) for k in RETENTION_SPLITS for it in suite[k])
    ok = (chk["seed_disjoint"] and all(v == 0 for v in dup.values())
          and all(v == 0 for v in chk["hop_exact_prompt_overlap"].values())
          and all(v == 0 for v in chk["hop_query_line_overlap"].values())
          and chk["hop_cross_split_overlap"] == 0 and chk["hop_demo_line_overlap"] == 0
          and chk["caesar_exact_prompt_overlap"] == 0
          and not chk["code_file_overlap"] and chk["code_n_distinct_files"] >= 10
          and chk["code_exact_chunk_overlap_val"] == 0 and chk.get("code_substring_in_discovery_docs", 0) == 0
          and chk["prose_exact_overlap"] == 0 and chk["prose_8gram_overlap"] == 0
          and chk["retention_forbidden_token_hits"] == 0)
    chk["all_pass"] = bool(ok)
    return chk


def suite_manifest(suite, firewall: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "harness_version": HARNESS_VERSION,
        "generator_sha256": generator_sha256(),
        "sealed_seeds": SEALED_SEEDS,
        "discovery_task_seeds": list(DISCOVERY_TASK_SEEDS),
        "splits": {k: {"n": len(v), "sha256": split_sha256(v)} for k, v in sorted(suite.items())},
        "suite_sha256": suite_sha256(suite),
        "python": platform.python_version(),
        "firewall": firewall,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_sealed_suite(out_dir, suite=None, stdlib=None, require_firewall=True) -> Dict[str, Any]:
    """Freeze suite -> sealed_suite.json + sealed_manifest.json (with file SHA-256). Returns manifest."""
    suite = suite or build_sealed_suite(stdlib)
    fw = firewall_report(suite, stdlib)
    if require_firewall and not fw["all_pass"]:
        raise RuntimeError(f"Firewall FAILED: {fw}")
    os.makedirs(out_dir, exist_ok=True)
    sp = os.path.join(out_dir, "sealed_suite.json")
    with open(sp, "wb") as f:
        f.write(canonical_json(suite))
    man = suite_manifest(suite, fw)
    man["sealed_suite_file_sha256"] = sha256_file(sp)
    with open(os.path.join(out_dir, "sealed_manifest.json"), "w") as f:
        json.dump(man, f, indent=2, sort_keys=True)
    return man


class SealViolation(RuntimeError):
    pass


def load_sealed_suite(path, expected_suite_sha256: Optional[str] = None):
    """Load a frozen suite (dir or sealed_suite.json) and verify every split hash vs its manifest."""
    p = Path(path)
    sp = p / "sealed_suite.json" if p.is_dir() else p
    mp = sp.parent / "sealed_manifest.json"
    suite = json.loads(sp.read_bytes())
    if mp.exists():
        man = json.loads(mp.read_text())
        if sha256_file(sp) != man.get("sealed_suite_file_sha256"):
            raise SealViolation("sealed_suite.json file SHA-256 mismatch vs manifest")
        for k, meta in man["splits"].items():
            if split_sha256(suite[k]) != meta["sha256"] or len(suite[k]) != meta["n"]:
                raise SealViolation(f"split {k} SHA-256 mismatch")
    got = suite_sha256(suite)
    if expected_suite_sha256 is not None and got != expected_suite_sha256:
        raise SealViolation(f"suite_sha256 {got} != committed {expected_suite_sha256}")
    return suite


def open_seal(ledger_path, suite_sha: str, arm: str, checkpoint_sha: str,
              manifest: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Append-only zero-retry ledger with OS file locking (fcntl.flock).
    An arm label must be a bare canonical identifier (no ':' run_tag prefix that could bypass zero-retry)
    and may be opened on a sealed suite with exactly ONE checkpoint SHA-256."""
    import fcntl
    if not arm or ":" in arm or "/" in arm or arm.strip() != arm:
        raise SealViolation(f"invalid arm identifier '{arm}': must be a bare canonical arm name (no ':' run_tag prefixes)")
    if manifest is not None:
        if arm not in manifest:
            raise SealViolation(f"arm '{arm}' is not declared in immutable sealed arm manifest")
        if manifest[arm] != checkpoint_sha:
            raise SealViolation(f"arm '{arm}' checkpoint SHA {checkpoint_sha[:12]}.. != manifest {manifest[arm][:12]}..")
    os.makedirs(os.path.dirname(os.path.abspath(ledger_path)), exist_ok=True)
    with open(ledger_path, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0)
            recs = [json.loads(l) for l in f if l.strip()]
            for r in recs:
                if r["suite_sha256"] == suite_sha and r["arm"] == arm:
                    if r["checkpoint_sha256"] != checkpoint_sha:
                        raise SealViolation(
                            f"zero-retry violation: arm '{arm}' already opened on this sealed suite "
                            f"with checkpoint {r['checkpoint_sha256'][:12]}.."
                        )
                    return r
            rec = {"suite_sha256": suite_sha, "arm": arm, "checkpoint_sha256": checkpoint_sha,
                   "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
            return rec
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


# =====================================================================================================
# C. Exact statistics
# =====================================================================================================
def mcnemar_exact(a, b) -> Dict[str, Any]:
    """Exact (binomial) McNemar on paired binary outcomes. b10 = a right & b wrong, b01 = a wrong & b right."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    assert a.shape == b.shape and a.ndim == 1
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n = n10 + n01
    if n == 0:
        p2 = p_greater = 1.0
    else:
        p2 = float(min(1.0, 2.0 * _sps.binom.cdf(min(n10, n01), n, 0.5)))
        p_greater = float(_sps.binom.sf(n10 - 1, n, 0.5))   # H1: a better than b
    return {"n10": n10, "n01": n01, "discordant": n, "p_two_sided": p2, "p_one_sided_a_better": p_greater}


def wilson_ci(k: int, n: int, alpha=0.05) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    z = float(_sps.norm.ppf(1 - alpha / 2))
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _boot_indices(n, n_boot, seed, chunk=2000):
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        yield rng.integers(0, n, size=(m, n))
        done += m


def bootstrap_mean_ci(x, n_boot=10000, alpha=0.05, seed=0) -> Dict[str, float]:
    x = np.asarray(x, float)
    bs = np.concatenate([x[ix].mean(1) for ix in _boot_indices(len(x), n_boot, seed)])
    lo, hi = np.quantile(bs, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(x.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "se": float(bs.std(ddof=1))}


def paired_bootstrap_diff(a, b, n_boot=10000, alpha=0.05, seed=0) -> Dict[str, float]:
    """Percentile CI of mean(a) - mean(b) resampling ITEMS (pairs kept together)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    d = a - b
    bs = np.concatenate([d[ix].mean(1) for ix in _boot_indices(len(d), n_boot, seed)])
    lo, hi = np.quantile(bs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "se": float(bs.std(ddof=1)),
            "p_boot_le0": float((bs <= 0).mean()), "n_boot": int(n_boot)}


def holm_bonferroni(pvals: Dict[Any, float], alpha=0.05) -> Dict[Any, Dict[str, Any]]:
    keys = list(pvals)
    p = np.array([pvals[k] for k in keys], float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return {k: {"p": float(p[j]), "p_holm": float(adj[j]), "reject": bool(adj[j] <= alpha)} for j, k in enumerate(keys)}


def noninferiority(a, b, margin=0.05, n_boot=10000, alpha=0.05, seed=0) -> Dict[str, Any]:
    """One-sided non-inferiority of a vs b: lower (1-alpha) bootstrap bound of mean(a-b) > -margin."""
    r = paired_bootstrap_diff(a, b, n_boot=n_boot, alpha=2 * alpha, seed=seed)
    r.update({"margin": margin, "noninferior": bool(r["ci_lo"] > -margin)})
    return r


DEFAULT_BASELINES = ("STOCK", "SELF-SHARP", "SELF-GRAFT", "RAND")
DEFAULT_PRIMARY = ("HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "CAESAR_MULTI_SEALED")
HOP2_PRIMARY = ("HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_PAIRED_BOTH", "HOP2_9KV_5s_SEALED")


def _is_binary_split(val: Any) -> bool:
    if isinstance(val, dict):
        return "correct" in val
    if isinstance(val, (list, tuple, np.ndarray)):
        return True
    return False


def conservative_rand_baseline(preds: Dict[str, Dict[str, Any]], rand_arms: Sequence[str],
                               endpoints: Sequence[str] = HOP2_PRIMARY,
                               mode: str = "strongest_overall") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build a conservative RAND baseline across all seeded KL-matched RAND arms (never 10KV-only).
    - mode='strongest_overall' (default): selects the single strongest real RAND checkpoint by macro-mean
      accuracy across ALL declared primary endpoints (avoids stitching different models per endpoint while
      still taking the max across all 8 seeds), and logs per-endpoint maxima + full 8-seed summary.
    - mode='per_endpoint_max': selects the highest-scoring RAND seed independently on each endpoint."""
    rand_arms = list(rand_arms)
    if not rand_arms:
        raise SealViolation("conservative_rand_baseline requires at least one RAND arm")
    missing_arms = [a for a in rand_arms if a not in preds]
    if missing_arms:
        raise SealViolation(f"missing RAND arms: {missing_arms}")
    if mode not in ("strongest_overall", "per_endpoint_max"):
        raise ValueError(f"unsupported mode: {mode}")
    per_ep: Dict[str, Dict[str, float]] = {}
    for ep in endpoints:
        accs = {}
        for a in rand_arms:
            if ep not in preds[a] or not _is_binary_split(preds[a][ep]):
                raise SealViolation(f"RAND arm '{a}' missing binary endpoint '{ep}'")
            v = preds[a][ep]
            c = np.asarray(v["correct"] if isinstance(v, dict) else v, bool)
            accs[a] = float(c.mean())
        per_ep[ep] = accs
    macro_means = {a: float(np.mean([per_ep[ep][a] for ep in endpoints])) for a in rand_arms}
    best_overall = max(rand_arms, key=lambda a: (macro_means[a], a))
    out: Dict[str, Any] = {}
    selected_by_ep = {}
    for ep in endpoints:
        best_ep = max(rand_arms, key=lambda a: (per_ep[ep][a], a))
        chosen = best_overall if mode == "strongest_overall" else best_ep
        out[ep] = preds[chosen][ep]
        selected_by_ep[ep] = {"arm": chosen, "acc": per_ep[ep][chosen],
                              "endpoint_max_arm": best_ep, "endpoint_max_acc": per_ep[ep][best_ep]}
    meta = {
        "mode": mode, "rand_arms": rand_arms,
        "strongest_overall_arm": best_overall, "strongest_overall_macro_mean": macro_means[best_overall],
        "macro_means": macro_means,
        "mean_by_endpoint": {ep: float(np.mean(list(per_ep[ep].values()))) for ep in endpoints},
        "selected_by_endpoint": selected_by_ep, "per_endpoint_accs": per_ep,
    }
    return out, meta


def compare_arms(preds: Dict[str, Dict[str, Any]], graft="GRAFT", baselines=DEFAULT_BASELINES,
                 primary=DEFAULT_PRIMARY, retention=("HOP1_RETENTION_SEALED",), n_boot=10000, alpha=0.05,
                 seed=20261128, ni_margin=0.05, strict: bool = True) -> Dict[str, Any]:
    """preds[arm][task] = per-item bool array (or dict with key 'correct'); full evaluate_arm dicts containing
    non-binary retention splits (CODE_SEALED / PROSE_SEALED) are safely ignored for binary accuracy scoring.
    When strict=True (default), missing required arms or endpoints raise SealViolation instead of silently
    shrinking the Holm multiplicity family."""
    def corr(arm, task):
        if arm not in preds or task not in preds[arm]:
            raise SealViolation(f"missing arm/task: ({arm}, {task})")
        v = preds[arm][task]
        if not _is_binary_split(v):
            raise SealViolation(f"task ({arm}, {task}) is not a binary accuracy split")
        return np.asarray(v["correct"] if isinstance(v, dict) else v, bool)

    if graft not in preds:
        raise SealViolation(f"graft arm '{graft}' missing from predictions")
    req_baselines = list(baselines)
    req_primary = list(primary)
    req_retention = list(retention)
    if strict:
        miss_b = [b for b in req_baselines if b not in preds]
        if miss_b:
            raise SealViolation(f"strict compare_arms: missing required baselines {miss_b}")
        miss_p = [t for t in req_primary if t not in preds[graft] or not _is_binary_split(preds[graft][t])]
        if miss_p:
            raise SealViolation(f"strict compare_arms: graft '{graft}' missing required primary endpoints {miss_p}")
        for b in req_baselines:
            mbp = [t for t in req_primary if t not in preds[b] or not _is_binary_split(preds[b][t])]
            if mbp:
                raise SealViolation(f"strict compare_arms: baseline '{b}' missing primary endpoints {mbp}")
        for t in req_retention:
            if (t not in preds[graft] or not _is_binary_split(preds[graft][t])
                    or "STOCK" not in preds or t not in preds["STOCK"] or not _is_binary_split(preds["STOCK"][t])):
                raise SealViolation(f"strict compare_arms: missing valid binary retention endpoint '{t}' for '{graft}' or 'STOCK'")
        used_baselines, used_primary = req_baselines, req_primary
    else:
        used_baselines = [b for b in req_baselines if b in preds]
        used_primary = [t for t in req_primary if t in preds[graft] and _is_binary_split(preds[graft][t])]

    arms = {}
    for arm in preds:
        arms[arm] = {}
        for t, val in preds[arm].items():
            if not _is_binary_split(val):
                continue
            c = corr(arm, t)
            arms[arm][t] = {"n": int(c.size), "k": int(c.sum()), "acc": float(c.mean()),
                            "wilson95": wilson_ci(int(c.sum()), int(c.size), alpha)}
    rows, pv = {}, {}
    for t in used_primary:
        g = corr(graft, t)
        for bname in used_baselines:
            b = corr(bname, t)
            mc = mcnemar_exact(g, b)
            bt = paired_bootstrap_diff(g, b, n_boot=n_boot, alpha=alpha, seed=seed)
            rows[(t, bname)] = {"task": t, "baseline": bname, "acc_graft": float(g.mean()), "acc_base": float(b.mean()),
                                **{f"mcnemar_{k}": v for k, v in mc.items()}, **{f"boot_{k}": v for k, v in bt.items()}}
            pv[(t, bname)] = mc["p_two_sided"]
    holm = holm_bonferroni(pv, alpha)
    for key, r in rows.items():
        r.update({"p_holm": holm[key]["p_holm"], "holm_reject": holm[key]["reject"]})
        r["decisive_win"] = bool(r["holm_reject"] and r["boot_diff"] > 0 and r["boot_ci_lo"] > 0)
    ni = {}
    for t in req_retention:
        if t in preds[graft] and "STOCK" in preds and t in preds["STOCK"] and _is_binary_split(preds[graft][t]):
            ni[t] = noninferiority(corr(graft, t), corr("STOCK", t), ni_margin, n_boot, alpha, seed)
    expected_family = len(req_primary) * len(req_baselines)
    ni_pass = (len(ni) == len(req_retention) and all(v["noninferior"] for v in ni.values())) if req_retention else True
    out = {"graft": graft, "family_size": len(pv), "expected_family_size": expected_family,
           "alpha": alpha, "n_boot": n_boot, "arms": arms,
           "comparisons": [rows[k] for k in rows], "noninferiority_vs_STOCK": ni,
           "noninferiority_pass": bool(ni_pass)}
    out["superiority_all_decisive"] = bool(rows) and (len(pv) == expected_family) and all(r["decisive_win"] for r in rows.values())
    out["all_decisive"] = bool(out["superiority_all_decisive"] and out["noninferiority_pass"])
    out["decisive_by_baseline"] = {b: all(rows[(t, b)]["decisive_win"] for t in used_primary) for b in used_baselines}
    return out


def release_verdict(
    preds: Dict[str, Dict[str, Any]],
    checkpoint_report: Dict[str, Any],
    graft: str = "GRAFT",
    baselines: Sequence[str] = DEFAULT_BASELINES,
    primary: Sequence[str] = HOP2_PRIMARY,
    retention_tasks: Sequence[str] = ("HOP1_RETENTION_SEALED",),
    generic_splits: Sequence[str] = RETENTION_SPLITS,
    min_acc: Optional[Dict[str, float]] = None,
    max_kl: float = 0.02,
    max_ppl: float = 1.05,
    max_p99: float = 0.15,
    ni_margin: float = 0.05,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261128,
    graft_checkpoint_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Single atomic release verdict combining superiority, noninferiority, absolute bars, generic retention
    (with file-clustered bootstrap CIs), and 12-gate offline-reloaded standalone checkpoint verification."""
    min_acc = {"HOP2_10KV_SEALED": 0.50, "HOP2_EDGE_FLIP_SEALED": 0.50} if min_acc is None else dict(min_acc)
    cmp = compare_arms(preds, graft=graft, baselines=baselines, primary=primary, retention=retention_tasks,
                       n_boot=n_boot, alpha=alpha, seed=seed, ni_margin=ni_margin, strict=True)
    gates: Dict[str, bool] = {}
    gates["checkpoint_all_pass"] = bool(checkpoint_report and checkpoint_report.get("all_pass") is True)
    if graft_checkpoint_sha is not None:
        gates["checkpoint_sha_matches_evaluated"] = (
            graft_checkpoint_sha == checkpoint_report.get("edited_state_dict_sha256")
        )
    gates["superiority_holm"] = bool(cmp["superiority_all_decisive"])
    gates["retention_noninferior"] = bool(cmp["noninferiority_pass"])

    abs_detail = {}
    for ep, bar in min_acc.items():
        if ep not in cmp["arms"][graft]:
            raise SealViolation(f"release_verdict: graft missing absolute-bar endpoint '{ep}'")
        val = cmp["arms"][graft][ep]["acc"]
        abs_detail[ep] = {"acc": val, "bar": float(bar), "pass": bool(val >= bar)}
    gates["absolute_bars"] = all(d["pass"] for d in abs_detail.values())

    gen_detail = {}
    for gs in generic_splits:
        if gs not in preds[graft] or not isinstance(preds[graft][gs], dict) or "kl_mean" not in preds[graft][gs]:
            raise SealViolation(f"release_verdict: graft missing full generic retention dict '{gs}'")
        r = preds[graft][gs]
        ci = retention_bootstrap(r, n_boot=n_boot, alpha=alpha, seed=seed)
        if gs == "CODE_SEALED" and (ci["cluster_mode"] != "by_source_file" or ci["n_clusters"] < 10):
            raise SealViolation(
                f"release_verdict: CODE_SEALED requires file-clustered bootstrap (got mode={ci['cluster_mode']}, n_clusters={ci['n_clusters']})"
            )
        ok_kl = float(r["kl_mean"]) <= max_kl
        ok_ppl = float(r["ppl_ratio"]) <= max_ppl
        ok_p99 = float(r["kl_p99"]) <= max_p99
        gen_detail[gs] = {
            "kl_mean": float(r["kl_mean"]), "kl_p99": float(r["kl_p99"]), "ppl_ratio": float(r["ppl_ratio"]),
            **ci, "pass_kl": ok_kl, "pass_ppl": ok_ppl, "pass_p99": ok_p99,
            "pass": bool(ok_kl and ok_ppl and ok_p99),
        }
    gates["generic_retention"] = all(d["pass"] for d in gen_detail.values())
    return {
        "release_pass": bool(all(gates.values())),
        "gates": gates,
        "absolute_bars": abs_detail,
        "generic_retention": gen_detail,
        "comparison": cmp,
    }


def format_comparison_table(res: Dict[str, Any]) -> str:
    lines = [f"{'task':24s} {'vs':11s} {'graft':>6s} {'base':>6s} {'diff':>7s} {'95% CI':>17s} {'b/c':>8s} {'p':>9s} {'p_holm':>9s} win"]
    for r in res["comparisons"]:
        lines.append(f"{r['task']:24s} {r['baseline']:11s} {r['acc_graft']:6.3f} {r['acc_base']:6.3f} {r['boot_diff']:+7.3f} "
                     f"[{r['boot_ci_lo']:+.3f},{r['boot_ci_hi']:+.3f}] {r['mcnemar_n10']:>3d}/{r['mcnemar_n01']:<4d} "
                     f"{r['mcnemar_p_two_sided']:9.2e} {r['p_holm']:9.2e} {'YES' if r['decisive_win'] else 'no'}")
    return "\n".join(lines)


def required_n_mcnemar(p10: float, p01: float, alpha=0.05, power=0.8) -> int:
    """Approximate n (Connor 1987) to detect discordance p10 vs p01 with a two-sided McNemar test."""
    pd, dd = p10 + p01, p10 - p01
    za, zb = _sps.norm.ppf(1 - alpha / 2), _sps.norm.ppf(power)
    return int(math.ceil((za * math.sqrt(pd) + zb * math.sqrt(pd - dd * dd)) ** 2 / (dd * dd)))


# =====================================================================================================
# D. Per-item evaluators (torch)
# =====================================================================================================
def _dev(mod):
    return next(mod.parameters()).device


def eval_hop2_items(mod, tok, items, bs=16) -> Dict[str, Any]:
    """Next-token argmax scoring identical to qwen3_lab.eval_hop2, but returning per-item arrays."""
    import torch
    dev, side = _dev(mod), tok.padding_side
    tok.padding_side = "left"
    correct, margins = [], []
    try:
        with torch.inference_mode():
            for st in range(0, len(items), bs):
                chunk = items[st:st + bs]
                enc = tok([it["prompt"] for it in chunk], return_tensors="pt", padding=True).to(dev)
                lg = mod(enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float().cpu()
                for j, it in enumerate(chunk):
                    t = it["target"]
                    tid = tok.encode(" " + t, add_special_tokens=False)[0]
                    pid = int(lg[j].argmax())
                    correct.append(bool(pid == tid or tok.decode([pid]).strip().upper() == t))
                    oids = [tok.encode(" " + v, add_special_tokens=False)[0] for v in it["candidates"] if v != t]
                    margins.append(float(lg[j, tid]) - max(float(lg[j, o]) for o in oids))
    finally:
        tok.padding_side = side
    return {"correct": np.array(correct, bool), "margin": np.array(margins, float)}


def _generate_first_lines(mod, tok, prompts, max_new_tokens, bs=16):
    import torch
    dev, side = _dev(mod), tok.padding_side
    tok.padding_side = "left"
    outs = []
    try:
        with torch.inference_mode():
            for st in range(0, len(prompts), bs):
                enc = tok(prompts[st:st + bs], return_tensors="pt", padding=True).to(dev)
                il = enc["input_ids"].shape[1]
                out = mod.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for j in range(out.shape[0]):
                    gids = out[j, il:].tolist()
                    has_eos = tok.eos_token_id in gids
                    if has_eos:
                        gids = gids[:gids.index(tok.eos_token_id)]
                    outs.append((tok.decode(gids, skip_special_tokens=False), has_eos))
    finally:
        tok.padding_side = side
    return outs


def eval_1hop_items(mod, tok, items, bs=16) -> Dict[str, Any]:
    """Greedy 3-token decode; first word of first line (punctuation stripped) == target (qwen3_lab.eval_1hop)."""
    gens = _generate_first_lines(mod, tok, [it["prompt"] for it in items], 3, bs)
    corr = []
    for (g, _), it in zip(gens, items):
        g = g.replace("<|endoftext|>", "").split("\n")[0].strip()
        corr.append((g.split()[0].strip(".,;:!?") if g.split() else "") == it["target"])
    return {"correct": np.array(corr, bool)}


def eval_caesar_items(mod, tok, items, bs=16, max_new_tokens=12) -> Dict[str, Any]:
    """Exact answer: first generated line stripped == target AND terminated by newline or EOS (qwen3_lab rule)."""
    gens = _generate_first_lines(mod, tok, [it["prompt"] for it in items], max_new_tokens, bs)
    corr, outs = [], []
    for (g, has_eos), it in zip(gens, items):
        corr.append(bool(g.split("\n")[0].strip() == it["target"] and ("\n" in g or has_eos)))
        outs.append(g.split("\n")[0].strip())
    return {"correct": np.array(corr, bool), "generated": outs}


def eval_retention_pair(mod, ref_mod, tok, items, bs=8, max_length=160) -> Dict[str, Any]:
    """Per-token KL(ref || mod) and per-doc NLL on held-out texts, on-the-fly (no vocab-sized cache)."""
    import torch
    import torch.nn.functional as F
    dev, side = _dev(mod), tok.padding_side
    tok.padding_side = "right"
    kl_tok, doc_kl, doc_nll_m, doc_nll_r, doc_nt = [], [], [], [], []
    try:
        with torch.inference_mode():
            for st in range(0, len(items), bs):
                enc = tok([it["text"] for it in items[st:st + bs]], return_tensors="pt", padding=True,
                          truncation=True, max_length=max_length)
                ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                lp = F.log_softmax(mod(ids, attention_mask=am, use_cache=False).logits[:, :-1, :].float(), -1)
                rlp = F.log_softmax(ref_mod(ids.to(_dev(ref_mod)), attention_mask=am.to(_dev(ref_mod)),
                                            use_cache=False).logits[:, :-1, :].float(), -1).to(dev)
                vm = am[:, 1:].bool()
                kl = (rlp.exp() * (rlp - lp)).sum(-1)
                tgt = ids[:, 1:].unsqueeze(-1)
                nm, nr = -lp.gather(-1, tgt).squeeze(-1), -rlp.gather(-1, tgt).squeeze(-1)
                for j in range(ids.shape[0]):
                    m = vm[j]
                    kl_tok.append(kl[j][m].cpu().numpy())
                    doc_kl.append(float(kl[j][m].mean()))
                    doc_nll_m.append(float(nm[j][m].sum())); doc_nll_r.append(float(nr[j][m].sum()))
                    doc_nt.append(int(m.sum()))
    finally:
        tok.padding_side = side
    kv = np.concatenate(kl_tok)
    nt = np.array(doc_nt, float)
    nm_, nr_ = np.array(doc_nll_m), np.array(doc_nll_r)
    return {"kl_mean": float(kv.mean()), "kl_p95": float(np.quantile(kv, 0.95)), "kl_p99": float(np.quantile(kv, 0.99)),
            "ppl_ratio": float(math.exp(nm_.sum() / nt.sum() - nr_.sum() / nt.sum())),
            "doc_kl": np.array(doc_kl), "doc_nll_mod": nm_, "doc_nll_ref": nr_, "doc_ntok": nt,
            "doc_sources": [str(it.get("source", f"item-{i}")) for i, it in enumerate(items)],
            "n_tokens": int(nt.sum())}


def retention_bootstrap(ret: Dict[str, Any], n_boot=10000, alpha=0.05, seed=0) -> Dict[str, Any]:
    """Document/source-file cluster bootstrap CIs for token-weighted mean KL and PPL ratio.
    When multiple chunks share a source file (e.g. 64 CODE_SEALED chunks across 24 stdlib files),
    resamples whole file clusters rather than independent chunks."""
    dk_raw = np.asarray(ret["doc_kl"], float) * np.asarray(ret["doc_ntok"], float)
    nt_raw = np.asarray(ret["doc_ntok"], float)
    nm_raw = np.asarray(ret["doc_nll_mod"], float)
    nr_raw = np.asarray(ret["doc_nll_ref"], float)
    sources = ret.get("doc_sources")
    uniq = sorted(set(sources)) if sources is not None and len(sources) == len(nt_raw) else []
    if 1 < len(uniq) < len(nt_raw):
        idx_map = {s: i for i, s in enumerate(uniq)}
        g = len(uniq)
        dk = np.zeros(g, float); nt = np.zeros(g, float); nm = np.zeros(g, float); nr = np.zeros(g, float)
        for i, s in enumerate(sources):
            c = idx_map[s]
            dk[c] += dk_raw[i]; nt[c] += nt_raw[i]; nm[c] += nm_raw[i]; nr[c] += nr_raw[i]
        mode = "by_source_file"
    else:
        dk, nt, nm, nr = dk_raw, nt_raw, nm_raw, nr_raw
        mode = "per_item"
    kls, pps = [], []
    for ix in _boot_indices(len(nt), n_boot, seed):
        w = nt[ix].sum(1)
        kls.append(dk[ix].sum(1) / w)
        pps.append(np.exp((nm[ix].sum(1) - nr[ix].sum(1)) / w))
    kls, pps = np.concatenate(kls), np.concatenate(pps)
    q = [alpha / 2, 1 - alpha / 2]
    return {"kl_mean_ci": tuple(map(float, np.quantile(kls, q))),
            "ppl_ratio_ci": tuple(map(float, np.quantile(pps, q))),
            "n_clusters": int(len(nt)), "cluster_mode": mode}


def evaluate_arm(mod, tok, suite, ref_mod=None, bs=16, splits=None) -> Dict[str, Any]:
    """Run every sealed split for one arm; returns {split: per-item dict}. Retention needs ref_mod (STOCK)."""
    splits = splits or list(TASK_SPLITS) + (list(RETENTION_SPLITS) if ref_mod is not None else [])
    out: Dict[str, Any] = {}
    for k in splits:
        if k.startswith("HOP2"):
            out[k] = eval_hop2_items(mod, tok, suite[k], bs)
        elif k == "HOP1_RETENTION_SEALED":
            out[k] = eval_1hop_items(mod, tok, suite[k], bs)
        elif k == "CAESAR_MULTI_SEALED":
            out[k] = eval_caesar_items(mod, tok, suite[k], bs)
        elif k in RETENTION_SPLITS and ref_mod is not None:
            out[k] = eval_retention_pair(mod, ref_mod, tok, suite[k], bs=max(1, bs // 2))
    if "HOP2_10KV_SEALED" in out and "HOP2_EDGE_FLIP_SEALED" in out:
        out["HOP2_PAIRED_BOTH"] = {"correct": out["HOP2_10KV_SEALED"]["correct"] & out["HOP2_EDGE_FLIP_SEALED"]["correct"]}
    if "CAESAR_MULTI_SEALED" in out:
        c = out["CAESAR_MULTI_SEALED"]["correct"]
        for s in CAESAR_SHIFTS:
            m = np.array([it["shift"] == s for it in suite["CAESAR_MULTI_SEALED"]])
            out[f"CAESAR_P{s}_SEALED"] = {"correct": c[m]}
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.astype(int).tolist() if x.dtype == bool else x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def save_predictions(path, arm: str, preds: Dict[str, Any], suite_sha: str, checkpoint_sha: str = "") -> None:
    rec = {"arm": arm, "suite_sha256": suite_sha, "checkpoint_sha256": checkpoint_sha, "preds": _jsonable(preds),
           "harness_version": HARNESS_VERSION, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f)


def load_predictions(paths: Iterable[str], expected_suite_sha: Optional[str] = None,
                     expected_manifest: Optional[Dict[str, str]] = None) -> Dict[str, Dict[str, Any]]:
    out = {}
    for p in paths:
        with open(p) as f:
            rec = json.load(f)
        if expected_suite_sha and rec["suite_sha256"] != expected_suite_sha:
            raise SealViolation(f"{p}: predictions were made on a different suite")
        arm = rec["arm"]
        if arm in out:
            raise SealViolation(f"{p}: duplicate arm '{arm}' across prediction files")
        if expected_manifest is not None:
            if arm not in expected_manifest:
                raise SealViolation(f"{p}: arm '{arm}' not present in expected_manifest")
            if rec.get("checkpoint_sha256") != expected_manifest[arm]:
                raise SealViolation(f"{p}: arm '{arm}' checkpoint SHA mismatch vs manifest")
        out[arm] = {k: ({"correct": np.array(v["correct"], bool)} if isinstance(v, dict) and "correct" in v else v)
                    for k, v in rec["preds"].items()}
    return out


# =====================================================================================================
# E. Standalone offline checkpoint & bit-exact rollback verifier
# =====================================================================================================


def _bits(t):
    """Unsigned bit pattern of a 16/32-bit float tensor as int64 (CPU, flattened)."""
    import torch
    t = t.detach().cpu().contiguous()
    if t.element_size() == 2:
        return t.view(torch.int16).to(torch.int64).reshape(-1) & 0xFFFF, 16
    if t.element_size() == 4:
        return t.view(torch.int32).to(torch.int64).reshape(-1) & 0xFFFFFFFF, 32
    raise TypeError(f"unsupported dtype {t.dtype}")


def _from_bits(u, width, like):
    import torch
    sig = torch.where(u >= (1 << (width - 1)), u - (1 << width), u)
    it = torch.int16 if width == 16 else torch.int32
    return sig.to(it).view(like.dtype).reshape(like.shape)


def tensor_sha256(t) -> str:
    import torch
    t = t.detach().cpu().contiguous()
    return sha256_bytes(t.view(torch.uint8).numpy().tobytes())


def state_dict_sha256(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(tuple(v.shape)).encode())
        h.update(bytes.fromhex(tensor_sha256(v)))
    return h.hexdigest()


def count_hooks(model) -> Dict[str, Any]:
    import torch.nn.modules.module as M
    per = {"forward": 0, "forward_pre": 0, "backward": 0, "backward_pre": 0, "instance_forward_override": 0, "hf_hook": 0}
    for m in model.modules():
        per["forward"] += len(m._forward_hooks)
        per["forward_pre"] += len(m._forward_pre_hooks)
        per["backward"] += len(m._backward_hooks)
        per["backward_pre"] += len(getattr(m, "_backward_pre_hooks", {}))
        per["instance_forward_override"] += int("forward" in m.__dict__)
        per["hf_hook"] += int(hasattr(m, "_hf_hook"))
    per["global"] = (len(M._global_forward_hooks) + len(M._global_forward_pre_hooks) + len(M._global_backward_hooks)
                     + len(getattr(M, "_global_backward_pre_hooks", {})))
    per["total"] = sum(per.values())
    return per


def _canonical_names(model) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """state_dict (all keys) + alias map name -> canonical name for tensors sharing storage (tied weights)."""
    sd = model.state_dict(keep_vars=False)
    seen, alias = {}, {}
    for k, v in sd.items():
        key = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape))
        if key in seen:
            alias[k] = seen[key]
        else:
            seen[key] = k
    return sd, alias


def extract_sparse_delta(stock_model, edited_model, dense_threshold=0.33):
    """uint16 (or uint32) mod 2^w bit-delta of edited vs stock over every canonical state_dict tensor.
    Returns (tensors_for_safetensors, manifest_dict)."""
    import torch
    sd0, _ = _canonical_names(stock_model)
    sd1, alias1 = _canonical_names(edited_model)
    assert list(sd0) == list(sd1), "state_dict key mismatch between stock and edited"
    tensors, entries = {}, {}
    for k in sd1:
        if k in alias1:
            continue
        u0, w = _bits(sd0[k]); u1, _ = _bits(sd1[k])
        d = (u1 - u0) & ((1 << w) - 1)
        nz = torch.nonzero(d, as_tuple=False).reshape(-1)
        e = {"shape": list(sd1[k].shape), "dtype": str(sd1[k].dtype), "width": w, "nnz": int(nz.numel()),
             "base_sha256": tensor_sha256(sd0[k]), "edited_sha256": tensor_sha256(sd1[k])}
        if nz.numel():
            vt = torch.int16 if w == 16 else torch.int32
            utype = torch.uint16 if w == 16 else torch.uint32
            sig = torch.where(d >= (1 << (w - 1)), d - (1 << w), d).to(vt)
            if nz.numel() > dense_threshold * d.numel():
                e["mode"] = "dense"
                tensors[f"{k}::val"] = sig.view(utype).contiguous()
            else:
                e["mode"] = "sparse"
                idx_t = torch.int32 if d.numel() < 2 ** 31 else torch.int64
                tensors[f"{k}::idx"] = nz.to(idx_t).contiguous()
                tensors[f"{k}::val"] = sig[nz].view(utype).contiguous()
        entries[k] = e
    manifest = {"format": "platonicswap-u16-delta-v1", "aliases": alias1, "tensors": entries,
                "n_state_dict_tensors": len(sd1), "n_changed": sum(e["nnz"] > 0 for e in entries.values()),
                "nnz_total": sum(e["nnz"] for e in entries.values())}
    return tensors, manifest


def save_delta(tensors, manifest, out_dir) -> Dict[str, Any]:
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    fp = os.path.join(out_dir, "delta_u16.safetensors")
    save_file(tensors, fp, metadata={"format": manifest["format"]})
    manifest = dict(manifest)
    manifest["delta_file"] = "delta_u16.safetensors"
    manifest["delta_file_sha256"] = sha256_file(fp)
    manifest["delta_file_bytes"] = os.path.getsize(fp)
    with open(os.path.join(out_dir, "delta_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def load_delta(out_dir):
    from safetensors.torch import load_file
    manifest = json.load(open(os.path.join(out_dir, "delta_manifest.json")))
    fp = os.path.join(out_dir, manifest["delta_file"])
    if sha256_file(fp) != manifest["delta_file_sha256"]:
        raise SealViolation("delta_u16.safetensors SHA-256 mismatch vs manifest")
    return load_file(fp), manifest


def apply_delta_(model, tensors, manifest, sign=-1, verify_sha=True) -> Dict[str, Any]:
    """In-place apply (+1) or invert (-1) the bit-delta. Checks pre/post tensor SHA-256 against the manifest."""
    import torch
    sd, alias = _canonical_names(model)
    mism = []
    with torch.no_grad():
        for k, e in manifest["tensors"].items():
            if e["nnz"] == 0:
                continue
            t = sd[k]
            pre = e["edited_sha256"] if sign < 0 else e["base_sha256"]
            if verify_sha and tensor_sha256(t) != pre:
                mism.append(("pre", k))
            u, w = _bits(t)
            mask = (1 << w) - 1
            dval = tensors[f"{k}::val"].view(torch.int16 if w == 16 else torch.int32).to(torch.int64) & mask
            if e["mode"] == "sparse":
                idx = tensors[f"{k}::idx"].to(torch.int64)
                u[idx] = (u[idx] + sign * dval) & mask
            else:
                u = (u + sign * dval) & mask
            t.copy_(_from_bits(u, w, t).to(t.device))
            post = e["base_sha256"] if sign < 0 else e["edited_sha256"]
            if verify_sha and tensor_sha256(t) != post:
                mism.append(("post", k))
    return {"sha_mismatches": mism, "ok": not mism}


def max_bit_diff(model_a, model_b) -> Dict[str, Any]:
    """Max |uint bit pattern diff| over EVERY state_dict key (aliases included)."""
    sa, sb = model_a.state_dict(), model_b.state_dict()
    assert list(sa) == list(sb)
    worst, nbad = 0, 0
    for k in sa:
        ua, _ = _bits(sa[k]); ub, _ = _bits(sb[k])
        d = int((ua - ub).abs().max()) if ua.numel() else 0
        worst = max(worst, d); nbad += int(d != 0)
    return {"n_tensors": len(sa), "max_bit_diff": worst, "n_tensors_differing": nbad}


def buffer_diff(model_a, model_b) -> Dict[str, Any]:
    """Non-persistent buffers (e.g. rotary inv_freq) are NOT in state_dict/safetensors, so they must match
    between the in-memory model and a fresh reload. Classic failure: `model.to(torch.bfloat16)` casts the fp32
    inv_freq to bf16 -> logits drift although every weight bit is identical."""
    import torch
    ba, bb = dict(model_a.named_buffers()), dict(model_b.named_buffers())
    bad = []
    for k in sorted(set(ba) | set(bb)):
        if k not in ba or k not in bb:
            bad.append({"name": k, "issue": "missing"})
        elif ba[k].dtype != bb[k].dtype or ba[k].shape != bb[k].shape:
            bad.append({"name": k, "issue": f"dtype/shape {ba[k].dtype}{tuple(ba[k].shape)} vs {bb[k].dtype}{tuple(bb[k].shape)}"})
        elif not torch.equal(ba[k].detach().cpu(), bb[k].detach().cpu()):
            bad.append({"name": k, "issue": "values"})
    return {"n_buffers": len(ba), "mismatches": bad}


def _probe_ids(tok, probe_texts, vocab, device, seed=0):
    import torch
    if tok is not None and probe_texts:
        side = tok.padding_side
        tok.padding_side = "right"
        enc = tok(list(probe_texts), return_tensors="pt", padding=True, truncation=True, max_length=96)
        tok.padding_side = side
        return enc["input_ids"].to(device), enc["attention_mask"].to(device)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (4, 32), generator=g)
    return ids.to(device), torch.ones_like(ids).to(device)


def _max_logit_diff(ma, mb, ids, am) -> float:
    import torch
    with torch.inference_mode():
        la = ma(ids.to(_dev(ma)), attention_mask=am.to(_dev(ma)), use_cache=False).logits.float().cpu()
        lb = mb(ids.to(_dev(mb)), attention_mask=am.to(_dev(mb)), use_cache=False).logits.float().cpu()
    m = am.cpu().bool()
    return float((la - lb).abs()[m].max())


DEFAULT_PROBES = [
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):",
    "The river wound slowly through the green valley toward the distant sea.",
    "Map: A->3, B->7, C->2; 3->X, 7->Y, 2->Z. Follow two steps from B:",
    "Shift letter forward by 3 in the alphabet.\nA -> D\nB -> E\nK ->",
]


def verify_standalone_checkpoint(edited_model, stock_model, tok, out_dir, probe_texts=None,
                                 expected_n_tensors: Optional[int] = None, expected_class="Qwen3ForCausalLM",
                                 overwrite=False, device=None) -> Dict[str, Any]:
    """Full deliverable check (CURRENT_DIRECTION §3.1-3.2). Writes out_dir/ (HF checkpoint) and
    out_dir/rollback/ (delta_u16.safetensors + delta_manifest.json) and out_dir/rollback/verify_report.json.
    Use expected_n_tensors=311 for Qwen3-0.6B."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    out_dir = str(out_dir)
    if os.path.exists(os.path.join(out_dir, "config.json")) and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a checkpoint (overwrite=False)")
    dev = torch.device(device) if device is not None else _dev(edited_model)
    dtype = next(edited_model.parameters()).dtype
    probe_texts = DEFAULT_PROBES if probe_texts is None else probe_texts
    rep: Dict[str, Any] = {"out_dir": out_dir, "checks": {}}
    C = rep["checks"]

    C["in_memory_hooks"] = count_hooks(edited_model)
    C["in_memory_class"] = type(edited_model).__name__
    rep["edited_state_dict_sha256"] = state_dict_sha256(edited_model)
    rep["stock_state_dict_sha256"] = state_dict_sha256(stock_model)

    # 1. save_pretrained (+ tokenizer) and inspect the directory
    edited_model.save_pretrained(out_dir, safe_serialization=True)
    if tok is not None:
        tok.save_pretrained(out_dir)
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    py_files = [f for f in os.listdir(out_dir) if f.endswith(".py")]
    C["config_architectures"] = cfg.get("architectures")
    C["config_auto_map"] = cfg.get("auto_map")
    C["custom_code_files"] = py_files
    rep["checkpoint_files"] = {f: sha256_file(os.path.join(out_dir, f)) for f in sorted(os.listdir(out_dir))
                               if os.path.isfile(os.path.join(out_dir, f))}

    # 2. Offline reload with the STOCK auto class
    reloaded = AutoModelForCausalLM.from_pretrained(out_dir, dtype=dtype, local_files_only=True).to(dev).eval()
    cls = type(reloaded)
    stock_cls = getattr(transformers, expected_class, None)
    C["reload_class"] = cls.__name__
    C["reload_class_is_stock"] = bool(stock_cls is not None and cls is stock_cls)
    non_stock = sorted({type(m).__module__ + "." + type(m).__name__ for m in reloaded.modules()
                        if not (type(m).__module__.startswith("transformers.") or type(m).__module__.startswith("torch.nn"))})
    C["reload_non_stock_module_classes"] = non_stock
    C["reload_hooks"] = count_hooks(reloaded)
    C["reload_n_state_dict_tensors"] = len(reloaded.state_dict())
    C["reload_vs_inmemory_bits"] = max_bit_diff(reloaded, edited_model)
    C["reload_vs_inmemory_buffers"] = buffer_diff(reloaded, edited_model)
    ids, am = _probe_ids(tok, probe_texts, reloaded.config.vocab_size, dev)
    C["reload_vs_inmemory_max_abs_logit_diff"] = _max_logit_diff(reloaded, edited_model, ids, am)

    # 3. Sparse uint16 delta manifest (safetensors + SHA-256)
    rb_dir = os.path.join(out_dir, "rollback")
    tensors, man = extract_sparse_delta(stock_model, reloaded)
    man["stock_state_dict_sha256"] = rep["stock_state_dict_sha256"]
    man["edited_state_dict_sha256"] = rep["edited_state_dict_sha256"]
    man = save_delta(tensors, man, rb_dir)
    rep["delta"] = {k: man[k] for k in ("n_state_dict_tensors", "n_changed", "nnz_total", "delta_file_sha256", "delta_file_bytes")}
    del tensors

    # 4. Inverse rollback on a FRESH offline reload, read back from disk
    rolled = AutoModelForCausalLM.from_pretrained(out_dir, dtype=dtype, local_files_only=True).to(dev).eval()
    dt, dman = load_delta(rb_dir)
    C["rollback_apply"] = apply_delta_(rolled, dt, dman, sign=-1)
    C["rollback_vs_stock_bits"] = max_bit_diff(rolled, stock_model)
    C["rollback_vs_stock_max_abs_logit_diff"] = _max_logit_diff(rolled, stock_model, ids, am)
    C["rollback_state_dict_sha256_matches_stock"] = state_dict_sha256(rolled) == rep["stock_state_dict_sha256"]
    # 5. Forward re-application: rolled-back + delta == edited (bitwise)
    C["reapply"] = apply_delta_(rolled, dt, dman, sign=+1)
    C["reapply_vs_edited_bits"] = max_bit_diff(rolled, edited_model)
    del rolled, reloaded

    n_exp = expected_n_tensors if expected_n_tensors is not None else C["reload_n_state_dict_tensors"]
    gates = {
        "class_exact": C["reload_class"] == expected_class and C["reload_class_is_stock"] and C["in_memory_class"] == expected_class,
        "config_clean": C["config_architectures"] == [expected_class] and not C["config_auto_map"] and not py_files,
        "no_custom_modules": not non_stock,
        "zero_hooks": C["reload_hooks"]["total"] == 0 and C["in_memory_hooks"]["total"] == 0,
        "n_tensors": C["reload_n_state_dict_tensors"] == n_exp == C["rollback_vs_stock_bits"]["n_tensors"],
        "reload_bit_exact": C["reload_vs_inmemory_bits"]["max_bit_diff"] == 0,
        "buffers_match": not C["reload_vs_inmemory_buffers"]["mismatches"],
        "reload_logits_exact": C["reload_vs_inmemory_max_abs_logit_diff"] == 0.0,
        "rollback_sha_chain": C["rollback_apply"]["ok"] and C["reapply"]["ok"],
        "rollback_bit_exact": C["rollback_vs_stock_bits"]["max_bit_diff"] == 0 and C["rollback_state_dict_sha256_matches_stock"],
        "rollback_logits_exact": C["rollback_vs_stock_max_abs_logit_diff"] == 0.0,
        "reapply_bit_exact": C["reapply_vs_edited_bits"]["max_bit_diff"] == 0,
    }
    rep["gates"] = gates
    rep["all_pass"] = bool(all(gates.values()))
    with open(os.path.join(rb_dir, "verify_report.json"), "w") as f:
        json.dump(_jsonable(rep), f, indent=2, sort_keys=True, default=str)
    return rep


# =====================================================================================================
# CLI
# =====================================================================================================
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build / freeze / verify the PlatonicSwap sealed suite (CPU only).")
    ap.add_argument("--freeze", metavar="DIR", help="write sealed_suite.json + sealed_manifest.json into DIR")
    ap.add_argument("--verify", metavar="DIR", help="load DIR and re-verify all hashes")
    ap.add_argument("--expected-sha", default=None)
    a = ap.parse_args()
    if a.freeze:
        m = write_sealed_suite(a.freeze)
        print(json.dumps({k: m[k] for k in ("suite_sha256", "generator_sha256", "splits")}, indent=2))
        print("firewall all_pass:", m["firewall"]["all_pass"])
    if a.verify:
        s = load_sealed_suite(a.verify, a.expected_sha)
        print("verified suite_sha256:", suite_sha256(s), {k: len(v) for k, v in s.items()})
    if not (a.freeze or a.verify):
        s = build_sealed_suite()
        print({k: len(v) for k, v in s.items()}, "suite_sha256:", suite_sha256(s))
        print(json.dumps(firewall_report(s), indent=1))
