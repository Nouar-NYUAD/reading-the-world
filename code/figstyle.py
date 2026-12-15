"""Shared look of every figure: one serif font (STIX, close to the Times body text and bundled with matplotlib), one
colour per system in every figure, recessive axes. Figures are drawn at the text width (5.5 in), so sizes are printed
sizes. Categorical colours checked for colour-vision deficiency (blue / orange / aqua, all pairs Delta E >= 9)."""
import matplotlib

INK, MUTED, FAINT = "#222222", "#5f5e5a", "#b4b2ab"
VLM, VLM_LIGHT = "#2a78d6", "#dce9f8"     # ours, VLM reader (and the tint of our components in the diagram)
CNN = "#eb6834"                           # ours, CNN reader
DREAMER = "#1baf7a"                       # DreamerV3
VAE = "#8a8984"                           # World Models VAE
REF = INK                                 # planner on the simulator state (reference)
TEXT_W = 5.5


def apply():
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "Times"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.titleweight": "normal", "axes.titlepad": 3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": FAINT, "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK,
        "axes.grid": False, "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.pad_inches": 0.02})
