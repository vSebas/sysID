import os
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from utils import load_config, view

os.chdir(SCRIPTS)

# motion = "fast_flip"
# motion = "sliding_toss"
# motion = "slow_flip"
motion = "tilted_3d"
c = load_config()
c["simulator"] = "simple"
c["trials"]["motion"] = "toss"
c["object"]["friction"] = 0.5
c["visualization"]["parameters"] = "truth"
c["output"]["simple"] = (
    f"results/toss_motions/20261026_174216_148024/"
    f"{motion}/noise_0/dataset"
)
view(c)