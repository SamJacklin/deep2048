"""The reference player's own functions (experiments/search/dual.py's _dual, _afterstate, _state, game, _halved_above_gap),
loaded from that file as it stands without running its command line, so the audit measures the code that played the
saved games. Paths of the reference checkpoints and benchmark files."""
import sys, types
sys.path.insert(0, ".")

MAIN = "checkpoints/ntuple/small-three-nolate/latest.npz"
SPLIT512 = "checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz"
GAMES = "experiments/paired-games/games/"
PREFIX = GAMES + "prefix-main-d3-4000-from0.pkl"
QUARTER = GAMES + "arrivals-q4-d3-4000-from0.pkl"
QUARTER_B = GAMES + "arrivals-q4b-split512-d3-4000-from300000.pkl"
POST32 = GAMES + "post32-q4-split512-beta0-boundary-to32-d3-4000.pkl"
CHAIN = GAMES + "arrivals-chain-split512-d3-4000-from300000.pkl"
CHAIN512 = GAMES + "arrivals-chain512-split512-d3-4000-from300000.pkl"
CHAIN_REFERENCE = GAMES + "chain-split512-d3-4000-from300000-reference.pkl"

_source = open("experiments/search/dual.py").read()
# A real module in sys.modules: numba resolves a recursive jitted function through its module, and aborts without one
_module = types.ModuleType("dual_reference")
sys.modules["dual_reference"] = _module
exec(compile(_source[: _source.index("\nname, depth, games = sys.argv")], "experiments/search/dual.py", "exec"), _module.__dict__)
dual, afterstate_value, state_value, game, halved_above_gap = _module._dual, _module._afterstate, _module._state, _module.game, _module._halved_above_gap
