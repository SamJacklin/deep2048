"""Give a single-stage n-tuple network a second copy of its tuple tables for afterstates whose own largest tile is
LAP_TILE or more (NTUPLE_LAP_TILE). The small-tile tables are not copied. Every board keeps its value: the copy starts
as the tables it is read in place of. The temporal coherence sums are copied with their tables unless --drop-coherence,
which saves none (the trainer then starts every weight's sums at zero, as --reset-coherence does). From the repository root:
    uv run python experiments/stream-e/add_lap.py CHECKPOINT OUTPUT [--lap-tile 16384] [--drop-coherence]"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import CoherenceTraces, load_traces


def add_lap(network: NTupleNetwork, lap_tile: int) -> NTupleNetwork:
    """Return the network with a second copy of its tuple tables from lap_tile."""
    if network.lap_tile is not None or network.stage_tile is not None or network.scale_feature:
        raise ValueError("The network needs a single stage, no scale feature and no lap tables yet")
    tuple_weights = sum(16 ** len(cells) for cells in network.tuples)
    return NTupleNetwork(network.tuples, np.concatenate([network.weights, network.weights[:tuple_weights]]), **network.features | {"lap_tile": lap_tile})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Copy an n-tuple network's tuple tables into a second lap")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lap-tile", type=int, default=16384)
    parser.add_argument("--drop-coherence", action="store_true")
    args = parser.parse_args()
    network, metadata = NTupleNetwork.load(args.checkpoint)
    tuple_weights = sum(16 ** len(cells) for cells in network.tuples)
    traces = None if args.drop_coherence else load_traces(args.checkpoint)
    if traces is not None:
        traces = CoherenceTraces.from_arrays(*(np.concatenate([sums, sums[:tuple_weights]]) for sums in (traces.errors, traces.abs_errors)))
    lapped = add_lap(network, args.lap_tile)
    lapped.save(args.output, metadata, traces)
    print(f"Saved {args.output}: {lapped.weights.size:,} weights, {tuple_weights:,} of them a second copy of the tuple tables from {args.lap_tile}, "
          f"copied from {args.checkpoint} ({network.weights.size:,} weights); coherence sums {'copied' if traces is not None else 'not saved'}")
