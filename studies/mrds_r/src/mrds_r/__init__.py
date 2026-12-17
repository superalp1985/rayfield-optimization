"""MRDS-R pilot: rotating direction excursions on layered black-box terrain."""

from .maps import MAP_FAMILIES, TerrainMap, generate_map, oracle_dp

__all__ = ["MAP_FAMILIES", "TerrainMap", "generate_map", "oracle_dp"]
