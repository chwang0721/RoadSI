"""Build dense road constraints from an OSMnx graph and edge shapefile."""

import numpy as np
import geopandas as gpd
import osmnx as ox

from utils import dataset_dir, geodistance


def interpolate_edge(u, v, spacing_meters):
    """Sample midpoint coordinates along a straight edge at a target spacing."""
    total_distance = geodistance(u[1], u[0], v[1], v[0]) * 1000
    num_segments = max(1, int(total_distance / spacing_meters))

    points = []
    for i in range(1, num_segments + 1):
        t = (i - 0.5) / num_segments
        lat = u[0] + t * (v[0] - u[0])
        lng = u[1] + t * (v[1] - u[1])
        points.append([lat, lng])

    return points


def extract_road_network(G, gdf_edges, spacing_meters=20):
    """Convert graph edges into dense nodes, node-to-edge IDs, and endpoints.

    Coordinates use ``[latitude, longitude]`` order throughout.
    """
    node_id_to_coord = {nid: [data["y"], data["x"]] for nid, data in G.nodes(data=True)}
    edges_orig = []
    nodes_dense = []
    node2edge = []

    for _, row in gdf_edges.iterrows():
        u = row["u"]
        v = row["v"]
        fid = int(row["fid"])
        u_coord = node_id_to_coord[u]
        v_coord = node_id_to_coord[v]
        edges_orig.append([u_coord, v_coord])
        pts = interpolate_edge(u_coord, v_coord, spacing_meters=spacing_meters)

        if pts:
            nodes_dense.extend(pts)
            node2edge.extend([fid] * len(pts))

    return np.asarray(nodes_dense, np.float32), np.asarray(node2edge, np.int64), np.asarray(edges_orig, np.float32)


def prepare_road_constraint(dataset):
    """Load one dataset's road files and return model-ready NumPy arrays."""
    data_dir = dataset_dir(dataset)
    G = ox.load_graphml(f"{data_dir}/road_network.graphml")
    gdf_edges = gpd.read_file(f"{data_dir}/rn/edges.shp").sort_values("fid")
    road_nodes, node2edge, road_edges = extract_road_network(G, gdf_edges)
    return road_nodes, node2edge, road_edges
