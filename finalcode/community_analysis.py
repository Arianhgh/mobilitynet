import networkx as nx
import numpy as np
import pandas as pd
from typing import Dict, Tuple
import pickle
try:
    import community as community_louvain
except ImportError:
    import community.community_louvain as community_louvain
from sklearn.metrics import normalized_mutual_info_score

class CommunityAnalyzer:
    def __init__(self):
        pass
    
    def detect_communities(self, G: nx.DiGraph, weight: str = 'weight',
                          resolution: float = 1.0, random_state: int = 42) -> Tuple[Dict, float]:
        G_undirected = G.to_undirected()
        partition = community_louvain.best_partition(G_undirected, weight=weight,
                                                     resolution=resolution, random_state=random_state)
        modularity = community_louvain.modularity(partition, G_undirected, weight=weight)
        return partition, modularity
    
    def analyze_community_properties(self, G: nx.DiGraph, partition: Dict) -> pd.DataFrame:
        community_stats = []
        communities = {}
        for node, comm_id in partition.items():
            if comm_id not in communities:
                communities[comm_id] = []
            communities[comm_id].append(node)
        
        for comm_id, nodes in communities.items():
            stats = {'community_id': comm_id, 'size': len(nodes), 'nodes': nodes}
            
            x_coords = [n[0] for n in nodes]
            y_coords = [n[1] for n in nodes]
            stats['center_x'] = np.mean(x_coords)
            stats['center_y'] = np.mean(y_coords)
            stats['spread_x'] = np.std(x_coords)
            stats['spread_y'] = np.std(y_coords)
            
            subgraph = G.subgraph(nodes)
            stats['internal_edges'] = subgraph.number_of_edges()
            internal_flow = sum(G[u][v]['weight'] for u, v in subgraph.edges() if G.has_edge(u, v))
            stats['internal_flow'] = internal_flow
            
            external_edges = 0
            external_flow = 0
            for node in nodes:
                for neighbor in G.successors(node):
                    if partition.get(neighbor, -1) != comm_id:
                        external_edges += 1
                        external_flow += G[node][neighbor]['weight']
            
            stats['external_edges'] = external_edges
            stats['external_flow'] = external_flow
            total_flow = internal_flow + external_flow
            stats['flow_retention'] = internal_flow / total_flow if total_flow > 0 else 0
            
            community_stats.append(stats)
        
        return pd.DataFrame(community_stats).sort_values('size', ascending=False).reset_index(drop=True)
    
    @staticmethod
    def compute_temporal_stability(partition1: Dict, partition2: Dict) -> float:
        common_nodes = set(partition1.keys()) & set(partition2.keys())
        if len(common_nodes) == 0:
            return 0.0
        nodes_list = sorted(common_nodes)
        labels1 = [partition1[node] for node in nodes_list]
        labels2 = [partition2[node] for node in nodes_list]
        return normalized_mutual_info_score(labels1, labels2)
    
    @staticmethod
    def save_partition(partition: Dict, filename: str):
        with open(filename, 'wb') as f:
            pickle.dump(partition, f)
    
    @staticmethod
    def load_partition(filename: str) -> Dict:
        with open(filename, 'rb') as f:
            return pickle.load(f)

def analyze_temporal_stability_series(partitions: Dict[str, Dict]) -> pd.DataFrame:
    names = list(partitions.keys())
    nmi_matrix = np.zeros((len(names), len(names)))
    
    for i, name1 in enumerate(names):
        for j, name2 in enumerate(names):
            if i == j:
                nmi_matrix[i, j] = 1.0
            else:
                nmi_matrix[i, j] = CommunityAnalyzer.compute_temporal_stability(
                    partitions[name1], partitions[name2])
    
    return pd.DataFrame(nmi_matrix, index=names, columns=names)

