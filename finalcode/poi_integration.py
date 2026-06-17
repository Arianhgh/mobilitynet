import pandas as pd
import numpy as np
import pickle
import networkx as nx
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple

class POIIntegrationAnalyzer:
    def __init__(self, poi_filepath: str = 'cell_POIcat.csv'):
        self.poi_df = pd.read_csv(poi_filepath)
        self.cell_poi_profiles = self._create_cell_poi_profiles()
    
    def _create_cell_poi_profiles(self) -> Dict[Tuple[int, int], Dict[int, int]]:
        profiles = defaultdict(dict)
        for _, row in self.poi_df.iterrows():
            cell = (int(row['x']), int(row['y']))
            poi_cat = int(row['POIcategory'])
            count = int(row['POI_count'])
            profiles[cell][poi_cat] = count
        return dict(profiles)
    
    def get_cell_poi_vector(self, cell: Tuple[int, int], n_categories: int = 85) -> np.ndarray:
        vector = np.zeros(n_categories)
        if cell in self.cell_poi_profiles:
            for poi_cat, count in self.cell_poi_profiles[cell].items():
                if 1 <= poi_cat <= n_categories:
                    vector[poi_cat - 1] = count
        return vector
    
    def get_total_pois_in_cell(self, cell: Tuple[int, int]) -> int:
        if cell not in self.cell_poi_profiles:
            return 0
        return sum(self.cell_poi_profiles[cell].values())
    
    def analyze_node_poi_distribution(self, G: nx.DiGraph) -> pd.DataFrame:
        node_data = []
        for node in G.nodes():
            total_pois = self.get_total_pois_in_cell(node)
            poi_profile = self.cell_poi_profiles.get(node, {})
            n_poi_types = len(poi_profile)
            
            node_data.append({
                'node': node,
                'x': node[0],
                'y': node[1],
                'degree': G.degree(node),
                'in_degree': G.in_degree(node),
                'out_degree': G.out_degree(node),
                'total_pois': total_pois,
                'poi_diversity': n_poi_types,
                'has_pois': total_pois > 0
            })
        return pd.DataFrame(node_data)
    
    def characterize_communities_by_poi(self, partition: Dict[Tuple[int, int], int],
                                       top_n_categories: int = 10) -> pd.DataFrame:
        community_poi_data = []
        communities = defaultdict(list)
        for node, comm_id in partition.items():
            communities[comm_id].append(node)
        
        for comm_id, nodes in communities.items():
            poi_counter = Counter()
            total_nodes = len(nodes)
            nodes_with_pois = 0
            
            for node in nodes:
                if node in self.cell_poi_profiles:
                    nodes_with_pois += 1
                    for poi_cat, count in self.cell_poi_profiles[node].items():
                        poi_counter[poi_cat] += count
            
            total_pois = sum(poi_counter.values())
            poi_diversity = len(poi_counter)
            top_pois = poi_counter.most_common(top_n_categories)
            
            community_poi_data.append({
                'community_id': comm_id,
                'num_nodes': total_nodes,
                'nodes_with_pois': nodes_with_pois,
                'pct_nodes_with_pois': nodes_with_pois / total_nodes * 100,
                'total_pois': total_pois,
                'poi_diversity': poi_diversity,
                'avg_pois_per_node': total_pois / total_nodes,
                'top_poi_categories': [cat for cat, _ in top_pois],
                'top_poi_counts': [cnt for _, cnt in top_pois]
            })
        
        return pd.DataFrame(community_poi_data).sort_values('total_pois', ascending=False)
    
    def compare_temporal_networks_poi(self, networks: Dict[str, nx.DiGraph],
                                     partition_dict: Dict[str, Dict]) -> pd.DataFrame:
        temporal_data = []
        for net_name, G in networks.items():
            partition = partition_dict.get(net_name)
            total_nodes = G.number_of_nodes()
            nodes_with_pois = sum(1 for node in G.nodes() if self.get_total_pois_in_cell(node) > 0)
            
            if partition:
                comm_poi_df = self.characterize_communities_by_poi(partition, top_n_categories=5)
                avg_comm_poi_diversity = comm_poi_df['poi_diversity'].mean()
                num_communities = len(comm_poi_df)
            else:
                avg_comm_poi_diversity = 0
                num_communities = 0
            
            total_pois_accessed = sum(self.get_total_pois_in_cell(node) for node in G.nodes())
            
            temporal_data.append({
                'network': net_name,
                'num_nodes': total_nodes,
                'nodes_with_pois': nodes_with_pois,
                'pct_nodes_with_pois': nodes_with_pois / total_nodes * 100,
                'total_pois_accessed': total_pois_accessed,
                'avg_pois_per_node': total_pois_accessed / total_nodes,
                'num_communities': num_communities,
                'avg_community_poi_diversity': avg_comm_poi_diversity
            })
        
        return pd.DataFrame(temporal_data)
    
    def visualize_node_poi_vs_centrality(self, G: nx.DiGraph, save_path: str = None):
        node_poi_df = self.analyze_node_poi_distribution(G)
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        nodes_with_pois = node_poi_df[node_poi_df['total_pois'] > 0]
        
        axes[0, 0].scatter(nodes_with_pois['degree'], nodes_with_pois['total_pois'], alpha=0.5, s=20, c='steelblue')
        axes[0, 0].set_xlabel('Node Degree')
        axes[0, 0].set_ylabel('Total POIs')
        axes[0, 0].set_title(f'Degree vs POI (corr={nodes_with_pois["degree"].corr(nodes_with_pois["total_pois"]):.3f})')
        axes[0, 0].set_xscale('log')
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].scatter(nodes_with_pois['in_degree'], nodes_with_pois['total_pois'], alpha=0.5, s=20, c='coral')
        axes[0, 1].set_xlabel('In-Degree')
        axes[0, 1].set_ylabel('Total POIs')
        axes[0, 1].set_title(f'In-Degree vs POI (corr={nodes_with_pois["in_degree"].corr(nodes_with_pois["total_pois"]):.3f})')
        axes[0, 1].set_xscale('log')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].hist(nodes_with_pois['poi_diversity'], bins=30, color='forestgreen', alpha=0.7, edgecolor='black')
        axes[1, 0].set_xlabel('POI Diversity')
        axes[1, 0].set_ylabel('Number of Nodes')
        axes[1, 0].set_title('POI Diversity Distribution')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        axes[1, 1].hist(nodes_with_pois['total_pois'], bins=50, color='purple', alpha=0.7, edgecolor='black')
        axes[1, 1].set_xlabel('Total POIs')
        axes[1, 1].set_ylabel('Number of Nodes')
        axes[1, 1].set_title('POI Count Distribution')
        axes[1, 1].set_xscale('log')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

