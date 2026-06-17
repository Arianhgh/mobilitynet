import pandas as pd
import networkx as nx
import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional
import pickle

class MobilityNetworkBuilder:
    def __init__(self, filepath: str, compressed: bool = False):
        self.filepath = filepath
        self.compressed = compressed
        self.dtype_mapping = {
            'uid': 'uint32', 'd': 'uint8', 't': 'uint8',
            'x': 'uint16', 'y': 'uint16'
        }
    
    def create_network(self, chunk_size: int = 500_000, day_filter: Optional[List[int]] = None,
                      time_filter: Optional[List[int]] = None, min_weight: int = 1) -> nx.DiGraph:
        edge_counts = defaultdict(int)
        last_row_per_user = {}
        
        read_params = {'dtype': self.dtype_mapping, 'chunksize': chunk_size}
        if self.compressed:
            read_params['compression'] = 'gzip'
        
        reader = pd.read_csv(self.filepath, **read_params)
        
        for chunk in reader:
            if day_filter is not None:
                chunk = chunk[chunk['d'].isin(day_filter)]
            if time_filter is not None:
                chunk = chunk[chunk['t'].isin(time_filter)]
            if len(chunk) == 0:
                continue
            
            for uid in chunk['uid'].unique():
                user_data = chunk[chunk['uid'] == uid].sort_values(['d', 't'])
                
                if uid in last_row_per_user:
                    prev_row = last_row_per_user[uid]
                    first_row = user_data.iloc[0]
                    if (prev_row['x'] != first_row['x'] or prev_row['y'] != first_row['y']):
                        origin = (int(prev_row['x']), int(prev_row['y']))
                        dest = (int(first_row['x']), int(first_row['y']))
                        edge_counts[(origin, dest)] += 1
                
                user_data['prev_x'] = user_data['x'].shift(1)
                user_data['prev_y'] = user_data['y'].shift(1)
                
                trips = user_data[
                    (user_data['x'] != user_data['prev_x']) | 
                    (user_data['y'] != user_data['prev_y'])
                ].iloc[1:]
                
                for _, row in trips.iterrows():
                    origin = (int(row['prev_x']), int(row['prev_y']))
                    dest = (int(row['x']), int(row['y']))
                    edge_counts[(origin, dest)] += 1
                
                last_row_per_user[uid] = user_data.iloc[-1]
        
        edge_counts = {k: v for k, v in edge_counts.items() if v >= min_weight}
        
        G = nx.DiGraph()
        weighted_edges = [(origin, dest, {'weight': weight})
                         for (origin, dest), weight in edge_counts.items()]
        G.add_edges_from(weighted_edges)
        return G
    
    def create_temporal_networks(self, chunk_size: int = 500_000, min_weight: int = 1) -> Dict[str, nx.DiGraph]:
        networks = {}
        
        networks['full'] = self.create_network(chunk_size, min_weight=min_weight)
        
        try:
            from config import WEEKDAY_DAYS, WEEKEND_DAYS
            weekday_days = WEEKDAY_DAYS
            weekend_days = WEEKEND_DAYS
        except ImportError:
            weekday_days = [d for d in range(75) if (d + 6) % 7 not in [5, 6]]
            weekend_days = [d for d in range(75) if (d + 6) % 7 in [5, 6]]
        
        networks['weekday'] = self.create_network(chunk_size, day_filter=weekday_days, min_weight=min_weight)
        networks['weekend'] = self.create_network(chunk_size, day_filter=weekend_days, min_weight=min_weight)
        
        time_periods = {
            'morning': list(range(12, 20)),
            'midday': list(range(20, 32)),
            'evening': list(range(32, 40)),
            'night': list(range(0, 12)) + list(range(40, 48))
        }
        
        for period_name, time_slots in time_periods.items():
            networks[period_name] = self.create_network(chunk_size, time_filter=time_slots, min_weight=min_weight)
        
        return networks
    
    @staticmethod
    def compute_network_metrics(G: nx.DiGraph) -> Dict[str, float]:
        metrics = {}
        metrics['num_nodes'] = G.number_of_nodes()
        metrics['num_edges'] = G.number_of_edges()
        metrics['density'] = nx.density(G)
        
        in_degrees = [d for n, d in G.in_degree()]
        out_degrees = [d for n, d in G.out_degree()]
        metrics['avg_in_degree'] = np.mean(in_degrees) if in_degrees else 0
        metrics['avg_out_degree'] = np.mean(out_degrees) if out_degrees else 0
        
        weights = [G[u][v]['weight'] for u, v in G.edges()]
        metrics['total_flow'] = sum(weights)
        metrics['avg_edge_weight'] = np.mean(weights) if weights else 0
        
        G_undirected = G.to_undirected()
        if G_undirected.number_of_nodes() > 0:
            largest_cc = max(nx.connected_components(G_undirected), key=len)
            metrics['largest_component_size'] = len(largest_cc)
            subgraph = G_undirected.subgraph(largest_cc)
            metrics['avg_clustering'] = nx.average_clustering(subgraph, weight='weight')
        
        return metrics
    
    @staticmethod
    def save_network(G: nx.DiGraph, filename: str):
        with open(filename, 'wb') as f:
            pickle.dump(G, f)
    
    @staticmethod
    def load_network(filename: str) -> nx.DiGraph:
        with open(filename, 'rb') as f:
            return pickle.load(f)

