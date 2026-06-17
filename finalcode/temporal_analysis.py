import pandas as pd
import numpy as np
import networkx as nx
from typing import Dict
from community_analysis import CommunityAnalyzer

class TemporalAnalyzer:
    @staticmethod
    def compare_network_metrics(networks: Dict[str, nx.DiGraph]) -> pd.DataFrame:
        results = []
        for name, G in networks.items():
            metrics = {
                'network': name,
                'num_nodes': G.number_of_nodes(),
                'num_edges': G.number_of_edges(),
                'density': nx.density(G),
            }
            
            in_degrees = [d for n, d in G.in_degree()]
            out_degrees = [d for n, d in G.out_degree()]
            metrics['avg_in_degree'] = np.mean(in_degrees) if in_degrees else 0
            metrics['avg_out_degree'] = np.mean(out_degrees) if out_degrees else 0
            
            weights = [G[u][v]['weight'] for u, v in G.edges()]
            metrics['total_flow'] = sum(weights)
            metrics['avg_edge_weight'] = np.mean(weights) if weights else 0
            
            G_undirected = G.to_undirected()
            if G_undirected.number_of_nodes() > 0:
                components = list(nx.connected_components(G_undirected))
                largest_cc = max(components, key=len)
                metrics['largest_component_size'] = len(largest_cc)
                metrics['num_components'] = len(components)
            
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    @staticmethod
    def weekday_weekend_comparison(weekday_network: nx.DiGraph, weekend_network: nx.DiGraph,
                                   weekday_partition: Dict, weekend_partition: Dict) -> Dict:
        comparison = {}
        
        weekday_flow = sum(weekday_network[u][v]['weight'] for u, v in weekday_network.edges())
        weekend_flow = sum(weekend_network[u][v]['weight'] for u, v in weekend_network.edges())
        
        comparison['weekday_total_flow'] = weekday_flow
        comparison['weekend_total_flow'] = weekend_flow
        comparison['flow_ratio_weekend_to_weekday'] = weekend_flow / weekday_flow if weekday_flow > 0 else 0
        comparison['weekday_num_edges'] = weekday_network.number_of_edges()
        comparison['weekend_num_edges'] = weekend_network.number_of_edges()
        comparison['weekday_num_communities'] = len(set(weekday_partition.values()))
        comparison['weekend_num_communities'] = len(set(weekend_partition.values()))
        
        nmi = CommunityAnalyzer.compute_temporal_stability(weekday_partition, weekend_partition)
        comparison['community_nmi'] = nmi
        
        return comparison
    
    @staticmethod
    def diurnal_pattern_analysis(time_networks: Dict[str, nx.DiGraph], time_partitions: Dict[str, Dict]) -> pd.DataFrame:
        return TemporalAnalyzer.compare_network_metrics(time_networks)

def run_complete_temporal_analysis(temporal_networks: Dict[str, nx.DiGraph],
                                   temporal_partitions: Dict[str, Dict]) -> Dict[str, pd.DataFrame]:
    results = {}
    analyzer = TemporalAnalyzer()
    
    if 'weekday' in temporal_networks and 'weekend' in temporal_networks:
        weekday_weekend_results = analyzer.weekday_weekend_comparison(
            temporal_networks['weekday'], temporal_networks['weekend'],
            temporal_partitions['weekday'], temporal_partitions['weekend'])
        results['weekday_weekend'] = pd.DataFrame([weekday_weekend_results])
        results['weekday_weekend'].to_csv('weekday_weekend_comparison.csv', index=False)
    
    time_periods = ['morning', 'midday', 'evening', 'night']
    time_networks = {k: temporal_networks[k] for k in time_periods if k in temporal_networks}
    time_partitions = {k: temporal_partitions[k] for k in time_periods if k in temporal_partitions}
    
    if len(time_networks) == len(time_periods):
        diurnal_results = analyzer.diurnal_pattern_analysis(time_networks, time_partitions)
        results['diurnal'] = diurnal_results
        diurnal_results.to_csv('diurnal_analysis.csv', index=False)
    
    return results

