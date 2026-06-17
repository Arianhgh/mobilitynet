import os
import pickle
import pandas as pd
from datetime import datetime
from network_construction import MobilityNetworkBuilder
from community_analysis import CommunityAnalyzer, analyze_temporal_stability_series
from temporal_analysis import TemporalAnalyzer
from poi_integration import POIIntegrationAnalyzer
from visualizations import (plot_degree_distribution, plot_flow_distribution,
                           plot_community_size_distribution, plot_temporal_metrics_comparison,
                           create_comparative_community_grid, visualize_communities)

class UrbanMobilityAnalysisPipeline:
    def __init__(self, dataset_path: str, output_dir: str = 'results', poi_path: str = None):
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        self.poi_path = poi_path
        os.makedirs(output_dir, exist_ok=True)
        self.networks = {}
        self.partitions = {}
        self.metrics = {}
        self.poi_analyzer = POIIntegrationAnalyzer(poi_path) if poi_path else None
    
    def phase_1_network_construction(self, chunk_size: int = 500_000, min_weight: int = 2):
        builder = MobilityNetworkBuilder(self.dataset_path)
        self.networks = builder.create_temporal_networks(chunk_size=chunk_size, min_weight=min_weight)
        
        for name, G in self.networks.items():
            self.metrics[name] = builder.compute_network_metrics(G)
        
        for name, G in self.networks.items():
            filepath = os.path.join(self.output_dir, f'network_{name}.pkl')
            builder.save_network(G, filepath)
        
        metrics_df = pd.DataFrame(self.metrics).T
        metrics_df.to_csv(os.path.join(self.output_dir, 'network_metrics.csv'))
        
        return self.networks, self.metrics
    
    def phase_2_community_detection(self, visualize: bool = True):
        analyzer = CommunityAnalyzer()
        
        for name, G in self.networks.items():
            partition, modularity = analyzer.detect_communities(G)
            self.partitions[name] = partition
            
            community_df = analyzer.analyze_community_properties(G, partition)
            community_df.to_csv(os.path.join(self.output_dir, f'community_stats_{name}.csv'), index=False)
            
            partition_path = os.path.join(self.output_dir, f'partition_{name}.pkl')
            analyzer.save_partition(partition, partition_path)
            
            if visualize:
                viz_path = os.path.join(self.output_dir, f'communities_{name}.png')
                visualize_communities(partition, title=f'{name.title()} Communities', save_path=viz_path)
        
        time_periods = ['morning', 'midday', 'evening', 'night']
        time_partitions = {k: self.partitions[k] for k in time_periods if k in self.partitions}
        
        if len(time_partitions) == 4:
            nmi_df = analyze_temporal_stability_series(time_partitions)
            nmi_df.to_csv(os.path.join(self.output_dir, 'community_nmi_time_periods.csv'))
        
        if visualize and len(self.partitions) > 1:
            create_comparative_community_grid(
                self.partitions,
                save_path=os.path.join(self.output_dir, 'communities_comparison.png'))
        
        return self.partitions
    
    def phase_4_temporal_dynamics(self, visualize: bool = True):
        analyzer = TemporalAnalyzer()
        
        if 'weekday' in self.networks and 'weekend' in self.networks:
            comparison = analyzer.weekday_weekend_comparison(
                self.networks['weekday'], self.networks['weekend'],
                self.partitions['weekday'], self.partitions['weekend'])
            comparison_df = pd.DataFrame([comparison])
            comparison_df.to_csv(os.path.join(self.output_dir, 'weekday_weekend_comparison.csv'), index=False)
        
        time_periods = ['morning', 'midday', 'evening', 'night']
        time_networks = {k: self.networks[k] for k in time_periods if k in self.networks}
        time_partitions = {k: self.partitions[k] for k in time_periods if k in self.partitions}
        
        if len(time_networks) == 4:
            diurnal_df = analyzer.diurnal_pattern_analysis(time_networks, time_partitions)
            diurnal_df.to_csv(os.path.join(self.output_dir, 'diurnal_patterns.csv'), index=False)
        
        metrics_df = pd.DataFrame(self.metrics).T
        metrics_df.to_csv(os.path.join(self.output_dir, 'all_network_metrics.csv'))
        
        if visualize:
            plot_temporal_metrics_comparison(
                metrics_df.reset_index().rename(columns={'index': 'network'}),
                save_path=os.path.join(self.output_dir, 'temporal_metrics.png'))
        
        return True
    
    def analyze_poi_integration(self):
        if not self.poi_analyzer:
            return
        
        if 'full' in self.networks:
            node_poi_df = self.poi_analyzer.analyze_node_poi_distribution(self.networks['full'])
            node_poi_df.to_csv(os.path.join(self.output_dir, 'node_poi_analysis.csv'), index=False)
            
            self.poi_analyzer.visualize_node_poi_vs_centrality(
                self.networks['full'],
                save_path=os.path.join(self.output_dir, 'poi_vs_centrality.png'))
        
        if 'full' in self.partitions:
            comm_poi_df = self.poi_analyzer.characterize_communities_by_poi(self.partitions['full'])
            comm_poi_df.to_csv(os.path.join(self.output_dir, 'community_poi_profiles.csv'), index=False)
        
        if len(self.networks) > 1 and len(self.partitions) > 1:
            temporal_poi_df = self.poi_analyzer.compare_temporal_networks_poi(self.networks, self.partitions)
            temporal_poi_df.to_csv(os.path.join(self.output_dir, 'temporal_poi_analysis.csv'), index=False)
    
    def create_visualizations(self):
        if 'full' in self.networks:
            G = self.networks['full']
            plot_degree_distribution(G, save_path=os.path.join(self.output_dir, 'degree_distribution.png'))
            plot_flow_distribution(G, save_path=os.path.join(self.output_dir, 'flow_distribution.png'))
        
        if 'full' in self.partitions:
            plot_community_size_distribution(
                self.partitions['full'],
                save_path=os.path.join(self.output_dir, 'community_size_dist.png'))
    
    def generate_summary_report(self):
        report_lines = []
        report_lines.append("URBAN MOBILITY ANALYSIS - SUMMARY REPORT")
        report_lines.append(f"Dataset: {self.dataset_path}")
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        for name, G in self.networks.items():
            report_lines.append(f"{name}: Nodes={G.number_of_nodes()}, Edges={G.number_of_edges()}")
        
        report_lines.append("")
        for name, partition in self.partitions.items():
            num_communities = len(set(partition.values()))
            report_lines.append(f"{name}: {num_communities} communities")
        
        report_text = "\n".join(report_lines)
        report_path = os.path.join(self.output_dir, 'SUMMARY_REPORT.txt')
        with open(report_path, 'w') as f:
            f.write(report_text)
    
    def run_complete_analysis(self, visualize: bool = True):
        self.phase_1_network_construction()
        self.phase_2_community_detection(visualize=visualize)
        self.phase_4_temporal_dynamics(visualize=visualize)
        if self.poi_analyzer:
            self.analyze_poi_integration()
        if visualize:
            self.create_visualizations()
        self.generate_summary_report()

if __name__ == '__main__':
    DATASET_PATH = 'yjmob100k-d1.csv'
    POI_PATH = 'cell_POIcat.csv'
    OUTPUT_DIR = 'results'
    
    pipeline = UrbanMobilityAnalysisPipeline(
        dataset_path=DATASET_PATH,
        output_dir=OUTPUT_DIR,
        poi_path=POI_PATH
    )
    pipeline.run_complete_analysis(visualize=True)

