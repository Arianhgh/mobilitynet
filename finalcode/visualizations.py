import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from typing import Dict, List, Tuple, Optional

def plot_degree_distribution(G: nx.DiGraph, title: str = "Degree Distribution", save_path: Optional[str] = None):
    in_degrees = [d for n, d in G.in_degree()]
    out_degrees = [d for n, d in G.out_degree()]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(in_degrees, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('In-Degree')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('In-Degree Distribution')
    axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(out_degrees, bins=50, edgecolor='black', alpha=0.7, color='orange')
    axes[1].set_xlabel('Out-Degree')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Out-Degree Distribution')
    axes[1].set_yscale('log')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_flow_distribution(G: nx.DiGraph, title: str = "Flow Distribution", save_path: Optional[str] = None):
    weights = [G[u][v]['weight'] for u, v in G.edges()]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(weights, bins=50, edgecolor='black', alpha=0.7, color='green')
    axes[0].set_xlabel('Flow (trips)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Flow Distribution (Linear)')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(weights, bins=50, edgecolor='black', alpha=0.7, color='green')
    axes[1].set_xlabel('Flow (trips)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Flow Distribution (Log-Log)')
    axes[1].set_xscale('log')
    axes[1].set_yscale('log')
    axes[1].grid(True, alpha=0.3, which='both')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_community_size_distribution(partition: Dict, title: str = "Community Size Distribution", save_path: Optional[str] = None):
    community_sizes = {}
    for node, comm_id in partition.items():
        community_sizes[comm_id] = community_sizes.get(comm_id, 0) + 1
    sizes = list(community_sizes.values())
    
    plt.figure(figsize=(10, 6))
    plt.hist(sizes, bins=30, edgecolor='black', alpha=0.7, color='purple')
    plt.xlabel('Community Size')
    plt.ylabel('Frequency')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    stats_text = f"Total: {len(sizes)}\nMean: {np.mean(sizes):.1f}\nMedian: {np.median(sizes):.1f}\nLargest: {max(sizes)}"
    plt.text(0.7, 0.95, stats_text, transform=plt.gca().transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_temporal_metrics_comparison(metrics_df: pd.DataFrame, metrics_to_plot: List[str] = ['total_flow', 'num_edges', 'density'],
                                     save_path: Optional[str] = None):
    n_metrics = len(metrics_to_plot)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]
    
    for ax, metric in zip(axes, metrics_to_plot):
        if metric in metrics_df.columns:
            values = metrics_df[metric].values
            labels = metrics_df['network'].values if 'network' in metrics_df.columns else metrics_df.index
            
            bars = ax.bar(range(len(values)), values, edgecolor='black', alpha=0.7)
            ax.set_xticks(range(len(values)))
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.set_ylabel(metric.replace('_', ' ').title())
            ax.set_title(metric.replace('_', ' ').title())
            ax.grid(True, alpha=0.3, axis='y')
            
            colors = plt.cm.viridis(np.linspace(0, 1, len(bars)))
            for bar, color in zip(bars, colors):
                bar.set_color(color)
    
    plt.suptitle('Temporal Metrics', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def create_comparative_community_grid(partitions: Dict[str, Dict], grid_size: int = 200, save_path: Optional[str] = None):
    n = len(partitions)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = axes.flatten() if n > 1 else [axes]
    
    for idx, (name, partition) in enumerate(partitions.items()):
        ax = axes[idx]
        num_communities = len(set(partition.values()))
        community_map = np.full((grid_size, grid_size), -1.0)
        
        for node, comm_id in partition.items():
            x, y = node
            if 1 <= x <= grid_size and 1 <= y <= grid_size:
                community_map[y - 1, x - 1] = comm_id
        
        cmap = plt.cm.get_cmap('tab20', num_communities)
        im = ax.imshow(community_map, cmap=cmap, interpolation='nearest', origin='lower')
        ax.set_title(f'{name}\n({num_communities} communities)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
    
    for idx in range(n, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Community Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def visualize_communities(partition: Dict[Tuple[int, int], int], title: str = "Communities",
                         grid_size: int = 200, save_path: Optional[str] = None):
    num_communities = len(set(partition.values()))
    community_map = np.full((grid_size, grid_size), -1.0)
    
    for node, comm_id in partition.items():
        x, y = node
        if 1 <= x <= grid_size and 1 <= y <= grid_size:
            community_map[y - 1, x - 1] = comm_id
    
    plt.figure(figsize=(12, 10))
    cmap = plt.cm.get_cmap('tab20', num_communities)
    im = plt.imshow(community_map, cmap=cmap, interpolation='nearest', origin='lower')
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.colorbar(im, ticks=np.linspace(0, num_communities-1, min(20, num_communities)), label='Community ID')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

