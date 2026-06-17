"""
Small-World Network Analysis
Mathematically prove the urban mobility network exhibits small-world properties
"""

import pickle
import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

def compute_small_world_metrics(G, n_random_graphs=10, sample_size=1000):
    """
    Compute small-world metrics for a network
    
    Args:
        G: NetworkX graph
        n_random_graphs: Number of random graphs to average over
        sample_size: Number of nodes to sample for path length calculation (for speed)
    
    Returns:
        Dictionary with all small-world metrics
    """
    
    print(f"\nAnalyzing network with {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    
    # Convert to undirected for analysis
    G_undirected = G.to_undirected() if G.is_directed() else G
    
    # Get largest connected component (required for path length)
    print("\nFinding largest connected component...")
    largest_cc = max(nx.connected_components(G_undirected), key=len)
    G_lcc = G_undirected.subgraph(largest_cc).copy()
    print(f"Largest component: {len(largest_cc):,} nodes ({len(largest_cc)/G.number_of_nodes()*100:.1f}%)")
    
    metrics = {
        'num_nodes': G.number_of_nodes(),
        'num_edges': G.number_of_edges(),
        'lcc_size': len(largest_cc),
        'lcc_fraction': len(largest_cc) / G.number_of_nodes()
    }
    
    # =====================================================================
    # METRIC 1: Clustering Coefficient (C)
    # =====================================================================
    
    print("\n[1/3] Computing clustering coefficient...")
    C_actual = nx.average_clustering(G_lcc, weight=None)
    metrics['clustering_actual'] = C_actual
    print(f"  Actual clustering coefficient: C = {C_actual:.6f}")
    
    # =====================================================================
    # METRIC 2: Average Path Length (L)
    # =====================================================================
    
    print("\n[2/3] Computing average path length...")
    
    # Sample nodes for efficiency (exact calculation is O(N^3), very slow)
    if len(largest_cc) > sample_size:
        print(f"  Sampling {sample_size} nodes for path length estimation...")
        sampled_nodes = np.random.choice(list(largest_cc), size=sample_size, replace=False)
        G_sample = G_lcc.subgraph(sampled_nodes)
        
        # Compute average shortest path length
        path_lengths = []
        for node in tqdm(sampled_nodes, desc="  Computing paths"):
            lengths = nx.single_source_shortest_path_length(G_sample, node)
            path_lengths.extend(lengths.values())
        
        L_actual = np.mean([l for l in path_lengths if l > 0])
    else:
        print("  Computing exact average path length...")
        L_actual = nx.average_shortest_path_length(G_lcc)
    
    metrics['path_length_actual'] = L_actual
    print(f"  Actual average path length: L = {L_actual:.4f}")
    
    # =====================================================================
    # METRIC 3: Random Graph Comparison
    # =====================================================================
    
    print(f"\n[3/3] Generating {n_random_graphs} random graphs for comparison...")
    
    n = G_lcc.number_of_nodes()
    m = G_lcc.number_of_edges()
    p = m / (n * (n - 1) / 2)  # Edge probability for Erdős–Rényi model
    
    print(f"  Random graph parameters: n={n:,}, m={m:,}, p={p:.6f}")
    
    C_random_list = []
    L_random_list = []
    
    for i in range(n_random_graphs):
        print(f"  Generating random graph {i+1}/{n_random_graphs}...", end='\r')
        
        # Create Erdős–Rényi random graph with same n, p
        G_random = nx.erdos_renyi_graph(n, p)
        
        # Get largest component (random graphs might not be fully connected)
        largest_cc_random = max(nx.connected_components(G_random), key=len)
        G_random_lcc = G_random.subgraph(largest_cc_random)
        
        # Clustering coefficient
        C_random = nx.average_clustering(G_random_lcc)
        C_random_list.append(C_random)
        
        # Average path length (on sample for speed)
        if len(largest_cc_random) > 500:
            sample_nodes_random = np.random.choice(list(largest_cc_random), 
                                                   size=min(500, len(largest_cc_random)), 
                                                   replace=False)
            G_random_sample = G_random_lcc.subgraph(sample_nodes_random)
            
            path_lengths_random = []
            for node in sample_nodes_random:
                lengths = nx.single_source_shortest_path_length(G_random_sample, node)
                path_lengths_random.extend(lengths.values())
            L_random = np.mean([l for l in path_lengths_random if l > 0])
        else:
            L_random = nx.average_shortest_path_length(G_random_lcc)
        
        L_random_list.append(L_random)
    
    print()  # New line after progress
    
    C_random = np.mean(C_random_list)
    L_random = np.mean(L_random_list)
    
    metrics['clustering_random'] = C_random
    metrics['path_length_random'] = L_random
    
    print(f"\n  Random graph clustering: C_rand = {C_random:.6f}")
    print(f"  Random graph path length: L_rand = {L_random:.4f}")
    
    # =====================================================================
    # METRIC 4: Small-World Coefficient (σ)
    # =====================================================================
    
    gamma = C_actual / C_random  # Clustering ratio
    lambda_ratio = L_actual / L_random  # Path length ratio
    sigma = gamma / lambda_ratio  # Small-world coefficient
    
    metrics['gamma'] = gamma
    metrics['lambda'] = lambda_ratio
    metrics['sigma'] = sigma
    
    print("\n" + "=" * 70)
    print("SMALL-WORLD ANALYSIS RESULTS")
    print("=" * 70)
    print(f"\nClustering Ratio (γ):        γ = C/C_rand = {C_actual:.6f}/{C_random:.6f} = {gamma:.2f}")
    print(f"Path Length Ratio (λ):       λ = L/L_rand = {L_actual:.4f}/{L_random:.4f} = {lambda_ratio:.2f}")
    print(f"\nSmall-World Coefficient:     σ = γ/λ = {sigma:.2f}")
    print()
    
    if sigma > 1:
        print("✓ CONCLUSION: This network exhibits SMALL-WORLD properties!")
        print(f"  - Clustering is {gamma:.1f}× higher than random")
        print(f"  - Path length is only {lambda_ratio:.2f}× that of random")
        if sigma > 3:
            print(f"  - σ = {sigma:.2f} >> 1 indicates STRONG small-world structure")
    else:
        print("✗ This network does NOT exhibit small-world properties")
        print(f"  - σ = {sigma:.2f} < 1")
    
    print("=" * 70)
    
    return metrics


def analyze_all_networks(network_dir='results'):
    """Analyze small-world properties for all temporal networks"""
    
    print("\n" + "+" * 70)
    print("SMALL-WORLD ANALYSIS FOR ALL TEMPORAL NETWORKS")
    print("+" * 70)
    
    network_types = ['full', 'weekday', 'weekend', 'morning', 'midday', 'evening', 'night']
    all_metrics = {}
    
    for net_type in network_types:
        filepath = f'{network_dir}/network_{net_type}.pkl'
        
        try:
            print(f"\n{'='*70}")
            print(f"ANALYZING: {net_type.upper()} NETWORK")
            print(f"{'='*70}")
            
            with open(filepath, 'rb') as f:
                G = pickle.load(f)
            
            metrics = compute_small_world_metrics(G, n_random_graphs=5, sample_size=1000)
            all_metrics[net_type] = metrics
            
        except FileNotFoundError:
            print(f"✗ Network file not found: {filepath}")
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(all_metrics).T
    
    print("\n" + "=" * 70)
    print("SUMMARY: SMALL-WORLD METRICS ACROSS TIME PERIODS")
    print("=" * 70)
    print()
    print(summary_df[['num_nodes', 'num_edges', 'clustering_actual', 
                      'path_length_actual', 'gamma', 'lambda', 'sigma']].to_string())
    
    # Save results
    summary_df.to_csv('results/small_world_metrics.csv')
    print(f"\n✓ Saved to results/small_world_metrics.csv")
    
    return summary_df


def visualize_small_world_comparison(metrics_df):
    """Create visualization comparing small-world metrics"""
    
    print("\nCreating visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    networks = metrics_df.index.tolist()
    
    # Plot 1: Clustering Coefficient Comparison
    x = np.arange(len(networks))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, metrics_df['clustering_actual'], width, 
                   label='Actual', color='steelblue', alpha=0.8)
    axes[0, 0].bar(x + width/2, metrics_df['clustering_random'], width,
                   label='Random', color='coral', alpha=0.8)
    axes[0, 0].set_xlabel('Network', fontweight='bold')
    axes[0, 0].set_ylabel('Clustering Coefficient', fontweight='bold')
    axes[0, 0].set_title('Clustering Coefficient: Actual vs Random', fontweight='bold')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(networks, rotation=45, ha='right')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Average Path Length Comparison
    axes[0, 1].bar(x - width/2, metrics_df['path_length_actual'], width,
                   label='Actual', color='forestgreen', alpha=0.8)
    axes[0, 1].bar(x + width/2, metrics_df['path_length_random'], width,
                   label='Random', color='purple', alpha=0.8)
    axes[0, 1].set_xlabel('Network', fontweight='bold')
    axes[0, 1].set_ylabel('Average Path Length', fontweight='bold')
    axes[0, 1].set_title('Average Path Length: Actual vs Random', fontweight='bold')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(networks, rotation=45, ha='right')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Small-World Coefficient (σ)
    colors = ['green' if s > 1 else 'red' for s in metrics_df['sigma']]
    axes[1, 0].bar(x, metrics_df['sigma'], color=colors, alpha=0.7, edgecolor='black')
    axes[1, 0].axhline(y=1, color='red', linestyle='--', linewidth=2, label='Threshold (σ=1)')
    axes[1, 0].set_xlabel('Network', fontweight='bold')
    axes[1, 0].set_ylabel('Small-World Coefficient (σ)', fontweight='bold')
    axes[1, 0].set_title('Small-World Test: σ = (C/C_rand) / (L/L_rand)', fontweight='bold')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(networks, rotation=45, ha='right')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Gamma vs Lambda scatter
    axes[1, 1].scatter(metrics_df['lambda'], metrics_df['gamma'], 
                      s=200, c=colors, alpha=0.7, edgecolors='black', linewidth=2)
    
    # Add network labels
    for i, net in enumerate(networks):
        axes[1, 1].annotate(net, 
                           (metrics_df.loc[net, 'lambda'], metrics_df.loc[net, 'gamma']),
                           fontsize=9, ha='center', va='bottom')
    
    # Add diagonal line (σ = 1)
    max_val = max(metrics_df['lambda'].max(), metrics_df['gamma'].max()) * 1.1
    axes[1, 1].plot([0, max_val], [0, max_val], 'r--', linewidth=2, 
                   label='σ = 1 (boundary)', alpha=0.7)
    
    axes[1, 1].set_xlabel('Path Length Ratio (λ = L/L_rand)', fontweight='bold')
    axes[1, 1].set_ylabel('Clustering Ratio (γ = C/C_rand)', fontweight='bold')
    axes[1, 1].set_title('Small-World Space: Points above line are small-world', fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/small_world_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Saved visualization to results/small_world_analysis.png")
    
    plt.show()


if __name__ == '__main__':
    """
    Run complete small-world analysis
    """
    
    print("\n" + "+" * 70)
    print("SMALL-WORLD NETWORK ANALYSIS")
    print("+" * 70)
    print("\nThis script will:")
    print("  1. Compute clustering coefficients (C)")
    print("  2. Compute average path lengths (L)")
    print("  3. Generate random graphs for comparison")
    print("  4. Calculate small-world coefficient (σ)")
    print("  5. Create visualizations")
    print()
    
    # Analyze all networks
    metrics_df = analyze_all_networks()
    
    # Create visualizations
    visualize_small_world_comparison(metrics_df)
    
    print("\n" + "+" * 70)
    print("✓ SMALL-WORLD ANALYSIS COMPLETE!")
    print("+" * 70)
    print("\nGenerated files:")
    print("  - results/small_world_metrics.csv")
    print("  - results/small_world_analysis.png")
    print("\nUse these results to mathematically prove small-world properties!")

