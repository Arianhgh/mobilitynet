"""
Visualize Power Law Relationship: Linear vs Log-Log Comparison
Creates side-by-side plots to demonstrate log-log linearity in POI-Centrality relationship
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 11

def create_power_law_comparison():
    """Create side-by-side comparison of linear vs log-log scales"""
    
    print("Loading POI analysis data...")
    # Load the node POI analysis data
    node_poi_df = pd.read_csv('results/node_poi_analysis.csv')
    
    # Filter to nodes with POIs
    nodes_with_pois = node_poi_df[node_poi_df['total_pois'] > 0].copy()
    
    print(f"Analyzing {len(nodes_with_pois):,} nodes with POIs...")
    
    # Calculate power law fit in log space
    log_degree = np.log10(nodes_with_pois['degree'])
    log_pois = np.log10(nodes_with_pois['total_pois'])
    
    # Linear regression in log space
    slope, intercept = np.polyfit(log_degree, log_pois, 1)
    
    print(f"Power law fit: POI ∝ Degree^{slope:.3f}")
    print(f"Correlation: r = {nodes_with_pois['degree'].corr(nodes_with_pois['total_pois']):.3f}")
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # ========================================
    # LEFT PLOT: Linear Scale (Curved)
    # ========================================
    
    ax1.scatter(nodes_with_pois['degree'], 
                nodes_with_pois['total_pois'],
                alpha=0.4, s=15, c='steelblue', edgecolors='none')
    
    ax1.set_xlabel('Node Degree', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Total POIs', fontsize=13, fontweight='bold')
    ax1.set_title('Linear Scale: Exponential Relationship\n(Difficult to interpret)', 
                  fontsize=14, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Add annotation
    ax1.text(0.98, 0.97, 
             'Data clusters in\nbottom-left corner\n(hard to see pattern)',
             transform=ax1.transAxes,
             fontsize=11,
             verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    # ========================================
    # RIGHT PLOT: Log-Log Scale (Linear)
    # ========================================
    
    ax2.scatter(nodes_with_pois['degree'], 
                nodes_with_pois['total_pois'],
                alpha=0.4, s=15, c='coral', edgecolors='none',
                label='Observed data')
    
    # Add fitted power law line
    x_fit = np.logspace(0, 4, 100)
    y_fit = (10 ** intercept) * (x_fit ** slope)
    
    ax2.plot(x_fit, y_fit, 'r-', linewidth=3, 
             label=f'Power law fit: y ∝ x$^{{{slope:.2f}}}$',
             alpha=0.8)
    
    ax2.set_xlabel('Node Degree (log scale)', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Total POIs (log scale)', fontsize=13, fontweight='bold')
    ax2.set_title('Log-Log Scale: Linear Relationship\n(Clear power law)', 
                  fontsize=14, fontweight='bold', pad=15)
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3, linestyle='--', which='both')
    ax2.legend(loc='lower right', fontsize=11, framealpha=0.9)
    
    # Add annotation
    ax2.text(0.02, 0.97, 
             f'Correlation: r = {nodes_with_pois["degree"].corr(nodes_with_pois["total_pois"]):.3f}\n' +
             f'Slope: {slope:.3f}\n' +
             'Straight line = Power law',
             transform=ax2.transAxes,
             fontsize=11,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    plt.tight_layout()
    
    # Save figure
    output_path = 'results/power_law_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved to {output_path}")
    
    plt.show()


def create_enhanced_poi_plot():
    """Create POI plot with power law comparison on top and distributions on bottom"""
    
    print("\nCreating enhanced POI vs Centrality plot...")
    
    # Load data
    node_poi_df = pd.read_csv('results/node_poi_analysis.csv')
    nodes_with_pois = node_poi_df[node_poi_df['total_pois'] > 0].copy()
    
    # Filter out zeros for degree calculations
    valid_degree = nodes_with_pois[(nodes_with_pois['degree'] > 0)].copy()
    
    # Calculate power law fit
    log_degree = np.log10(valid_degree['degree'])
    log_pois = np.log10(valid_degree['total_pois'])
    slope_degree, intercept_degree = np.polyfit(log_degree, log_pois, 1)
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # ========================================
    # TOP-LEFT: Linear Scale (Curved)
    # ========================================
    
    axes[0, 0].scatter(valid_degree['degree'], 
                       valid_degree['total_pois'],
                       alpha=0.4, s=15, c='steelblue', edgecolors='none')
    
    axes[0, 0].set_xlabel('Node Degree', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Total POIs', fontsize=12, fontweight='bold')
    axes[0, 0].set_title('Linear Scale: Exponential Relationship\n(Data clusters in corner)', 
                         fontsize=13, fontweight='bold', pad=10)
    axes[0, 0].grid(True, alpha=0.3, linestyle='--')
    
    # Add annotation
    axes[0, 0].text(0.98, 0.97, 
                    'Hard to interpret:\nMost data in bottom-left',
                    transform=axes[0, 0].transAxes,
                    fontsize=10,
                    verticalalignment='top',
                    horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    # ========================================
    # TOP-RIGHT: Log-Log Scale (Linear) with fitted line
    # ========================================
    
    axes[0, 1].scatter(valid_degree['degree'], 
                       valid_degree['total_pois'],
                       alpha=0.4, s=15, c='coral', edgecolors='none',
                       label='Observed data')
    
    # Add fitted power law line
    x_fit = np.logspace(0, 4, 100)
    y_fit_degree = (10 ** intercept_degree) * (x_fit ** slope_degree)
    axes[0, 1].plot(x_fit, y_fit_degree, 'r-', linewidth=3, 
                    label=f'Power law fit: y ∝ x$^{{{slope_degree:.2f}}}$',
                    alpha=0.8)
    
    axes[0, 1].set_xlabel('Node Degree (log scale)', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Total POIs (log scale)', fontsize=12, fontweight='bold')
    axes[0, 1].set_title('Log-Log Scale: Linear Relationship\n(Clear power law)', 
                         fontsize=13, fontweight='bold', pad=10)
    axes[0, 1].set_xscale('log')
    axes[0, 1].set_yscale('log')
    axes[0, 1].grid(True, alpha=0.3, linestyle='--', which='both')
    axes[0, 1].legend(loc='lower right', fontsize=10, framealpha=0.9)
    
    # Add annotation
    axes[0, 1].text(0.02, 0.97, 
                    f'Correlation: r = {valid_degree["degree"].corr(valid_degree["total_pois"]):.3f}\n' +
                    f'Exponent: {slope_degree:.3f}\n' +
                    'Straight line = Power law',
                    transform=axes[0, 1].transAxes,
                    fontsize=10,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    # ========================================
    # BOTTOM-LEFT: POI Diversity Distribution
    # ========================================
    
    axes[1, 0].hist(nodes_with_pois['poi_diversity'], bins=30, 
                    color='forestgreen', alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('POI Diversity (# of POI types)', fontsize=11)
    axes[1, 0].set_ylabel('Number of Nodes', fontsize=11)
    axes[1, 0].set_title('Distribution of POI Diversity', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # ========================================
    # BOTTOM-RIGHT: Total POIs Distribution
    # ========================================
    
    axes[1, 1].hist(nodes_with_pois['total_pois'], bins=50,
                    color='purple', alpha=0.7, edgecolor='black')
    axes[1, 1].set_xlabel('Total POIs', fontsize=11)
    axes[1, 1].set_ylabel('Number of Nodes', fontsize=11)
    axes[1, 1].set_title('Distribution of POI Count', fontweight='bold')
    axes[1, 1].set_xscale('log')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # Save figure
    output_path = 'results/poi_vs_centrality_enhanced.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {output_path}")
    
    plt.show()


def print_statistics():
    """Print detailed statistics about the power law relationship"""
    
    print("\n" + "=" * 70)
    print("POWER LAW ANALYSIS STATISTICS")
    print("=" * 70)
    
    node_poi_df = pd.read_csv('results/node_poi_analysis.csv')
    nodes_with_pois = node_poi_df[node_poi_df['total_pois'] > 0].copy()
    
    # Calculate power law parameters
    log_degree = np.log10(nodes_with_pois['degree'])
    log_pois = np.log10(nodes_with_pois['total_pois'])
    slope, intercept = np.polyfit(log_degree, log_pois, 1)
    
    print(f"\nTotal nodes in network: {len(node_poi_df):,}")
    print(f"Nodes with POIs: {len(nodes_with_pois):,} ({len(nodes_with_pois)/len(node_poi_df)*100:.1f}%)")
    
    print(f"\nPOWER LAW FIT:")
    print(f"  Equation: POI = {10**intercept:.3f} × Degree^{slope:.3f}")
    print(f"  Exponent (slope): {slope:.3f}")
    print(f"  Pearson correlation: r = {nodes_with_pois['degree'].corr(nodes_with_pois['total_pois']):.3f}")
    
    print(f"\nDEGREE STATISTICS:")
    print(f"  Mean: {nodes_with_pois['degree'].mean():.1f}")
    print(f"  Median: {nodes_with_pois['degree'].median():.1f}")
    print(f"  Max: {nodes_with_pois['degree'].max()}")
    
    print(f"\nPOI STATISTICS:")
    print(f"  Mean: {nodes_with_pois['total_pois'].mean():.1f}")
    print(f"  Median: {nodes_with_pois['total_pois'].median():.1f}")
    print(f"  Max: {nodes_with_pois['total_pois'].max()}")
    
    # Identify superhubs
    superhubs = nodes_with_pois.nlargest(10, 'total_pois')[['node', 'degree', 'total_pois', 'poi_diversity']]
    print(f"\nTOP 10 SUPERHUBS:")
    print(superhubs.to_string(index=False))
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    """
    Run all visualizations to demonstrate power law relationship
    """
    
    print("\n" + "+" * 70)
    print("POWER LAW VISUALIZATION GENERATOR")
    print("+" * 70)
    
    # Print statistics
    print_statistics()
    
    # Create side-by-side comparison (linear vs log-log)
    print("\n[1/2] Creating Linear vs Log-Log comparison...")
    create_power_law_comparison()
    
    # Create enhanced version with fitted lines
    print("\n[2/2] Creating enhanced POI plot with fitted lines...")
    create_enhanced_poi_plot()
    
    print("\n" + "+" * 70)
    print("✓ ALL VISUALIZATIONS COMPLETE!")
    print("+" * 70)
    print("\nGenerated files:")
    print("  - results/power_law_comparison.png (for presentation slide)")
    print("  - results/poi_vs_centrality_enhanced.png (updated 4-panel plot)")
    print("\nUse power_law_comparison.png to show the log-log linearity!")

