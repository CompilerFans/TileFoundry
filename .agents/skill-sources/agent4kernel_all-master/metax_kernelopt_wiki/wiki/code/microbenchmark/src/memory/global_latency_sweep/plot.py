import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Read the data
data = pd.read_csv('result.csv')

# Find the maximum values for Latency and Bandwidth in the entire dataset
max_latency = data['Latency(cycles)'].max()
max_bandwidth = data['Bandwidth(GB/sec)'].max()

for selected_array_size in data['ArraySize'].unique():
    for selected_stride in data['Stride'].unique():
        # Filter the data for the selected ArraySize and Stride
        filtered_data = data[(data['ArraySize'] == selected_array_size) & (data['Stride'] == selected_stride)]

        # Pivot the data for heatmaps
        latency_pivot = filtered_data.pivot("InstPerThread", "#Warp", "Latency(cycles)")
        bandwidth_pivot = filtered_data.pivot("InstPerThread", "#Warp", "Bandwidth(GB/sec)")

        # Plotting the heatmaps
        plt.figure(figsize=(14, 6))

        # Latency Heatmap
        plt.subplot(1, 2, 1)
        sns.heatmap(latency_pivot, annot=True, fmt=".1f", cmap="viridis", vmax=max_latency)
        plt.title(f'Latency (cycle) for ArraySize {selected_array_size} and Stride {selected_stride}')

        # Bandwidth Heatmap
        plt.subplot(1, 2, 2)
        sns.heatmap(bandwidth_pivot, annot=True, fmt=".2f", cmap="magma", vmax=max_bandwidth)
        plt.title(f'Bandwidth (GB/sec) for ArraySize {selected_array_size} and Stride {selected_stride}')

        # Save the figure
        plt.tight_layout()
        array_size = selected_array_size/1024
        plt.savefig(f'heatmap_{array_size:.0f}K_{selected_stride}.png')
