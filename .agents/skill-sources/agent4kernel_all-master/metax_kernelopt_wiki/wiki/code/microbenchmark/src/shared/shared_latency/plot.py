import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Reading data from 'result.csv'
df = pd.read_csv('result.csv')

# Setting up the plots
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Line plots for Latency vs. InstPerThread for each #Warp value
for warp in df['#Warp'].unique():
    subset = df[df['#Warp'] == warp]
    axes[0, 0].plot(subset['InstPerThread'], subset['Latency(cycle)'], label=f'Warp={warp}')
axes[0, 0].set_xlabel('InstPerThread')
axes[0, 0].set_ylabel('Latency (cycles)')
axes[0, 0].set_title('Latency vs. InstPerThread for each #Warp')
axes[0, 0].legend()

# Line plots for Bandwidth vs. InstPerThread for each #Warp value
for warp in df['#Warp'].unique():
    subset = df[df['#Warp'] == warp]
    axes[0, 1].plot(subset['InstPerThread'], subset['Bandwidth(B/cycle)'], label=f'Warp={warp}')
axes[0, 1].set_xlabel('InstPerThread')
axes[0, 1].set_ylabel('Bandwidth (B/cycle)')
axes[0, 1].set_title('Bandwidth vs. InstPerThread for each #Warp')
axes[0, 1].legend()

# Heatmap for Latency
latency_heatmap = df.pivot("InstPerThread", "#Warp", "Latency(cycle)")
sns.heatmap(latency_heatmap, ax=axes[1, 0], cmap='viridis', annot=True)
axes[1, 0].set_title('Latency Heatmap')

# Heatmap for Bandwidth
bandwidth_heatmap = df.pivot("InstPerThread", "#Warp", "Bandwidth(B/cycle)")
sns.heatmap(bandwidth_heatmap, ax=axes[1, 1], cmap='viridis', annot=True)
axes[1, 1].set_title('Bandwidth Heatmap')

# Adjust layout and save the plot
plt.tight_layout()
plt.savefig('plot.png')
