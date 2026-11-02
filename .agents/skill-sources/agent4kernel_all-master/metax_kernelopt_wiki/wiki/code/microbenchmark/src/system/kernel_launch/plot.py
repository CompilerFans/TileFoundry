import pandas as pd
import matplotlib.pyplot as plt

# Read the CSV data (skip the first line which contains the NullKernel info)
df = pd.read_csv('result.csv', skiprows=1)

# Create the figure and axis
plt.figure(figsize=(10, 6))

# Plot lines for each numBlocks value
for num_blocks in df['numBlocks'].unique():
    data = df[df['numBlocks'] == num_blocks]
    plt.plot(data['workUnit'], data['avgOverhead'], 
             marker='o', label=f'numBlocks={num_blocks}')

# Set x-axis to log scale
plt.xscale('log')

# Customize the plot
plt.xlabel('Work Unit')
plt.ylabel('Average Overhead (ms)')
plt.title('Kernel Launch Performance')
plt.grid(True)
plt.legend()

# Save the plot
plt.savefig('kernel_launch_plot.png')
plt.close()