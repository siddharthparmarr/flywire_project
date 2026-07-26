import pandas as pd
import scipy.sparse as sp
import numpy as np

print("1. Loading visual subset & connectome...")
# Load visual neurons (79,481)
visual_df = pd.read_csv("visual_neurons_filtered.csv", low_memory=False)
visual_ids = set(visual_df['root_id'].dropna().astype('Int64'))

# Load connectome (using chunking or full read)
connectome = pd.read_csv("../data/raw/annotated_connectome.csv", low_memory=False)

# Ensure ID types match
connectome['pre_pt_root_id'] = connectome['pre_pt_root_id'].astype('Int64')
connectome['post_pt_root_id'] = connectome['post_pt_root_id'].astype('Int64')

print("2. Filtering for internal visual edges (Visual -> Visual)...")
# Filter where BOTH pre and post are inside the 79k visual set
MIN_SYNAPSE_WEIGHT = 1  # Keep all edges (set to 5 or 10 if you want to prune noise)

visual_edges = connectome[
    (connectome['weight'] >= MIN_SYNAPSE_WEIGHT) &
    (connectome['pre_pt_root_id'].isin(visual_ids)) &
    (connectome['post_pt_root_id'].isin(visual_ids))
].copy()

print(f"Total visual-to-visual directed edges found: {len(visual_edges):,}")
print(f"Total synapses across these edges: {visual_edges['weight'].sum():,}")

# Save the full edge list CSV
visual_edges.to_csv("visual_network_edges.csv", index=False)
print("Saved edge list to 'visual_network_edges.csv'")

# -------------------------------------------------------------
# 3. Optional: Convert to Sparse Adjacency Matrix (Memory Efficient)
# -------------------------------------------------------------
print("\n3. Building Sparse Adjacency Matrix (79k x 79k)...")

# Index mapping for root_id <-> matrix index
unique_ids = sorted(list(visual_ids))
id_to_idx = {root_id: idx for idx, root_id in enumerate(unique_ids)}

row_indices = visual_edges['pre_pt_root_id'].map(id_to_idx).values
col_indices = visual_edges['post_pt_root_id'].map(id_to_idx).values
weights = visual_edges['weight'].values

# Create Compressed Sparse Row (CSR) matrix
adj_matrix = sp.csr_matrix(
    (weights, (row_indices, col_indices)), 
    shape=(len(unique_ids), len(unique_ids)),
    dtype=np.int32
)

# Save sparse matrix for LIF simulation / graph analysis
sp.save_npz("visual_adj_matrix.npz", adj_matrix)
print("Saved sparse adjacency matrix to 'visual_adj_matrix.npz'")
